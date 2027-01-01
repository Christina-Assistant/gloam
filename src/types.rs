//! Static type checker. Runs over the whole program before anything executes.

use crate::ast::*;
use crate::builtins;
use crate::error::{Error, Span};
use std::collections::{HashMap, HashSet};

/// A `struct` or `enum` declaration, known only to the checker.
#[derive(Clone)]
enum TypeDef {
    Struct(Vec<(String, Type)>),
    /// Variants with their payload fields (`(variant, [(field, type)])`).
    Enum(Vec<(String, Vec<(String, Type)>)>),
}

/// Scope stack of variable types. Cheap enough to clone for REPL rollback.
#[derive(Clone)]
pub struct TypeEnv {
    scopes: Vec<HashMap<String, Type>>,
    /// Expected return type of each enclosing function.
    ret_stack: Vec<Type>,
    /// Number of enclosing loops in the current function (for `break` / `continue`).
    loop_depth: usize,
    /// Declared structs and enums; they are top-level only, so one flat table.
    types: HashMap<String, TypeDef>,
}

impl TypeEnv {
    pub fn with_builtins() -> Self {
        let root = builtins::NATIVES
            .iter()
            .map(|n| (n.name.to_string(), Type::Builtin(n.name)))
            .collect();
        Self {
            scopes: vec![root],
            ret_stack: Vec::new(),
            loop_depth: 0,
            types: HashMap::new(),
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    pub fn define(&mut self, name: String, ty: Type) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, ty);
        }
    }

    pub fn get(&self, name: &str) -> Option<&Type> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    /// Every visible name (innermost first, duplicates removed) for suggestions.
    pub fn visible_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for scope in self.scopes.iter().rev() {
            for name in scope.keys() {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
        }
        out
    }
}

/// Levenshtein distance on characters.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().flat_map(char::to_lowercase).collect();
    let b: Vec<char> = b.chars().flat_map(char::to_lowercase).collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Closest candidate within a small edit distance (or a shared prefix of length >= 3).
fn suggest_name<'a>(name: &str, candidates: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let len = name.chars().count();
    let max_d = (len / 3).clamp(1, 3);
    let mut best: Option<(usize, String)> = None;
    for cand in candidates {
        if cand == name || cand.is_empty() {
            continue;
        }
        let d = edit_distance(name, cand);
        let prefix = len >= 3 && (cand.starts_with(name) || name.starts_with(cand));
        if d <= max_d || prefix {
            let better = match &best {
                None => true,
                Some((bd, bs)) => d < *bd || (d == *bd && cand < bs.as_str()),
            };
            if better {
                best = Some((d, cand.to_string()));
            }
        }
    }
    best.map(|(_, c)| c)
}

/// Recognize parser-mangled std module calls: `__std_nn_forward` -> ("nn", "forward").
fn std_module_method(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("__std_")?;
    let (module, method) = rest.split_once('_')?;
    if matches!(module, "ai" | "train" | "nn" | "gpu" | "regex") && !method.is_empty() {
        Some((module, method))
    } else {
        None
    }
}

fn undefined_message(name: &str, tenv: &TypeEnv) -> String {
    if let Some((module, method)) = std_module_method(name) {
        let prefix = format!("__std_{module}_");
        let methods: Vec<String> = tenv
            .visible_names()
            .into_iter()
            .filter_map(|n| n.strip_prefix(&prefix).map(str::to_owned))
            .collect();
        return match suggest_name(method, methods.iter().map(String::as_str)) {
            Some(found) => format!(
                "module '{module}' has no function '{method}' (did you mean '{module}.{found}'?)"
            ),
            None => format!("module '{module}' has no function '{method}'"),
        };
    }
    let names = tenv.visible_names();
    match suggest_name(name, names.iter().map(String::as_str)) {
        Some(found) => format!("undefined variable '{name}' (did you mean '{found}'?)"),
        None => format!("undefined variable '{name}'"),
    }
}

/// Check a program; returns the type of its last statement.
pub fn check_program(stmts: &[Stmt], tenv: &mut TypeEnv) -> Result<Type, Error> {
    check_block(stmts, tenv)
}

/// Define the signatures of every function declared directly in this block before
/// checking it, so functions can call ones declared later (mutual recursion, P0-4).
/// The evaluator hoists the same way.
pub fn hoist(stmts: &[Stmt], tenv: &mut TypeEnv) -> Result<(), Error> {
    let mut seen = HashSet::new();
    let mut declared = HashSet::new();
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::Fn(decl) => {
                let name = decl.name.clone().unwrap_or_default();
                if decl.is_ctor {
                    let fields = decl
                        .params
                        .iter()
                        .map(|p| (p.name.clone(), p.ty.clone().unwrap_or(Type::Any)))
                        .collect();
                    declare_type(tenv, &mut declared, stmt.span, &name, TypeDef::Struct(fields))?;
                }
                if !seen.insert(name.clone()) {
                    return Err(Error::ty(
                        stmt.span,
                        format!("function '{name}' is defined twice in the same block"),
                    ));
                }
                tenv.define(name, decl.signature());
            }
            StmtKind::Let {
                ty: Some(Type::EnumNs(name)),
                expr,
                ..
            } => {
                let ExprKind::Map(entries) = &expr.kind else { continue };
                let variants: Vec<(String, Vec<(String, Type)>)> = entries
                    .iter()
                    .filter_map(|(k, v)| match &k.kind {
                        ExprKind::Str(s) => {
                            // Payload variants are stored as constructor lambdas.
                            let fields = match &v.kind {
                                ExprKind::Lambda(decl) => decl
                                    .params
                                    .iter()
                                    .map(|p| (p.name.clone(), p.ty.clone().unwrap_or(Type::Any)))
                                    .collect(),
                                _ => Vec::new(),
                            };
                            Some((s.to_string(), fields))
                        }
                        _ => None,
                    })
                    .collect();
                declare_type(tenv, &mut declared, stmt.span, name, TypeDef::Enum(variants))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn declare_type(
    tenv: &mut TypeEnv,
    declared: &mut HashSet<String>,
    span: Span,
    name: &str,
    def: TypeDef,
) -> Result<(), Error> {
    if !declared.insert(name.to_string()) {
        return Err(Error::ty(span, format!("type '{name}' is declared twice")));
    }
    tenv.types.insert(name.to_string(), def);
    Ok(())
}

/// Every struct or enum named in an annotation must have been declared.
fn known_type(ty: &Type, tenv: &TypeEnv, span: Span) -> Result<(), Error> {
    match ty {
        Type::Named(name) if !tenv.types.contains_key(name) => {
            Err(Error::ty(span, format!("unknown type '{name}'")))
        }
        Type::List(item) => known_type(item, tenv, span),
        Type::Map(k, v) => {
            known_type(k, tenv, span)?;
            known_type(v, tenv, span)
        }
        Type::Fn { params, ret, .. } => {
            for p in params {
                known_type(p, tenv, span)?;
            }
            known_type(ret, tenv, span)
        }
        _ => Ok(()),
    }
}

fn check_block(stmts: &[Stmt], tenv: &mut TypeEnv) -> Result<Type, Error> {
    hoist(stmts, tenv)?;
    let mut last = Type::Nil;
    for stmt in stmts {
        last = check_stmt(stmt, tenv)?;
    }
    Ok(last)
}

fn check_scoped(stmts: &[Stmt], tenv: &mut TypeEnv) -> Result<Type, Error> {
    tenv.push_scope();
    let r = check_block(stmts, tenv);
    tenv.pop_scope();
    r
}

/// Do all paths through the block end in `return`?
fn always_returns(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match &s.kind {
        StmtKind::Return(_) => true,
        StmtKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            // `if true` never reaches its `else`; `match` is rewritten to one.
            always_returns(then_branch)
                && (matches!(cond.kind, ExprKind::Bool(true)) || always_returns(else_branch))
        }
        StmtKind::Try { body, handler, .. } => always_returns(body) && always_returns(handler),
        StmtKind::ValueMatch { arms, .. } => {
            !arms.is_empty() && arms.iter().all(|arm| always_returns(&arm.body))
        }
        _ => false,
    })
}

fn check_fn_body(decl: &FnDecl, tenv: &mut TypeEnv) -> Result<(), Error> {
    for p in &decl.params {
        if let Some(ty) = &p.ty {
            known_type(ty, tenv, p.span)?;
        }
    }
    let ret = decl.ret_ty.clone().unwrap_or(Type::Any);
    known_type(&ret, tenv, decl.span)?;
    tenv.push_scope();
    for p in &decl.params {
        // A default may refer to earlier parameters, so it is checked before the
        // parameter it belongs to is in scope.
        if let Some(default) = &p.default {
            let dt = check_expr(default, tenv)?;
            if let Some(ty) = &p.ty {
                if !ty.is_compatible(&dt) {
                    return Err(Error::ty(
                        default.span,
                        format!("default for '{}' must be {ty}, got {dt}", p.name),
                    ));
                }
            }
        }
        tenv.define(p.name.clone(), p.ty.clone().unwrap_or(Type::Any));
    }
    tenv.ret_stack.push(ret.clone());
    let saved_loops = std::mem::replace(&mut tenv.loop_depth, 0);
    let res = check_block(&decl.body, tenv);
    tenv.loop_depth = saved_loops;
    tenv.ret_stack.pop();
    tenv.pop_scope();

    let last = res?;
    // Without a final `return`, the value of the last statement is returned.
    if ret != Type::Nil && ret != Type::Any && !always_returns(&decl.body) && !ret.is_compatible(&last) {
        let name = decl.name.as_deref().unwrap_or("<fn>");
        return Err(Error::ty(
            decl.span,
            format!("function '{name}' must return {ret}, but its body can end with {last}"),
        ));
    }
    Ok(())
}

fn expect_bool(what: &str, cond: &Expr, tenv: &mut TypeEnv) -> Result<(), Error> {
    let t = check_expr(cond, tenv)?;
    if Type::Bool.is_compatible(&t) {
        Ok(())
    } else {
        Err(Error::ty(cond.span, format!("{what} condition expects bool, got {t}")))
    }
}

pub fn check_stmt(stmt: &Stmt, tenv: &mut TypeEnv) -> Result<Type, Error> {
    match &stmt.kind {
        // `enum`: the generated map is only the run-time representation.
        StmtKind::Let {
            name,
            ty: Some(ns @ Type::EnumNs(_)),
            ..
        } => {
            tenv.define(name.clone(), ns.clone());
            Ok(Type::Nil)
        }
        StmtKind::Let { name, ty, expr, .. } => {
            if let Some(annotated) = ty {
                known_type(annotated, tenv, expr.span)?;
            }
            let val_ty = check_expr(expr, tenv)?;
            let final_ty = match ty {
                Some(expected) if !expected.is_compatible(&val_ty) => {
                    return Err(Error::ty(
                        expr.span,
                        format!("variable '{name}' expects {expected}, got {val_ty}"),
                    ));
                }
                Some(expected) => expected.clone(),
                None => val_ty,
            };
            tenv.define(name.clone(), final_ty);
            Ok(Type::Nil)
        }
        StmtKind::Assign { target, op, value } => {
            let (target_ty, what) = match &target.kind {
                ExprKind::Ident { name, .. } => (
                    tenv.get(name)
                        .cloned()
                        .ok_or_else(|| Error::ty(target.span, undefined_message(name, tenv)))?,
                    format!("'{name}'"),
                ),
                ExprKind::Index { target: base, .. } => {
                    match check_expr(base, tenv)? {
                        Type::Str => return Err(Error::ty(target.span, "strings are immutable")),
                        Type::EnumNs(_) => return Err(Error::ty(target.span, "enum variants cannot be assigned")),
                        _ => {}
                    }
                    (check_expr(target, tenv)?, "element".to_string())
                }
                _ => return Err(Error::ty(target.span, "invalid assignment target")),
            };
            let value_ty = check_expr(value, tenv)?;
            let result_ty = match op {
                Some(op) => binary_type(*op, &target_ty, &value_ty, stmt.span)?,
                None => value_ty,
            };
            if !target_ty.is_compatible(&result_ty) {
                return Err(Error::ty(
                    value.span,
                    format!("cannot assign {result_ty} to {what} of type {target_ty}"),
                ));
            }
            Ok(Type::Nil)
        }
        StmtKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expect_bool("if", cond, tenv)?;
            check_scoped(then_branch, tenv)?;
            check_scoped(else_branch, tenv)?;
            Ok(Type::Nil)
        }
        StmtKind::While { cond, body } => {
            expect_bool("while", cond, tenv)?;
            tenv.loop_depth += 1;
            let r = check_scoped(body, tenv);
            tenv.loop_depth -= 1;
            r?;
            Ok(Type::Nil)
        }
        StmtKind::For { var, iter, body } => {
            let var_ty = match iter {
                ForIter::Range(start, end) => {
                    for bound in [start, end] {
                        let t = check_expr(bound, tenv)?;
                        if !Type::Int.is_compatible(&t) {
                            return Err(Error::ty(bound.span, format!("range bounds must be int, got {t}")));
                        }
                    }
                    Type::Int
                }
                ForIter::Each(collection) => match check_expr(collection, tenv)? {
                    Type::List(t) => *t,
                    Type::Map(k, _) => *k,
                    Type::Str => Type::Str,
                    Type::Any => Type::Any,
                    other => {
                        return Err(Error::ty(collection.span, format!("cannot iterate over {other}")))
                    }
                },
            };
            tenv.push_scope();
            tenv.define(var.clone(), var_ty);
            tenv.loop_depth += 1;
            let r = check_block(body, tenv);
            tenv.loop_depth -= 1;
            tenv.pop_scope();
            r?;
            Ok(Type::Nil)
        }
        StmtKind::Fn(decl) => {
            if decl.is_ctor {
                // The body is generated; only the field types need checking.
                for p in &decl.params {
                    if let Some(ty) = &p.ty {
                        known_type(ty, tenv, p.span)?;
                    }
                }
            } else {
                check_fn_body(decl, tenv)?;
            }
            Ok(Type::Nil)
        }
        StmtKind::Return(expr) => {
            let expected = tenv
                .ret_stack
                .last()
                .cloned()
                .ok_or_else(|| Error::ty(stmt.span, "'return' outside of a function"))?;
            let (actual, span) = match expr {
                Some(e) => (check_expr(e, tenv)?, e.span),
                None => (Type::Nil, stmt.span),
            };
            if !expected.is_compatible(&actual) {
                return Err(Error::ty(span, format!("return expects {expected}, got {actual}")));
            }
            Ok(Type::Nil)
        }
        StmtKind::Break | StmtKind::Continue => {
            if tenv.loop_depth == 0 {
                let word = if matches!(stmt.kind, StmtKind::Break) { "break" } else { "continue" };
                return Err(Error::ty(stmt.span, format!("'{word}' outside of a loop")));
            }
            Ok(Type::Nil)
        }
        StmtKind::Try { body, name, handler } => {
            // `break` / `continue` may not leave a `try` block: its handler would stay.
            let loops = std::mem::replace(&mut tenv.loop_depth, 0);
            let result = check_scoped(body, tenv);
            tenv.loop_depth = loops;
            result?;
            tenv.push_scope();
            tenv.define(name.clone(), Type::Str);
            let result = check_block(handler, tenv);
            tenv.pop_scope();
            result?;
            Ok(Type::Nil)
        }
        StmtKind::ValueMatch { subject, arms, .. } => {
            let subject_ty = check_expr(subject, tenv)?;
            let mut arm_types = Vec::with_capacity(arms.len());
            for arm in arms {
                tenv.push_scope();
                let mut seen = HashSet::new();
                let result = check_pattern(&arm.pattern, &subject_ty, tenv, &mut seen)
                    .and_then(|()| check_block(&arm.body, tenv));
                tenv.pop_scope();
                arm_types.push(result?);
            }
            check_exhaustive(arms, &subject_ty, tenv, stmt.span)?;
            Ok(unify(arm_types))
        }
        StmtKind::Expr(expr) => check_expr(expr, tenv),
    }
}

/// Check a value pattern against the subject's type, defining its bindings in
/// the current (arm) scope. `seen` rejects a name bound twice in one pattern.
fn check_pattern(
    pat: &Pattern,
    expected: &Type,
    tenv: &mut TypeEnv,
    seen: &mut HashSet<String>,
) -> Result<(), Error> {
    let bind = |name: &str, ty: Type, tenv: &mut TypeEnv, seen: &mut HashSet<String>, span: Span| -> Result<(), Error> {
        if !seen.insert(name.to_string()) {
            return Err(Error::ty(span, format!("variable '{name}' is bound twice in one pattern")));
        }
        tenv.define(name.to_string(), ty);
        Ok(())
    };
    let literal = |actual: Type, what: &str, span: Span| -> Result<(), Error> {
        if !expected.is_compatible(&actual) {
            return Err(Error::ty(
                span,
                format!("pattern {what} cannot match a value of type {expected}"),
            ));
        }
        Ok(())
    };
    match &pat.kind {
        PatternKind::Wildcard => Ok(()),
        PatternKind::Var { name, .. } => bind(name, expected.clone(), tenv, seen, pat.span),
        PatternKind::Int(n) => literal(Type::Int, &n.to_string(), pat.span),
        PatternKind::Float(x) => literal(Type::Float, &x.to_string(), pat.span),
        PatternKind::Str(s) => literal(Type::Str, &format!("{s:?}"), pat.span),
        PatternKind::Bool(b) => literal(Type::Bool, &b.to_string(), pat.span),
        PatternKind::Nil => literal(Type::Nil, "nil", pat.span),
        PatternKind::Variant {
            enum_name,
            variant,
            tag,
            args,
            ..
        } => {
            let def = match expected {
                Type::Any => tenv.types.get(enum_name).cloned(),
                Type::Named(n) if n == enum_name => tenv.types.get(n).cloned(),
                Type::Named(n) => {
                    return Err(Error::ty(
                        pat.span,
                        format!("pattern '{tag}' matches enum '{enum_name}', but the value has type {n}"),
                    ))
                }
                other => {
                    return Err(Error::ty(
                        pat.span,
                        format!("pattern '{tag}' matches an enum, but the value has type {other}"),
                    ))
                }
            };
            let Some(TypeDef::Enum(variants)) = def else {
                return Err(Error::ty(pat.span, format!("unknown enum '{enum_name}' in pattern")));
            };
            let Some((_, fields)) = variants.iter().find(|(v, _)| v == variant) else {
                let names: Vec<&str> = variants.iter().map(|(v, _)| v.as_str()).collect();
                let msg = match suggest_name(variant, names) {
                    Some(found) => format!("enum '{enum_name}' has no variant '{variant}' (did you mean '{found}'?)"),
                    None => format!("enum '{enum_name}' has no variant '{variant}'"),
                };
                return Err(Error::ty(pat.span, msg));
            };
            if args.len() != fields.len() {
                return Err(Error::ty(
                    pat.span,
                    format!(
                        "variant '{tag}' takes {} field(s), pattern has {}",
                        fields.len(),
                        args.len()
                    ),
                ));
            }
            for (arg, (_, field_ty)) in args.iter().zip(fields) {
                check_pattern(arg, field_ty, tenv, seen)?;
            }
            Ok(())
        }
        PatternKind::Struct { name, fields, rest } => {
            let def = match expected {
                Type::Any => tenv.types.get(name).cloned(),
                Type::Named(n) if n == name => tenv.types.get(n).cloned(),
                Type::Named(n) => {
                    return Err(Error::ty(
                        pat.span,
                        format!("pattern '{name}{{..}}' matches struct '{name}', but the value has type {n}"),
                    ))
                }
                other => {
                    return Err(Error::ty(
                        pat.span,
                        format!("pattern '{name}{{..}}' matches a struct, but the value has type {other}"),
                    ))
                }
            };
            let Some(TypeDef::Struct(def_fields)) = def else {
                return Err(Error::ty(pat.span, format!("unknown struct '{name}' in pattern")));
            };
            for (fname, sub) in fields {
                let Some((_, field_ty)) = def_fields.iter().find(|(n, _)| n == fname) else {
                    let names: Vec<&str> = def_fields.iter().map(|(n, _)| n.as_str()).collect();
                    let msg = match suggest_name(fname, names) {
                        Some(found) => format!("struct '{name}' has no field '{fname}' (did you mean '{found}'?)"),
                        None => format!("struct '{name}' has no field '{fname}'"),
                    };
                    return Err(Error::ty(sub.span, msg));
                };
                check_pattern(sub, field_ty, tenv, seen)?;
            }
            if !rest {
                let missing: Vec<&str> = def_fields
                    .iter()
                    .filter(|(n, _)| !fields.iter().any(|(f, _)| f == n))
                    .map(|(n, _)| n.as_str())
                    .collect();
                if !missing.is_empty() {
                    return Err(Error::ty(
                        pat.span,
                        format!(
                            "pattern for struct '{name}' is missing field(s) {} (add them or use ..)",
                            missing.join(", ")
                        ),
                    ));
                }
            }
            Ok(())
        }
        PatternKind::Map { entries } => {
            let (key_ty, val_ty) = match expected {
                Type::Map(k, v) => ((**k).clone(), (**v).clone()),
                Type::Any => (Type::Any, Type::Any),
                other => {
                    return Err(Error::ty(
                        pat.span,
                        format!("map pattern cannot match a value of type {other}"),
                    ))
                }
            };
            for (key, sub) in entries {
                let key_lit = match key {
                    MapKey::Str(_) => Type::Str,
                    MapKey::Int(_) => Type::Int,
                    MapKey::Bool(_) => Type::Bool,
                };
                if !key_ty.is_compatible(&key_lit) {
                    return Err(Error::ty(
                        sub.span,
                        format!("map pattern key has type {key_lit}, but the map's keys are {key_ty}"),
                    ));
                }
                check_pattern(sub, &val_ty, tenv, seen)?;
            }
            Ok(())
        }
        PatternKind::List { items, rest } => {
            let elem = match expected {
                Type::List(t) => (**t).clone(),
                Type::Any => Type::Any,
                other => {
                    return Err(Error::ty(
                        pat.span,
                        format!("list pattern cannot match a value of type {other}"),
                    ))
                }
            };
            for sub in items {
                check_pattern(sub, &elem, tenv, seen)?;
            }
            if let Some(Rest { name: Some(name), .. }) = rest {
                bind(name, Type::List(Box::new(elem)), tenv, seen, pat.span)?;
            }
            Ok(())
        }
    }
}

/// A pattern that matches every value of its type (ignoring literals' types).
fn is_irrefutable(pattern: &Pattern) -> bool {
    match &pattern.kind {
        PatternKind::Wildcard | PatternKind::Var { .. } => true,
        PatternKind::Variant { args, .. } => args.iter().all(is_irrefutable),
        PatternKind::Struct { fields, .. } => fields.iter().all(|(_, p)| is_irrefutable(p)),
        _ => false,
    }
}

fn check_exhaustive(arms: &[MatchArm], subject_ty: &Type, tenv: &TypeEnv, span: Span) -> Result<(), Error> {
    if arms
        .iter()
        .any(|arm| matches!(arm.pattern.kind, PatternKind::Wildcard | PatternKind::Var { .. }))
    {
        return Ok(());
    }
    let missing = |what: &str| {
        if what.is_empty() {
            Error::ty(span, format!("match on {subject_ty} is not exhaustive: add a _ arm"))
        } else {
            Error::ty(
                span,
                format!("match on {subject_ty} is not exhaustive: missing {what} (or add a _ arm)"),
            )
        }
    };
    match subject_ty {
        Type::Nil => {
            if arms.iter().any(|arm| matches!(arm.pattern.kind, PatternKind::Nil)) {
                Ok(())
            } else {
                Err(missing("nil"))
            }
        }
        Type::Bool => {
            let t = arms.iter().any(|a| matches!(a.pattern.kind, PatternKind::Bool(true)));
            let f = arms.iter().any(|a| matches!(a.pattern.kind, PatternKind::Bool(false)));
            match (t, f) {
                (true, true) => Ok(()),
                (false, true) => Err(missing("true")),
                (true, false) => Err(missing("false")),
                (false, false) => Err(missing("true and false")),
            }
        }
        Type::List(_) => {
            // A list is covered when every length is: exact-length arms for
            // 0..k plus a `[..]`-style arm with k leading irrefutable items.
            let mut exact: HashSet<usize> = HashSet::new();
            let mut rest_from: Option<usize> = None;
            for arm in arms {
                if let PatternKind::List { items, rest } = &arm.pattern.kind {
                    if items.iter().all(is_irrefutable) {
                        match rest {
                            None => {
                                exact.insert(items.len());
                            }
                            Some(_) => {
                                rest_from = Some(rest_from.map_or(items.len(), |k: usize| k.min(items.len())));
                            }
                        }
                    }
                }
            }
            match rest_from {
                Some(k) if (0..k).all(|len| exact.contains(&len)) => Ok(()),
                _ => Err(missing("")),
            }
        }
        Type::Named(name) => match tenv.types.get(name) {
            Some(TypeDef::Enum(variants)) => {
                let missing_variants: Vec<String> = variants
                    .iter()
                    .filter(|(v, fields)| {
                        !arms.iter().any(|arm| match &arm.pattern.kind {
                            PatternKind::Variant {
                                enum_name,
                                variant,
                                args,
                                ..
                            } => enum_name == name
                                && variant == v
                                && args.len() == fields.len()
                                && args.iter().all(is_irrefutable),
                            _ => false,
                        })
                    })
                    .map(|(v, fields)| {
                        if fields.is_empty() {
                            format!("{name}.{v}")
                        } else {
                            format!("{name}.{v}(..)")
                        }
                    })
                    .collect();
                if missing_variants.is_empty() {
                    Ok(())
                } else {
                    Err(missing(&missing_variants.join(", ")))
                }
            }
            Some(TypeDef::Struct(fields)) => {
                let covered = arms.iter().any(|arm| match &arm.pattern.kind {
                    PatternKind::Struct {
                        name: pname,
                        fields: pfields,
                        rest,
                    } => {
                        pname == name
                            && (*rest
                                || fields
                                    .iter()
                                    .all(|(f, _)| pfields.iter().any(|(pf, _)| pf == f)))
                            && pfields.iter().all(|(_, p)| is_irrefutable(p))
                    }
                    _ => false,
                });
                if covered {
                    Ok(())
                } else {
                    Err(missing(&format!("a complete '{name}{{..}}' pattern")))
                }
            }
            _ => Err(missing("")),
        },
        _ => Err(missing("")),
    }
}

/// Element type of a list / map literal: the common type, or `any` if they differ.
fn unify(types: impl IntoIterator<Item = Type>) -> Type {
    let mut iter = types.into_iter();
    let Some(first) = iter.next() else { return Type::Any };
    if iter.all(|t| t == first) {
        first
    } else {
        Type::Any
    }
}

pub fn check_expr(expr: &Expr, tenv: &mut TypeEnv) -> Result<Type, Error> {
    let span = expr.span;
    match &expr.kind {
        ExprKind::Int(_) => Ok(Type::Int),
        ExprKind::Float(_) => Ok(Type::Float),
        ExprKind::Bool(_) => Ok(Type::Bool),
        ExprKind::Str(_) => Ok(Type::Str),
        ExprKind::Nil => Ok(Type::Nil),
        ExprKind::Ident { name, .. } => tenv
            .get(name)
            .cloned()
            .ok_or_else(|| Error::ty(span, undefined_message(name, tenv))),
        ExprKind::List(items) => {
            let mut types = Vec::with_capacity(items.len());
            for item in items {
                types.push(check_expr(item, tenv)?);
            }
            Ok(Type::List(Box::new(unify(types))))
        }
        ExprKind::Map(entries) => {
            let (mut keys, mut vals) = (Vec::new(), Vec::new());
            for (k, v) in entries {
                let kt = check_expr(k, tenv)?;
                if !kt.is_hashable() {
                    return Err(Error::ty(k.span, format!("map keys must be int, str or bool, got {kt}")));
                }
                keys.push(kt);
                vals.push(check_expr(v, tenv)?);
            }
            Ok(Type::Map(Box::new(unify(keys)), Box::new(unify(vals))))
        }
        ExprKind::Index { target, index } => {
            let t = check_expr(target, tenv)?;
            let i = check_expr(index, tenv)?;
            let need = |want: &Type| {
                if want.is_compatible(&i) {
                    Ok(())
                } else {
                    Err(Error::ty(index.span, format!("index expects {want}, got {i}")))
                }
            };
            match t {
                Type::Named(name) => {
                    let Some(def) = tenv.types.get(&name) else {
                        return Err(Error::ty(target.span, format!("cannot index into {name}")));
                    };
                    match def {
                        TypeDef::Struct(fields) => {
                            let ExprKind::Str(field) = &index.kind else {
                                let msg = format!("fields of struct '{name}' are written as .name");
                                return Err(Error::ty(index.span, msg));
                            };
                            fields
                                .iter()
                                .find(|(n, _)| n.as_str() == &**field)
                                .map(|(_, ty)| ty.clone())
                                .ok_or_else(|| {
                                    let fields: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
                                    let msg = match suggest_name(&field, fields) {
                                        Some(found) => format!(
                                            "struct '{name}' has no field '{field}' (did you mean '{found}'?)"
                                        ),
                                        None => format!("struct '{name}' has no field '{field}'"),
                                    };
                                    Error::ty(index.span, msg)
                                })
                        }
                        TypeDef::Enum(variants) => {
                            // Payload fields are readable when every variant declares
                            // the field; otherwise match on a variant first.
                            let ExprKind::Str(field) = &index.kind else {
                                let msg = format!("fields of enum '{name}' are written as .name");
                                return Err(Error::ty(index.span, msg));
                            };
                            let mut found: Option<Type> = None;
                            for (variant, fields) in variants {
                                match fields.iter().find(|(n, _)| n.as_str() == &**field) {
                                    Some((_, ty)) if found.is_none() => found = Some(ty.clone()),
                                    Some((_, ty)) if found.as_ref() != Some(ty) => {
                                        return Err(Error::ty(
                                            index.span,
                                            format!("field '{field}' has different types across variants of '{name}'"),
                                        ))
                                    }
                                    Some(_) => {}
                                    None => {
                                        return Err(Error::ty(
                                            index.span,
                                            format!(
                                                "field '{field}' is not on variant '{name}.{variant}'; match on a variant first"
                                            ),
                                        ))
                                    }
                                }
                            }
                            found.ok_or_else(|| Error::ty(index.span, format!("enum '{name}' has no field '{field}'")))
                        }
                    }
                }
                Type::EnumNs(name) => {
                    let Some(TypeDef::Enum(variants)) = tenv.types.get(&name) else {
                        return Err(Error::ty(target.span, format!("cannot index into enum {name}")));
                    };
                    let ExprKind::Str(variant) = &index.kind else {
                        let msg = format!("variants of enum '{name}' are written as {name}.Variant");
                        return Err(Error::ty(index.span, msg));
                    };
                    if let Some((_, fields)) = variants.iter().find(|(v, _)| v == &**variant) {
                        if fields.is_empty() {
                            Ok(Type::Named(name))
                        } else {
                            // A payload variant is a constructor function.
                            Ok(Type::Fn {
                                params: fields.iter().map(|(_, t)| t.clone()).collect(),
                                ret: Box::new(Type::Named(name)),
                                names: fields.iter().map(|(n, _)| n.clone()).collect(),
                                defaults: vec![false; fields.len()],
                            })
                        }
                    } else {
                        let names: Vec<&str> = variants.iter().map(|(v, _)| v.as_str()).collect();
                        let msg = match suggest_name(&variant, names) {
                            Some(found) => format!(
                                "enum '{name}' has no variant '{variant}' (did you mean '{found}'?)"
                            ),
                            None => format!("enum '{name}' has no variant '{variant}'"),
                        };
                        Err(Error::ty(index.span, msg))
                    }
                }
                Type::List(elem) => need(&Type::Int).map(|_| *elem),
                Type::Str => need(&Type::Int).map(|_| Type::Str),
                Type::Map(k, v) => need(&k).map(|_| *v),
                Type::Any => Ok(Type::Any),
                other => Err(Error::ty(target.span, format!("cannot index into {other}"))),
            }
        }
        ExprKind::Lambda(decl) => {
            check_fn_body(decl, tenv)?;
            Ok(decl.signature())
        }
        ExprKind::Unary { op, rhs } => {
            let t = check_expr(rhs, tenv)?;
            match (op, &t) {
                (UnOp::Neg, Type::Int | Type::Float | Type::Duration | Type::Any | Type::Tensor | Type::GpuTensor) => Ok(t),
                (UnOp::Not, Type::Bool | Type::Any) => Ok(Type::Bool),
                _ => Err(Error::ty(span, format!("cannot apply '{}' to {t}", op.symbol()))),
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let lt = check_expr(lhs, tenv)?;
            let rt = check_expr(rhs, tenv)?;
            binary_type(*op, &lt, &rt, span)
        }
        ExprKind::Call { callee, args } => {
            let callee_ty = check_expr(callee, tenv)?;
            let mut supplied: Vec<(Option<&str>, Type, Span)> = Vec::with_capacity(args.len());
            for a in args {
                match &a.kind {
                    ExprKind::NamedArg { name, value } => {
                        supplied.push((Some(name.as_str()), check_expr(value, tenv)?, value.span));
                    }
                    _ => supplied.push((None, check_expr(a, tenv)?, a.span)),
                }
            }
            match callee_ty {
                Type::Any => Ok(Type::Any),
                Type::Builtin(name) => {
                    if supplied.iter().any(|(n, _, _)| n.is_some()) {
                        return Err(Error::ty(span, format!("builtin '{name}' does not accept named arguments")));
                    }
                    let arg_types: Vec<(Type, Span)> = supplied.into_iter().map(|(_, t, s)| (t, s)).collect();
                    builtins::check_call(name, &arg_types, span)
                }
                Type::Fn {
                    params,
                    ret,
                    names,
                    defaults,
                } => {
                    if names.len() != params.len() {
                        // A `fn(..)` annotation carries no parameter names: named
                        // arguments are checked at run time instead.
                        if supplied.iter().any(|(n, _, _)| n.is_some()) {
                            let positional = supplied.iter().take_while(|(n, _, _)| n.is_none()).count();
                            if positional > params.len() {
                                return Err(Error::ty(
                                    span,
                                    format!("expected at most {} arguments, got {}", params.len(), positional),
                                ));
                            }
                            for (i, (_, actual, arg_span)) in supplied.iter().take(positional).enumerate() {
                                if !params[i].is_compatible(actual) {
                                    return Err(Error::ty(
                                        *arg_span,
                                        format!("argument {} expects {}, got {actual}", i + 1, params[i]),
                                    ));
                                }
                            }
                            return Ok(*ret);
                        }
                        if params.len() != supplied.len() {
                            return Err(Error::ty(
                                span,
                                format!("expected {} arguments, got {}", params.len(), supplied.len()),
                            ));
                        }
                        for (i, (expected, (_, actual, arg_span))) in params.iter().zip(&supplied).enumerate() {
                            if !expected.is_compatible(actual) {
                                return Err(Error::ty(
                                    *arg_span,
                                    format!("argument {} expects {expected}, got {actual}", i + 1),
                                ));
                            }
                        }
                        return Ok(*ret);
                    }
                    let bound = map_supplied_args(params.len(), &names, &defaults, &supplied, span)?;
                    for (pi, (expected, slot)) in params.iter().zip(&bound).enumerate() {
                        let Some(ai) = slot else { continue };
                        let (_, actual, arg_span) = &supplied[*ai];
                        if !expected.is_compatible(actual) {
                            return Err(Error::ty(
                                *arg_span,
                                format!("argument {} expects {expected}, got {actual}", pi + 1),
                            ));
                        }
                    }
                    Ok(*ret)
                }
                other => Err(Error::ty(callee.span, format!("cannot call a value of type {other}"))),
            }
        }
        ExprKind::NamedArg { .. } => Err(Error::ty(
            span,
            "a named argument is only allowed in a function call",
        )),
    }
}

/// Map supplied call arguments onto parameters by position and name, checking
/// unknown/duplicate/missing names. Shared shape with the runtime binder in
/// `interp::validate_call`.
fn map_supplied_args(
    param_count: usize,
    names: &[String],
    defaults: &[bool],
    supplied: &[(Option<&str>, Type, Span)],
    span: Span,
) -> Result<Vec<Option<usize>>, Error> {
    let any_named = supplied.iter().any(|(n, _, _)| n.is_some());
    let any_default = defaults.iter().any(|&d| d);
    let mut bound: Vec<Option<usize>> = vec![None; param_count];
    if !any_named && !any_default {
        if supplied.len() != param_count {
            return Err(Error::ty(
                span,
                format!("expected {param_count} arguments, got {}", supplied.len()),
            ));
        }
        for (i, slot) in bound.iter_mut().enumerate() {
            *slot = Some(i);
        }
        return Ok(bound);
    }
    let mut next_pos = 0;
    for (ai, (name, _, _)) in supplied.iter().enumerate() {
        match name {
            None => {
                if next_pos >= param_count {
                    return Err(Error::ty(
                        span,
                        format!("expected at most {param_count} arguments, got {} positional", next_pos + 1),
                    ));
                }
                bound[next_pos] = Some(ai);
                next_pos += 1;
            }
            Some(name) => {
                let Some(pi) = names.iter().position(|p| p == name) else {
                    return Err(Error::ty(span, format!("unknown parameter '{name}'")));
                };
                if bound[pi].is_some() {
                    return Err(Error::ty(span, format!("argument '{name}' was given more than once")));
                }
                bound[pi] = Some(ai);
            }
        }
    }
    for (pi, slot) in bound.iter().enumerate() {
        if slot.is_none() && !defaults[pi] {
            return Err(Error::ty(span, format!("missing argument '{}'", names[pi])));
        }
    }
    Ok(bound)
}

/// Result type of `lt op rt` (shared by binary expressions and `op=` assignments).
pub fn binary_type(op: BinOp, lt: &Type, rt: &Type, span: Span) -> Result<Type, Error> {
    use Type::*;
    let err = || Error::ty(span, format!("cannot apply '{}' to {lt} and {rt}", op.symbol()));
    // Tensors: elementwise arithmetic with tensors or scalars; `==` / `!=` compare values.
    if *lt == Tensor || *rt == Tensor {
        return match (op, lt, rt) {
            (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, Tensor, Tensor) => Ok(Tensor),
            (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, Tensor, Int | Float)
            | (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, Int | Float, Tensor) => Ok(Tensor),
            (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, Tensor, Any)
            | (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, Any, Tensor) => Ok(Any),
            (BinOp::Eq | BinOp::Ne, Tensor | Any, Tensor | Any) => Ok(Bool),
            _ => Err(err()),
        };
    }
    // GPU tensors: same operators as CPU tensors, but the result stays on the GPU.
    if *lt == GpuTensor || *rt == GpuTensor {
        return match (op, lt, rt) {
            (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, GpuTensor, GpuTensor) => Ok(GpuTensor),
            (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, GpuTensor, Int | Float)
            | (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, Int | Float, GpuTensor) => Ok(GpuTensor),
            (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, GpuTensor, Any)
            | (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, Any, GpuTensor) => Ok(Any),
            (BinOp::Eq | BinOp::Ne, GpuTensor | Any, GpuTensor | Any) => Ok(Bool),
            _ => Err(err()),
        };
    }
    // A datetime moves by durations and compares with other datetimes.
    if *lt == Datetime || *rt == Datetime {
        return match (op, lt, rt) {
            (BinOp::Add, Datetime, Duration) => Ok(Datetime),
            (BinOp::Add, Datetime | Any, Any) | (BinOp::Add, Any, Datetime) => Ok(Any),
            (BinOp::Sub, Datetime, Datetime) => Ok(Duration),
            (BinOp::Sub, Datetime, Duration) => Ok(Datetime),
            (BinOp::Sub, Datetime | Any, Any) | (BinOp::Sub, Any, Datetime) => Ok(Any),
            (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, Datetime | Any, Datetime | Any) => Ok(Bool),
            _ => Err(err()),
        };
    }
    // Durations add and compare among themselves and scale by plain ints.
    if *lt == Duration || *rt == Duration {
        return match (op, lt, rt) {
            (BinOp::Add | BinOp::Sub | BinOp::Mod, Duration | Any, Duration | Any) => Ok(Duration),
            (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, Duration | Any, Duration | Any) => Ok(Bool),
            (BinOp::Eq | BinOp::Ne, Duration | Any, Duration | Any) => Ok(Bool),
            (BinOp::Mul, Duration, Int | Any) | (BinOp::Mul, Int | Any, Duration) => Ok(Duration),
            (BinOp::Div, Duration, Int) => Ok(Duration),
            (BinOp::Div, Duration | Any, Duration) => Ok(Int),
            (BinOp::Div, Duration, Any) => Ok(Any),
            _ => Err(err()),
        };
    }
    match op {
        BinOp::And | BinOp::Or => {
            if Bool.is_compatible(lt) && Bool.is_compatible(rt) {
                Ok(Bool)
            } else {
                Err(err())
            }
        }
        BinOp::Add => match (lt, rt) {
            (Int, Int) => Ok(Int),
            (Float, Float) => Ok(Float),
            (Str, Str) => Ok(Str),
            (List(a), List(b)) if a.is_compatible(b) => Ok(List(if **a == Any { b.clone() } else { a.clone() })),
            (Any, t @ (Int | Float | Str | List(_) | Any)) | (t @ (Int | Float | Str | List(_)), Any) => Ok(t.clone()),
            _ => Err(err()),
        },
        BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => match (lt, rt) {
            (Int, Int) | (Any, Int) | (Int, Any) => Ok(Int),
            (Float, Float) | (Any, Float) | (Float, Any) => Ok(Float),
            (Any, Any) => Ok(Any),
            _ => Err(err()),
        },
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => match (lt, rt) {
            (Int, Int) | (Float, Float) | (Str, Str) => Ok(Bool),
            (Any, Int | Float | Str | Any) | (Int | Float | Str, Any) => Ok(Bool),
            _ => Err(err()),
        },
        BinOp::Eq | BinOp::Ne => {
            if lt.is_compatible(rt) {
                Ok(Bool)
            } else {
                Err(err())
            }
        }
        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => match (lt, rt) {
            (Int, Int) | (Any, Int) | (Int, Any) | (Any, Any) => Ok(Int),
            _ => Err(err()),
        },
    }
}
