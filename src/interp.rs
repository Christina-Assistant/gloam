//! Tree-walking evaluator: the reference backend. The bytecode VM (`vm.rs`) must
//! behave identically; the tests run every program on both and compare.

use crate::ast::*;
use crate::error::{Error, Span};
use crate::gc;
use crate::value::{Closure, Env, EnvRef, Key, Value};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// Maximum depth of nested Gloam calls (P0-2). Deeper recursion is a runtime error
/// instead of a native stack overflow that kills the process.
pub const MAX_CALL_DEPTH: usize = 10_000;

/// Stack for the interpreter thread (see `crate::with_big_stack`): enough for
/// `MAX_CALL_DEPTH` calls even in debug builds. Only touched pages are committed.
pub const STACK_SIZE: usize = 512 << 20;

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Non-local control flow inside a function body.
pub enum Signal {
    Return(Value),
    Break,
    Continue,
    Err(Error),
}

impl From<Error> for Signal {
    fn from(e: Error) -> Self {
        Signal::Err(e)
    }
}

type Flow = Result<Value, Signal>;

fn rt(span: Span, msg: impl Into<String>) -> Error {
    Error::runtime(span, msg)
}

/// Define every function declared directly in `stmts` up front (hoisting, P0-4).
fn hoist(stmts: &[Stmt], env: &EnvRef) {
    for stmt in stmts {
        if let StmtKind::Fn(decl) = &stmt.kind {
            let func = Value::new_closure(Rc::clone(decl), Rc::clone(env));
            env.borrow_mut().define(decl.slot.get(), func);
        }
    }
}

fn eval_block(stmts: &[Stmt], env: &EnvRef) -> Flow {
    hoist(stmts, env);
    let mut last = Value::Nil;
    for stmt in stmts {
        last = eval_stmt(stmt, env)?;
    }
    Ok(last)
}

/// Run a block in a fresh scope, or in `env` itself when the block declares nothing
/// (saves an allocation per `if` / loop iteration, P1-3).
fn eval_scoped(stmts: &[Stmt], env: &EnvRef) -> Flow {
    if declares(stmts) {
        let scope = Env::new(Some(Rc::clone(env)));
        eval_block(stmts, &scope)
    } else {
        eval_block(stmts, env)
    }
}

/// Run top-level statements. On failure also returns the index of the failing
/// statement, so the REPL can roll its type environment back to match (P0-5).
pub fn exec_program(stmts: &[Stmt], env: &EnvRef) -> Result<Value, (usize, Error)> {
    hoist(stmts, env);
    let mut last = Value::Nil;
    for (i, stmt) in stmts.iter().enumerate() {
        match eval_stmt(stmt, env) {
            Ok(v) => last = v,
            Err(Signal::Return(v)) => return Ok(v),
            Err(Signal::Break | Signal::Continue) => {
                return Err((i, rt(stmt.span, "'break' or 'continue' outside of a loop")))
            }
            Err(Signal::Err(e)) => return Err((i, e)),
        }
    }
    Ok(last)
}

/// Runs one loop iteration with the loop variable (slot 0) bound to `value`;
/// returns `true` on `break`.
fn loop_body(value: Value, body: &[Stmt], env: &EnvRef) -> Result<bool, Signal> {
    gc::maybe_collect();
    let scope = Env::new(Some(Rc::clone(env)));
    scope.borrow_mut().define(0, value);
    match eval_block(body, &scope) {
        Ok(_) | Err(Signal::Continue) => Ok(false),
        Err(Signal::Break) => Ok(true),
        Err(other) => Err(other),
    }
}

/// Like `loop_body`, but reuses one scope across iterations (used when the body
/// creates no closures, so nothing can capture a particular iteration's bindings).
fn loop_body_reuse(value: Value, body: &[Stmt], scope: &EnvRef) -> Result<bool, Signal> {
    gc::maybe_collect();
    scope.borrow_mut().define(0, value);
    match eval_block(body, scope) {
        Ok(_) | Err(Signal::Continue) => Ok(false),
        Err(Signal::Break) => Ok(true),
        Err(other) => Err(other),
    }
}

fn eval_stmt(stmt: &Stmt, env: &EnvRef) -> Flow {
    match &stmt.kind {
        StmtKind::Let { name, ty, expr, slot } => {
            let val = eval_expr(expr, env)?;
            if let Some(ty) = ty {
                check_let(name, ty, &val, expr.span)?;
            }
            env.borrow_mut().define(slot.get(), val);
            Ok(Value::Nil)
        }
        StmtKind::Assign { target, op, value } => {
            assign(target, *op, value, env)?;
            Ok(Value::Nil)
        }
        StmtKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            if eval_expr(cond, env)?.is_truthy() {
                eval_scoped(then_branch, env)
            } else {
                eval_scoped(else_branch, env)
            }
        }
        StmtKind::While { cond, body } => {
            loop {
                gc::maybe_collect();
                if !eval_expr(cond, env)?.is_truthy() {
                    break;
                }
                match eval_scoped(body, env) {
                    Ok(_) | Err(Signal::Continue) => {}
                    Err(Signal::Break) => break,
                    Err(other) => return Err(other),
                }
            }
            Ok(Value::Nil)
        }
        StmtKind::For { iter, body, .. } => {
            let reuse = !block_has_closure(body);
            let shared = if reuse { Some(Env::new(Some(Rc::clone(env)))) } else { None };
            match iter {
                ForIter::Range(start, end) => {
                    let mut i = int_bound(start, env)?;
                    let end = int_bound(end, env)?;
                    while i < end {
                        let broke = match &shared {
                            Some(scope) => loop_body_reuse(Value::Int(i), body, scope)?,
                            None => loop_body(Value::Int(i), body, env)?,
                        };
                        if broke {
                            break;
                        }
                        i += 1;
                    }
                }
                ForIter::Each(collection) => {
                    let items = iter_items(&eval_expr(collection, env)?, collection.span)?;
                    for item in items {
                        let broke = match &shared {
                            Some(scope) => loop_body_reuse(item, body, scope)?,
                            None => loop_body(item, body, env)?,
                        };
                        if broke {
                            break;
                        }
                    }
                }
            }
            Ok(Value::Nil)
        }
        // Already defined when the enclosing block was entered.
        StmtKind::Fn(_) => Ok(Value::Nil),
        StmtKind::Return(expr) => {
            let val = match expr {
                Some(e) => eval_expr(e, env)?,
                None => Value::Nil,
            };
            Err(Signal::Return(val))
        }
        StmtKind::Break => Err(Signal::Break),
        StmtKind::Continue => Err(Signal::Continue),
        StmtKind::Try { body, handler, .. } => match eval_scoped(body, env) {
            Err(Signal::Err(error)) => {
                let scope = Env::new(Some(Rc::clone(env)));
                scope.borrow_mut().define(0, Value::Str(error.msg.into()));
                eval_block(handler, &scope)
            }
            other => other,
        },
        StmtKind::ValueMatch { subject, arms, .. } => {
            let value = eval_expr(subject, env)?;
            for arm in arms {
                if let Some(bound) = crate::match_value::capture(&arm.pattern, &value) {
                    let scope = Env::new(Some(Rc::clone(env)));
                    let mut bindings = Vec::new();
                    pattern_bindings(&arm.pattern, &mut bindings);
                    {
                        let mut scope_ref = scope.borrow_mut();
                        for ((_, slot), value) in bindings.into_iter().zip(bound) {
                            scope_ref.define(slot.get(), value);
                        }
                    }
                    return eval_block(&arm.body, &scope);
                }
            }
            Ok(Value::Nil)
        }
        StmtKind::Expr(expr) => Ok(eval_expr(expr, env)?),
    }
}

fn int_bound(expr: &Expr, env: &EnvRef) -> Result<i64, Error> {
    range_bound(&eval_expr(expr, env)?, expr.span)
}

// ---- semantics shared with the bytecode VM (vm.rs), so both backends agree ----

pub(crate) fn range_bound(value: &Value, span: Span) -> Result<i64, Error> {
    match value {
        Value::Int(n) => Ok(*n),
        other => Err(rt(
            span,
            format!("range bounds must be int, got {}", other.type_name()),
        )),
    }
}

/// What `for x in value` iterates over: a snapshot, so the body may modify the
/// collection. Lists give elements, maps keys (in order), strings chars.
pub(crate) fn iter_items(value: &Value, span: Span) -> Result<Vec<Value>, Error> {
    match value {
        Value::List(l) => Ok(l.borrow().clone()),
        Value::Map(m) => Ok(m.borrow().keys().map(Key::to_value).collect()),
        Value::Str(s) => Ok(s.chars().map(|c| Value::Str(c.to_string().into())).collect()),
        other => Err(rt(span, format!("cannot iterate over {}", other.type_name()))),
    }
}

pub(crate) fn check_let(name: &str, ty: &Type, val: &Value, span: Span) -> Result<(), Error> {
    if val.conforms(ty) {
        Ok(())
    } else {
        Err(rt(
            span,
            format!("variable '{name}' expects {ty}, got {}", val.type_name()),
        ))
    }
}

/// Bind evaluated arguments to `decl`'s parameters by position and name.
/// `names[i]` is the parameter name of argument `i` (`None` for positional
/// arguments; a shorter slice means all positional). Returns, for each parameter,
/// the index of the supplied argument or `None` when its default is used.
///
/// Arity and parameter types are checked here (P0-6): a value typed `any`
/// statically is checked when it crosses into a typed parameter, so the error
/// points at the call.
pub(crate) fn validate_call(
    decl: &FnDecl,
    args: &[Value],
    names: &[Option<&str>],
    span: Span,
) -> Result<Vec<Option<usize>>, Error> {
    let n = decl.params.len();
    let any_named = names.iter().any(|name| name.is_some());
    let any_default = decl.params.iter().any(|p| p.default.is_some());
    let name_of = |i: usize| names.get(i).copied().flatten();
    let mut bound: Vec<Option<usize>> = vec![None; n];
    if !any_named && !any_default {
        if args.len() != n {
            return Err(rt(span, format!("expected {n} arguments, got {}", args.len())));
        }
        for (i, slot) in bound.iter_mut().enumerate() {
            *slot = Some(i);
        }
    } else {
        let mut next_pos = 0;
        for ai in 0..args.len() {
            match name_of(ai) {
                None => {
                    if next_pos >= n {
                        return Err(rt(
                            span,
                            format!("expected at most {n} arguments, got {} positional", next_pos + 1),
                        ));
                    }
                    bound[next_pos] = Some(ai);
                    next_pos += 1;
                }
                Some(name) => {
                    let Some(pi) = decl.params.iter().position(|p| p.name == name) else {
                        return Err(rt(span, format!("unknown parameter '{name}'")));
                    };
                    if bound[pi].is_some() {
                        return Err(rt(span, format!("argument '{name}' was given more than once")));
                    }
                    bound[pi] = Some(ai);
                }
            }
        }
    }
    for (pi, param) in decl.params.iter().enumerate() {
        match (bound[pi], &param.ty) {
            (Some(ai), Some(ty)) => {
                let arg = &args[ai];
                if !arg.conforms(ty) {
                    return Err(rt(
                        span,
                        format!("argument {} expects {ty}, got {}", pi + 1, arg.type_name()),
                    ));
                }
            }
            (None, _) if param.default.is_none() => {
                return Err(rt(span, format!("missing argument '{}'", param.name)));
            }
            _ => {}
        }
    }
    Ok(bound)
}

/// Define every parameter in `env` (slots `0..n`, as resolved by `resolve.rs`):
/// supplied arguments as given, omitted ones by evaluating their default in order
/// so a default may refer to earlier parameters.
pub(crate) fn bind_call(
    decl: &FnDecl,
    args: &[Value],
    bound: &[Option<usize>],
    env: &EnvRef,
    span: Span,
) -> Result<(), Error> {
    for (pi, param) in decl.params.iter().enumerate() {
        let value = match bound[pi] {
            Some(ai) => args[ai].clone(),
            None => {
                let Some(default) = &param.default else {
                    return Err(rt(span, format!("missing argument '{}'", param.name)));
                };
                let value = eval_expr(default, env)?;
                if let Some(ty) = &param.ty {
                    if !value.conforms(ty) {
                        return Err(rt(
                            default.span,
                            format!("default for '{}' expects {ty}, got {}", param.name, value.type_name()),
                        ));
                    }
                }
                value
            }
        };
        env.borrow_mut().define(pi as u32, value);
    }
    Ok(())
}

/// Return-type check at the call boundary; `-> nil` functions return `nil`.
pub(crate) fn check_return(decl: &FnDecl, value: Value, span: Span) -> Result<Value, Error> {
    match &decl.ret_ty {
        Some(Type::Nil) => Ok(Value::Nil),
        Some(ty) if !value.conforms(ty) => Err(rt(
            span,
            format!(
                "{} must return {ty}, got {}",
                decl.name.as_deref().unwrap_or("function"),
                value.type_name()
            ),
        )),
        _ => Ok(value),
    }
}

pub(crate) fn depth_exceeded(span: Span) -> Error {
    rt(span, "maximum recursion depth exceeded")
}

fn assign(target: &Expr, op: Option<BinOp>, value: &Expr, env: &EnvRef) -> Result<(), Error> {
    match &target.kind {
        ExprKind::Ident { name, slot } => {
            let slot = slot.get();
            let undefined = || rt(target.span, format!("undefined variable '{name}'"));
            let new = match op {
                None => eval_expr(value, env)?,
                Some(op) => {
                    let current = env.borrow().get(slot).ok_or_else(undefined)?;
                    let rhs = eval_expr(value, env)?;
                    binary(op, current, rhs, target.span)?
                }
            };
            // The old value is dropped here, after the borrow is released.
            let old = env.borrow_mut().assign(slot, new);
            old.map(drop).ok_or_else(undefined)
        }
        ExprKind::Index { target: base, index } => {
            let container = eval_expr(base, env)?;
            let key = eval_expr(index, env)?;
            let new = match op {
                None => eval_expr(value, env)?,
                Some(op) => {
                    let current = index_value(&container, &key, target.span)?;
                    let rhs = eval_expr(value, env)?;
                    binary(op, current, rhs, target.span)?
                }
            };
            store(&container, key, new, target.span)
        }
        _ => Err(rt(target.span, "invalid assignment target")),
    }
}

/// Python-style index: negative values count from the end.
fn list_index(key: &Value, len: usize, span: Span) -> Result<usize, Error> {
    let Value::Int(n) = key else {
        return Err(rt(span, format!("list index must be int, got {}", key.type_name())));
    };
    let idx = if *n < 0 { *n + len as i64 } else { *n };
    if idx >= 0 && (idx as usize) < len {
        Ok(idx as usize)
    } else {
        Err(rt(span, format!("index {n} out of bounds for length {len}")))
    }
}

pub(crate) fn index_value(container: &Value, key: &Value, span: Span) -> Result<Value, Error> {
    match container {
        Value::List(l) => {
            let items = l.borrow();
            Ok(items[list_index(key, items.len(), span)?].clone())
        }
        Value::Map(m) => {
            let k = Key::from_value(key).map_err(|msg| rt(span, msg))?;
            m.borrow()
                .get(&k)
                .cloned()
                .ok_or_else(|| rt(span, format!("key {key:?} not found")))
        }
        Value::Str(s) => {
            let len = s.chars().count();
            let idx = list_index(key, len, span)?;
            Ok(Value::Str(s.chars().nth(idx).map(String::from).unwrap_or_default().into()))
        }
        other => Err(rt(span, format!("cannot index into {}", other.type_name()))),
    }
}

pub(crate) fn store(container: &Value, key: Value, new: Value, span: Span) -> Result<(), Error> {
    match container {
        Value::List(l) => {
            let len = l.borrow().len();
            let idx = list_index(&key, len, span)?;
            let old = std::mem::replace(&mut l.borrow_mut()[idx], new);
            drop(old);
            Ok(())
        }
        Value::Map(m) => {
            let k = Key::from_value(&key).map_err(|msg| rt(span, msg))?;
            let old = m.borrow_mut().insert(k, new);
            drop(old);
            Ok(())
        }
        Value::Str(_) => Err(rt(span, "strings are immutable")),
        other => Err(rt(span, format!("cannot index into {}", other.type_name()))),
    }
}

pub fn eval_expr(expr: &Expr, env: &EnvRef) -> Result<Value, Error> {
    let span = expr.span;
    match &expr.kind {
        ExprKind::Int(n) => Ok(Value::Int(*n)),
        ExprKind::Float(x) => Ok(Value::Float(*x)),
        ExprKind::Bool(b) => Ok(Value::Bool(*b)),
        ExprKind::Str(s) => Ok(Value::Str(Rc::clone(s))),
        ExprKind::Nil => Ok(Value::Nil),
        ExprKind::Ident { name, slot } => env
            .borrow()
            .get(slot.get())
            .ok_or_else(|| rt(span, format!("undefined variable '{name}'"))),
        ExprKind::List(items) => {
            let mut vals = Vec::with_capacity(items.len());
            for item in items {
                vals.push(eval_expr(item, env)?);
            }
            Ok(Value::new_list(vals))
        }
        ExprKind::Map(entries) => {
            let mut map = BTreeMap::new();
            for (k, v) in entries {
                let key = Key::from_value(&eval_expr(k, env)?).map_err(|msg| rt(k.span, msg))?;
                let val = eval_expr(v, env)?;
                map.insert(key, val);
            }
            Ok(Value::new_map(map))
        }
        ExprKind::Index { target, index } => {
            let container = eval_expr(target, env)?;
            let key = eval_expr(index, env)?;
            index_value(&container, &key, span)
        }
        ExprKind::Lambda(decl) => Ok(Value::new_closure(Rc::clone(decl), Rc::clone(env))),
        ExprKind::Unary { op, rhs } => unary(*op, eval_expr(rhs, env)?, span),
        ExprKind::Binary { op, lhs, rhs } => match op {
            BinOp::And => {
                if !eval_expr(lhs, env)?.is_truthy() {
                    return Ok(Value::Bool(false));
                }
                Ok(Value::Bool(eval_expr(rhs, env)?.is_truthy()))
            }
            BinOp::Or => {
                if eval_expr(lhs, env)?.is_truthy() {
                    return Ok(Value::Bool(true));
                }
                Ok(Value::Bool(eval_expr(rhs, env)?.is_truthy()))
            }
            _ => {
                let l = eval_expr(lhs, env)?;
                let r = eval_expr(rhs, env)?;
                binary(*op, l, r, span)
            }
        },
        ExprKind::Call { callee, args } => {
            let func = eval_expr(callee, env)?;
            let mut vals = Vec::with_capacity(args.len());
            let mut names: Vec<Option<&str>> = Vec::with_capacity(args.len());
            for a in args {
                match &a.kind {
                    ExprKind::NamedArg { name, value } => {
                        vals.push(eval_expr(value, env)?);
                        names.push(Some(name.as_str()));
                    }
                    _ => {
                        vals.push(eval_expr(a, env)?);
                        names.push(None);
                    }
                }
            }
            call_value_with_names(func, vals, &names, span)
        }
        ExprKind::NamedArg { .. } => Err(rt(
            span,
            "a named argument is only allowed in a function call",
        )),
    }
}

pub(crate) fn unary(op: UnOp, v: Value, span: Span) -> Result<Value, Error> {
    match (op, v) {
        (UnOp::Neg, Value::Int(n)) => n
            .checked_neg()
            .map(Value::Int)
            .ok_or_else(|| rt(span, "integer overflow")),
        (UnOp::Neg, Value::Float(x)) => Ok(Value::Float(-x)),
        (UnOp::Neg, Value::Tensor(t)) => Ok(Value::Tensor(crate::tensor::neg(&t))),
        (UnOp::Neg, g @ Value::GpuTensor(_)) => crate::gpu::neg_op(&g).map_err(|msg| rt(span, msg)),
        (UnOp::Not, v) => Ok(Value::Bool(!v.is_truthy())),
        (UnOp::Neg, other) => Err(rt(
            span,
            format!("cannot apply '-' to {}", other.type_name()),
        )),
    }
}

fn compare<T: PartialOrd + ?Sized>(op: BinOp, a: &T, b: &T) -> bool {
    match op {
        BinOp::Lt => a < b,
        BinOp::Le => a <= b,
        BinOp::Gt => a > b,
        _ => a >= b,
    }
}

/// Arithmetic and comparison on two evaluated operands. Integer arithmetic is
/// checked: overflow is an error, never a panic or a silent wrap (P0-1).
pub fn binary(op: BinOp, l: Value, r: Value, span: Span) -> Result<Value, Error> {
    if matches!(l, Value::GpuTensor(_)) || matches!(r, Value::GpuTensor(_)) {
        return crate::gpu::binary_op(op, &l, &r).map_err(|msg| rt(span, msg));
    }
    if matches!(l, Value::Tensor(_)) || matches!(r, Value::Tensor(_)) {
        return tensor_binary(op, l, r, span);
    }
    use Value::{Float, Int, Str};
    let overflow = || rt(span, "integer overflow");
    match (op, l, r) {
        (BinOp::Add, Int(a), Int(b)) => a.checked_add(b).map(Int).ok_or_else(overflow),
        (BinOp::Sub, Int(a), Int(b)) => a.checked_sub(b).map(Int).ok_or_else(overflow),
        (BinOp::Mul, Int(a), Int(b)) => a.checked_mul(b).map(Int).ok_or_else(overflow),
        (BinOp::Div | BinOp::Mod, Int(_), Int(0)) => Err(rt(span, "division by zero")),
        // i64::MIN / -1 and i64::MIN % -1 overflow
        (BinOp::Div, Int(a), Int(b)) => a.checked_div(b).map(Int).ok_or_else(overflow),
        (BinOp::Mod, Int(a), Int(b)) => a.checked_rem(b).map(Int).ok_or_else(overflow),
        (BinOp::BitAnd, Int(a), Int(b)) => Ok(Int(a & b)),
        (BinOp::BitOr, Int(a), Int(b)) => Ok(Int(a | b)),
        (BinOp::BitXor, Int(a), Int(b)) => Ok(Int(a ^ b)),
        (BinOp::Shl | BinOp::Shr, Int(a), Int(b)) => {
            if !(0..64).contains(&b) {
                return Err(rt(span, "shift amount out of range (must be 0..63)"));
            }
            Ok(Int(if op == BinOp::Shl { a << b } else { a >> b }))
        }
        (BinOp::Add, Float(a), Float(b)) => Ok(Float(a + b)),
        (BinOp::Sub, Float(a), Float(b)) => Ok(Float(a - b)),
        (BinOp::Mul, Float(a), Float(b)) => Ok(Float(a * b)),
        (BinOp::Div | BinOp::Mod, Float(_), Float(b)) if b == 0.0 => Err(rt(span, "division by zero")),
        (BinOp::Div, Float(a), Float(b)) => Ok(Float(a / b)),
        (BinOp::Mod, Float(a), Float(b)) => Ok(Float(a % b)),
        (BinOp::Add, Str(a), Str(b)) => {
            let mut s = String::with_capacity(a.len() + b.len());
            s.push_str(&a);
            s.push_str(&b);
            Ok(Str(s.into()))
        }
        (BinOp::Add, Value::List(a), Value::List(b)) => {
            let mut items = a.borrow().clone();
            items.extend(b.borrow().iter().cloned());
            Ok(Value::new_list(items))
        }
        (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, Int(a), Int(b)) => Ok(Value::Bool(compare(op, &a, &b))),
        (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, Float(a), Float(b)) => Ok(Value::Bool(compare(op, &a, &b))),
        (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, Str(a), Str(b)) => Ok(Value::Bool(compare(op, &*a, &*b))),
        (BinOp::Eq, a, b) => Ok(Value::Bool(a == b)),
        (BinOp::Ne, a, b) => Ok(Value::Bool(a != b)),
        (op, a, b) => Err(rt(
            span,
            format!("cannot apply '{}' to {} and {}", op.symbol(), a.type_name(), b.type_name()),
        )),
    }
}

/// Arithmetic on tensors (elementwise with scalar broadcasting) and equality.
fn tensor_binary(op: BinOp, l: Value, r: Value, span: Span) -> Result<Value, Error> {
    use crate::tensor as t;
    match op {
        BinOp::Eq => return Ok(Value::Bool(l == r)),
        BinOp::Ne => return Ok(Value::Bool(l != r)),
        _ => {}
    }
    let scalar = |v: &Value| -> Option<t::TensorRef> {
        match v {
            Value::Float(x) => Some(t::scalar(*x)),
            Value::Int(n) => Some(t::scalar(*n as f64)),
            _ => None,
        }
    };
    let result = match (op, &l, &r) {
        (BinOp::Add, Value::Tensor(a), Value::Tensor(b)) => t::add(a, b),
        (BinOp::Sub, Value::Tensor(a), Value::Tensor(b)) => t::sub(a, b),
        (BinOp::Mul, Value::Tensor(a), Value::Tensor(b)) => t::mul(a, b),
        (BinOp::Div, Value::Tensor(a), Value::Tensor(b)) => t::div(a, b),
        (BinOp::Add, Value::Tensor(a), other) if scalar(other).is_some() => t::add(a, &scalar(other).unwrap()),
        (BinOp::Add, other, Value::Tensor(b)) if scalar(other).is_some() => t::add(&scalar(other).unwrap(), b),
        (BinOp::Sub, Value::Tensor(a), other) if scalar(other).is_some() => t::sub(a, &scalar(other).unwrap()),
        (BinOp::Sub, other, Value::Tensor(b)) if scalar(other).is_some() => t::sub(&scalar(other).unwrap(), b),
        (BinOp::Mul, Value::Tensor(a), other) if scalar(other).is_some() => t::mul(a, &scalar(other).unwrap()),
        (BinOp::Mul, other, Value::Tensor(b)) if scalar(other).is_some() => t::mul(&scalar(other).unwrap(), b),
        (BinOp::Div, Value::Tensor(a), other) if scalar(other).is_some() => t::div(a, &scalar(other).unwrap()),
        (BinOp::Div, other, Value::Tensor(b)) if scalar(other).is_some() => t::div(&scalar(other).unwrap(), b),
        _ => {
            return Err(rt(
                span,
                format!("cannot apply '{}' to {} and {}", op.symbol(), l.type_name(), r.type_name()),
            ))
        }
    };
    result.map(Value::Tensor).map_err(|msg| rt(span, msg))
}

pub fn call_value(func: Value, args: Vec<Value>, span: Span) -> Result<Value, Error> {
    call_value_with_names(func, args, &[], span)
}

/// Call with named arguments: `names[i]` is the parameter name for `args[i]`, or
/// `None` for a positional argument.
pub fn call_value_with_names(
    func: Value,
    args: Vec<Value>,
    names: &[Option<&str>],
    span: Span,
) -> Result<Value, Error> {
    match func {
        Value::Native(native) => {
            if names.iter().any(|name| name.is_some()) {
                return Err(rt(span, format!("{}() does not accept named arguments", native.name)));
            }
            (native.f)(&args).map_err(|msg| rt(span, msg))
        }
        Value::Func(closure) => call_closure(&closure, args, names, span),
        other => Err(rt(span, format!("cannot call a value of type {}", other.type_name()))),
    }
}

fn call_closure(
    closure: &Closure,
    args: Vec<Value>,
    names: &[Option<&str>],
    span: Span,
) -> Result<Value, Error> {
    let decl = &closure.decl;
    let has_named = names.iter().any(|name| name.is_some());
    let all_required = decl.params.iter().all(|p| p.default.is_none());
    let depth = DEPTH.with(Cell::get);
    // Parameters are slots 0..n of the call environment (see resolve.rs).
    let call_env = if !has_named && all_required {
        // Fast path: positional call, no defaults. Validate and build the
        // parameter slots directly, reusing the caller's Vec.
        let n = decl.params.len();
        if args.len() != n {
            return Err(rt(span, format!("expected {n} arguments, got {}", args.len())));
        }
        for (i, param) in decl.params.iter().enumerate() {
            if let Some(ty) = &param.ty {
                if !args[i].conforms(ty) {
                    return Err(rt(
                        span,
                        format!("argument {} expects {ty}, got {}", i + 1, args[i].type_name()),
                    ));
                }
            }
        }
        if depth >= MAX_CALL_DEPTH {
            return Err(depth_exceeded(span));
        }
        gc::maybe_collect();
        let slots: Vec<Option<Value>> = args.into_iter().map(Some).collect();
        let parent = Rc::clone(&closure.env);
        if decl.body_has_closure() {
            Env::new_with_slots(Some(parent), slots)
        } else {
            Env::new_with_slots_untracked(Some(parent), slots)
        }
    } else {
        let bound = validate_call(decl, &args, names, span)?;
        if depth >= MAX_CALL_DEPTH {
            return Err(depth_exceeded(span));
        }
        gc::maybe_collect();
        let env = Env::new(Some(Rc::clone(&closure.env)));
        bind_call(decl, &args, &bound, &env, span)?;
        env
    };
    DEPTH.with(|d| d.set(depth + 1));
    let result = eval_block(&decl.body, &call_env);
    DEPTH.with(|d| d.set(depth));

    let value = match result {
        Ok(v) | Err(Signal::Return(v)) => v,
        Err(Signal::Err(mut e)) => {
            e.push_frame(decl.name.as_deref(), span);
            return Err(e);
        }
        Err(Signal::Break | Signal::Continue) => {
            return Err(rt(span, "'break' or 'continue' outside of a loop"))
        }
    };
    check_return(decl, value, span)
}
