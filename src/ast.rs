//! Static types and the abstract syntax tree.

use crate::compile::Chunk;
use crate::error::Span;
use std::cell::{Cell, OnceCell};
use std::fmt;
use std::rc::Rc;

/// Static type. `Any` is the gradual-typing escape hatch: compatible with everything.
#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    Int,
    Float,
    Bool,
    Str,
    Nil,
    Any,
    /// `[T]`
    List(Box<Type>),
    /// `{K: V}`
    Map(Box<Type>, Box<Type>),
    /// `fn(A, B) -> R`. For declared functions `names`/`defaults` mirror the
    /// declaration's parameters (both empty for annotation types); they let calls be
    /// checked for named arguments and omitted defaulted parameters.
    Fn {
        params: Vec<Type>,
        ret: Box<Type>,
        names: Vec<String>,
        defaults: Vec<bool>,
    },
    /// A built-in function with a hand-written typing rule (`builtins::check_call`),
    /// e.g. `push(xs: [T], x: T)`.
    Builtin(&'static str),
    /// A `struct` or `enum` by name. At run time a struct is a map and a variant a str.
    Named(String),
    /// Milliseconds: an `int` at run time that the checker keeps apart from numbers.
    Duration,
    /// Milliseconds since the Unix epoch (UTC), likewise an `int` at run time.
    Datetime,
    /// The type of an enum's own name, e.g. `Level` in `Level.Info`.
    EnumNs(String),
    /// A dense numeric tensor (shape is checked at run time).
    Tensor,
    /// A CUDA tensor living on the GPU (always forward-only).
    GpuTensor,
}

impl Type {
    /// Can a value of type `actual` be used where `self` is expected?
    pub fn is_compatible(&self, actual: &Type) -> bool {
        match (self, actual) {
            (Type::Any, _) | (_, Type::Any) => true,
            (Type::List(a), Type::List(b)) => a.is_compatible(b),
            (Type::Map(k1, v1), Type::Map(k2, v2)) => k1.is_compatible(k2) && v1.is_compatible(v2),
            (
                Type::Fn {
                    params: p1, ret: r1, ..
                },
                Type::Fn {
                    params: p2,
                    ret: r2,
                    defaults: d2,
                    ..
                },
            ) => {
                // A function whose trailing parameters have defaults can stand in
                // for a function type with fewer parameters.
                let required = if d2.len() == p2.len() {
                    d2.iter().filter(|&&has_default| !has_default).count()
                } else {
                    p2.len()
                };
                p1.len() >= required
                    && p1.len() <= p2.len()
                    && p1.iter().zip(p2).all(|(a, b)| a.is_compatible(b))
                    && r1.is_compatible(r2)
            }
            // Builtins have ad-hoc typing rules; as values they behave like `any` functions.
            (Type::Fn { .. } | Type::Builtin(_), Type::Builtin(_)) | (Type::Builtin(_), Type::Fn { .. }) => true,
            (a, b) => a == b,
        }
    }

    /// Types usable as map keys.
    pub fn is_hashable(&self) -> bool {
        matches!(self, Type::Int | Type::Str | Type::Bool | Type::Any)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Int => write!(f, "int"),
            Type::Float => write!(f, "float"),
            Type::Bool => write!(f, "bool"),
            Type::Str => write!(f, "str"),
            Type::Nil => write!(f, "nil"),
            Type::Any => write!(f, "any"),
            Type::List(t) => write!(f, "[{t}]"),
            Type::Map(k, v) => write!(f, "{{{k}: {v}}}"),
            Type::Fn { params, ret, .. } => {
                let ps: Vec<String> = params.iter().map(|t| t.to_string()).collect();
                write!(f, "fn({}) -> {ret}", ps.join(", "))
            }
            Type::Builtin(name) => write!(f, "builtin fn {name}"),
            Type::Named(name) => write!(f, "{name}"),
            Type::Duration => write!(f, "duration"),
            Type::Datetime => write!(f, "datetime"),
            Type::EnumNs(name) => write!(f, "enum {name}"),
            Type::Tensor => write!(f, "Tensor"),
            Type::GpuTensor => write!(f, "GpuTensor"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

impl UnOp {
    pub fn symbol(self) -> &'static str {
        match self {
            UnOp::Neg => "-",
            UnOp::Not => "!",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Mod => "%",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "&&",
            BinOp::Or => "||",
            BinOp::BitAnd => "&",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: Option<Type>,
    /// `param = expr` in a function declaration: used when the argument is omitted.
    pub default: Option<Expr>,
    pub span: Span,
}

/// Where a variable lives at runtime: `depth` environments up the scope chain, at
/// position `index` there. Filled in by `resolve.rs` (P1-2), so a lookup is a few
/// pointer hops plus a `Vec` index instead of a string hash per scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    pub depth: u32,
    pub index: u32,
}

impl Slot {
    /// Not resolved yet. Looking it up walks off the end of the chain and fails as
    /// "undefined variable" instead of silently reading some other variable.
    pub const UNRESOLVED: Slot = Slot {
        depth: u32::MAX,
        index: 0,
    };
}

/// A function literal or declaration. Shared via `Rc` by the AST and every closure
/// created from it, so defining or calling a function never copies its body (P1-1).
#[derive(Debug)]
pub struct FnDecl {
    pub name: Option<String>,
    pub params: Vec<Param>,
    pub ret_ty: Option<Type>,
    pub body: Vec<Stmt>,
    pub span: Span,
    /// For declarations: the slot of the function's name in the enclosing scope.
    pub slot: Cell<u32>,
    /// Bytecode, compiled on the first call by the VM backend (P1-4).
    pub code: OnceCell<Rc<Chunk>>,
    /// Cached answer to `body_has_closure`.
    pub closure_free: OnceCell<bool>,
    /// Generated by `struct`: it builds the map, and `params` are the fields.
    pub is_ctor: bool,
}

impl FnDecl {
    /// True when neither the body nor a parameter default creates a closure (a
    /// lambda or a hoisted function). Such a call's environment can never be
    /// captured by a closure, so it needs no cycle-collector registration.
    pub fn body_has_closure(&self) -> bool {
        *self.closure_free.get_or_init(|| {
            block_has_closure(&self.body)
                || self
                    .params
                    .iter()
                    .any(|p| p.default.as_ref().is_some_and(expr_has_closure))
        })
    }

    /// Unannotated parameters and return types are `any`.
    pub fn signature(&self) -> Type {
        Type::Fn {
            params: self
                .params
                .iter()
                .map(|p| p.ty.clone().unwrap_or(Type::Any))
                .collect(),
            ret: Box::new(self.ret_ty.clone().unwrap_or(Type::Any)),
            names: self.params.iter().map(|p| p.name.clone()).collect(),
            defaults: self.params.iter().map(|p| p.default.is_some()).collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Rc<str>),
    Nil,
    Ident {
        name: String,
        slot: Cell<Slot>,
    },
    /// `[a, b, c]`
    List(Vec<Expr>),
    /// `{k: v, ...}`
    Map(Vec<(Expr, Expr)>),
    /// `target[index]`
    Index {
        target: Box<Expr>,
        index: Box<Expr>,
    },
    Unary {
        op: UnOp,
        rhs: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    /// `name: value` in a call argument list; only valid directly inside `Call`.
    NamedArg {
        name: String,
        value: Box<Expr>,
    },
    Lambda(Rc<FnDecl>),
}

#[derive(Debug, Clone)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum StmtKind {
    Let {
        name: String,
        ty: Option<Type>,
        expr: Expr,
        /// Index of `name` in the current scope (set by the resolver).
        slot: Cell<u32>,
    },
    /// `target = value` or `target op= value`; `target` is an `Ident` or `Index` expression.
    Assign {
        target: Expr,
        op: Option<BinOp>,
        value: Expr,
    },
    If {
        cond: Expr,
        then_branch: Vec<Stmt>,
        else_branch: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    /// `for x in a..b { }` or `for x in collection { }`. Each iteration gets a fresh
    /// scope in which `var` is slot 0.
    For {
        var: String,
        iter: ForIter,
        body: Vec<Stmt>,
    },
    /// Named function; hoisted to the top of its block (P0-4).
    Fn(Rc<FnDecl>),
    Return(Option<Expr>),
    Break,
    Continue,
    /// `try { body } catch name { handler }`; `name` is slot 0 of the handler's scope.
    Try {
        body: Vec<Stmt>,
        name: String,
        handler: Vec<Stmt>,
    },
    /// Structured `match value { pattern => body, .. }`. The subject is stored in
    /// `subject_slot` (a hidden variable of the enclosing scope) while the arms are
    /// tried; each arm body runs in a scope holding its pattern bindings.
    ValueMatch {
        subject: Expr,
        arms: Vec<MatchArm>,
        subject_slot: Cell<u32>,
    },
    Expr(Expr),
}

/// One arm of a structured `match`.
#[derive(Debug, Clone)]
pub struct MatchArm {
    pub pattern: Pattern,
    pub body: Vec<Stmt>,
}

/// A value pattern for structured `match`.
#[derive(Debug, Clone)]
pub struct Pattern {
    pub kind: PatternKind,
    pub span: Span,
}

/// A literal key in a map pattern.
#[derive(Debug, Clone)]
pub enum MapKey {
    Str(std::rc::Rc<str>),
    Int(i64),
    Bool(bool),
}

/// `..name` (or bare `..` when `name` is `None`) at the tail of a list pattern.
#[derive(Debug, Clone)]
pub struct Rest {
    pub name: Option<String>,
    pub slot: Cell<u32>,
}

#[derive(Debug, Clone)]
pub enum PatternKind {
    /// `_`
    Wildcard,
    /// `x`: matches anything and binds it to `x`.
    Var { name: String, slot: Cell<u32> },
    Int(i64),
    Float(f64),
    Str(std::rc::Rc<str>),
    Bool(bool),
    Nil,
    /// `Shape.Circle(r)` or the unit variant `Shape.Empty`.
    Variant {
        enum_name: String,
        variant: String,
        /// Runtime tag compared against the value, e.g. `"Shape.Circle"`.
        tag: std::rc::Rc<str>,
        /// Payload field names in declaration order (empty for unit variants).
        field_names: Vec<String>,
        args: Vec<Pattern>,
    },
    /// `Point { x, y: py, .. }`
    Struct {
        name: String,
        fields: Vec<(String, Pattern)>,
        rest: bool,
    },
    /// `{"kind": "error", "service": name}` (extra keys are ignored)
    Map {
        entries: Vec<(MapKey, Pattern)>,
    },
    /// `[first, ..rest]`, `[a, b]` or `[]`
    List {
        items: Vec<Pattern>,
        rest: Option<Rest>,
    },
}

/// The variables a pattern binds, in the order the matcher captures them:
/// left to right, with a list's `..rest` binding after its items.
pub fn pattern_bindings<'a>(pattern: &'a Pattern, out: &mut Vec<(&'a str, &'a Cell<u32>)>) {
    match &pattern.kind {
        PatternKind::Var { name, slot } => out.push((name.as_str(), slot)),
        PatternKind::Variant { args, .. } => {
            for arg in args {
                pattern_bindings(arg, out);
            }
        }
        PatternKind::Struct { fields, .. } => {
            for (_, pat) in fields {
                pattern_bindings(pat, out);
            }
        }
        PatternKind::Map { entries } => {
            for (_, pat) in entries {
                pattern_bindings(pat, out);
            }
        }
        PatternKind::List { items, rest } => {
            for item in items {
                pattern_bindings(item, out);
            }
            if let Some(Rest { name: Some(name), slot }) = rest {
                out.push((name.as_str(), slot));
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone)]
pub enum ForIter {
    /// `start..end`, end exclusive
    Range(Expr, Expr),
    /// a list (elements), map (keys) or str (chars)
    Each(Expr),
}

/// Does this block introduce bindings of its own? Blocks that don't are run in the
/// enclosing scope (saves an environment allocation per `if` / loop iteration).
/// `let` and named `fn` statements declare in the block's own scope; nested blocks
/// (`if`, `while`, `for`, `try`) scope their own bindings.
pub fn declares(stmts: &[Stmt]) -> bool {
    stmts
        .iter()
        .any(|stmt| matches!(stmt.kind, StmtKind::Let { .. } | StmtKind::Fn(_)))
}

/// Does the block create a closure (a lambda or a hoisted named function)?
/// A loop body that does cannot share one environment across iterations, because
/// each closure must capture that iteration's bindings; otherwise the loop may
/// reuse a single scope and skip an environment allocation per iteration.
pub fn block_has_closure(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_closure)
}

fn stmt_has_closure(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::Fn(_) => true,
        StmtKind::Let { expr, .. } => expr_has_closure(expr),
        StmtKind::Assign { target, value, .. } => expr_has_closure(target) || expr_has_closure(value),
        StmtKind::If {
            cond,
            then_branch,
            else_branch,
        } => expr_has_closure(cond) || block_has_closure(then_branch) || block_has_closure(else_branch),
        StmtKind::While { cond, body } => expr_has_closure(cond) || block_has_closure(body),
        StmtKind::For { iter, body, .. } => {
            let iter_has = match iter {
                ForIter::Range(a, b) => expr_has_closure(a) || expr_has_closure(b),
                ForIter::Each(e) => expr_has_closure(e),
            };
            iter_has || block_has_closure(body)
        }
        StmtKind::Return(Some(expr)) => expr_has_closure(expr),
        StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => false,
        StmtKind::Try { body, handler, .. } => block_has_closure(body) || block_has_closure(handler),
        StmtKind::ValueMatch { subject, arms, .. } => {
            expr_has_closure(subject) || arms.iter().any(|arm| block_has_closure(&arm.body))
        }
        StmtKind::Expr(expr) => expr_has_closure(expr),
    }
}

pub fn expr_has_closure(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Lambda(_) => true,
        ExprKind::List(items) => items.iter().any(expr_has_closure),
        ExprKind::Map(entries) => entries
            .iter()
            .any(|(k, v)| expr_has_closure(k) || expr_has_closure(v)),
        ExprKind::Index { target, index } => expr_has_closure(target) || expr_has_closure(index),
        ExprKind::Unary { rhs, .. } => expr_has_closure(rhs),
        ExprKind::Binary { lhs, rhs, .. } => expr_has_closure(lhs) || expr_has_closure(rhs),
        ExprKind::Call { callee, args } => expr_has_closure(callee) || args.iter().any(expr_has_closure),
        ExprKind::NamedArg { value, .. } => expr_has_closure(value),
        _ => false,
    }
}
