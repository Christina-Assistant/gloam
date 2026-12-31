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
    /// `fn(A, B) -> R`
    Fn { params: Vec<Type>, ret: Box<Type> },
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
            (Type::Fn { params: p1, ret: r1 }, Type::Fn { params: p2, ret: r2 }) => {
                p1.len() == p2.len()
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
            Type::Fn { params, ret } => {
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
    /// Generated by `struct`: it builds the map, and `params` are the fields.
    pub is_ctor: bool,
}

impl FnDecl {
    /// Unannotated parameters and return types are `any`.
    pub fn signature(&self) -> Type {
        Type::Fn {
            params: self
                .params
                .iter()
                .map(|p| p.ty.clone().unwrap_or(Type::Any))
                .collect(),
            ret: Box::new(self.ret_ty.clone().unwrap_or(Type::Any)),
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
    Expr(Expr),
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
