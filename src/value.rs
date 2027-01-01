//! Runtime values and environments.

use crate::ast::{FnDecl, Slot, Type};
use crate::gc;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;

pub type EnvRef = Rc<RefCell<Env>>;
pub type ListRef = Rc<RefCell<Vec<Value>>>;
pub type MapRef = Rc<RefCell<BTreeMap<Key, Value>>>;
pub type NativeFn = fn(&[Value]) -> Result<Value, String>;

#[derive(Clone, Copy)]
pub struct Native {
    pub name: &'static str,
    pub f: NativeFn,
}

/// A function value. The body is shared with the AST through `Rc<FnDecl>`, so
/// looking a function up or calling it never copies its body (P1-1).
pub struct Closure {
    pub decl: Rc<FnDecl>,
    pub env: EnvRef,
}

/// Cloning a `Value` is cheap: scalars are copied, everything else is an `Rc` bump.
#[derive(Clone)]
pub enum Value {
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    List(ListRef),
    Map(MapRef),
    Func(Rc<Closure>),
    Native(Native),
    /// A dense numeric tensor (see [`crate::tensor`]).
    Tensor(Rc<crate::tensor::Tensor>),
    /// A CUDA tensor (see [`crate::gpu`]).
    GpuTensor(Rc<crate::gpu::GpuTensor>),
}

/// Map key. `BTreeMap` keeps iteration and printing order deterministic.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Key {
    Bool(bool),
    Int(i64),
    Str(Rc<str>),
}

impl Key {
    pub fn from_value(v: &Value) -> Result<Key, String> {
        match v {
            Value::Bool(b) => Ok(Key::Bool(*b)),
            Value::Int(n) => Ok(Key::Int(*n)),
            Value::Str(s) => Ok(Key::Str(Rc::clone(s))),
            other => Err(format!("{} cannot be used as a map key", other.type_name())),
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            Key::Bool(b) => Value::Bool(*b),
            Key::Int(n) => Value::Int(*n),
            Key::Str(s) => Value::Str(Rc::clone(s)),
        }
    }
}

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(s.into())
    }

    pub fn new_list(items: Vec<Value>) -> Value {
        let list = Rc::new(RefCell::new(items));
        gc::track_list(&list);
        Value::List(list)
    }

    pub fn new_map(entries: BTreeMap<Key, Value>) -> Value {
        let map = Rc::new(RefCell::new(entries));
        gc::track_map(&map);
        Value::Map(map)
    }

    pub fn new_closure(decl: Rc<FnDecl>, env: EnvRef) -> Value {
        let closure = Rc::new(Closure { decl, env });
        gc::track_closure(&closure);
        Value::Func(closure)
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Nil => "nil",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Map(_) => "map",
            Value::Func(_) | Value::Native(_) => "fn",
            Value::Tensor(_) => "tensor",
            Value::GpuTensor(_) => "gpu_tensor",
        }
    }

    /// `false` and `nil` are falsy, everything else is truthy.
    pub fn is_truthy(&self) -> bool {
        !matches!(self, Value::Bool(false) | Value::Nil)
    }

    /// Runtime check at a typed boundary (P0-6). Shallow: a `[int]` parameter checks
    /// that the argument is a list, not every element, so calls stay O(1).
    pub fn conforms(&self, ty: &Type) -> bool {
        match (ty, self) {
            (Type::Any, _) => true,
            (Type::Int | Type::Duration | Type::Datetime, Value::Int(_))
            | (Type::Float, Value::Float(_))
            | (Type::Bool, Value::Bool(_))
            | (Type::Str, Value::Str(_))
            | (Type::Nil, Value::Nil)
            | (Type::List(_), Value::List(_))
            | (Type::Map(..), Value::Map(_))
            | (Type::Tensor, Value::Tensor(_))
            | (Type::GpuTensor, Value::GpuTensor(_))
            // Struct and enum types exist only in the checker, so this is shallow.
            | (Type::Named(_), Value::Map(_) | Value::Str(_))
            | (Type::EnumNs(_), Value::Map(_)) => true,
            (Type::Fn { params, .. }, Value::Func(c)) => c.decl.params.len() == params.len(),
            (Type::Fn { .. } | Type::Builtin(_), Value::Native(_) | Value::Func(_)) => true,
            _ => false,
        }
    }
}

const MAX_DEPTH: usize = 32;

fn eq_depth(a: &Value, b: &Value, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match (a, b) {
        (Value::Nil, Value::Nil) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::List(x), Value::List(y)) => {
            Rc::ptr_eq(x, y) || {
                let (x, y) = (x.borrow(), y.borrow());
                x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| eq_depth(p, q, depth + 1))
            }
        }
        (Value::Map(x), Value::Map(y)) => {
            Rc::ptr_eq(x, y) || {
                let (x, y) = (x.borrow(), y.borrow());
                x.len() == y.len()
                    && x.iter()
                        .zip(y.iter())
                        .all(|((k1, v1), (k2, v2))| k1 == k2 && eq_depth(v1, v2, depth + 1))
            }
        }
        (Value::Func(x), Value::Func(y)) => Rc::ptr_eq(x, y),
        (Value::Native(x), Value::Native(y)) => x.name == y.name,
        (Value::Tensor(x), Value::Tensor(y)) => Rc::ptr_eq(x, y) || x.same_values(y),
        (Value::GpuTensor(x), Value::GpuTensor(y)) => Rc::ptr_eq(x, y) || x.same_values(y),
        _ => false,
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        eq_depth(self, other, 0)
    }
}

/// Floats always show a fractional part so they can't be mistaken for ints (P0-7).
pub fn format_float(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

fn write_value(f: &mut fmt::Formatter<'_>, v: &Value, depth: usize, quote: bool) -> fmt::Result {
    match v {
        Value::Nil => write!(f, "nil"),
        Value::Bool(b) => write!(f, "{b}"),
        Value::Int(n) => write!(f, "{n}"),
        Value::Float(x) => f.write_str(&format_float(*x)),
        Value::Str(s) if quote => write!(f, "{s:?}"),
        Value::Str(s) => f.write_str(s),
        Value::List(_) | Value::Map(_) if depth >= MAX_DEPTH => write!(f, "..."),
        Value::List(items) => {
            f.write_str("[")?;
            for (i, item) in items.borrow().iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write_value(f, item, depth + 1, true)?;
            }
            f.write_str("]")
        }
        Value::Map(entries) => {
            f.write_str("{")?;
            for (i, (k, val)) in entries.borrow().iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write_value(f, &k.to_value(), depth + 1, true)?;
                f.write_str(": ")?;
                write_value(f, val, depth + 1, true)?;
            }
            f.write_str("}")
        }
        Value::Func(c) => match &c.decl.name {
            Some(name) => write!(f, "<fn {name}>"),
            None => write!(f, "<fn>"),
        },
        Value::Native(n) => write!(f, "<builtin fn {}>", n.name),
        Value::Tensor(t) => write!(f, "{t}"),
        Value::GpuTensor(g) => write!(f, "{g}"),
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_value(f, self, 0, false)
    }
}

/// Like `Display`, but strings are quoted (REPL echo, test assertions).
impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_value(f, self, 0, true)
    }
}

/// A scope: variables by slot index, as computed by `resolve.rs` (P1-2). A `None`
/// slot is a variable whose `let` has not run yet. Environments are tracked by the
/// cycle collector in `gc.rs` (P0-3).
pub struct Env {
    pub slots: Vec<Option<Value>>,
    pub parent: Option<EnvRef>,
}

impl Env {
    pub fn new(parent: Option<EnvRef>) -> EnvRef {
        let env = Rc::new(RefCell::new(Env {
            slots: Vec::new(),
            parent,
        }));
        gc::track_env(&env);
        env
    }

    /// Bind slot `index` of this scope (`let`, parameters, hoisted functions).
    pub fn define(&mut self, index: u32, val: Value) {
        let i = index as usize;
        if i >= self.slots.len() {
            self.slots.resize(i + 1, None);
        }
        self.slots[i] = Some(val);
    }

    /// Recursion depth is the lexical nesting depth, which the parser bounds.
    pub fn get(&self, slot: Slot) -> Option<Value> {
        if slot.depth == 0 {
            self.slots.get(slot.index as usize)?.clone()
        } else {
            let up = Slot {
                depth: slot.depth - 1,
                ..slot
            };
            self.parent.as_ref()?.borrow().get(up)
        }
    }

    /// Overwrite an existing binding; returns the old value (so the caller can drop
    /// it after releasing the borrow), or `None` if the variable is not defined yet.
    pub fn assign(&mut self, slot: Slot, val: Value) -> Option<Value> {
        if slot.depth == 0 {
            self.slots.get_mut(slot.index as usize)?.as_mut().map(|v| std::mem::replace(v, val))
        } else {
            let up = Slot {
                depth: slot.depth - 1,
                ..slot
            };
            self.parent.as_ref()?.borrow_mut().assign(up, val)
        }
    }
}
