//! Built-in functions: runtime implementations and their static typing rules.
//!
//! | name | type rule |
//! | --- | --- |
//! | `print(...)` | any arguments -> nil |
//! | `len(x)` | str / [T] / {K: V} -> int |
//! | `typeof(x)`, `str(x)` | any -> str |
//! | `to_float(x)`, `to_int(x)` | int / float / str -> float / int |
//! | `push(xs, x)` | [T], T -> nil |
//! | `pop(xs)` | [T] -> T |
//! | `keys(m)` | {K: V} -> [K] |
//! | `contains(c, x)` | [T], T / {K: V}, K / str, str -> bool |

use crate::ast::Type;
use crate::error::{Error, Span};
use crate::value::{Key, Native, Value};
use std::cell::RefCell;

pub const NATIVES: &[Native] = &[
    Native { name: "print", f: print },
    Native { name: "len", f: len },
    Native { name: "typeof", f: type_of },
    Native { name: "str", f: to_str },
    Native { name: "to_float", f: to_float },
    Native { name: "to_int", f: to_int },
    Native { name: "push", f: push },
    Native { name: "pop", f: pop },
    Native { name: "keys", f: keys },
    Native { name: "contains", f: contains },
];

thread_local! {
    static CAPTURE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Send `print` output to a buffer instead of stdout (tests, embedding).
pub fn start_capture() {
    CAPTURE.with(|c| *c.borrow_mut() = Some(String::new()));
}

/// Stop capturing and return what was printed.
pub fn take_capture() -> String {
    CAPTURE.with(|c| c.borrow_mut().take().unwrap_or_default())
}

fn emit(line: &str) {
    CAPTURE.with(|c| match c.borrow_mut().as_mut() {
        Some(buf) => {
            buf.push_str(line);
            buf.push('\n');
        }
        None => println!("{line}"),
    });
}

fn arity(name: &str, args: &[Value], n: usize) -> Result<(), String> {
    if args.len() == n {
        Ok(())
    } else {
        Err(format!(
            "{name}() expects {n} argument{}, got {}",
            if n == 1 { "" } else { "s" },
            args.len()
        ))
    }
}

fn wrong(name: &str, want: &str, got: &Value) -> String {
    format!("{name}() expects {want}, got {}", got.type_name())
}

fn print(args: &[Value]) -> Result<Value, String> {
    let parts: Vec<String> = args.iter().map(|v| v.to_string()).collect();
    emit(&parts.join(" "));
    Ok(Value::Nil)
}

fn len(args: &[Value]) -> Result<Value, String> {
    arity("len", args, 1)?;
    let n = match &args[0] {
        Value::Str(s) => s.chars().count(),
        Value::List(l) => l.borrow().len(),
        Value::Map(m) => m.borrow().len(),
        other => return Err(wrong("len", "str, list or map", other)),
    };
    Ok(Value::Int(n as i64))
}

fn type_of(args: &[Value]) -> Result<Value, String> {
    arity("typeof", args, 1)?;
    Ok(Value::str(args[0].type_name()))
}

fn to_str(args: &[Value]) -> Result<Value, String> {
    arity("str", args, 1)?;
    Ok(Value::Str(args[0].to_string().into()))
}

fn to_float(args: &[Value]) -> Result<Value, String> {
    arity("to_float", args, 1)?;
    match &args[0] {
        Value::Int(n) => Ok(Value::Float(*n as f64)),
        Value::Float(x) => Ok(Value::Float(*x)),
        Value::Str(s) => s
            .trim()
            .parse::<f64>()
            .map(Value::Float)
            .map_err(|_| format!("cannot parse {s:?} as float")),
        other => Err(wrong("to_float", "int, float or str", other)),
    }
}

fn to_int(args: &[Value]) -> Result<Value, String> {
    arity("to_int", args, 1)?;
    match &args[0] {
        Value::Int(n) => Ok(Value::Int(*n)),
        // Truncates toward zero; NaN, infinities and out-of-range values are errors
        // instead of being silently saturated.
        Value::Float(x) if x.is_finite() && *x >= -9.223_372_036_854_775_808e18 && *x < 9.223_372_036_854_775_808e18 => {
            Ok(Value::Int(*x as i64))
        }
        Value::Float(x) => Err(format!("cannot convert {x} to int")),
        Value::Str(s) => s
            .trim()
            .parse::<i64>()
            .map(Value::Int)
            .map_err(|_| format!("cannot parse {s:?} as int")),
        other => Err(wrong("to_int", "int, float or str", other)),
    }
}

fn push(args: &[Value]) -> Result<Value, String> {
    arity("push", args, 2)?;
    match &args[0] {
        Value::List(l) => {
            l.borrow_mut().push(args[1].clone());
            Ok(Value::Nil)
        }
        other => Err(wrong("push", "a list", other)),
    }
}

fn pop(args: &[Value]) -> Result<Value, String> {
    arity("pop", args, 1)?;
    match &args[0] {
        Value::List(l) => l.borrow_mut().pop().ok_or_else(|| "pop from empty list".to_string()),
        other => Err(wrong("pop", "a list", other)),
    }
}

fn keys(args: &[Value]) -> Result<Value, String> {
    arity("keys", args, 1)?;
    match &args[0] {
        Value::Map(m) => Ok(Value::new_list(m.borrow().keys().map(Key::to_value).collect())),
        other => Err(wrong("keys", "a map", other)),
    }
}

fn contains(args: &[Value]) -> Result<Value, String> {
    arity("contains", args, 2)?;
    let found = match (&args[0], &args[1]) {
        (Value::List(l), x) => l.borrow().iter().any(|v| v == x),
        (Value::Map(m), k) => match Key::from_value(k) {
            Ok(key) => m.borrow().contains_key(&key),
            Err(_) => false,
        },
        (Value::Str(s), Value::Str(sub)) => s.contains(&**sub),
        (Value::Str(_), other) => return Err(wrong("contains", "a str to search for", other)),
        (other, _) => return Err(wrong("contains", "list, map or str", other)),
    };
    Ok(Value::Bool(found))
}

/// Static typing rule for a call to builtin `name`; `args` are (type, span) pairs.
pub fn check_call(name: &str, args: &[(Type, Span)], call: Span) -> Result<Type, Error> {
    let arity = |n: usize| {
        if args.len() == n {
            Ok(())
        } else {
            Err(Error::ty(
                call,
                format!(
                    "{name}() expects {n} argument{}, got {}",
                    if n == 1 { "" } else { "s" },
                    args.len()
                ),
            ))
        }
    };
    let bad = |i: usize, want: &str| {
        Error::ty(
            args[i].1,
            format!("argument {} of {name}() expects {want}, got {}", i + 1, args[i].0),
        )
    };
    match name {
        "print" => Ok(Type::Nil),
        "len" => {
            arity(1)?;
            match &args[0].0 {
                Type::Str | Type::List(_) | Type::Map(..) | Type::Any => Ok(Type::Int),
                _ => Err(bad(0, "str, list or map")),
            }
        }
        "typeof" | "str" => {
            arity(1)?;
            Ok(Type::Str)
        }
        "to_float" | "to_int" => {
            arity(1)?;
            match &args[0].0 {
                Type::Int | Type::Float | Type::Str | Type::Any if name == "to_float" => Ok(Type::Float),
                Type::Int | Type::Float | Type::Str | Type::Any => Ok(Type::Int),
                _ => Err(bad(0, "int, float or str")),
            }
        }
        "push" => {
            arity(2)?;
            match &args[0].0 {
                Type::List(t) if t.is_compatible(&args[1].0) => Ok(Type::Nil),
                Type::List(t) => Err(bad(1, &t.to_string())),
                Type::Any => Ok(Type::Nil),
                _ => Err(bad(0, "a list")),
            }
        }
        "pop" => {
            arity(1)?;
            match &args[0].0 {
                Type::List(t) => Ok((**t).clone()),
                Type::Any => Ok(Type::Any),
                _ => Err(bad(0, "a list")),
            }
        }
        "keys" => {
            arity(1)?;
            match &args[0].0 {
                Type::Map(k, _) => Ok(Type::List(k.clone())),
                Type::Any => Ok(Type::List(Box::new(Type::Any))),
                _ => Err(bad(0, "a map")),
            }
        }
        "contains" => {
            arity(2)?;
            match (&args[0].0, &args[1].0) {
                (Type::List(t), x) if t.is_compatible(x) => Ok(Type::Bool),
                (Type::Map(k, _), x) if k.is_compatible(x) => Ok(Type::Bool),
                (Type::Str, Type::Str | Type::Any) | (Type::Any, _) => Ok(Type::Bool),
                (Type::List(t), _) => Err(bad(1, &t.to_string())),
                (Type::Map(k, _), _) => Err(bad(1, &k.to_string())),
                (Type::Str, _) => Err(bad(1, "str")),
                _ => Err(bad(0, "list, map or str")),
            }
        }
        _ => Ok(Type::Any),
    }
}
