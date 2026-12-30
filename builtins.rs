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
//! | `read_lines(path)` | str -> [str] |
//! | `args()` | -> [str], what follows the script path on the command line |
//! | `split(s, sep)` | str, str -> [str] |
//! | `trim(s)`, `replace(s, from, to)` | str... -> str |
//! | `starts_with(s, prefix)` | str, str -> bool |
//! | `sum(xs)`, `avg(xs)` | [T] -> T for int / float / duration; int averages truncate |
//! | `min(xs)`, `max(xs)` | [T] -> T for int / float / duration / str |
//! | `sort(xs)` | [T] -> [T], a sorted copy |
//!
//! `sum`, `avg`, `min` and `max` reject an empty list: its element type is unknown
//! at run time.
//!
//! | `map(xs, f)`, `filter(xs, f)`, `reduce(xs, start, f)` | written in Gloam, see `PRELUDE` |
//! | `fail(msg)` | raises a runtime error |
//! | `write_file(path, text)`, `append_file(path, text)` | str, str -> nil |
//! | `to_json(x)`, `from_json(s)` | any -> str, str -> any |
//!
//! `@str` (f-strings), `@ms`, `@match` and `@timeline` are what `3s`, `match` and `expect timeline`
//! are rewritten to.

use crate::ast::Type;
use crate::error::{Error, Span};
use crate::json;
use crate::pattern;
use crate::timeline;
use crate::value::{Key, Native, Value};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::io::Write;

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
    Native { name: "read_lines", f: read_lines },
    Native { name: "args", f: script_args },
    Native { name: "split", f: split },
    Native { name: "trim", f: trim },
    Native { name: "starts_with", f: starts_with },
    Native { name: "replace", f: replace },
    Native { name: "sum", f: sum },
    Native { name: "avg", f: avg },
    Native { name: "min", f: min },
    Native { name: "max", f: max },
    Native { name: "sort", f: sort },
    // `@` cannot appear in a Gloam identifier, so user code cannot shadow these.
    Native { name: "@ms", f: as_duration },
    Native { name: "@str", f: to_str },
    // Placeholders: the prelude replaces them, since natives cannot call closures.
    Native { name: "map", f: from_prelude },
    Native { name: "filter", f: from_prelude },
    Native { name: "reduce", f: from_prelude },
    Native { name: "fail", f: fail },
    Native { name: "write_file", f: write_file },
    Native { name: "append_file", f: append_file },
    Native { name: "to_json", f: to_json },
    Native { name: "from_json", f: from_json },
    Native { name: "@match", f: match_line },
    Native { name: "@timeline", f: expect_timeline },
];

/// Built-ins written in Gloam. It is not type checked; `check_call` types its functions.
pub const PRELUDE: &str = "
fn map(xs, f) { let out = []; for x in xs { out.push(f(x)); } return out; }
fn filter(xs, f) { let out = []; for x in xs { if f(x) { out.push(x); } } return out; }
fn reduce(xs, total, f) { for x in xs { total = f(total, x); } return total; }
";

thread_local! {
    static CAPTURE: RefCell<Option<String>> = const { RefCell::new(None) };
    static ARGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// What `args()` returns to scripts run on the current thread.
pub fn set_args(args: Vec<String>) {
    ARGS.with(|a| *a.borrow_mut() = args);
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
        Value::Float(x) if x.is_finite() && *x >= i64::MIN as f64 && *x < -(i64::MIN as f64) => {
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
        (Value::List(l), x) => l.borrow().contains(x),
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

fn read_lines(args: &[Value]) -> Result<Value, String> {
    arity("read_lines", args, 1)?;
    match &args[0] {
        Value::Str(path) => {
            // Logs often contain stray bytes, so invalid UTF-8 is replaced, not rejected.
            let bytes = std::fs::read(&**path).map_err(|e| format!("cannot read {path}: {e}"))?;
            let text = String::from_utf8_lossy(&bytes);
            Ok(Value::new_list(text.lines().map(Value::str).collect()))
        }
        other => Err(wrong("read_lines", "a str path", other)),
    }
}

fn as_duration(args: &[Value]) -> Result<Value, String> {
    arity("@ms", args, 1)?;
    Ok(args[0].clone())
}

/// The captures of `line` against `pattern` as a map, or nil if it does not match.
fn match_line(args: &[Value]) -> Result<Value, String> {
    arity("match", args, 2)?;
    match (&args[0], &args[1]) {
        (Value::Str(line), Value::Str(text)) => {
            let pieces = pattern::parse(text)?;
            Ok(match pattern::matches(&pieces, line) {
                Some(found) => Value::new_map(
                    found
                        .into_iter()
                        .map(|(name, value)| (Key::Str(name.into()), value))
                        .collect(),
                ),
                None => Value::Nil,
            })
        }
        (other, _) => Err(wrong("match", "a str", other)),
    }
}

fn script_args(args: &[Value]) -> Result<Value, String> {
    arity("args", args, 0)?;
    let values: Vec<Value> = ARGS.with(|a| a.borrow().iter().map(|s| Value::str(s)).collect());
    Ok(Value::new_list(values))
}

fn text<'a>(name: &str, value: &'a Value) -> Result<&'a str, String> {
    match value {
        Value::Str(s) => Ok(s),
        other => Err(wrong(name, "a str", other)),
    }
}

fn split(args: &[Value]) -> Result<Value, String> {
    arity("split", args, 2)?;
    let (s, sep) = (text("split", &args[0])?, text("split", &args[1])?);
    if sep.is_empty() {
        return Err("split() separator must not be empty".to_string());
    }
    Ok(Value::new_list(s.split(sep).map(Value::str).collect()))
}

fn trim(args: &[Value]) -> Result<Value, String> {
    arity("trim", args, 1)?;
    Ok(Value::str(text("trim", &args[0])?.trim()))
}

fn starts_with(args: &[Value]) -> Result<Value, String> {
    arity("starts_with", args, 2)?;
    let (s, prefix) = (text("starts_with", &args[0])?, text("starts_with", &args[1])?);
    Ok(Value::Bool(s.starts_with(prefix)))
}

fn replace(args: &[Value]) -> Result<Value, String> {
    arity("replace", args, 3)?;
    let s = text("replace", &args[0])?;
    let (from, to) = (text("replace", &args[1])?, text("replace", &args[2])?);
    Ok(Value::str(&s.replace(from, to)))
}

/// A copy of the only argument, which must be a list.
fn list_arg(name: &str, args: &[Value]) -> Result<Vec<Value>, String> {
    arity(name, args, 1)?;
    match &args[0] {
        Value::List(l) => Ok(l.borrow().clone()),
        other => Err(wrong(name, "a list", other)),
    }
}

fn order(name: &str, a: &Value, b: &Value) -> Result<Ordering, String> {
    match (a, b) {
        (Value::Int(a), Value::Int(b)) => Ok(a.cmp(b)),
        (Value::Float(a), Value::Float(b)) => Ok(a.total_cmp(b)),
        (Value::Str(a), Value::Str(b)) => Ok(a.cmp(b)),
        (a, b) => Err(format!("{name}() cannot compare {} and {}", a.type_name(), b.type_name())),
    }
}

/// The first element that no other one beats in the direction of `wanted`.
fn extreme(name: &str, args: &[Value], wanted: Ordering) -> Result<Value, String> {
    let mut items = list_arg(name, args)?.into_iter();
    let mut best = items.next().ok_or_else(|| format!("{name}() of an empty list"))?;
    order(name, &best, &best)?; // a single element must be comparable too
    for item in items {
        if order(name, &item, &best)? == wanted {
            best = item;
        }
    }
    Ok(best)
}

fn min(args: &[Value]) -> Result<Value, String> {
    extreme("min", args, Ordering::Less)
}

fn max(args: &[Value]) -> Result<Value, String> {
    extreme("max", args, Ordering::Greater)
}

fn sort(args: &[Value]) -> Result<Value, String> {
    let mut items = list_arg("sort", args)?;
    if let Some(first) = items.first() {
        for item in &items {
            order("sort", first, item)?;
        }
    }
    items.sort_by(|a, b| order("sort", a, b).unwrap_or(Ordering::Equal));
    Ok(Value::new_list(items))
}

fn total(name: &str, items: &[Value]) -> Result<Value, String> {
    let mut rest = items.iter();
    match rest.next() {
        None => Err(format!("{name}() of an empty list")),
        Some(Value::Int(first)) => rest
            .try_fold(*first, |acc, v| match v {
                Value::Int(n) => acc.checked_add(*n).ok_or_else(|| "integer overflow".to_string()),
                other => Err(wrong(name, "numbers of one type", other)),
            })
            .map(Value::Int),
        Some(Value::Float(first)) => rest
            .try_fold(*first, |acc, v| match v {
                Value::Float(x) => Ok(acc + x),
                other => Err(wrong(name, "numbers of one type", other)),
            })
            .map(Value::Float),
        Some(other) => Err(wrong(name, "a list of numbers", other)),
    }
}

fn sum(args: &[Value]) -> Result<Value, String> {
    total("sum", &list_arg("sum", args)?)
}

fn avg(args: &[Value]) -> Result<Value, String> {
    let items = list_arg("avg", args)?;
    match total("avg", &items)? {
        Value::Int(t) => Ok(Value::Int(t / items.len() as i64)),
        Value::Float(t) => Ok(Value::Float(t / items.len() as f64)),
        other => Ok(other),
    }
}

/// `@timeline(source, step, limit, step, limit, ..)`; a negative limit means none.
fn expect_timeline(args: &[Value]) -> Result<Value, String> {
    let lines: Vec<String> = match args.first() {
        Some(Value::Str(path)) => {
            let bytes = std::fs::read(&**path).map_err(|e| format!("cannot read {path}: {e}"))?;
            String::from_utf8_lossy(&bytes).lines().map(str::to_string).collect()
        }
        Some(Value::List(items)) => items.borrow().iter().map(|v| v.to_string()).collect(),
        _ => return Err("a timeline needs a log path or a list of lines".to_string()),
    };
    let mut steps = Vec::new();
    for pair in args[1..].chunks(2) {
        let (Value::Str(step), Some(Value::Int(limit))) = (&pair[0], pair.get(1)) else {
            return Err("a timeline step needs a text and a duration".to_string());
        };
        steps.push(timeline::Step {
            text: step.to_string(),
            within_ms: (*limit >= 0).then_some(*limit),
        });
    }
    timeline::check(&lines, &steps)
        .map(|()| Value::Nil)
        .map_err(|problem| format!("timeline: {problem}"))
}

fn from_prelude(_: &[Value]) -> Result<Value, String> {
    Err("this function is defined by the prelude".to_string())
}

fn fail(args: &[Value]) -> Result<Value, String> {
    arity("fail", args, 1)?;
    Err(args[0].to_string())
}

fn write_file(args: &[Value]) -> Result<Value, String> {
    arity("write_file", args, 2)?;
    let (path, content) = (text("write_file", &args[0])?, text("write_file", &args[1])?);
    std::fs::write(path, content).map_err(|e| format!("cannot write {path}: {e}"))?;
    Ok(Value::Nil)
}

fn append_file(args: &[Value]) -> Result<Value, String> {
    arity("append_file", args, 2)?;
    let (path, content) = (text("append_file", &args[0])?, text("append_file", &args[1])?);
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(content.as_bytes()))
        .map_err(|e| format!("cannot append to {path}: {e}"))?;
    Ok(Value::Nil)
}

fn to_json(args: &[Value]) -> Result<Value, String> {
    arity("to_json", args, 1)?;
    Ok(Value::str(&json::encode(&args[0])?))
}

fn from_json(args: &[Value]) -> Result<Value, String> {
    arity("from_json", args, 1)?;
    json::decode(text("from_json", &args[0])?)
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
    let string = |i: usize| match &args[i].0 {
        Type::Str | Type::Any => Ok(()),
        _ => Err(bad(i, "str")),
    };
    let list_item = || match &args[0].0 {
        Type::List(t) => Ok((**t).clone()),
        Type::Any => Ok(Type::Any),
        _ => Err(bad(0, "a list")),
    };
    // The result type of the function at `args[i]`, called with values of `given` types.
    let callback = |i: usize, given: &[Type]| match &args[i].0 {
        Type::Any | Type::Builtin(_) => Ok(Type::Any),
        Type::Fn { params, ret }
            if params.len() == given.len() && params.iter().zip(given).all(|(p, g)| p.is_compatible(g)) =>
        {
            Ok((**ret).clone())
        }
        _ => {
            let types: Vec<String> = given.iter().map(ToString::to_string).collect();
            Err(bad(i, &format!("a function taking ({})", types.join(", "))))
        }
    };
    match name {
        "map" => {
            arity(2)?;
            let item = list_item()?;
            Ok(Type::List(Box::new(callback(1, &[item])?)))
        }
        "filter" => {
            arity(2)?;
            let item = list_item()?;
            let keep = callback(1, std::slice::from_ref(&item))?;
            if !Type::Bool.is_compatible(&keep) {
                return Err(bad(1, "a function returning bool"));
            }
            Ok(Type::List(Box::new(item)))
        }
        "reduce" => {
            arity(3)?;
            let item = list_item()?;
            let start = args[1].0.clone();
            let next = callback(2, &[start.clone(), item])?;
            if !start.is_compatible(&next) {
                return Err(bad(2, &format!("a function returning {start}")));
            }
            Ok(if start == Type::Any { next } else { start })
        }
        // `any`, so that a function may end in `fail(..)` whatever it returns.
        "fail" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Any)
        }
        "write_file" | "append_file" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::Nil)
        }
        "to_json" => {
            arity(1)?;
            Ok(Type::Str)
        }
        "from_json" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Any)
        }
        "@str" => Ok(Type::Str),
        "print" => Ok(Type::Nil),
        "args" => {
            arity(0)?;
            Ok(Type::List(Box::new(Type::Str)))
        }
        "split" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::List(Box::new(Type::Str)))
        }
        "trim" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Str)
        }
        "starts_with" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::Bool)
        }
        "replace" => {
            arity(3)?;
            string(0)?;
            string(1)?;
            string(2)?;
            Ok(Type::Str)
        }
        "sum" | "avg" | "min" | "max" | "sort" => {
            arity(1)?;
            let item = match &args[0].0 {
                Type::List(t) => (**t).clone(),
                Type::Any => Type::Any,
                _ => return Err(bad(0, "a list")),
            };
            let numeric = matches!(item, Type::Int | Type::Float | Type::Duration | Type::Any);
            let ordered_text = item == Type::Str && matches!(name, "min" | "max" | "sort");
            if !numeric && !ordered_text {
                return Err(bad(0, "a list of numbers"));
            }
            Ok(if name == "sort" { Type::List(Box::new(item)) } else { item })
        }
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
                Type::Duration if name == "to_int" => Ok(Type::Int),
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
        "read_lines" => {
            arity(1)?;
            match &args[0].0 {
                Type::Str | Type::Any => Ok(Type::List(Box::new(Type::Str))),
                _ => Err(bad(0, "a str path")),
            }
        }
        "@ms" => Ok(Type::Duration),
        "@timeline" => {
            match &args[0].0 {
                Type::Str | Type::Any => {}
                Type::List(t) if matches!(**t, Type::Str | Type::Any) => {}
                other => {
                    let msg = format!("a timeline reads a path or a list of lines, got {other}");
                    return Err(Error::ty(args[0].1, msg));
                }
            }
            // Arguments after the source alternate between step text and limit.
            for (ty, span) in args.iter().skip(2).step_by(2) {
                if !Type::Duration.is_compatible(ty) {
                    return Err(Error::ty(*span, format!("within expects a duration, got {ty}")));
                }
            }
            Ok(Type::Nil)
        }
        "@match" => match &args[0].0 {
            Type::Str | Type::Any => Ok(Type::Any),
            other => Err(Error::ty(args[0].1, format!("match expects a str, got {other}"))),
        },
        _ => Ok(Type::Any),
    }
}
