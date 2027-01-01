//! Value patterns for structured `match`: test a runtime value against a
//! [`Pattern`] and collect its bindings.

use crate::ast::{MapKey, Pattern, PatternKind};
use crate::value::{Key, Value};

/// Try `pattern` against `value`; on success returns the captured bindings in
/// [`ast::pattern_bindings`] order.
pub fn capture(pattern: &Pattern, value: &Value) -> Option<Vec<Value>> {
    let mut out = Vec::new();
    capture_into(pattern, value, &mut out).then_some(out)
}

fn capture_into(pattern: &Pattern, value: &Value, out: &mut Vec<Value>) -> bool {
    match &pattern.kind {
        PatternKind::Wildcard => true,
        PatternKind::Var { .. } => {
            out.push(value.clone());
            true
        }
        PatternKind::Int(n) => matches!(value, Value::Int(v) if v == n),
        PatternKind::Float(x) => matches!(value, Value::Float(v) if v == x),
        PatternKind::Str(s) => matches!(value, Value::Str(v) if v == s),
        PatternKind::Bool(b) => matches!(value, Value::Bool(v) if v == b),
        PatternKind::Nil => matches!(value, Value::Nil),
        PatternKind::Variant {
            tag,
            field_names,
            args,
            ..
        } => {
            if args.is_empty() {
                // Unit variants are plain strings at run time.
                return matches!(value, Value::Str(s) if s == tag);
            }
            let Value::Map(map) = value else { return false };
            let map = map.borrow();
            let tag_key = Key::Str("$enum".into());
            if !matches!(map.get(&tag_key), Some(Value::Str(s)) if s == tag) {
                return false;
            }
            for (i, sub) in args.iter().enumerate() {
                let key = Key::Str(field_names[i].as_str().into());
                let Some(field) = map.get(&key) else { return false };
                let mut probe = Vec::new();
                if !capture_into(sub, field, &mut probe) {
                    return false;
                }
                out.extend(probe);
            }
            true
        }
        PatternKind::Struct { fields, .. } => {
            let Value::Map(map) = value else { return false };
            let map = map.borrow();
            for (field, sub) in fields {
                let key = Key::Str(field.as_str().into());
                let Some(found) = map.get(&key) else { return false };
                let mut probe = Vec::new();
                if !capture_into(sub, found, &mut probe) {
                    return false;
                }
                out.extend(probe);
            }
            true
        }
        PatternKind::Map { entries } => {
            let Value::Map(map) = value else { return false };
            let map = map.borrow();
            for (key, sub) in entries {
                let key = match key {
                    MapKey::Str(s) => Key::Str(s.clone()),
                    MapKey::Int(n) => Key::Int(*n),
                    MapKey::Bool(b) => Key::Bool(*b),
                };
                let Some(found) = map.get(&key) else { return false };
                let mut probe = Vec::new();
                if !capture_into(sub, found, &mut probe) {
                    return false;
                }
                out.extend(probe);
            }
            true
        }
        PatternKind::List { items, rest } => {
            let Value::List(list) = value else { return false };
            let list = list.borrow();
            match rest {
                None => {
                    if list.len() != items.len() {
                        return false;
                    }
                }
                Some(_) => {
                    if list.len() < items.len() {
                        return false;
                    }
                }
            }
            for (i, sub) in items.iter().enumerate() {
                let mut probe = Vec::new();
                if !capture_into(sub, &list[i], &mut probe) {
                    return false;
                }
                out.extend(probe);
            }
            if let Some(rest) = rest {
                if rest.name.is_some() {
                    out.push(Value::new_list(list[items.len()..].to_vec()));
                }
            }
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{pattern_bindings, Rest};
    use std::cell::Cell;
    use std::collections::BTreeMap;

    fn var(name: &str) -> Pattern {
        Pattern {
            kind: PatternKind::Var {
                name: name.to_string(),
                slot: Cell::new(0),
            },
            span: Default::default(),
        }
    }

    fn lit_int(n: i64) -> Pattern {
        Pattern {
            kind: PatternKind::Int(n),
            span: Default::default(),
        }
    }

    fn list_value(items: Vec<Value>) -> Value {
        Value::new_list(items)
    }

    fn map_value(entries: Vec<(&str, Value)>) -> Value {
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(Key::Str(k.into()), v);
        }
        Value::new_map(map)
    }

    #[test]
    fn list_patterns_bind_head_and_rest_in_order() {
        let head = var("head");
        let rest_slot = Cell::new(0);
        let pattern = Pattern {
            kind: PatternKind::List {
                items: vec![lit_int(1), head],
                rest: Some(Rest {
                    name: Some("rest".to_string()),
                    slot: rest_slot,
                }),
            },
            span: Default::default(),
        };
        let value = list_value(vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
        let bound = capture(&pattern, &value).unwrap();
        assert_eq!(bound, vec![Value::Int(2), list_value(vec![Value::Int(3)])]);
        assert!(capture(&pattern, &list_value(vec![Value::Int(1)])).is_none());
        assert!(capture(&pattern, &Value::Int(1)).is_none());
        let mut names = Vec::new();
        let mut vars = Vec::new();
        pattern_bindings(&pattern, &mut vars);
        for (n, _) in &vars {
            names.push(*n);
        }
        assert_eq!(names, vec!["head", "rest"]);
    }

    #[test]
    fn map_and_struct_patterns_are_open_about_extra_keys() {
        let svc = var("svc");
        let pattern = Pattern {
            kind: PatternKind::Map {
                entries: vec![
                    (MapKey::Str("kind".into()), Pattern {
                        kind: PatternKind::Str("error".into()),
                        span: Default::default(),
                    }),
                    (MapKey::Str("service".into()), svc),
                ],
            },
            span: Default::default(),
        };
        let value = map_value(vec![
            ("kind", Value::str("error")),
            ("service", Value::str("api")),
            ("extra", Value::Int(9)),
        ]);
        assert_eq!(capture(&pattern, &value).unwrap(), vec![Value::str("api")]);
        let wrong = map_value(vec![("kind", Value::str("warn")), ("service", Value::str("api"))]);
        assert!(capture(&pattern, &wrong).is_none());
    }

    #[test]
    fn variant_patterns_read_payload_fields_by_name() {
        let r = var("radius");
        let pattern = Pattern {
            kind: PatternKind::Variant {
                enum_name: "Shape".to_string(),
                variant: "Circle".to_string(),
                tag: "Shape.Circle".into(),
                field_names: vec!["radius".to_string()],
                args: vec![r],
            },
            span: Default::default(),
        };
        let value = map_value(vec![("$enum", Value::str("Shape.Circle")), ("radius", Value::Float(2.5))]);
        assert_eq!(capture(&pattern, &value).unwrap(), vec![Value::Float(2.5)]);
        let unit = Pattern {
            kind: PatternKind::Variant {
                enum_name: "Shape".to_string(),
                variant: "Empty".to_string(),
                tag: "Shape.Empty".into(),
                field_names: Vec::new(),
                args: Vec::new(),
            },
            span: Default::default(),
        };
        assert!(capture(&unit, &Value::str("Shape.Empty")).is_some());
        assert!(capture(&unit, &value).is_none());
    }
}
