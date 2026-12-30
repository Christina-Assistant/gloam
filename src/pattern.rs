//! Line patterns for `match`: literal text with typed holes, for example
//! `"{name: word} ready in {t: duration}"`. `{_}` skips text; `{{` and `}}` are braces.

use crate::ast::Type;
use crate::value::Value;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Str,
    Word,
    Int,
    Float,
    Duration,
}

impl Kind {
    /// Static type of the variable a hole of this kind binds.
    pub fn ty(self) -> Type {
        match self {
            Kind::Str | Kind::Word => Type::Str,
            Kind::Int => Type::Int,
            Kind::Float => Type::Float,
            Kind::Duration => Type::Duration,
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum Piece {
    Text(Vec<char>),
    /// `{name: kind}`; `{_}` has no name and captures nothing.
    Hole { name: Option<String>, kind: Kind },
}

pub fn parse(pattern: &str) -> Result<Vec<Piece>, String> {
    let mut pieces = Vec::new();
    let mut names = HashSet::new();
    let mut text = Vec::new();
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' | '}' if chars.peek() == Some(&c) => {
                chars.next();
                text.push(c);
            }
            '{' => {
                let mut body = String::new();
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(c) => body.push(c),
                        None => return Err("unclosed '{' in pattern".to_string()),
                    }
                }
                if !text.is_empty() {
                    pieces.push(Piece::Text(std::mem::take(&mut text)));
                }
                let piece = hole(&body)?;
                if let Piece::Hole { name: Some(name), .. } = &piece {
                    if !names.insert(name.clone()) {
                        return Err(format!("capture '{name}' appears twice in pattern"));
                    }
                }
                pieces.push(piece);
            }
            '}' => return Err("unmatched '}' in pattern (write '}}' for a literal one)".to_string()),
            c => text.push(c),
        }
    }
    if !text.is_empty() {
        pieces.push(Piece::Text(text));
    }
    Ok(pieces)
}

fn hole(body: &str) -> Result<Piece, String> {
    let (name, kind) = match body.split_once(':') {
        Some((name, kind)) => (name.trim(), kind.trim()),
        None => (body.trim(), "str"),
    };
    let valid = name.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_alphanumeric() || c == '_');
    if !valid {
        return Err(format!("bad capture name '{name}' in pattern"));
    }
    let kind = match kind {
        "str" => Kind::Str,
        "word" => Kind::Word,
        "int" => Kind::Int,
        "float" => Kind::Float,
        "duration" => Kind::Duration,
        other => return Err(format!("unknown capture type '{other}'")),
    };
    let name = (name != "_").then(|| name.to_string());
    Ok(Piece::Hole { name, kind })
}

/// Match the whole line; returns the captured values by name.
pub fn matches(pieces: &[Piece], line: &str) -> Option<Vec<(String, Value)>> {
    let chars: Vec<char> = line.chars().collect();
    let mut found = Vec::new();
    let mut dead = HashSet::new();
    solve(pieces, 0, &chars, 0, &mut found, &mut dead).then_some(found)
}

/// Backtracking. `dead` remembers (piece, position) pairs that cannot match, which
/// keeps the search polynomial.
fn solve(
    pieces: &[Piece],
    i: usize,
    line: &[char],
    at: usize,
    found: &mut Vec<(String, Value)>,
    dead: &mut HashSet<(usize, usize)>,
) -> bool {
    let Some(piece) = pieces.get(i) else { return at == line.len() };
    if dead.contains(&(i, at)) {
        return false;
    }
    let ok = match piece {
        Piece::Text(text) => line[at..].starts_with(text) && solve(pieces, i + 1, line, at + text.len(), found, dead),
        Piece::Hole { name, kind } => {
            let rest = line.len() - at;
            // `str` takes as little as it can, the other kinds as much as they can.
            let lengths: Box<dyn Iterator<Item = usize>> = if *kind == Kind::Str {
                Box::new(0..=rest)
            } else {
                Box::new((1..=rest).rev())
            };
            let mut hit = false;
            for n in lengths {
                // `str` accepts anything; checking it first would copy every prefix.
                if *kind != Kind::Str && read(*kind, &line[at..at + n]).is_none() {
                    continue;
                }
                if solve(pieces, i + 1, line, at + n, found, dead) {
                    if let (Some(name), Some(value)) = (name, read(*kind, &line[at..at + n])) {
                        found.push((name.clone(), value));
                    }
                    hit = true;
                    break;
                }
            }
            hit
        }
    };
    if !ok {
        dead.insert((i, at));
    }
    ok
}

fn read(kind: Kind, chars: &[char]) -> Option<Value> {
    let text: String = chars.iter().collect();
    match kind {
        Kind::Str => Some(Value::str(&text)),
        Kind::Word => (!text.chars().any(char::is_whitespace)).then(|| Value::str(&text)),
        Kind::Int => {
            let digits = text.strip_prefix('-').unwrap_or(&text);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            text.parse().ok().map(Value::Int)
        }
        Kind::Float => number(&text).map(Value::Float),
        Kind::Duration => {
            let units = [("ms", 1.0), ("min", 60_000.0), ("s", 1_000.0), ("h", 3_600_000.0)];
            let (amount, factor) = units
                .iter()
                .find_map(|&(unit, factor)| text.strip_suffix(unit).map(|amount| (amount, factor)))?;
            let ms: f64 = (number(amount)? * factor).round();
            (ms.is_finite() && ms.abs() < 9.2e18).then(|| Value::Int(ms as i64))
        }
    }
}

/// A decimal number; unlike `str::parse` it rejects `inf` and `nan`.
fn number(text: &str) -> Option<f64> {
    let plain = text.strip_prefix('-').unwrap_or(text);
    let looks_numeric = plain.starts_with(|c: char| c.is_ascii_digit())
        && plain.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-'));
    if looks_numeric {
        text.parse().ok()
    } else {
        None
    }
}
