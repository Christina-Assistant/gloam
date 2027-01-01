//! Line patterns for `match`: literal text with typed holes, for example
//! `"{name: word} ready in {t: duration}"`. `{_}` skips text; `{{` and `}}` are braces.

use crate::ast::Type;
use crate::value::Value;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

thread_local! {
    /// Parsed patterns, keyed by pattern text. `match` calls parse the same literal
    /// pattern once per line, so this keeps log loops from re-parsing on every line.
    static CACHE: RefCell<HashMap<String, Rc<Vec<Piece>>>> = RefCell::new(HashMap::new());
}

const CACHE_LIMIT: usize = 512;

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

/// Parse `pattern`, reusing a cached copy when the same pattern was seen before.
pub fn parse_cached(pattern: &str) -> Result<Rc<Vec<Piece>>, String> {
    if let Some(hit) = CACHE.with(|cache| cache.borrow().get(pattern).cloned()) {
        return Ok(hit);
    }
    let pieces = Rc::new(parse(pattern)?);
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(pattern.to_owned(), Rc::clone(&pieces));
    });
    Ok(pieces)
}

/// Match the whole line; returns the captured values by name (innermost hole first).
///
/// Dynamic programming over `(piece, position)`: `can[i][q]` says whether
/// `pieces[i..]` can match `line[q..]`. Each hole picks the first end position in
/// its preference order (`str` shortest, the other kinds longest) whose suffix
/// can match, which is exactly what depth-first backtracking finds, in
/// O(len(pieces) * len(line)) instead of trying every length with a fresh parse.
pub fn matches(pieces: &[Piece], line: &str) -> Option<Vec<(String, Value)>> {
    // Buffers are reused across calls: `match` runs this once per log line.
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let Scratch {
            chars,
            can,
            next_true,
            prev_true,
        } = &mut *scratch;
        chars.clear();
        chars.extend(line.chars());
        let n = chars.len();
        let width = n + 1;
        let rows = pieces.len() + 1;
        can.clear();
        can.resize(rows * width, false);
        can[(rows - 1) * width + n] = true;
        next_true.clear();
        next_true.resize(width, usize::MAX);
        prev_true.clear();
        prev_true.resize(width, usize::MAX);

        for i in (0..pieces.len()).rev() {
            let next_start = (i + 1) * width;
            let (head, tail) = can.split_at_mut(next_start);
            let can_next = &tail[..width];
            build_reach_tables(can_next, n, next_true, prev_true);
            let layer = &mut head[i * width..];
            match &pieces[i] {
                Piece::Text(text) => {
                    let len = text.len();
                    for q in 0..=n {
                        layer[q] = q + len <= n
                            && chars[q..q + len] == text[..]
                            && can_next[q + len];
                    }
                }
                Piece::Hole { kind, .. } => {
                    let kind = *kind;
                    for (q, slot) in layer.iter_mut().enumerate() {
                        *slot = choose(kind, chars, q, can_next, next_true, prev_true).is_some();
                    }
                }
            }
        }
        if !can[0] {
            return None;
        }

        let mut found = Vec::new();
        let mut p = 0;
        for (i, piece) in pieces.iter().enumerate() {
            match piece {
                Piece::Text(text) => p += text.len(),
                Piece::Hole { name, kind } => {
                    let next_start = (i + 1) * width;
                    let can_next = &can[next_start..next_start + width];
                    build_reach_tables(can_next, n, next_true, prev_true);
                    let end = choose(*kind, chars, p, can_next, next_true, prev_true)
                        .expect("a reachable state has a completion");
                    if let Some(name) = name {
                        let value = read(*kind, &chars[p..end]).expect("choose validated the slice");
                        found.push((name.clone(), value));
                    }
                    p = end;
                }
            }
        }
        found.reverse();
        Some(found)
    })
}

#[derive(Default)]
struct Scratch {
    chars: Vec<char>,
    can: Vec<bool>,
    next_true: Vec<usize>,
    prev_true: Vec<usize>,
}

thread_local! {
    /// Reusable working buffers for [`matches`].
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// For a layer of `can` (indexed by end position): `next_true[q]` is the smallest
/// `r >= q` that can match (`n + 1` if none) and `prev_true[q]` the largest
/// `r <= q` that can match (`usize::MAX` if none).
fn build_reach_tables(can_next: &[bool], n: usize, next_true: &mut [usize], prev_true: &mut [usize]) {
    let mut nxt = n + 1;
    for q in (0..=n).rev() {
        if can_next[q] {
            nxt = q;
        }
        next_true[q] = nxt;
    }
    let mut prv = usize::MAX;
    for q in 0..=n {
        if can_next[q] {
            prv = q;
        }
        prev_true[q] = prv;
    }
}

fn is_number_char(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-')
}

/// The end position a hole at `q` takes given what the rest of the pattern can
/// match: the smallest end for `str`, the largest for the other kinds. `None` if
/// no valid end lets the suffix match.
fn choose(
    kind: Kind,
    chars: &[char],
    q: usize,
    can_next: &[bool],
    next_true: &[usize],
    prev_true: &[usize],
) -> Option<usize> {
    let n = chars.len();
    match kind {
        Kind::Str => {
            let end = next_true[q];
            (end <= n).then_some(end)
        }
        Kind::Word => {
            let mut hi = q;
            while hi < n && !chars[hi].is_whitespace() {
                hi += 1;
            }
            if hi == q {
                return None;
            }
            let end = prev_true[hi];
            (end != usize::MAX && end > q).then_some(end)
        }
        Kind::Int => {
            let (lo, hi) = if q < n && chars[q].is_ascii_digit() {
                let mut e = q;
                while e < n && chars[e].is_ascii_digit() {
                    e += 1;
                }
                (q + 1, e)
            } else if q + 1 < n && chars[q] == '-' && chars[q + 1].is_ascii_digit() {
                let mut e = q + 1;
                while e < n && chars[e].is_ascii_digit() {
                    e += 1;
                }
                (q + 2, e)
            } else {
                return None;
            };
            // Lengths are tried longest first; i64 overflow falls through to shorter ones.
            let mut end = prev_true[hi];
            while end != usize::MAX && end >= lo {
                if read(Kind::Int, &chars[q..end]).is_some() {
                    return Some(end);
                }
                end = if end == 0 { usize::MAX } else { prev_true[end - 1] };
            }
            None
        }
        Kind::Float => {
            let plain_start = if q < n && chars[q] == '-' { q + 1 } else { q };
            if plain_start >= n || !chars[plain_start].is_ascii_digit() {
                return None;
            }
            let mut hi = q;
            while hi < n && is_number_char(chars[hi]) {
                hi += 1;
            }
            let mut end = prev_true[hi];
            while end != usize::MAX && end > q {
                if can_next[end] && read(Kind::Float, &chars[q..end]).is_some() {
                    return Some(end);
                }
                end = if end == 0 { usize::MAX } else { prev_true[end - 1] };
            }
            None
        }
        Kind::Duration => {
            let plain_start = if q < n && chars[q] == '-' { q + 1 } else { q };
            if plain_start >= n || !chars[plain_start].is_ascii_digit() {
                return None;
            }
            // A unit starts with a non-number char, so it can only sit right after
            // the run of number chars (the same units `read` accepts).
            let mut end = q;
            while end < n && is_number_char(chars[end]) {
                end += 1;
            }
            let rest = &chars[end..];
            let unit_len = if rest.starts_with(&['m', 'i', 'n']) {
                3
            } else if rest.starts_with(&['m', 's']) {
                2
            } else if rest.starts_with(&['s']) || rest.starts_with(&['h']) {
                1
            } else {
                return None;
            };
            let e = end + unit_len;
            (can_next.get(e).copied().unwrap_or(false) && read(Kind::Duration, &chars[q..e]).is_some())
                .then_some(e)
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(pattern: &str, line: &str) -> Option<Vec<(String, Value)>> {
        let pieces = parse(pattern).expect("pattern parses");
        matches(&pieces, line)
    }

    fn ok(pattern: &str, line: &str) -> Vec<(String, Value)> {
        caps(pattern, line).unwrap_or_else(|| panic!("pattern {pattern:?} did not match {line:?}"))
    }

    #[test]
    fn captures_typed_holes() {
        let found = ok("{name: word} ready in {t: duration}", "camera ready in 150ms");
        // Captures are returned innermost-first (last hole first).
        assert_eq!(found, vec![("t".to_string(), Value::Int(150)), ("name".to_string(), Value::str("camera"))]);
    }

    #[test]
    fn skips_with_underscore_and_anchors_the_whole_line() {
        let found = ok("{_}ERROR {module: word}: {_}", "2026 [error] ERROR camera: boom");
        assert_eq!(found, vec![("module".to_string(), Value::str("camera"))]);
        assert_eq!(ok("{_}x{_}", "axb").len(), 0);
        assert!(caps("{_}ERROR {module: word}: {_}", "ERROR camera: boom").is_some());
        assert!(caps("ready in {t: duration}", "ready in 150ms extra").is_none());
    }

    #[test]
    fn str_is_lazy_and_word_is_greedy() {
        assert_eq!(ok("{a: str}{b: str}", "abc"), vec![("b".to_string(), Value::str("abc")), ("a".to_string(), Value::str(""))]);
        assert_eq!(
            ok("{a: str}b{c: str}", "abcb"),
            vec![("c".to_string(), Value::str("cb")), ("a".to_string(), Value::str("a"))]
        );
        assert_eq!(
            ok("{a: word}{b: str}", "hello world"),
            vec![("b".to_string(), Value::str(" world")), ("a".to_string(), Value::str("hello"))]
        );
        assert_eq!(
            ok("{a: word}-{b: word}", "x-y-z"),
            vec![("b".to_string(), Value::str("z")), ("a".to_string(), Value::str("x-y"))]
        );
        assert_eq!(ok("{s: str}", "abc"), vec![("s".to_string(), Value::str("abc"))]);
        assert_eq!(ok("{name}", "bob"), vec![("name".to_string(), Value::str("bob"))]);
        assert_eq!(ok("{_}", "abc").len(), 0);
    }

    #[test]
    fn greedy_holes_backtrack_when_the_tail_cannot_match() {
        assert!(caps("{a: word} {b: word}", "one two three").is_none());
        assert_eq!(
            ok("{a: word} {b: word}", "one two"),
            vec![("b".to_string(), Value::str("two")), ("a".to_string(), Value::str("one"))]
        );
        assert_eq!(
            ok("{a: int},{b: int}", "12,34"),
            vec![("b".to_string(), Value::Int(34)), ("a".to_string(), Value::Int(12))]
        );
        assert!(caps("{a: int},{b: int}", "1,2,3").is_none());
    }

    #[test]
    fn leading_skip_backtracks_to_the_right_start() {
        let found = ok("{_}ERROR {m: word}: {_}", "ERROR first ERROR camera: x");
        assert_eq!(found, vec![("m".to_string(), Value::str("camera"))]);
    }

    #[test]
    fn word_stops_at_whitespace() {
        assert!(caps("{w: word}", " a").is_none());
        assert!(caps("{w: word}", "a b").is_none());
        let found = ok("{name: word} ready", "名字 ready");
        assert_eq!(found, vec![("name".to_string(), Value::str("名字"))]);
    }

    #[test]
    fn ints_and_floats() {
        assert_eq!(ok("took {n: int}ms", "took -42ms"), vec![("n".to_string(), Value::Int(-42))]);
        assert!(caps("took {n: int}ms", "took 12.5ms").is_none());
        assert!(caps("{n: int}", "+5").is_none());
        assert!(caps("{n: int}", "-").is_none());
        assert_eq!(ok("{n: int}", "9223372036854775807"), vec![("n".to_string(), Value::Int(i64::MAX))]);
        assert!(caps("{n: int}", "9223372036854775808").is_none());
        assert!(caps("{n: int}", "99999999999999999999").is_none());
        assert!(caps("{n: int} {m: int}", "1 2").is_some());

        assert_eq!(ok("loss {x: float}", "loss 1.5e-3"), vec![("x".to_string(), Value::Float(1.5e-3))]);
        assert_eq!(ok("loss {x: float}", "loss -2.5"), vec![("x".to_string(), Value::Float(-2.5))]);
        assert_eq!(ok("loss {x: float}", "loss 3"), vec![("x".to_string(), Value::Float(3.0))]);
        assert!(caps("loss {x: float}", "loss inf").is_none());
        assert!(caps("loss {x: float}", "loss 1.2.3").is_none());
        assert!(caps("loss {x: float}", "loss -.5").is_none());
    }

    #[test]
    fn durations() {
        let ms = |p: &str, l: &str| match caps(p, l) {
            Some(found) => match found.into_iter().next().unwrap().1 {
                Value::Int(n) => Some(n),
                other => panic!("expected int, got {other:?}"),
            },
            None => None,
        };
        assert_eq!(ms("{t: duration}", "1500ms"), Some(1500));
        assert_eq!(ms("{t: duration}", "2min"), Some(120_000));
        assert_eq!(ms("{t: duration}", "1.5s"), Some(1500));
        assert_eq!(ms("{t: duration}", "2h"), Some(7_200_000));
        assert_eq!(ms("{t: duration}", "-3s"), Some(-3000));
        assert_eq!(ms("{t: duration}", "5"), None);
        assert_eq!(ms("{t: duration}", "1m"), None);
        assert_eq!(ms("{t: duration}", "1s x"), None);
    }

    #[test]
    fn literal_braces_and_empty_pattern() {
        let pieces = parse("a{{b}}c").unwrap();
        assert!(matches(&pieces, "a{b}c").is_some());
        assert!(matches(&pieces, "abc").is_none());
        assert_eq!(matches(&parse("").unwrap(), ""), Some(vec![]));
        assert_eq!(matches(&parse("").unwrap(), "a"), None);
    }

    #[test]
    fn parse_errors() {
        assert!(parse("{bad name: int}").is_err());
        assert!(parse("{a: str} {a: str}").is_err());
        assert!(parse("{a: nope}").is_err());
        assert!(parse("{a: int").is_err());
        assert!(parse("a}b").is_err());
        assert_eq!(parse("{a: int}").unwrap(), vec![Piece::Hole { name: Some("a".to_string()), kind: Kind::Int }]);
        assert_eq!(
            parse("{x: word} {_: duration}").unwrap(),
            vec![
                Piece::Hole { name: Some("x".to_string()), kind: Kind::Word },
                Piece::Text(vec![' ']),
                Piece::Hole { name: None, kind: Kind::Duration },
            ]
        );
    }
}
