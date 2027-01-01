//! Regular expressions (`std/regex`): a small RE2-style subset run by a
//! Thompson/Pike VM, so matching is linear in the input and cannot backtrack
//! exponentially.
//!
//! Syntax: literals, `.` (any char except `\n`), `[abc]`, `[a-z]`, `[^...]`,
//! `\d \w \s \D \W \S`, `\n \t \r \\`, `^`, `$`, `|`, `(...)`, `(?:...)`,
//! `* + ? {m} {m,} {m,n}` (greedy, with a trailing `?` for lazy).
//! No backreferences or lookaround (a backtracking engine is required for those).

use crate::value::{Key, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

#[derive(Debug, Clone)]
enum ClassItem {
    Single(char),
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

#[derive(Debug, Clone)]
struct CharClass {
    negate: bool,
    items: Vec<ClassItem>,
}

impl CharClass {
    fn matches(&self, c: char) -> bool {
        let hit = self.items.iter().any(|item| match item {
            ClassItem::Single(x) => c == *x,
            ClassItem::Range(a, b) => c >= *a && c <= *b,
            ClassItem::Digit(neg) => c.is_ascii_digit() != *neg,
            ClassItem::Word(neg) => (c.is_alphanumeric() || c == '_') != *neg,
            ClassItem::Space(neg) => c.is_whitespace() != *neg,
        });
        hit != self.negate
    }
}

#[derive(Debug, Clone)]
enum Node {
    Empty,
    Char(char),
    Any,
    Class(CharClass),
    Start,
    End,
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    },
}

const MAX_REPEAT: u32 = 100;

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn parse_alt(&mut self) -> Result<Node, String> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.bump();
            branches.push(self.parse_concat()?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::Alt(branches)
        })
    }

    fn parse_concat(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == ')' || c == '|' {
                break;
            }
            items.push(self.parse_repeat()?);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.pop().unwrap(),
            _ => Node::Concat(items),
        })
    }

    fn parse_repeat(&mut self) -> Result<Node, String> {
        let atom = self.parse_atom()?;
        let (min, max) = match self.peek() {
            Some('*') => {
                self.bump();
                (0, None)
            }
            Some('+') => {
                self.bump();
                (1, None)
            }
            Some('?') => {
                self.bump();
                (0, Some(1))
            }
            Some('{') => {
                let save = self.pos;
                match self.parse_braces() {
                    Ok(bounds) => bounds,
                    Err(_) => {
                        // Not a valid quantifier: treat `{` as a literal.
                        self.pos = save;
                        return Ok(atom);
                    }
                }
            }
            _ => return Ok(atom),
        };
        let greedy = if self.peek() == Some('?') {
            self.bump();
            false
        } else {
            true
        };
        if let Some(hi) = max {
            if hi < min {
                return Err("regex: repeat upper bound is smaller than the lower bound".to_string());
            }
        }
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        })
    }

    fn parse_braces(&mut self) -> Result<(u32, Option<u32>), String> {
        self.bump(); // '{'
        let mut lo = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                lo.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if lo.is_empty() {
            return Err("not a quantifier".to_string());
        }
        let min: u32 = lo.parse().map_err(|_| "regex: repeat count out of range".to_string())?;
        let max = match self.bump() {
            Some('}') => Some(min),
            Some(',') => {
                let mut hi = String::new();
                while let Some(c) = self.peek() {
                    if c.is_ascii_digit() {
                        hi.push(c);
                        self.bump();
                    } else {
                        break;
                    }
                }
                if self.bump() != Some('}') {
                    return Err("not a quantifier".to_string());
                }
                if hi.is_empty() {
                    None
                } else {
                    let n: u32 = hi.parse().map_err(|_| "regex: repeat count out of range".to_string())?;
                    Some(n)
                }
            }
            _ => return Err("not a quantifier".to_string()),
        };
        if min > MAX_REPEAT || max.is_some_and(|m| m > MAX_REPEAT) {
            return Err(format!("regex: repeat counts above {MAX_REPEAT} are not supported"));
        }
        Ok((min, max))
    }

    fn parse_atom(&mut self) -> Result<Node, String> {
        let Some(c) = self.bump() else {
            return Ok(Node::Empty);
        };
        match c {
            '(' => {
                // `(?:...)` is a plain group; capturing groups are grouping too.
                if self.peek() == Some('?') {
                    let save = self.pos;
                    self.bump();
                    if self.bump() == Some(':') {
                    } else {
                        self.pos = save;
                        return Err("regex: only (?:...) is supported after '(?'".to_string());
                    }
                }
                let inner = self.parse_alt()?;
                if self.bump() != Some(')') {
                    return Err("regex: unclosed '('".to_string());
                }
                Ok(inner)
            }
            '[' => self.parse_class(),
            '.' => Ok(Node::Any),
            '^' => Ok(Node::Start),
            '$' => Ok(Node::End),
            '\\' => match self.bump() {
                Some('d') => Ok(Node::Class(CharClass { negate: false, items: vec![ClassItem::Digit(false)] })),
                Some('D') => Ok(Node::Class(CharClass { negate: false, items: vec![ClassItem::Digit(true)] })),
                Some('w') => Ok(Node::Class(CharClass { negate: false, items: vec![ClassItem::Word(false)] })),
                Some('W') => Ok(Node::Class(CharClass { negate: false, items: vec![ClassItem::Word(true)] })),
                Some('s') => Ok(Node::Class(CharClass { negate: false, items: vec![ClassItem::Space(false)] })),
                Some('S') => Ok(Node::Class(CharClass { negate: false, items: vec![ClassItem::Space(true)] })),
                Some('n') => Ok(Node::Char('\n')),
                Some('t') => Ok(Node::Char('\t')),
                Some('r') => Ok(Node::Char('\r')),
                Some(other) if !other.is_alphanumeric() => Ok(Node::Char(other)),
                Some(other) => Err(format!("regex: unknown escape '\\{other}'")),
                None => Err("regex: trailing '\\'".to_string()),
            },
            '*' | '+' | '?' => Err(format!("regex: nothing to repeat before '{c}'")),
            other => Ok(Node::Char(other)),
        }
    }

    fn parse_class(&mut self) -> Result<Node, String> {
        let negate = if self.peek() == Some('^') {
            self.bump();
            true
        } else {
            false
        };
        let mut items = Vec::new();
        let mut first = true;
        loop {
            let Some(c) = self.bump() else {
                return Err("regex: unclosed '['".to_string());
            };
            if c == ']' && !first {
                break;
            }
            first = false;
            let item = match c {
                '\\' => match self.bump() {
                    Some('d') => ClassItem::Digit(false),
                    Some('D') => ClassItem::Digit(true),
                    Some('w') => ClassItem::Word(false),
                    Some('W') => ClassItem::Word(true),
                    Some('s') => ClassItem::Space(false),
                    Some('S') => ClassItem::Space(true),
                    Some('n') => ClassItem::Single('\n'),
                    Some('t') => ClassItem::Single('\t'),
                    Some('r') => ClassItem::Single('\r'),
                    Some(other) => ClassItem::Single(other),
                    None => return Err("regex: trailing '\\' in class".to_string()),
                },
                other => {
                    if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|&n| n != ']') {
                        self.bump(); // '-'
                        let hi = match self.bump() {
                            Some('\\') => match self.bump() {
                                Some(e) => e,
                                None => return Err("regex: trailing '\\' in class".to_string()),
                            },
                            Some(h) => h,
                            None => return Err("regex: unclosed '['".to_string()),
                        };
                        if other > hi {
                            return Err("regex: character class range is reversed".to_string());
                        }
                        ClassItem::Range(other, hi)
                    } else {
                        ClassItem::Single(other)
                    }
                }
            };
            items.push(item);
        }
        if items.is_empty() {
            return Err("regex: empty character class".to_string());
        }
        Ok(Node::Class(CharClass { negate, items }))
    }
}

#[derive(Debug, Clone, Copy)]
enum Inst {
    Char(char),
    Any,
    Class(usize),
    Start,
    End,
    Split(usize, usize),
    Jump(usize),
    Match,
}

fn compile(node: &Node, prog: &mut Vec<Inst>, classes: &mut Vec<CharClass>) {
    match node {
        Node::Empty => {}
        Node::Char(c) => prog.push(Inst::Char(*c)),
        Node::Any => prog.push(Inst::Any),
        Node::Class(class) => {
            classes.push(class.clone());
            prog.push(Inst::Class(classes.len() - 1));
        }
        Node::Start => prog.push(Inst::Start),
        Node::End => prog.push(Inst::End),
        Node::Concat(items) => {
            for item in items {
                compile(item, prog, classes);
            }
        }
        Node::Alt(branches) => {
            let mut jumps_to_end = Vec::new();
            for (i, branch) in branches.iter().enumerate() {
                if i + 1 < branches.len() {
                    let split = prog.len();
                    prog.push(Inst::Split(split + 1, 0));
                    compile(branch, prog, classes);
                    let jump = prog.len();
                    prog.push(Inst::Jump(0));
                    jumps_to_end.push(jump);
                    let next = prog.len();
                    prog[split] = Inst::Split(split + 1, next);
                } else {
                    compile(branch, prog, classes);
                }
            }
            let end = prog.len();
            for j in jumps_to_end {
                prog[j] = Inst::Jump(end);
            }
        }
        Node::Repeat { node, min, max, greedy } => {
            for _ in 0..*min {
                compile(node, prog, classes);
            }
            match max {
                None => {
                    let split = prog.len();
                    prog.push(Inst::Split(0, 0));
                    let body = prog.len();
                    compile(node, prog, classes);
                    prog.push(Inst::Jump(split));
                    let after = prog.len();
                    prog[split] = if *greedy {
                        Inst::Split(body, after)
                    } else {
                        Inst::Split(after, body)
                    };
                }
                Some(hi) => {
                    for _ in *min..*hi {
                        let split = prog.len();
                        prog.push(Inst::Split(0, 0));
                        let body = prog.len();
                        compile(node, prog, classes);
                        let after = prog.len();
                        prog[split] = if *greedy {
                            Inst::Split(body, after)
                        } else {
                            Inst::Split(after, body)
                        };
                    }
                }
            }
        }
    }
}

/// Reusable buffers for one Pike VM run (avoids per-call allocations).
struct Work {
    current: Vec<Thread>,
    next: Vec<Thread>,
    stack: Vec<usize>,
    seen_cur: Vec<bool>,
    seen_next: Vec<bool>,
}

impl Work {
    fn new(n: usize) -> Self {
        Self {
            current: Vec::with_capacity(n),
            next: Vec::with_capacity(n),
            stack: Vec::with_capacity(n),
            seen_cur: vec![false; n],
            seen_next: vec![false; n],
        }
    }
}

struct Thread {
    pc: usize,
    start: usize,
}

/// A compiled pattern. Matching runs in O(len(text) * len(pattern)).
#[derive(Debug)]
pub struct Regex {
    prog: Vec<Inst>,
    classes: Vec<CharClass>,
}

impl Regex {
    pub fn compile(pattern: &str) -> Result<Regex, String> {
        let mut parser = Parser {
            chars: pattern.chars().collect(),
            pos: 0,
        };
        let node = parser.parse_alt()?;
        if parser.pos != parser.chars.len() {
            return Err("regex: unmatched ')'".to_string());
        }
        let mut prog = Vec::new();
        let mut classes = Vec::new();
        compile(&node, &mut prog, &mut classes);
        prog.push(Inst::Match);
        Ok(Regex { prog, classes })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_thread(
        &self,
        list: &mut Vec<Thread>,
        seen: &mut [bool],
        stack: &mut Vec<usize>,
        pc: usize,
        start: usize,
        pos: usize,
        len: usize,
    ) {
        stack.clear();
        stack.push(pc);
        while let Some(pc) = stack.pop() {
            if seen[pc] {
                continue;
            }
            seen[pc] = true;
            match self.prog[pc] {
                Inst::Jump(t) => stack.push(t),
                Inst::Split(a, b) => {
                    stack.push(b);
                    stack.push(a);
                }
                Inst::Start => {
                    if pos == 0 {
                        stack.push(pc + 1);
                    }
                }
                Inst::End => {
                    if pos == len {
                        stack.push(pc + 1);
                    }
                }
                _ => list.push(Thread { pc, start }),
            }
        }
    }

    fn find_from(&self, chars: &[char], from: usize, work: &mut Work) -> Option<(usize, usize)> {
        let len = chars.len();
        let n = self.prog.len();
        if work.seen_cur.len() < n {
            let grow = n - work.seen_cur.len();
            work.seen_cur.resize(n, false);
            work.seen_next.resize(n, false);
            let _ = grow;
        }
        work.current.clear();
        work.seen_cur[..n].fill(false);
        let mut matched: Option<(usize, usize)> = None;
        let mut pos = from;
        loop {
            if matched.is_none() {
                let start_pc = 0;
                self.add_thread(
                    &mut work.current,
                    &mut work.seen_cur[..n],
                    &mut work.stack,
                    start_pc,
                    pos,
                    pos,
                    len,
                );
            }
            work.next.clear();
            work.seen_next[..n].fill(false);
            let mut found_at = None;
            for i in 0..work.current.len() {
                let Thread { pc, start } = work.current[i];
                let matched_pc = match self.prog[pc] {
                    Inst::Match => true,
                    Inst::Char(c) => {
                        if pos < len && chars[pos] == c {
                            self.add_thread(
                                &mut work.next,
                                &mut work.seen_next[..n],
                                &mut work.stack,
                                pc + 1,
                                start,
                                pos + 1,
                                len,
                            );
                        }
                        false
                    }
                    Inst::Any => {
                        if pos < len && chars[pos] != '\n' {
                            self.add_thread(
                                &mut work.next,
                                &mut work.seen_next[..n],
                                &mut work.stack,
                                pc + 1,
                                start,
                                pos + 1,
                                len,
                            );
                        }
                        false
                    }
                    Inst::Class(idx) => {
                        if pos < len && self.classes[idx].matches(chars[pos]) {
                            self.add_thread(
                                &mut work.next,
                                &mut work.seen_next[..n],
                                &mut work.stack,
                                pc + 1,
                                start,
                                pos + 1,
                                len,
                            );
                        }
                        false
                    }
                    _ => false,
                };
                if matched_pc {
                    found_at = Some((start, pos));
                    break;
                }
            }
            if let Some(m) = found_at {
                matched = Some(m);
            }
            if pos >= len {
                break;
            }
            std::mem::swap(&mut work.current, &mut work.next);
            std::mem::swap(&mut work.seen_cur, &mut work.seen_next);
            pos += 1;
            if work.current.is_empty() && matched.is_some() {
                break;
            }
        }
        matched
    }

    /// Leftmost match as `(start, end)` char offsets.
    pub fn find(&self, text: &str) -> Option<(usize, usize)> {
        let chars: Vec<char> = text.chars().collect();
        SCRATCH.with(|scratch| {
            let mut work = scratch.borrow_mut();
            self.find_from(&chars, 0, &mut work)
        })
    }

    pub fn is_match(&self, text: &str) -> bool {
        self.find(text).is_some()
    }

    pub fn find_all(&self, text: &str) -> Vec<(usize, usize)> {
        let chars: Vec<char> = text.chars().collect();
        let mut work = Work::new(self.prog.len());
        let mut out = Vec::new();
        let mut at = 0;
        while at <= chars.len() {
            match self.find_from(&chars, at, &mut work) {
                Some((s, e)) => {
                    out.push((s, e));
                    at = if e > s { e } else { e + 1 };
                }
                None => break,
            }
        }
        out
    }

    pub fn replace_all(&self, text: &str, replacement: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let matches = self.find_all(text);
        let mut out = String::new();
        let mut copied = 0;
        for (s, e) in matches {
            out.extend(&chars[copied..s]);
            out.push_str(replacement);
            copied = e;
        }
        out.extend(&chars[copied..]);
        out
    }

    pub fn split(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let matches = self.find_all(text);
        let mut out = Vec::new();
        let mut copied = 0;
        for (s, e) in matches {
            out.push(chars[copied..s].iter().collect());
            copied = e;
        }
        out.push(chars[copied..].iter().collect());
        out
    }
}

thread_local! {
    static CACHE: RefCell<HashMap<String, Rc<Regex>>> = RefCell::new(HashMap::new());
    static SCRATCH: RefCell<Work> = RefCell::new(Work::new(0));
}

const CACHE_LIMIT: usize = 256;

fn compile_cached(pattern: &str) -> Result<Rc<Regex>, String> {
    if let Some(hit) = CACHE.with(|cache| cache.borrow().get(pattern).cloned()) {
        return Ok(hit);
    }
    let regex = Rc::new(Regex::compile(pattern)?);
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(pattern.to_owned(), Rc::clone(&regex));
    });
    Ok(regex)
}

// ---------------------------------------------------------------- natives (std/regex)

fn text_arg<'a>(name: &str, args: &'a [Value], i: usize) -> Result<&'a str, String> {
    match &args[i] {
        Value::Str(s) => Ok(s),
        other => Err(format!("{name}(): argument {} must be str, got {}", i + 1, other.type_name())),
    }
}

fn two<'a>(name: &str, args: &'a [Value]) -> Result<(&'a str, Rc<Regex>), String> {
    if args.len() != 2 {
        return Err(format!("{name}() expects 2 arguments (text, pattern), got {}", args.len()));
    }
    let text = text_arg(name, args, 0)?;
    let pattern = text_arg(name, args, 1)?;
    let regex = compile_cached(pattern)?;
    Ok((text, regex))
}

fn slice_chars(chars: &[char], range: (usize, usize)) -> String {
    chars[range.0..range.1].iter().collect()
}

pub(crate) fn builtin_is_match(args: &[Value]) -> Result<Value, String> {
    let (text, regex) = two("regex.is_match", args)?;
    Ok(Value::Bool(regex.is_match(text)))
}

pub(crate) fn builtin_find(args: &[Value]) -> Result<Value, String> {
    let (text, regex) = two("regex.find", args)?;
    let Some((start, end)) = regex.find(text) else {
        return Ok(Value::Nil);
    };
    let chars: Vec<char> = text.chars().collect();
    let mut map = BTreeMap::new();
    map.insert(Key::Str("start".into()), Value::Int(start as i64));
    map.insert(Key::Str("end".into()), Value::Int(end as i64));
    map.insert(Key::Str("text".into()), Value::str(&slice_chars(&chars, (start, end))));
    Ok(Value::new_map(map))
}

pub(crate) fn builtin_find_all(args: &[Value]) -> Result<Value, String> {
    let (text, regex) = two("regex.find_all", args)?;
    let chars: Vec<char> = text.chars().collect();
    let items = regex
        .find_all(text)
        .into_iter()
        .map(|range| Value::str(&slice_chars(&chars, range)))
        .collect();
    Ok(Value::new_list(items))
}

pub(crate) fn builtin_replace(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("regex.replace() expects 3 arguments (text, pattern, replacement), got {}", args.len()));
    }
    let text = text_arg("regex.replace", args, 0)?;
    let pattern = text_arg("regex.replace", args, 1)?;
    let replacement = text_arg("regex.replace", args, 2)?;
    let regex = compile_cached(pattern)?;
    Ok(Value::str(&regex.replace_all(text, &replacement)))
}

pub(crate) fn builtin_split(args: &[Value]) -> Result<Value, String> {
    let (text, regex) = two("regex.split", args)?;
    let items = regex.split(text).into_iter().map(|s| Value::str(&s)).collect();
    Ok(Value::new_list(items))
}

/// `std/regex` module source: `regex.is_match/find/find_all/replace/split`.
pub fn std_module(path: &str) -> Option<&'static str> {
    match path {
        "std/regex" => Some(STD_REGEX),
        _ => None,
    }
}

const STD_REGEX: &str = r#"
let regex = {};
fn __std_regex_is_match(_regex: any, text: str, pattern: str) -> bool => __regex_is_match(text, pattern);
fn __std_regex_find(_regex: any, text: str, pattern: str) -> any => __regex_find(text, pattern);
fn __std_regex_find_all(_regex: any, text: str, pattern: str) -> [str] => __regex_find_all(text, pattern);
fn __std_regex_replace(_regex: any, text: str, pattern: str, replacement: str) -> str => __regex_replace(text, pattern, replacement);
fn __std_regex_split(_regex: any, text: str, pattern: str) -> [str] => __regex_split(text, pattern);
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn find(p: &str, t: &str) -> Option<(usize, usize)> {
        Regex::compile(p).unwrap().find(t)
    }

    #[test]
    fn literals_quantifiers_and_alternation() {
        assert_eq!(find("abc", "xxabcyy"), Some((2, 5)));
        assert_eq!(find("a+b", "aaab"), Some((0, 4)));
        assert_eq!(find("a+b", "b"), None);
        assert_eq!(find("a*b", "aaab"), Some((0, 4)));
        assert_eq!(find("a?b", "b"), Some((0, 1)));
        assert_eq!(find("ab|cd", "zzcd"), Some((2, 4)));
        assert_eq!(find("(ab)+c", "ababc"), Some((0, 5)));
        assert_eq!(find("a{2,3}", "aaaa"), Some((0, 3)));
        assert_eq!(find("a{2,}", "aaaa"), Some((0, 4)));
        assert_eq!(find("a{2}", "a"), None);
        assert_eq!(find("a+?b", "aaab"), Some((0, 4)));
        // lazy `.*?`
        assert_eq!(find("<.*?>", "<a><b>"), Some((0, 3)));
    }

    #[test]
    fn classes_escapes_and_anchors() {
        assert_eq!(find("[a-c]+", "xxabcax"), Some((2, 6)));
        assert_eq!(find("[^0-9]+", "123abc45"), Some((3, 6)));
        assert_eq!(find("\\d{3}-\\d{4}", "call 555-1234!"), Some((5, 13)));
        assert_eq!(find("\\w+", "  foo_bar!"), Some((2, 9)));
        assert_eq!(find("\\s+", "a \t b"), Some((1, 4)));
        assert_eq!(find("^abc", "abcabc"), Some((0, 3)));
        assert_eq!(find("^abc", "xabc"), None);
        assert_eq!(find("abc$", "xabc"), Some((1, 4)));
        assert_eq!(find("^$", ""), Some((0, 0)));
        assert_eq!(find(".", "\n"), None);
        assert_eq!(find("a\\.b", "a.b"), Some((0, 3)));
        assert_eq!(find("a\\.b", "axb"), None);
        assert!(Regex::compile("(").is_err());
        assert!(Regex::compile("[abc").is_err());
        assert!(Regex::compile("*a").is_err());
    }

    #[test]
    fn pike_vm_has_no_exponential_backtracking() {
        let text = "a".repeat(40) + "b";
        let start = std::time::Instant::now();
        assert!(Regex::compile("(a+)+c").unwrap().find(&text).is_none());
        assert!(start.elapsed().as_millis() < 500);
    }

    #[test]
    fn find_all_replace_and_split() {
        let re = Regex::compile("\\d+").unwrap();
        assert_eq!(re.find_all("a1bb22ccc333"), vec![(1, 2), (4, 6), (9, 12)]);
        assert_eq!(re.replace_all("a1bb22", "#"), "a#bb#");
        assert_eq!(re.split("a1bb22c"), vec!["a", "bb", "c"]);
        let empty = Regex::compile("").unwrap();
        assert!(empty.find_all("ab").len() >= 2);
    }
}
