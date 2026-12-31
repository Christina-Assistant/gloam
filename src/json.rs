//! `to_json` / `from_json`.

use crate::value::{Key, Value};
use std::collections::BTreeMap;

/// Deeper nesting is refused; it also catches a list or map that contains itself.
const MAX_DEPTH: usize = 64;

pub fn encode(value: &Value) -> Result<String, String> {
    let mut out = String::new();
    write(value, &mut out, 0)?;
    Ok(out)
}

fn write(value: &Value, out: &mut String, depth: usize) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err("to_json: nested too deeply, or the value contains itself".to_string());
    }
    match value {
        Value::Nil => out.push_str("null"),
        Value::Bool(b) => out.push_str(&b.to_string()),
        Value::Int(n) => out.push_str(&n.to_string()),
        Value::Float(x) if x.is_finite() => {
            if x.fract() == 0.0 {
                out.push_str(&format!("{x:.1}"));
            } else {
                out.push_str(&x.to_string());
            }
        }
        Value::Float(x) => return Err(format!("to_json: {x} has no JSON form")),
        Value::Str(s) => quote(s, out),
        Value::List(items) => {
            out.push('[');
            for (i, item) in items.borrow().iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write(item, out, depth + 1)?;
            }
            out.push(']');
        }
        Value::Map(entries) => {
            out.push('{');
            for (i, (key, item)) in entries.borrow().iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                match key {
                    Key::Str(s) => quote(s, out),
                    Key::Int(n) => quote(&n.to_string(), out),
                    Key::Bool(b) => quote(&b.to_string(), out),
                }
                out.push(':');
                write(item, out, depth + 1)?;
            }
            out.push('}');
        }
        Value::Func(_) | Value::Native(_) => return Err("to_json: a function has no JSON form".to_string()),
        Value::Tensor(_) => return Err("to_json: a tensor has no JSON form (use nn.tolist)".to_string()),
        Value::GpuTensor(_) => return Err("to_json: a gpu tensor has no JSON form (use gpu.to_list)".to_string()),
    }
    Ok(())
}

fn quote(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn decode(text: &str) -> Result<Value, String> {
    let mut reader = Reader {
        chars: text.trim_start_matches('\u{feff}').chars().collect(),
        at: 0,
    };
    let value = reader.value(0)?;
    reader.space();
    if reader.at < reader.chars.len() {
        return Err(reader.error("unexpected text after the value"));
    }
    Ok(value)
}

struct Reader {
    chars: Vec<char>,
    at: usize,
}

impl Reader {
    fn error(&self, what: &str) -> String {
        format!("from_json: {what} at character {}", self.at + 1)
    }

    fn space(&mut self) {
        while matches!(self.chars.get(self.at), Some(' ' | '\n' | '\r' | '\t')) {
            self.at += 1;
        }
    }

    fn next(&mut self) -> Option<char> {
        let c = self.chars.get(self.at).copied();
        self.at += 1;
        c
    }

    fn eat(&mut self, expected: char) -> bool {
        self.space();
        let found = self.chars.get(self.at) == Some(&expected);
        if found {
            self.at += 1;
        }
        found
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return Err(self.error("nested too deeply"));
        }
        self.space();
        match self.chars.get(self.at).copied() {
            Some('{') => {
                self.at += 1;
                let mut entries = BTreeMap::new();
                if !self.eat('}') {
                    loop {
                        self.space();
                        let key = self.string()?;
                        if !self.eat(':') {
                            return Err(self.error("expected ':'"));
                        }
                        entries.insert(Key::Str(key.into()), self.value(depth + 1)?);
                        if self.eat('}') {
                            break;
                        }
                        if !self.eat(',') {
                            return Err(self.error("expected ',' or '}'"));
                        }
                    }
                }
                Ok(Value::new_map(entries))
            }
            Some('[') => {
                self.at += 1;
                let mut items = Vec::new();
                if !self.eat(']') {
                    loop {
                        items.push(self.value(depth + 1)?);
                        if self.eat(']') {
                            break;
                        }
                        if !self.eat(',') {
                            return Err(self.error("expected ',' or ']'"));
                        }
                    }
                }
                Ok(Value::new_list(items))
            }
            Some('"') => Ok(Value::Str(self.string()?.into())),
            Some('t') => self.word("true", Value::Bool(true)),
            Some('f') => self.word("false", Value::Bool(false)),
            Some('n') => self.word("null", Value::Nil),
            Some(c) if c == '-' || c.is_ascii_digit() => self.number(),
            _ => Err(self.error("expected a value")),
        }
    }

    fn word(&mut self, word: &str, value: Value) -> Result<Value, String> {
        for expected in word.chars() {
            if self.next() != Some(expected) {
                return Err(self.error("expected a value"));
            }
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<Value, String> {
        let start = self.at;
        while matches!(self.chars.get(self.at), Some('0'..='9' | '-' | '+' | '.' | 'e' | 'E')) {
            self.at += 1;
        }
        let text: String = self.chars[start..self.at].iter().collect();
        if let Ok(n) = text.parse::<i64>() {
            return Ok(Value::Int(n));
        }
        match text.parse::<f64>() {
            Ok(x) if x.is_finite() => Ok(Value::Float(x)),
            _ => Err(self.error("bad number")),
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.next() != Some('"') {
            return Err(self.error("expected a string"));
        }
        let mut out = String::new();
        loop {
            match self.next() {
                None => return Err(self.error("unterminated string")),
                Some('"') => return Ok(out),
                Some('\\') => match self.next() {
                    Some(c @ ('"' | '\\' | '/')) => out.push(c),
                    Some('b') => out.push('\u{8}'),
                    Some('f') => out.push('\u{c}'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('u') => {
                        let mut code = self.hex4()?;
                        // A pair of surrogates encodes one character outside the BMP.
                        if (0xd800..0xdc00).contains(&code) && self.next() == Some('\\') && self.next() == Some('u') {
                            let low = self.hex4()?;
                            code = 0x10000 + ((code - 0xd800) << 10) + (low.wrapping_sub(0xdc00) & 0x3ff);
                        }
                        out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    }
                    _ => return Err(self.error("unknown escape")),
                },
                Some(c) => out.push(c),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut code = 0;
        for _ in 0..4 {
            let digit = self.next().and_then(|c| c.to_digit(16));
            code = code * 16 + digit.ok_or_else(|| self.error("bad \\u escape"))?;
        }
        Ok(code)
    }
}
