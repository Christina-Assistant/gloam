//! Lexer: source text -> tokens with spans.
//!
//! Numbers: `42`, `1_000`, `0xff`, `0b1010`, `0o17`, `3.14`, `1.`, `1e5`, `2.5e-3`.
//! Identifiers may use any Unicode letters (`let 总数 = 1;`).
//! Comments: `// ...`, `/* ... */`, and a leading `#!` shebang line.

use crate::error::{Error, Span};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    /// Integer magnitude. The parser applies a leading `-` and the i64 range check,
    /// so that `-9223372036854775808` is representable.
    Int(u64),
    Float(f64),
    /// `200ms`, `1.5s`: the value in milliseconds.
    Duration(u64),
    Str(String),
    /// `f"..{x}.."`, still with its holes.
    Interp(String),
    Ident(String),
    // keywords
    Let,
    Fn,
    If,
    Else,
    While,
    For,
    In,
    Break,
    Continue,
    Return,
    Struct,
    Enum,
    Match,
    Macro,
    Try,
    Catch,
    True,
    False,
    Nil,
    // operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    Bang,
    Eq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,
    Pipe,
    BitOr,
    Amp,
    Caret,
    Shl,
    Shr,
    // punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semicolon,
    Colon,
    Arrow,
    FatArrow,
    Dot,
    DotDot,
    Eof,
}

impl Token {
    /// Human-readable form for error messages.
    pub fn describe(&self) -> String {
        match self {
            Token::Eof => "end of input".into(),
            Token::Ident(s) => format!("identifier '{s}'"),
            Token::Str(s) => format!("string {s:?}"),
            other => format!("'{other}'"),
        }
    }
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Token::Int(n) => return write!(f, "{n}"),
            Token::Float(x) => return write!(f, "{x}"),
            Token::Duration(ms) => return write!(f, "{ms}ms"),
            Token::Str(s) => return write!(f, "{s:?}"),
            Token::Interp(s) => return write!(f, "f{s:?}"),
            Token::Ident(s) => return write!(f, "{s}"),
            Token::Let => "let",
            Token::Fn => "fn",
            Token::If => "if",
            Token::Else => "else",
            Token::While => "while",
            Token::For => "for",
            Token::In => "in",
            Token::Break => "break",
            Token::Continue => "continue",
            Token::Return => "return",
            Token::Struct => "struct",
            Token::Enum => "enum",
            Token::Match => "match",
            Token::Macro => "macro",
            Token::Try => "try",
            Token::Catch => "catch",
            Token::True => "true",
            Token::False => "false",
            Token::Nil => "nil",
            Token::Plus => "+",
            Token::Minus => "-",
            Token::Star => "*",
            Token::Slash => "/",
            Token::Percent => "%",
            Token::PlusEq => "+=",
            Token::MinusEq => "-=",
            Token::StarEq => "*=",
            Token::SlashEq => "/=",
            Token::PercentEq => "%=",
            Token::Bang => "!",
            Token::Eq => "=",
            Token::EqEq => "==",
            Token::BangEq => "!=",
            Token::Lt => "<",
            Token::LtEq => "<=",
            Token::Gt => ">",
            Token::GtEq => ">=",
            Token::AndAnd => "&&",
            Token::OrOr => "||",
            Token::Pipe => "|>",
            Token::BitOr => "|",
            Token::Amp => "&",
            Token::Caret => "^",
            Token::Shl => "<<",
            Token::Shr => ">>",
            Token::LParen => "(",
            Token::RParen => ")",
            Token::LBrace => "{",
            Token::RBrace => "}",
            Token::LBracket => "[",
            Token::RBracket => "]",
            Token::Comma => ",",
            Token::Semicolon => ";",
            Token::Colon => ":",
            Token::Arrow => "->",
            Token::FatArrow => "=>",
            Token::Dot => ".",
            Token::DotDot => "..",
            Token::Eof => "<eof>",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone)]
pub struct Tok {
    pub tok: Token,
    pub span: Span,
}

struct Lexer {
    chars: Vec<char>,
    pos: usize,
    line: u32,
    col: u32,
}

impl Lexer {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, n: usize) -> Option<char> {
        self.chars.get(self.pos + n).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        if c == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(c)
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn here(&self, len: u32) -> Span {
        Span::new(self.line, self.col, len)
    }

    fn skip_trivia(&mut self) -> Result<(), Error> {
        loop {
            match self.peek() {
                Some(c) if c.is_whitespace() => {
                    self.bump();
                }
                Some('/') if self.peek_at(1) == Some('/') => {
                    while let Some(c) = self.peek() {
                        if c == '\n' {
                            break;
                        }
                        self.bump();
                    }
                }
                Some('/') if self.peek_at(1) == Some('*') => {
                    let start = self.here(2);
                    self.bump();
                    self.bump();
                    loop {
                        match self.bump() {
                            None => return Err(Error::lex(start, "unterminated block comment")),
                            Some('*') if self.peek() == Some('/') => {
                                self.bump();
                                break;
                            }
                            Some(_) => {}
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    /// Digits of `radix`, with `_` separators dropped.
    fn take_digits(&mut self, radix: u32) -> String {
        let mut s = String::new();
        while let Some(c) = self.peek() {
            if c == '_' {
                self.bump();
            } else if c.is_digit(radix) {
                s.push(c);
                self.bump();
            } else {
                break;
            }
        }
        s
    }

    fn number(&mut self, line: u32, col: u32) -> Result<Token, Error> {
        let start = self.pos;
        let span = |lx: &Lexer| Span::new(line, col, (lx.pos - start) as u32);

        if self.peek() == Some('0')
            && matches!(self.peek_at(1), Some('x' | 'X' | 'b' | 'B' | 'o' | 'O'))
        {
            self.bump();
            let radix = match self.bump() {
                Some('x' | 'X') => 16,
                Some('b' | 'B') => 2,
                _ => 8,
            };
            let digits = self.take_digits(radix);
            self.reject_glued(&span)?;
            if digits.is_empty() {
                return Err(Error::lex(span(&*self), "missing digits after number prefix"));
            }
            return u64::from_str_radix(&digits, radix)
                .map(Token::Int)
                .map_err(|_| Error::lex(span(&*self), "integer literal too large"));
        }

        let mut text = self.take_digits(10);
        let mut is_float = false;
        // `1.5` and `1.` are floats; `1..5` is a range and `1.foo` is left alone.
        if self.peek() == Some('.')
            && !matches!(self.peek_at(1), Some(c) if c == '.' || c == '_' || c.is_alphabetic())
        {
            is_float = true;
            self.bump();
            text.push('.');
            text.push_str(&self.take_digits(10));
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            let digit_at = if matches!(self.peek_at(1), Some('+' | '-')) { 2 } else { 1 };
            if matches!(self.peek_at(digit_at), Some(c) if c.is_ascii_digit()) {
                is_float = true;
                self.bump();
                text.push('e');
                if digit_at == 2 {
                    if let Some(sign) = self.bump() {
                        text.push(sign);
                    }
                }
                text.push_str(&self.take_digits(10));
            }
        }
        // `200ms`, `1.5s`, `2min`, `1h` are durations.
        if let Some((unit, factor)) = self.duration_unit() {
            for _ in 0..unit.len() {
                self.bump();
            }
            self.reject_glued(&span)?;
            let ms = if is_float {
                let ms = text.parse::<f64>().unwrap_or(f64::INFINITY) * factor as f64;
                (ms < 9.2e18).then(|| ms.round() as u64)
            } else {
                text.parse::<u64>().ok().and_then(|n| n.checked_mul(factor))
            };
            return ms
                .map(Token::Duration)
                .ok_or_else(|| Error::lex(span(&*self), "duration too large"));
        }
        self.reject_glued(&span)?;

        if is_float {
            text.parse::<f64>()
                .map(Token::Float)
                .map_err(|e| Error::lex(span(&*self), format!("invalid float '{text}': {e}")))
        } else {
            text.parse::<u64>()
                .map(Token::Int)
                .map_err(|_| Error::lex(span(&*self), "integer literal too large"))
        }
    }

    /// `12abc` is an error, not `12` followed by `abc`.
    /// The unit right after a number, if it is followed by nothing word-like.
    fn duration_unit(&self) -> Option<(&'static str, u64)> {
        let units = [("ms", 1), ("min", 60_000), ("s", 1_000), ("h", 3_600_000)];
        units.into_iter().find(|(unit, _)| {
            unit.chars().enumerate().all(|(i, c)| self.peek_at(i) == Some(c))
                && !matches!(self.peek_at(unit.len()), Some(c) if c.is_alphanumeric() || c == '_')
        })
    }

    fn reject_glued(&mut self, span: &dyn Fn(&Lexer) -> Span) -> Result<(), Error> {
        if matches!(self.peek(), Some(c) if c.is_alphanumeric() || c == '_') {
            while matches!(self.peek(), Some(c) if c.is_alphanumeric() || c == '_') {
                self.bump();
            }
            return Err(Error::lex(span(&*self), "invalid number literal"));
        }
        Ok(())
    }

    fn ident(&mut self) -> Token {
        let mut s = String::new();
        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || c == '_' {
                s.push(c);
                self.bump();
            } else {
                break;
            }
        }
        match s.as_str() {
            "let" => Token::Let,
            "fn" => Token::Fn,
            "if" => Token::If,
            "else" => Token::Else,
            "while" => Token::While,
            "for" => Token::For,
            "in" => Token::In,
            "break" => Token::Break,
            "continue" => Token::Continue,
            "return" => Token::Return,
            "struct" => Token::Struct,
            "enum" => Token::Enum,
            "match" => Token::Match,
            "macro" => Token::Macro,
            "try" => Token::Try,
            "catch" => Token::Catch,
            "true" => Token::True,
            "false" => Token::False,
            "nil" => Token::Nil,
            _ => Token::Ident(s),
        }
    }

    fn string(&mut self) -> Result<Token, Error> {
        let open = self.here(1);
        self.bump(); // opening quote
        let mut s = String::new();
        loop {
            let esc_span = self.here(2);
            match self.bump() {
                None => return Err(Error::lex(open, "unterminated string")),
                Some('"') => return Ok(Token::Str(s)),
                Some('\\') => match self.bump() {
                    Some('n') => s.push('\n'),
                    Some('t') => s.push('\t'),
                    Some('r') => s.push('\r'),
                    Some('0') => s.push('\0'),
                    Some('"') => s.push('"'),
                    Some('\\') => s.push('\\'),
                    Some('u') if self.eat('{') => {
                        let hex = self.take_digits(16);
                        if !self.eat('}') {
                            return Err(Error::lex(esc_span, "expected '}' in \\u{...} escape"));
                        }
                        let ch = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32);
                        match ch {
                            Some(ch) => s.push(ch),
                            None => {
                                return Err(Error::lex(esc_span, format!("invalid unicode escape '\\u{{{hex}}}'")))
                            }
                        }
                    }
                    Some(other) => {
                        return Err(Error::lex(esc_span, format!("unknown escape '\\{other}'")))
                    }
                    None => return Err(Error::lex(open, "unterminated string")),
                },
                Some(c) => s.push(c),
            }
        }
    }

    fn symbol(&mut self) -> Result<Token, Error> {
        let span = self.here(1);
        let c = self.bump().unwrap_or('\0');
        let tok = match c {
            '+' if self.eat('=') => Token::PlusEq,
            '+' => Token::Plus,
            '-' if self.eat('>') => Token::Arrow,
            '-' if self.eat('=') => Token::MinusEq,
            '-' => Token::Minus,
            '*' if self.eat('=') => Token::StarEq,
            '*' => Token::Star,
            '/' if self.eat('=') => Token::SlashEq,
            '/' => Token::Slash,
            '%' if self.eat('=') => Token::PercentEq,
            '%' => Token::Percent,
            '=' if self.eat('=') => Token::EqEq,
            '=' if self.eat('>') => Token::FatArrow,
            '=' => Token::Eq,
            '!' if self.eat('=') => Token::BangEq,
            '!' => Token::Bang,
            '<' if self.eat('=') => Token::LtEq,
            '<' if self.eat('<') => Token::Shl,
            '<' => Token::Lt,
            '>' if self.eat('=') => Token::GtEq,
            '>' if self.eat('>') => Token::Shr,
            '>' => Token::Gt,
            '&' if self.eat('&') => Token::AndAnd,
            '&' => Token::Amp,
            '|' if self.eat('|') => Token::OrOr,
            '|' if self.eat('>') => Token::Pipe,
            '|' => Token::BitOr,
            '^' => Token::Caret,
            '.' if self.eat('.') => Token::DotDot,
            '.' => Token::Dot,
            '(' => Token::LParen,
            ')' => Token::RParen,
            '{' => Token::LBrace,
            '}' => Token::RBrace,
            '[' => Token::LBracket,
            ']' => Token::RBracket,
            ',' => Token::Comma,
            ';' => Token::Semicolon,
            ':' => Token::Colon,
            other => return Err(Error::lex(span, format!("unexpected character '{other}'"))),
        };
        Ok(tok)
    }
}

pub fn tokenize(src: &str) -> Result<Vec<Tok>, Error> {
    let mut lx = Lexer {
        chars: src.chars().collect(),
        pos: 0,
        line: 1,
        col: 1,
    };
    if src.starts_with("#!") {
        while matches!(lx.peek(), Some(c) if c != '\n') {
            lx.bump();
        }
    }

    let mut out = Vec::new();
    loop {
        lx.skip_trivia()?;
        let (line, col, start) = (lx.line, lx.col, lx.pos);
        let Some(c) = lx.peek() else {
            out.push(Tok {
                tok: Token::Eof,
                span: Span::new(line, col, 1),
            });
            return Ok(out);
        };
        let tok = if c.is_ascii_digit() {
            lx.number(line, col)?
        } else if c == 'f' && lx.peek_at(1) == Some('"') {
            lx.bump();
            match lx.string()? {
                Token::Str(template) => Token::Interp(template),
                other => other,
            }
        } else if c.is_alphabetic() || c == '_' {
            lx.ident()
        } else if c == '"' {
            lx.string()?
        } else {
            lx.symbol()?
        };
        // Strings may span lines; then the span covers just the first line's part.
        let len = if lx.line == line { lx.pos - start } else { 1 };
        out.push(Tok {
            tok,
            span: Span::new(line, col, len as u32),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(src: &str) -> Vec<Token> {
        tokenize(src).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn numbers() {
        assert_eq!(toks("1_000 0xff 0b101 1e3 2.5e-1 1.")[..6], [
            Token::Int(1000),
            Token::Int(255),
            Token::Int(5),
            Token::Float(1000.0),
            Token::Float(0.25),
            Token::Float(1.0),
        ]);
        assert_eq!(toks("0..3")[..3], [Token::Int(0), Token::DotDot, Token::Int(3)]);
        assert_eq!(toks("9223372036854775808")[0], Token::Int(1 << 63));
        assert!(tokenize("99999999999999999999").is_err());
        assert!(tokenize("12abc").is_err());
    }

    #[test]
    fn unicode_identifiers_and_spans() {
        let t = tokenize("let 总数 = 1;\n  x += 2").unwrap();
        assert_eq!(t[1].tok, Token::Ident("总数".into()));
        assert_eq!(t[1].span, Span::new(1, 5, 2));
        assert_eq!(t[5].tok, Token::Ident("x".into()));
        assert_eq!(t[5].span, Span::new(2, 3, 1));
        assert_eq!(t[6].tok, Token::PlusEq);
    }

    #[test]
    fn strings_and_comments() {
        assert_eq!(toks(r#""a\n\u{4e2d}" /* c */ // x"#)[0], Token::Str("a\n中".into()));
        let e = tokenize("\"abc").unwrap_err();
        assert_eq!(e.msg, "unterminated string");
        assert!(tokenize("/* open").is_err());
    }
}
