//! Errors with source positions (ROADMAP P2-1).

use std::fmt;

/// A source position: 1-based line and column (in chars), plus the length in chars.
/// `line == 0` means "no position known".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: u32,
    pub col: u32,
    pub len: u32,
}

impl Span {
    pub fn new(line: u32, col: u32, len: u32) -> Self {
        Self { line, col, len }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Lex,
    Parse,
    Type,
    Runtime,
}

impl ErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::Lex => "lex",
            ErrorKind::Parse => "parse",
            ErrorKind::Type => "type",
            ErrorKind::Runtime => "runtime",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub kind: ErrorKind,
    pub msg: String,
    pub span: Span,
}

impl Error {
    pub fn new(kind: ErrorKind, span: Span, msg: impl Into<String>) -> Self {
        Self {
            kind,
            msg: msg.into(),
            span,
        }
    }

    pub fn lex(span: Span, msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Lex, span, msg)
    }

    pub fn parse(span: Span, msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Parse, span, msg)
    }

    pub fn ty(span: Span, msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Type, span, msg)
    }

    pub fn runtime(span: Span, msg: impl Into<String>) -> Self {
        Self::new(ErrorKind::Runtime, span, msg)
    }

    /// Render like rustc:
    ///
    /// ```text
    /// error[type]: argument 1 expects int, got float
    ///  --> script.glm:3:14
    ///   |
    /// 3 | let r = area(3.14);
    ///   |              ^^^^
    /// ```
    pub fn render(&self, src: &str, file: &str) -> String {
        let mut out = format!("error[{}]: {}\n", self.kind.as_str(), self.msg);
        if self.span.line == 0 {
            return out;
        }
        let line_no = self.span.line.to_string();
        let pad = " ".repeat(line_no.len());
        out.push_str(&format!(
            "{pad}--> {file}:{}:{}\n",
            self.span.line, self.span.col
        ));
        if let Some(text) = src.lines().nth(self.span.line as usize - 1) {
            let start = self.span.col.saturating_sub(1) as usize;
            let lead: usize = text.chars().take(start).map(display_width).sum();
            let marked: usize = text
                .chars()
                .skip(start)
                .take(self.span.len.max(1) as usize)
                .map(display_width)
                .sum();
            out.push_str(&format!(
                "{pad} |\n{line_no} | {text}\n{pad} | {}{}\n",
                " ".repeat(lead),
                "^".repeat(marked.max(1))
            ));
        }
        out
    }
}

/// Terminal column width of a char: 2 for CJK / full-width characters, else 1.
fn display_width(c: char) -> usize {
    let u = c as u32;
    let wide = matches!(
        u,
        0x1100..=0x115F
            | 0x2E80..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1F64F
            | 0x20000..=0x3FFFD
    );
    if wide {
        2
    } else {
        1
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.span.line == 0 {
            write!(f, "{} error: {}", self.kind.as_str(), self.msg)
        } else {
            write!(
                f,
                "{} error at {}:{}: {}",
                self.kind.as_str(),
                self.span.line,
                self.span.col,
                self.msg
            )
        }
    }
}

impl std::error::Error for Error {}
