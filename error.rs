//! Errors with source positions (ROADMAP P2-1).

use std::fmt;

/// A source position: 1-based line and column (in chars), plus the length in chars.
/// `line == 0` means "no position known".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: u32,
    pub col: u32,
    pub len: u32,
    /// 0 for the source being run; `n` for the `n`th imported file.
    pub file: u32,
}

impl Span {
    pub fn new(line: u32, col: u32, len: u32) -> Self {
        Self { line, col, len, file: 0 }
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

/// An imported file, kept so that errors can quote it.
#[derive(Debug, Clone)]
pub struct Source {
    pub name: String,
    pub text: String,
}

/// Renamed private names and macro locals read like `name@2`; show just `name`.
fn visible(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let after_name = out.ends_with(|p: char| p.is_alphanumeric() || p == '_');
        if c == '@' && after_name && chars.peek().is_some_and(char::is_ascii_digit) {
            while chars.peek().is_some_and(char::is_ascii_digit) {
                chars.next();
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// A Gloam call that was still active when a runtime error was raised.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceFrame {
    /// Name of the called function; `<anonymous>` for a lambda.
    pub function: String,
    pub call_site: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub kind: ErrorKind,
    pub msg: String,
    pub span: Span,
    /// The call stack of a runtime error, innermost call first.
    pub trace: Vec<TraceFrame>,
}

impl Error {
    pub fn new(kind: ErrorKind, span: Span, msg: impl Into<String>) -> Self {
        Self {
            kind,
            msg: msg.into(),
            span,
            trace: Vec::new(),
        }
    }

    /// Record one enclosing call; the backends add them innermost first.
    pub(crate) fn push_frame(&mut self, function: Option<&str>, call_site: Span) {
        self.trace.push(TraceFrame {
            function: function.unwrap_or("<anonymous>").to_string(),
            call_site,
        });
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
    ///
    /// Runtime errors raised inside functions are followed by one
    /// `= in 'name', called at file:line:col` line per active call.
    pub fn render(&self, src: &str, file: &str) -> String {
        self.render_with(src, file, &[])
    }

    /// Like [`render`](Self::render), quoting imported files from `sources`.
    pub fn render_with(&self, src: &str, file: &str, sources: &[Source]) -> String {
        let locate = |span: Span| match (span.file as usize).checked_sub(1).and_then(|i| sources.get(i)) {
            Some(source) => (source.text.as_str(), source.name.as_str()),
            None => (src, file),
        };
        let mut out = format!("error[{}]: {}\n", self.kind.as_str(), visible(&self.msg));
        if self.span.line == 0 {
            return out;
        }
        let (src, file) = locate(self.span);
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
        // Deep recursion: keep both ends of the stack and count the middle.
        const EDGE: usize = 5;
        // Calls made from the built-in prelude have no position to show.
        let frames: Vec<&TraceFrame> = self.trace.iter().filter(|f| f.call_site.line > 0).collect();
        let total = frames.len();
        for (i, frame) in frames.into_iter().enumerate() {
            if total > 2 * EDGE && (EDGE..total - EDGE).contains(&i) {
                if i == EDGE {
                    let hidden = total - 2 * EDGE;
                    out.push_str(&format!("{pad} = ... {hidden} more calls ...\n"));
                }
                continue;
            }
            out.push_str(&format!(
                "{pad} = in '{}', called at {}:{}:{}\n",
                visible(&frame.function),
                locate(frame.call_site).1,
                frame.call_site.line,
                frame.call_site.col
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
