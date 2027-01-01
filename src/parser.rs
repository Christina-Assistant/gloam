//! Recursive-descent parser.
//!
//! Precedence, loosest first: `||`, `&&`, `== !=`, `< <= > >=`, `+ -`, `* / %`,
//! unary `- !`, postfix call `f(x)` / index `xs[i]` / method call `x.f(y)`.
//!
//! Sugar, rewritten here so that the checker and both backends never see it:
//! `x.f(y)` is `f(x, y)`, and `fn(..) => e` is `fn(..) { return e; }`.
//! `x.name` is `x["name"]`. `struct S` becomes a function `S(fields..)` returning a
//! map, and `enum E` becomes `let E = {"A": "E.A", ..}`. `3s` is `@ms(3000)` and
//! `match` is a chain of `let` and `if` around `@match`.
//!
//! `import` parses the named file in place, so later stages see one program.
//! `expect timeline` is a call to `@timeline`, and `f"a {x}"` is `"a " + @str(x)`.
//!
//! Macros are expanded here too: the arguments' tokens are spliced into the body's
//! tokens, which are then parsed in place of the call.

use crate::ast::*;
use crate::error::{Error, Source, Span};
use crate::lexer::{self, Tok, Token};
use crate::manifest::Manifest;
use crate::modules;
use crate::pattern::{self, Piece};
use std::cell::{Cell, OnceCell};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;

/// Deepest allowed nesting of expressions, blocks and types, counting operator chains
/// (`1 + 1 + ...` builds a deep tree too). Keeps the parser, the type checker and the
/// evaluator from overflowing the native stack on hostile input (P0-2).
pub const MAX_NESTING: usize = 256;

pub fn parse(tokens: Vec<Tok>) -> Result<Vec<Stmt>, Error> {
    parse_with(tokens, &mut Session::default(), &mut Vec::new())
}

/// What stays from one input to the next.
#[derive(Debug, Clone, Default)]
pub struct Session {
    pub(crate) macros: Macros,
    /// Imported files, by canonical path, so each one runs once.
    pub(crate) loaded: HashSet<PathBuf>,
    /// The script being run; relative imports start from its directory.
    pub(crate) script: Option<PathBuf>,
    /// Struct names seen so far, so `Point { x }` patterns parse in later inputs.
    pub(crate) structs: HashSet<String>,
    /// Enum name -> (variant, payload field names) for constructor calls and patterns.
    pub(crate) enums: HashMap<String, Vec<(String, Vec<String>)>>,
}

/// Like [`parse`], within a session. Imported files are added to `sources`, also
/// when parsing fails, so that the error can be shown.
pub fn parse_with(tokens: Vec<Tok>, session: &mut Session, sources: &mut Vec<Source>) -> Result<Vec<Stmt>, Error> {
    let mut parser = Parser::new(modules::apply_visibility(tokens, None)?);
    parser.macros = session.macros.clone();
    parser.loaded = session.loaded.clone();
    parser.structs = session.structs.clone();
    parser.enums = session.enums.clone();
    if let Some(script) = &session.script {
        parser.dir = script.parent().map(PathBuf::from).unwrap_or_default();
        parser.loading = script.canonicalize().into_iter().collect();
    }
    parser.root = parser.dir.clone();
    parser.sources = std::mem::take(sources);
    let result = parser.parse_program();
    *sources = parser.sources;
    let stmts = result?;
    session.macros = parser.macros;
    session.loaded = parser.loaded;
    session.structs = parser.structs;
    session.enums = parser.enums;
    Ok(stmts)
}

/// Most macro uses one program may expand, so nested macros cannot blow up.
const MAX_EXPANSIONS: usize = 10_000;

/// A user macro: its parameters and the tokens of its body.
#[derive(Debug, Clone)]
pub struct Macro {
    params: Vec<String>,
    body: Vec<Tok>,
    /// `=> expr` macros are expressions; block macros are statements.
    is_expr: bool,
    /// Names the body declares, renamed at each use so they cannot capture the caller's.
    locals: Vec<String>,
}

pub type Macros = HashMap<String, Macro>;

pub struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
    depth: usize,
    macros: Macros,
    expansions: usize,
    /// Struct and enum declarations seen so far (patterns and variant constructors
    /// need them at parse time).
    structs: HashSet<String>,
    enums: HashMap<String, Vec<(String, Vec<String>)>>,
    /// Where relative imports start.
    dir: PathBuf,
    /// Files being imported right now, to catch cycles.
    loading: Vec<PathBuf>,
    loaded: HashSet<PathBuf>,
    sources: Vec<Source>,
    /// The script's directory, where the search for `gloam.toml` starts.
    root: PathBuf,
    /// Read at the first import, so a script without imports never depends on it.
    manifest: Option<Manifest>,
}

/// Span from the start of `a` to the end of `b` (only when both are on one line).
fn join(a: Span, b: Span) -> Span {
    if a.line == b.line && b.col + b.len >= a.col {
        Span {
            file: a.file,
            ..Span::new(a.line, a.col, b.col + b.len - a.col)
        }
    } else {
        a
    }
}

fn ident_expr(name: &str, span: Span) -> Expr {
    Expr {
        kind: ExprKind::Ident {
            name: name.to_string(),
            slot: Cell::new(Slot::UNRESOLVED),
        },
        span,
    }
}

fn str_expr(text: &str, span: Span) -> Expr {
    Expr {
        kind: ExprKind::Str(text.into()),
        span,
    }
}


/// Split the inside of an f-string hole into `(expression, format_spec)`. A `:` at
/// nesting depth zero outside of string literals starts the format spec, so slices
/// like `xs[1:3]` and maps inside the expression are left untouched.
fn split_format_spec(code: &str) -> (String, Option<String>) {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, ch) in code.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ':' if depth == 0 => {
                let expr = code[..i].trim().to_string();
                let spec = code[i + 1..].trim().to_string();
                return (expr, Some(spec));
            }
            _ => {}
        }
    }
    (code.trim().to_string(), None)
}

fn builtin_call(name: &str, args: Vec<Expr>, span: Span) -> ExprKind {
    ExprKind::Call {
        callee: Box::new(ident_expr(name, span)),
        args,
    }
}

fn let_stmt(name: &str, ty: Option<Type>, expr: Expr, span: Span) -> Stmt {
    Stmt {
        kind: StmtKind::Let {
            name: name.to_string(),
            ty,
            expr,
            slot: Cell::new(0),
        },
        span,
    }
}

/// `let @m = @match(@line, pattern); if @m != nil { let x: T = @m["x"]; .. body }
/// else { otherwise }`
fn match_arm(pattern: &str, span: Span, body: Vec<Stmt>, otherwise: Vec<Stmt>) -> Result<Vec<Stmt>, Error> {
    let pieces = pattern::parse(pattern).map_err(|msg| Error::parse(span, msg))?;
    let mut then_branch = Vec::new();
    for piece in &pieces {
        if let Piece::Hole { name: Some(name), kind } = piece {
            let found = Expr {
                kind: ExprKind::Index {
                    target: Box::new(ident_expr("@m", span)),
                    index: Box::new(str_expr(name, span)),
                },
                span,
            };
            then_branch.push(let_stmt(name, Some(kind.ty()), found, span));
        }
    }
    then_branch.extend(body);
    let call = Expr {
        kind: builtin_call("@match", vec![ident_expr("@line", span), str_expr(pattern, span)], span),
        span,
    };
    let cond = Expr {
        kind: ExprKind::Binary {
            op: BinOp::Ne,
            lhs: Box::new(ident_expr("@m", span)),
            rhs: Box::new(Expr {
                kind: ExprKind::Nil,
                span,
            }),
        },
        span,
    };
    Ok(vec![
        let_stmt("@m", None, call, span),
        Stmt {
            kind: StmtKind::If {
                cond,
                then_branch,
                else_branch: otherwise,
            },
            span,
        },
    ])
}

fn assign_op(tok: &Token) -> Option<Option<BinOp>> {
    Some(match tok {
        Token::Eq => None,
        Token::PlusEq => Some(BinOp::Add),
        Token::MinusEq => Some(BinOp::Sub),
        Token::StarEq => Some(BinOp::Mul),
        Token::SlashEq => Some(BinOp::Div),
        Token::PercentEq => Some(BinOp::Mod),
        _ => return None,
    })
}

impl Parser {
    pub fn new(mut tokens: Vec<Tok>) -> Self {
        if !matches!(tokens.last(), Some(Tok { tok: Token::Eof, .. })) {
            tokens.push(Tok {
                tok: Token::Eof,
                span: Span::default(),
            });
        }
        Self {
            tokens,
            pos: 0,
            depth: 0,
            macros: Macros::new(),
            expansions: 0,
            structs: HashSet::new(),
            enums: HashMap::new(),
            dir: PathBuf::new(),
            loading: Vec::new(),
            loaded: HashSet::new(),
            sources: Vec::new(),
            root: PathBuf::new(),
            manifest: None,
        }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos].tok
    }

    fn peek_next(&self) -> &Token {
        &self.tokens[(self.pos + 1).min(self.tokens.len() - 1)].tok
    }

    fn span(&self) -> Span {
        self.tokens[self.pos].span
    }

    fn prev_span(&self) -> Span {
        self.tokens[self.pos.saturating_sub(1)].span
    }

    fn advance(&mut self) -> Tok {
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, expected: &Token) -> bool {
        if self.peek() == expected {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Token) -> Result<Span, Error> {
        if self.peek() == expected {
            Ok(self.advance().span)
        } else {
            Err(Error::parse(
                self.span(),
                format!("expected '{expected}', got {}", self.peek().describe()),
            ))
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Span), Error> {
        let t = self.advance();
        match t.tok {
            Token::Ident(s) => Ok((s, t.span)),
            other => Err(Error::parse(
                t.span,
                format!("expected identifier, got {}", other.describe()),
            )),
        }
    }

    fn enter(&mut self) -> Result<(), Error> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(Error::parse(
                self.span(),
                format!("nesting too deep (limit {MAX_NESTING})"),
            ));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    /// A statement ends with `;`, which may be omitted before `}` or end of input.
    fn end_stmt(&mut self) -> Result<(), Error> {
        if self.eat(&Token::Semicolon) || matches!(self.peek(), Token::RBrace | Token::Eof) {
            Ok(())
        } else {
            Err(Error::parse(
                self.span(),
                format!("expected ';', got {}", self.peek().describe()),
            ))
        }
    }

    // ---------------------------------------------------------------- types

    /// `int | float | bool | str | nil | any | [T] | {K: V} | fn(A, B) -> R`
    pub fn parse_type(&mut self) -> Result<Type, Error> {
        self.enter()?;
        let r = self.parse_type_inner();
        self.leave();
        r
    }

    fn parse_type_inner(&mut self) -> Result<Type, Error> {
        let t = self.advance();
        match t.tok {
            Token::Ident(s) => match s.as_str() {
                "int" => Ok(Type::Int),
                "float" => Ok(Type::Float),
                "duration" => Ok(Type::Duration),
                "datetime" => Ok(Type::Datetime),
                "bool" => Ok(Type::Bool),
                "str" => Ok(Type::Str),
                "any" => Ok(Type::Any),
                "Tensor" => Ok(Type::Tensor),
                "GpuTensor" => Ok(Type::GpuTensor),
                // A struct or enum; the type checker rejects undeclared names.
                other => Ok(Type::Named(other.to_string())),
            },
            Token::Nil => Ok(Type::Nil),
            Token::LBracket => {
                let inner = self.parse_type()?;
                self.expect(&Token::RBracket)?;
                Ok(Type::List(Box::new(inner)))
            }
            Token::LBrace => {
                let key_span = self.span();
                let key = self.parse_type()?;
                if !key.is_hashable() {
                    return Err(Error::parse(
                        key_span,
                        format!("map keys must be int, str, bool or any, not {key}"),
                    ));
                }
                self.expect(&Token::Colon)?;
                let val = self.parse_type()?;
                self.expect(&Token::RBrace)?;
                Ok(Type::Map(Box::new(key), Box::new(val)))
            }
            Token::Fn => {
                self.expect(&Token::LParen)?;
                let mut params = Vec::new();
                while self.peek() != &Token::RParen {
                    params.push(self.parse_type()?);
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.expect(&Token::RParen)?;
                let ret = if self.eat(&Token::Arrow) {
                    self.parse_type()?
                } else {
                    Type::Nil
                };
                Ok(Type::Fn {
                    params,
                    ret: Box::new(ret),
                    names: Vec::new(),
                    defaults: Vec::new(),
                })
            }
            other => Err(Error::parse(
                t.span,
                format!("expected a type, got {}", other.describe()),
            )),
        }
    }

    // ----------------------------------------------------------- statements

    pub fn parse_program(&mut self) -> Result<Vec<Stmt>, Error> {
        let mut stmts = Vec::new();
        while self.peek() != &Token::Eof {
            if self.eat(&Token::Semicolon) {
                continue;
            }
            if matches!(self.peek(), Token::Ident(word) if word == "import") && matches!(self.peek_next(), Token::Str(_)) {
                self.parse_import(&mut stmts)?;
                continue;
            }
            if self.peek() == &Token::Macro {
                self.parse_macro()?;
                continue;
            }
            stmts.push(match self.peek() {
                Token::Struct => self.parse_struct()?,
                Token::Enum => self.parse_enum()?,
                _ => self.parse_stmt()?,
            });
        }
        Ok(stmts)
    }

    /// `match value { pattern => body, .. }`. A string arm containing `{` or `}`
    /// switches the whole match to log-template mode (the classic behaviour, with
    /// hole captures); otherwise the arms are value patterns: literals, `_`,
    /// bindings, `[a, ..rest]`, `{"k": p}`, `Point { x, y }` and `Enum.Variant(p)`.
    fn parse_match(&mut self) -> Result<Stmt, Error> {
        self.enter()?;
        let start = self.advance().span;
        let subject = self.parse_expr()?;
        self.expect(&Token::LBrace)?;
        enum Head {
            Template(String, Span),
            Pattern(Pattern),
            Wildcard(Span),
        }
        let mut heads: Vec<(Head, Vec<Stmt>)> = Vec::new();
        while self.peek() != &Token::RBrace {
            let head = match self.peek().clone() {
                Token::Str(s) => {
                    let t = self.advance();
                    Head::Template(s, t.span)
                }
                Token::Ident(ref name) if name == "_" => {
                    let t = self.advance();
                    Head::Wildcard(t.span)
                }
                _ => Head::Pattern(self.parse_pattern()?),
            };
            self.expect(&Token::FatArrow)?;
            // An arm is a block, or a single expression followed by `,`.
            let body = if self.peek() == &Token::LBrace {
                self.parse_block()?
            } else {
                let expr = self.parse_expr()?;
                let span = expr.span;
                if !matches!(self.peek(), Token::Comma | Token::RBrace) {
                    return Err(Error::parse(self.span(), "expected ',' after a match arm"));
                }
                vec![Stmt {
                    kind: StmtKind::Expr(expr),
                    span,
                }]
            };
            self.eat(&Token::Comma);
            heads.push((head, body));
        }
        self.expect(&Token::RBrace)?;
        self.leave();
        if heads.is_empty() {
            return Err(Error::parse(start, "a match needs at least one arm"));
        }

        let template_mode = heads
            .iter()
            .any(|(head, _)| matches!(head, Head::Template(s, _) if s.contains(['{', '}'])));
        if template_mode {
            let total = heads.len();
            let mut arms: Vec<(String, Span, Vec<Stmt>)> = Vec::new();
            let mut fallback = Vec::new();
            for (i, (head, body)) in heads.into_iter().enumerate() {
                match head {
                    Head::Template(pattern, span) => {
                        if arms.len() >= MAX_NESTING {
                            let msg = format!("too many match arms (limit {MAX_NESTING})");
                            return Err(Error::parse(span, msg));
                        }
                        arms.push((pattern, span, body));
                    }
                    Head::Wildcard(span) => {
                        if i + 1 != total {
                            return Err(Error::parse(span, "the _ arm must come last"));
                        }
                        fallback = body;
                    }
                    Head::Pattern(pat) => {
                        return Err(Error::parse(pat.span, "cannot mix log template arms with value patterns"));
                    }
                }
            }
            // Each arm's `else` holds the arms after it.
            let mut chain = fallback;
            for (pattern, span, body) in arms.into_iter().rev() {
                chain = match_arm(&pattern, span, body, chain)?;
            }
            let mut block = vec![let_stmt("@line", None, subject, start)];
            block.append(&mut chain);
            return Ok(Stmt {
                kind: StmtKind::If {
                    cond: Expr {
                        kind: ExprKind::Bool(true),
                        span: start,
                    },
                    then_branch: block,
                    else_branch: Vec::new(),
                },
                span: start,
            });
        }

        let arms: Vec<MatchArm> = heads
            .into_iter()
            .map(|(head, body)| {
                let pattern = match head {
                    Head::Template(s, span) => Pattern {
                        kind: PatternKind::Str(s.into()),
                        span,
                    },
                    Head::Wildcard(span) => Pattern {
                        kind: PatternKind::Wildcard,
                        span,
                    },
                    Head::Pattern(p) => p,
                };
                MatchArm { pattern, body }
            })
            .collect();
        Ok(Stmt {
            kind: StmtKind::ValueMatch {
                subject,
                arms,
                subject_slot: Cell::new(0),
            },
            span: start,
        })
    }

    /// One value pattern for structured `match`.
    fn parse_pattern(&mut self) -> Result<Pattern, Error> {
        fn int_literal(n: u64, span: Span) -> Result<i64, Error> {
            i64::try_from(n).map_err(|_| Error::parse(span, "integer literal out of range"))
        }
        fn negative_literal(n: u64, span: Span) -> Result<i64, Error> {
            if n == (i64::MAX as u64) + 1 {
                Ok(i64::MIN)
            } else if n <= i64::MAX as u64 {
                Ok(-(n as i64))
            } else {
                Err(Error::parse(span, "integer literal out of range"))
            }
        }
        let t = self.advance();
        let span = t.span;
        let kind = match t.tok {
            Token::Ident(name) if name == "_" => PatternKind::Wildcard,
            Token::Ident(name) => {
                if self.peek() == &Token::Dot {
                    self.advance();
                    let (variant, vspan) = self.expect_ident()?;
                    let Some(variants) = self.enums.get(&name).cloned() else {
                        return Err(Error::parse(
                            span,
                            format!("unknown enum '{name}' in pattern (declare the enum first)"),
                        ));
                    };
                    let Some((_, fields)) = variants.iter().find(|(v, _)| v == &variant) else {
                        return Err(Error::parse(vspan, format!("enum '{name}' has no variant '{variant}'")));
                    };
                    let has_parens = self.eat(&Token::LParen);
                    let args = if has_parens {
                        self.parse_list_of(&Token::RParen, Self::parse_pattern)?
                    } else {
                        Vec::new()
                    };
                    if !fields.is_empty() && !has_parens {
                        return Err(Error::parse(
                            vspan,
                            format!(
                                "variant '{name}.{variant}' expects {} field(s); write {name}.{variant}(..)",
                                fields.len()
                            ),
                        ));
                    }
                    if args.len() != fields.len() {
                        return Err(Error::parse(
                            span,
                            format!(
                                "variant '{name}.{variant}' takes {} field(s), pattern has {}",
                                fields.len(),
                                args.len()
                            ),
                        ));
                    }
                    let base = name.split('@').next().unwrap_or(&name).to_string();
                    let tag = format!("{base}.{variant}").into();
                    PatternKind::Variant {
                        enum_name: name,
                        variant,
                        tag,
                        field_names: fields.clone(),
                        args,
                    }
                } else if self.peek() == &Token::LBrace && self.structs.contains(&name) {
                    self.advance();
                    let mut fields: Vec<(String, Pattern)> = Vec::new();
                    let mut rest = false;
                    while self.peek() != &Token::RBrace {
                        if self.eat(&Token::DotDot) {
                            rest = true;
                            break;
                        }
                        let (fname, fspan) = self.expect_ident()?;
                        let pat = if self.eat(&Token::Colon) {
                            self.parse_pattern()?
                        } else {
                            Pattern {
                                kind: PatternKind::Var {
                                    name: fname.clone(),
                                    slot: Cell::new(0),
                                },
                                span: fspan,
                            }
                        };
                        if fields.iter().any(|(f, _)| f == &fname) {
                            return Err(Error::parse(fspan, format!("field '{fname}' appears twice in pattern")));
                        }
                        fields.push((fname, pat));
                        if !self.eat(&Token::Comma) {
                            break;
                        }
                    }
                    self.expect(&Token::RBrace)?;
                    PatternKind::Struct { name, fields, rest }
                } else {
                    PatternKind::Var {
                        name,
                        slot: Cell::new(0),
                    }
                }
            }
            Token::Minus => {
                let next = self.advance();
                let Token::Int(n) = next.tok else {
                    return Err(Error::parse(span, "expected an integer after '-' in pattern"));
                };
                PatternKind::Int(negative_literal(n, span)?)
            }
            Token::Int(n) => PatternKind::Int(int_literal(n, span)?),
            Token::Float(x) => PatternKind::Float(x),
            Token::Str(s) => PatternKind::Str(s.into()),
            Token::True => PatternKind::Bool(true),
            Token::False => PatternKind::Bool(false),
            Token::Nil => PatternKind::Nil,
            Token::LBracket => {
                let mut items = Vec::new();
                let mut rest = None;
                while self.peek() != &Token::RBracket {
                    if self.eat(&Token::DotDot) {
                        let name = if matches!(self.peek(), Token::Ident(_)) {
                            let (n, _) = self.expect_ident()?;
                            Some(n)
                        } else {
                            None
                        };
                        rest = Some(Rest { name, slot: Cell::new(0) });
                        self.eat(&Token::Comma);
                        break;
                    }
                    items.push(self.parse_pattern()?);
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.expect(&Token::RBracket)?;
                PatternKind::List { items, rest }
            }
            Token::LBrace => {
                let mut entries: Vec<(MapKey, Pattern)> = Vec::new();
                while self.peek() != &Token::RBrace {
                    let key_tok = self.advance();
                    let key = match key_tok.tok {
                        Token::Str(s) => MapKey::Str(s.into()),
                        Token::Int(n) => MapKey::Int(int_literal(n, key_tok.span)?),
                        Token::Minus => {
                            let next = self.advance();
                            let Token::Int(n) = next.tok else {
                                return Err(Error::parse(key_tok.span, "expected an integer key after '-'"));
                            };
                            MapKey::Int(negative_literal(n, key_tok.span)?)
                        }
                        Token::True => MapKey::Bool(true),
                        Token::False => MapKey::Bool(false),
                        other => {
                            return Err(Error::parse(
                                key_tok.span,
                                format!(
                                    "map pattern keys must be string, int or bool literals, got {}",
                                    other.describe()
                                ),
                            ))
                        }
                    };
                    let duplicate = entries.iter().any(|(existing, _)| match (existing, &key) {
                        (MapKey::Str(a), MapKey::Str(b)) => a == b,
                        (MapKey::Int(a), MapKey::Int(b)) => a == b,
                        (MapKey::Bool(a), MapKey::Bool(b)) => a == b,
                        _ => false,
                    });
                    if duplicate {
                        return Err(Error::parse(key_tok.span, "duplicate key in map pattern"));
                    }
                    self.expect(&Token::Colon)?;
                    let pat = self.parse_pattern()?;
                    entries.push((key, pat));
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.expect(&Token::RBrace)?;
                PatternKind::Map { entries }
            }
            other => {
                return Err(Error::parse(span, format!("expected a pattern, got {}", other.describe())))
            }
        };
        Ok(Pattern { kind, span })
    }

    fn interpolate(&mut self, template: &str, span: Span) -> Result<Expr, Error> {
        // Starting from "" makes the result a str even for a lone hole.
        let mut parts = vec![str_expr("", span)];
        let mut text = String::new();
        let mut chars = template.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '{' | '}' if chars.peek() == Some(&c) => {
                    chars.next();
                    text.push(c);
                }
                '{' => {
                    let mut code = String::new();
                    let mut open = 1usize;
                    for c in chars.by_ref() {
                        match c {
                            '{' => open += 1,
                            '}' => open -= 1,
                            _ => {}
                        }
                        if open == 0 {
                            break;
                        }
                        code.push(c);
                    }
                    if open != 0 {
                        return Err(Error::parse(span, "unclosed '{' in f-string"));
                    }
                    if !text.is_empty() {
                        parts.push(str_expr(&std::mem::take(&mut text), span));
                    }
                    let (expr_text, spec) = split_format_spec(&code);
                    let value = self.parse_fragment(&expr_text, span)?;
                    let kind = match spec {
                        Some(spec) => builtin_call("@fmt", vec![value, str_expr(&spec, span)], span),
                        None => builtin_call("@str", vec![value], span),
                    };
                    parts.push(Expr { kind, span });
                }
                '}' => {
                    let msg = "unmatched '}' in f-string (write '}}' for a literal one)";
                    return Err(Error::parse(span, msg));
                }
                c => text.push(c),
            }
        }
        if !text.is_empty() {
            parts.push(str_expr(&text, span));
        }
        if self.depth + parts.len() > MAX_NESTING {
            return Err(Error::parse(span, "f-string has too many parts"));
        }
        let mut parts = parts.into_iter();
        let first = parts.next().unwrap_or_else(|| str_expr("", span));
        Ok(parts.fold(first, |lhs, rhs| Expr {
            kind: ExprKind::Binary {
                op: BinOp::Add,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            span,
        }))
    }

    /// The expression inside one hole of an f-string.
    fn parse_fragment(&mut self, code: &str, span: Span) -> Result<Expr, Error> {
        let mut tokens = lexer::tokenize(code).map_err(|e| Error::parse(span, e.msg))?;
        for token in &mut tokens {
            token.span = span;
        }
        self.parse_expansion(tokens, span, |inner| {
            let value = inner.parse_expr()?;
            if inner.peek() != &Token::Eof {
                let msg = format!("expected '}}' in f-string, got {}", inner.peek().describe());
                return Err(Error::parse(span, msg));
            }
            Ok(value)
        })
    }

    /// `expect timeline source { "step" within limit .. }`
    fn parse_timeline(&mut self) -> Result<Stmt, Error> {
        let start = self.advance().span;
        self.advance();
        let mut args = vec![self.parse_expr()?];
        self.expect(&Token::LBrace)?;
        while self.peek() != &Token::RBrace {
            let t = self.advance();
            let Token::Str(text) = t.tok else {
                return Err(Error::parse(t.span, "expected a timeline step string"));
            };
            if text.is_empty() {
                return Err(Error::parse(t.span, "a timeline step cannot be empty"));
            }
            pattern::parse(&text).map_err(|msg| Error::parse(t.span, msg))?;
            args.push(str_expr(&text, t.span));
            let limit = if matches!(self.peek(), Token::Ident(word) if word == "within") {
                self.advance();
                self.parse_expr()?
            } else {
                // No limit.
                let none = Expr {
                    kind: ExprKind::Int(-1),
                    span: t.span,
                };
                Expr {
                    kind: builtin_call("@ms", vec![none], t.span),
                    span: t.span,
                }
            };
            args.push(limit);
            self.eat(&Token::Comma);
        }
        let end = self.expect(&Token::RBrace)?;
        if args.len() == 1 {
            return Err(Error::parse(start, "a timeline needs at least one step"));
        }
        let call = Expr {
            kind: builtin_call("@timeline", args, start),
            span: join(start, end),
        };
        Ok(Stmt {
            kind: StmtKind::Expr(call),
            span: start,
        })
    }

    /// `import "path";` appends that file's statements here, the first time only.
    fn parse_import(&mut self, stmts: &mut Vec<Stmt>) -> Result<(), Error> {
        self.advance();
        let t = self.advance();
        let Token::Str(path) = t.tok else {
            return Err(Error::parse(t.span, "import expects a file path string"));
        };
        self.end_stmt()?;
        // Built-in modules such as `std/ai` are parsed from an embedded source.
        if let Some(source) = crate::ai::std_module(&path)
            .or_else(|| crate::train::std_module(&path))
            .or_else(|| crate::nn::std_module(&path))
            .or_else(|| crate::gpu::std_module(&path))
            .or_else(|| crate::regex::std_module(&path))
        {
            let key = PathBuf::from(format!("\0{path}"));
            if self.loading.contains(&key) {
                return Err(Error::parse(t.span, format!("cyclic import of '{path}'")));
            }
            if self.loaded.contains(&key) {
                return Ok(());
            }
            self.sources.push(Source {
                name: path.clone(),
                text: source.to_string(),
            });
            let id = self.sources.len();
            let mut tokens = lexer::tokenize(source).map_err(|mut e| {
                e.span.file = id as u32;
                e
            })?;
            for token in &mut tokens {
                token.span.file = id as u32;
            }
            let outer_tokens = std::mem::replace(&mut self.tokens, tokens);
            let outer_pos = std::mem::replace(&mut self.pos, 0);
            self.loading.push(key.clone());
            let result = self.parse_program();
            self.loading.pop();
            self.tokens = outer_tokens;
            self.pos = outer_pos;
            stmts.extend(result?);
            self.loaded.insert(key);
            return Ok(());
        }
        if self.manifest.is_none() {
            let found = Manifest::find(&self.root).map_err(|msg| Error::parse(t.span, msg))?;
            self.manifest = Some(found);
        }
        // A declared dependency wins; `./name` always means a file next to this one.
        let declared = match &self.manifest {
            Some(manifest) => manifest.resolve(&path).map_err(|msg| Error::parse(t.span, msg))?,
            None => None,
        };
        // The joined path gives the next directory; the canonical one identifies the file.
        // Saved skills under `<project>/.gloam/skills/` are importable as `skills/<name>.glm`.
        let joined = match declared {
            Some(path) => path,
            None => {
                let direct = self.dir.join(&path);
                if direct.exists() {
                    direct
                } else {
                    let via_skills = self.root.join(".gloam").join(&path);
                    if via_skills.exists() {
                        via_skills
                    } else {
                        direct
                    }
                }
            }
        };
        let cannot = |e: std::io::Error| {
            let msg = format!("cannot import '{path}' ({}): {e}", joined.display());
            Error::parse(t.span, msg)
        };
        let full = joined.canonicalize().map_err(cannot)?;
        if self.loading.contains(&full) {
            return Err(Error::parse(t.span, format!("cyclic import of '{path}'")));
        }
        if self.loaded.contains(&full) {
            return Ok(());
        }
        let text = std::fs::read_to_string(&full).map_err(cannot)?;
        self.sources.push(Source {
            name: path.clone(),
            text: text.clone(),
        });
        let id = self.sources.len();
        let mut tokens = lexer::tokenize(&text).map_err(|mut e| {
            e.span.file = id as u32;
            e
        })?;
        for token in &mut tokens {
            token.span.file = id as u32;
        }
        let tokens = modules::apply_visibility(tokens, Some(id))?;

        let dir = joined.parent().map(PathBuf::from).unwrap_or_default();
        let outer_dir = std::mem::replace(&mut self.dir, dir);
        let outer_tokens = std::mem::replace(&mut self.tokens, tokens);
        let outer_pos = std::mem::replace(&mut self.pos, 0);
        self.loading.push(full.clone());
        let result = self.parse_program();
        self.loading.pop();
        self.dir = outer_dir;
        self.tokens = outer_tokens;
        self.pos = outer_pos;
        stmts.extend(result?);
        self.loaded.insert(full);
        Ok(())
    }

    /// `macro name(a, b) { body }` or `macro name(a) => expr;`
    fn parse_macro(&mut self) -> Result<(), Error> {
        self.advance();
        let (name, name_span) = self.expect_ident()?;
        if self.macros.contains_key(&name) {
            return Err(Error::parse(name_span, format!("macro '{name}' is already defined")));
        }
        self.expect(&Token::LParen)?;
        let mut params: Vec<String> = Vec::new();
        while self.peek() != &Token::RParen {
            let (param, span) = self.expect_ident()?;
            if params.contains(&param) {
                return Err(Error::parse(span, format!("duplicate parameter '{param}'")));
            }
            params.push(param);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RParen)?;
        let is_expr = self.eat(&Token::FatArrow);
        let first = self.pos;
        // Parsed once so that syntax errors show up here; only the tokens are kept.
        // The name is not registered yet, so a macro cannot use itself.
        let body = if is_expr {
            self.parse_expr()?;
            let body = self.tokens[first..self.pos].to_vec();
            self.end_stmt()?;
            body
        } else {
            self.parse_block()?;
            self.tokens[first..self.pos].to_vec()
        };
        let locals: Vec<String> = body
            .windows(2)
            .filter(|pair| matches!(pair[0].tok, Token::Let | Token::For | Token::Fn | Token::Catch))
            .filter_map(|pair| match &pair[1].tok {
                Token::Ident(local) => Some(local.clone()),
                _ => None,
            })
            .collect();
        if let Some(clash) = locals.iter().find(|l| params.contains(l)) {
            let msg = format!("macro '{name}' declares its own parameter '{clash}'");
            return Err(Error::parse(name_span, msg));
        }
        let definition = Macro {
            params,
            body,
            is_expr,
            locals,
        };
        self.macros.insert(name, definition);
        Ok(())
    }

    /// Read `!(args)` after a macro name and splice the arguments into its body.
    /// Returns the tokens, the position of the call and whether it is an expression.
    fn expand_tokens(&mut self, name: &str, start: Span) -> Result<(Vec<Tok>, Span, bool), Error> {
        self.expect(&Token::Bang)?;
        self.expect(&Token::LParen)?;
        let Some(definition) = self.macros.get(name).cloned() else {
            return Err(Error::parse(start, format!("unknown macro '{name}'")));
        };
        let mut args: Vec<Vec<Tok>> = Vec::new();
        while self.peek() != &Token::RParen {
            let first = self.pos;
            self.parse_expr()?;
            args.push(self.tokens[first..self.pos].to_vec());
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        let end = self.expect(&Token::RParen)?;
        let site = join(start, end);
        if args.len() != definition.params.len() {
            let msg = format!(
                "macro '{name}' expects {} arguments, got {}",
                definition.params.len(),
                args.len()
            );
            return Err(Error::parse(site, msg));
        }
        self.expansions += 1;
        if self.expansions > MAX_EXPANSIONS {
            let msg = format!("too many macro expansions (limit {MAX_EXPANSIONS})");
            return Err(Error::parse(site, msg));
        }

        let punct = |tok: Token| Tok { tok, span: site };
        let mut out = Vec::new();
        let mut after_dot = false;
        for source in &definition.body {
            // Errors inside an expansion point at the call.
            let mut token = punct(source.tok.clone());
            // A name after `.` is a field or method, never a parameter or local.
            let is_member = std::mem::replace(&mut after_dot, token.tok == Token::Dot);
            if let (Token::Ident(word), false) = (&token.tok, is_member) {
                if let Some(i) = definition.params.iter().position(|p| p == word) {
                    out.push(punct(Token::LParen));
                    out.extend(args[i].iter().cloned());
                    out.push(punct(Token::RParen));
                    continue;
                }
                if definition.locals.contains(word) {
                    // `@` cannot be typed, so the caller's code never sees this name.
                    let renamed = format!("{word}@{}", self.expansions);
                    token.tok = Token::Ident(renamed);
                }
            }
            out.push(token);
        }
        Ok((out, site, definition.is_expr))
    }

    /// Parse the tokens of an expansion at the current nesting depth.
    fn parse_expansion<T>(
        &mut self,
        mut tokens: Vec<Tok>,
        site: Span,
        parse: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<T, Error> {
        tokens.push(Tok {
            tok: Token::Eof,
            span: site,
        });
        let mut inner = Parser::new(tokens);
        inner.macros = std::mem::take(&mut self.macros);
        inner.depth = self.depth;
        inner.expansions = self.expansions;
        let result = parse(&mut inner);
        self.macros = inner.macros;
        self.expansions = inner.expansions;
        result
    }

    fn expect_type_name(&mut self) -> Result<String, Error> {
        let (name, span) = self.expect_ident()?;
        if matches!(name.as_str(), "int" | "float" | "bool" | "str" | "any" | "duration" | "datetime") {
            return Err(Error::parse(span, format!("'{name}' is a built-in type")));
        }
        Ok(name)
    }

    /// `struct Name { field: T, .. }`
    fn parse_struct(&mut self) -> Result<Stmt, Error> {
        let start = self.advance().span;
        let name = self.expect_type_name()?;
        self.expect(&Token::LBrace)?;
        let mut params: Vec<Param> = Vec::new();
        while self.peek() != &Token::RBrace {
            let (field, span) = self.expect_ident()?;
            if params.iter().any(|p| p.name == field) {
                return Err(Error::parse(span, format!("duplicate field '{field}'")));
            }
            self.expect(&Token::Colon)?;
            let ty = Some(self.parse_type()?);
            params.push(Param { name: field, ty, default: None, span });
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RBrace)?;
        self.structs.insert(name.clone());
        let entries = params
            .iter()
            .map(|p| {
                let key = Expr {
                    kind: ExprKind::Str(p.name.as_str().into()),
                    span: p.span,
                };
                let value = Expr {
                    kind: ExprKind::Ident {
                        name: p.name.clone(),
                        slot: Cell::new(Slot::UNRESOLVED),
                    },
                    span: p.span,
                };
                (key, value)
            })
            .collect();
        let map = Expr {
            kind: ExprKind::Map(entries),
            span: start,
        };
        let decl = FnDecl {
            name: Some(name.clone()),
            params,
            ret_ty: Some(Type::Named(name)),
            body: vec![Stmt {
                kind: StmtKind::Return(Some(map)),
                span: start,
            }],
            span: start,
            slot: Cell::new(0),
            code: OnceCell::new(),
            closure_free: OnceCell::new(),
            is_ctor: true,
        };
        Ok(Stmt {
            kind: StmtKind::Fn(Rc::new(decl)),
            span: start,
        })
    }

    /// `enum Name { A, B(x: int, y: str), .. }` — unit variants are string constants
    /// (`"Name.A"`), payload variants are constructor functions stored in the
    /// enum's map. `Shape.Circle(1.0)` builds `{"$enum": "Shape.Circle", "x": 1.0}`.
    fn parse_enum(&mut self) -> Result<Stmt, Error> {
        let start = self.advance().span;
        let name = self.expect_type_name()?;
        self.expect(&Token::LBrace)?;
        let mut seen: Vec<String> = Vec::new();
        let mut entries: Vec<(Expr, Expr)> = Vec::new();
        let mut info: Vec<(String, Vec<String>)> = Vec::new();
        let base = name.split('@').next().unwrap_or(&name).to_string();
        while self.peek() != &Token::RBrace {
            let (variant, span) = self.expect_ident()?;
            if seen.contains(&variant) {
                return Err(Error::parse(span, format!("duplicate variant '{variant}'")));
            }
            let mut fields: Vec<Param> = Vec::new();
            if self.eat(&Token::LParen) {
                while self.peek() != &Token::RParen {
                    let (field, fspan) = self.expect_ident()?;
                    if fields.iter().any(|p| p.name == field) {
                        return Err(Error::parse(fspan, format!("duplicate field '{field}'")));
                    }
                    self.expect(&Token::Colon)?;
                    let ty = self.parse_type()?;
                    fields.push(Param {
                        name: field,
                        ty: Some(ty),
                        default: None,
                        span: fspan,
                    });
                    if !self.eat(&Token::Comma) {
                        break;
                    }
                }
                self.expect(&Token::RParen)?;
            }
            let field_names: Vec<String> = fields.iter().map(|p| p.name.clone()).collect();
            let key = Expr {
                kind: ExprKind::Str(variant.as_str().into()),
                span,
            };
            let tag = format!("{base}.{variant}");
            let value = if fields.is_empty() {
                Expr {
                    kind: ExprKind::Str(tag.into()),
                    span,
                }
            } else {
                let mut map_entries = vec![(
                    Expr {
                        kind: ExprKind::Str("$enum".into()),
                        span,
                    },
                    Expr {
                        kind: ExprKind::Str(tag.clone().into()),
                        span,
                    },
                )];
                for field in &fields {
                    map_entries.push((
                        Expr {
                            kind: ExprKind::Str(field.name.as_str().into()),
                            span: field.span,
                        },
                        Expr {
                            kind: ExprKind::Ident {
                                name: field.name.clone(),
                                slot: Cell::new(Slot::UNRESOLVED),
                            },
                            span: field.span,
                        },
                    ));
                }
                let body_expr = Expr {
                    kind: ExprKind::Map(map_entries),
                    span,
                };
                let body = vec![Stmt {
                    kind: StmtKind::Return(Some(body_expr)),
                    span,
                }];
                let decl = FnDecl {
                    name: Some(tag),
                    params: fields,
                    ret_ty: Some(Type::Named(name.clone())),
                    body,
                    span,
                    slot: Cell::new(0),
                    code: OnceCell::new(),
                    closure_free: OnceCell::new(),
                    is_ctor: false,
                };
                Expr {
                    kind: ExprKind::Lambda(Rc::new(decl)),
                    span,
                }
            };
            entries.push((key, value));
            info.push((variant.clone(), field_names));
            seen.push(variant);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RBrace)?;
        if entries.is_empty() {
            return Err(Error::parse(start, format!("enum '{name}' needs at least one variant")));
        }
        self.enums.insert(name.clone(), info);
        let expr = Expr {
            kind: ExprKind::Map(entries),
            span: start,
        };
        Ok(Stmt {
            kind: StmtKind::Let {
                name: name.clone(),
                ty: Some(Type::EnumNs(name)),
                expr,
                slot: Cell::new(0),
            },
            span: start,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, Error> {
        self.enter()?;
        self.expect(&Token::LBrace)?;
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Token::RBrace | Token::Eof) {
            if self.eat(&Token::Semicolon) {
                continue;
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Token::RBrace)?;
        self.leave();
        Ok(stmts)
    }

    /// `(a: int, b, c: [str] = [])` — parameters with defaults must come last.
    fn parse_params(&mut self) -> Result<Vec<Param>, Error> {
        self.expect(&Token::LParen)?;
        let mut params: Vec<Param> = Vec::new();
        while self.peek() != &Token::RParen {
            let (name, span) = self.expect_ident()?;
            if params.iter().any(|p| p.name == name) {
                return Err(Error::parse(span, format!("duplicate parameter '{name}'")));
            }
            let ty = if self.eat(&Token::Colon) {
                Some(self.parse_type()?)
            } else {
                None
            };
            let default = if self.eat(&Token::Eq) {
                Some(self.parse_expr()?)
            } else {
                if params.last().is_some_and(|p| p.default.is_some()) {
                    return Err(Error::parse(
                        span,
                        format!("parameter '{name}' needs a default: it follows a parameter with one"),
                    ));
                }
                None
            };
            params.push(Param { name, ty, default, span });
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RParen)?;
        Ok(params)
    }

    /// Call arguments: positional expressions, then optional `name: expr` named
    /// arguments. Positional arguments may not follow a named one.
    fn parse_call_args(&mut self) -> Result<Vec<Expr>, Error> {
        let mut args: Vec<Expr> = Vec::new();
        let mut seen_named = false;
        while self.peek() != &Token::RParen {
            let named = matches!(self.peek(), Token::Ident(_)) && self.peek_next() == &Token::Colon;
            let arg = if named {
                let (name, span) = self.expect_ident()?;
                self.expect(&Token::Colon)?;
                let value = self.parse_expr()?;
                let full = join(span, value.span);
                seen_named = true;
                Expr {
                    kind: ExprKind::NamedArg {
                        name,
                        value: Box::new(value),
                    },
                    span: full,
                }
            } else {
                let arg = self.parse_expr()?;
                if seen_named {
                    return Err(Error::parse(
                        arg.span,
                        "positional argument follows a named argument",
                    ));
                }
                arg
            };
            args.push(arg);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RParen)?;
        Ok(args)
    }

    /// Everything after `fn` / `fn name`: parameters, optional `-> T`, then a block
    /// or `=> expr`. The flag is true for the `=>` form.
    fn parse_fn_rest(&mut self, name: Option<String>, start: Span) -> Result<(Rc<FnDecl>, bool), Error> {
        let params = self.parse_params()?;
        let ret_ty = if self.eat(&Token::Arrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        let arrow = self.eat(&Token::FatArrow);
        let body = if arrow {
            let value = self.parse_expr()?;
            let span = value.span;
            vec![Stmt {
                kind: StmtKind::Return(Some(value)),
                span,
            }]
        } else {
            self.parse_block()?
        };
        let decl = FnDecl {
            name,
            params,
            ret_ty,
            body,
            span: start,
            slot: Cell::new(0),
            code: OnceCell::new(),
            closure_free: OnceCell::new(),
            is_ctor: false,
        };
        Ok((Rc::new(decl), arrow))
    }

    fn parse_stmt(&mut self) -> Result<Stmt, Error> {
        let start = self.span();
        let kind = match self.peek() {
            Token::Let => {
                self.advance();
                let (name, _) = self.expect_ident()?;
                let ty = if self.eat(&Token::Colon) {
                    Some(self.parse_type()?)
                } else {
                    None
                };
                self.expect(&Token::Eq)?;
                let expr = self.parse_expr()?;
                self.end_stmt()?;
                StmtKind::Let {
                    name,
                    ty,
                    expr,
                    slot: Cell::new(0),
                }
            }
            Token::If => return self.parse_if(),
            Token::Match => return self.parse_match(),
            Token::Ident(word)
                if word == "expect" && matches!(self.peek_next(), Token::Ident(n) if n == "timeline") =>
            {
                return self.parse_timeline()
            }
            Token::Macro => return Err(Error::parse(start, "macros can only be defined at the top level")),
            Token::Ident(word) if word == "import" && matches!(self.peek_next(), Token::Str(_)) => {
                return Err(Error::parse(start, "import is only allowed at the top level"))
            }
            Token::Ident(name)
                if self.macros.get(name).is_some_and(|m| !m.is_expr) && self.peek_next() == &Token::Bang =>
            {
                let (name, name_span) = self.expect_ident()?;
                let (tokens, site, _) = self.expand_tokens(&name, name_span)?;
                self.end_stmt()?;
                let body = self.parse_expansion(tokens, site, Self::parse_block)?;
                let always = Expr {
                    kind: ExprKind::Bool(true),
                    span: site,
                };
                return Ok(Stmt {
                    kind: StmtKind::If {
                        cond: always,
                        then_branch: body,
                        else_branch: Vec::new(),
                    },
                    span: site,
                });
            }
            Token::Struct | Token::Enum => {
                return Err(Error::parse(start, "struct and enum can only be declared at the top level"))
            }
            Token::While => {
                self.advance();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                StmtKind::While { cond, body }
            }
            Token::For => {
                self.advance();
                let (var, _) = self.expect_ident()?;
                self.expect(&Token::In)?;
                let first = self.parse_expr()?;
                let iter = if self.eat(&Token::DotDot) {
                    ForIter::Range(first, self.parse_expr()?)
                } else {
                    ForIter::Each(first)
                };
                let body = self.parse_block()?;
                StmtKind::For { var, iter, body }
            }
            Token::Fn if matches!(self.peek_next(), Token::Ident(_)) => {
                self.advance();
                let (name, _) = self.expect_ident()?;
                let (decl, arrow) = self.parse_fn_rest(Some(name), start)?;
                if arrow {
                    self.end_stmt()?;
                }
                StmtKind::Fn(decl)
            }
            Token::Return => {
                self.advance();
                let value = if matches!(self.peek(), Token::Semicolon | Token::RBrace | Token::Eof) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.end_stmt()?;
                StmtKind::Return(value)
            }
            Token::Break => {
                self.advance();
                self.end_stmt()?;
                StmtKind::Break
            }
            Token::Try => {
                self.advance();
                let body = self.parse_block()?;
                self.expect(&Token::Catch)?;
                let (name, _) = self.expect_ident()?;
                let handler = self.parse_block()?;
                StmtKind::Try { body, name, handler }
            }
            Token::Continue => {
                self.advance();
                self.end_stmt()?;
                StmtKind::Continue
            }
            _ => {
                let expr = self.parse_expr()?;
                if let Some(op) = assign_op(self.peek()) {
                    self.advance();
                    if !matches!(expr.kind, ExprKind::Ident { .. } | ExprKind::Index { .. }) {
                        return Err(Error::parse(expr.span, "invalid assignment target"));
                    }
                    let value = self.parse_expr()?;
                    self.end_stmt()?;
                    StmtKind::Assign {
                        target: expr,
                        op,
                        value,
                    }
                } else {
                    self.end_stmt()?;
                    StmtKind::Expr(expr)
                }
            }
        };
        Ok(Stmt { kind, span: start })
    }

    fn parse_if(&mut self) -> Result<Stmt, Error> {
        self.enter()?;
        let start = self.expect(&Token::If)?;
        let cond = self.parse_expr()?;
        let then_branch = self.parse_block()?;
        let else_branch = if self.eat(&Token::Else) {
            if self.peek() == &Token::If {
                vec![self.parse_if()?]
            } else {
                self.parse_block()?
            }
        } else {
            Vec::new()
        };
        self.leave();
        Ok(Stmt {
            kind: StmtKind::If {
                cond,
                then_branch,
                else_branch,
            },
            span: start,
        })
    }

    // ---------------------------------------------------------- expressions

    pub fn parse_expr(&mut self) -> Result<Expr, Error> {
        self.enter()?;
        let r = self.parse_pipe();
        self.leave();
        r
    }

    /// `x |> f` is `f(x)`, and `x |> f(a)` is `f(x, a)`.
    fn parse_pipe(&mut self) -> Result<Expr, Error> {
        let mut lhs = self.parse_or()?;
        let mut chain = 0;
        while self.eat(&Token::Pipe) {
            self.enter()?;
            chain += 1;
            let rhs = self.parse_or()?;
            let span = join(lhs.span, rhs.span);
            lhs = match rhs.kind {
                ExprKind::Call { callee, mut args } => {
                    let mut piped = Vec::with_capacity(args.len() + 1);
                    piped.push(lhs);
                    piped.append(&mut args);
                    Expr {
                        kind: ExprKind::Call {
                            callee,
                            args: piped,
                        },
                        span,
                    }
                }
                _ => Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(rhs),
                        args: vec![lhs],
                    },
                    span,
                },
            };
        }
        self.depth -= chain;
        Ok(lhs)
    }

    /// One left-associative precedence level. Every operator in a chain counts as one
    /// nesting level, because `a + b + c + ...` builds a left-deep tree.
    fn binary_level(
        &mut self,
        next: fn(&mut Self) -> Result<Expr, Error>,
        op_of: fn(&Token) -> Option<BinOp>,
    ) -> Result<Expr, Error> {
        let mut lhs = next(self)?;
        let mut chain = 0;
        while let Some(op) = op_of(self.peek()) {
            self.advance();
            self.enter()?;
            chain += 1;
            let rhs = next(self)?;
            let span = join(lhs.span, rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        self.depth -= chain;
        Ok(lhs)
    }

    fn parse_or(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_and, |t| (t == &Token::OrOr).then_some(BinOp::Or))
    }

    fn parse_and(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_bitor, |t| (t == &Token::AndAnd).then_some(BinOp::And))
    }

    fn parse_bitor(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_bitxor, |t| (t == &Token::BitOr).then_some(BinOp::BitOr))
    }

    fn parse_bitxor(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_bitand, |t| (t == &Token::Caret).then_some(BinOp::BitXor))
    }

    fn parse_bitand(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_equality, |t| (t == &Token::Amp).then_some(BinOp::BitAnd))
    }

    fn parse_equality(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_comparison, |t| match t {
            Token::EqEq => Some(BinOp::Eq),
            Token::BangEq => Some(BinOp::Ne),
            _ => None,
        })
    }

    fn parse_comparison(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_shift, |t| match t {
            Token::Lt => Some(BinOp::Lt),
            Token::LtEq => Some(BinOp::Le),
            Token::Gt => Some(BinOp::Gt),
            Token::GtEq => Some(BinOp::Ge),
            _ => None,
        })
    }

    fn parse_shift(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_term, |t| match t {
            Token::Shl => Some(BinOp::Shl),
            Token::Shr => Some(BinOp::Shr),
            _ => None,
        })
    }

    fn parse_term(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_factor, |t| match t {
            Token::Plus => Some(BinOp::Add),
            Token::Minus => Some(BinOp::Sub),
            _ => None,
        })
    }

    fn parse_factor(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_unary, |t| match t {
            Token::Star => Some(BinOp::Mul),
            Token::Slash => Some(BinOp::Div),
            Token::Percent => Some(BinOp::Mod),
            _ => None,
        })
    }

    fn parse_unary(&mut self) -> Result<Expr, Error> {
        let op = match self.peek() {
            Token::Minus => UnOp::Neg,
            Token::Bang => UnOp::Not,
            _ => return self.parse_postfix(),
        };
        let start = self.advance().span;
        // `-9223372036854775808` (i64::MIN): the magnitude alone does not fit in i64,
        // so the sign is applied to the literal here (P0-1).
        if op == UnOp::Neg && self.peek() == &Token::Int(1 << 63) {
            let lit = self.advance().span;
            return Ok(Expr {
                kind: ExprKind::Int(i64::MIN),
                span: join(start, lit),
            });
        }
        self.enter()?;
        let rhs = self.parse_unary();
        self.leave();
        let rhs = rhs?;
        let span = join(start, rhs.span);
        Ok(Expr {
            kind: ExprKind::Unary {
                op,
                rhs: Box::new(rhs),
            },
            span,
        })
    }

    /// Comma-separated items up to `close` (trailing comma allowed); consumes `close`.
    fn parse_list_of<T>(
        &mut self,
        close: &Token,
        mut item: impl FnMut(&mut Self) -> Result<T, Error>,
    ) -> Result<Vec<T>, Error> {
        let mut items = Vec::new();
        while self.peek() != close {
            items.push(item(self)?);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(close)?;
        Ok(items)
    }

    fn parse_postfix(&mut self) -> Result<Expr, Error> {
        let mut expr = self.parse_primary()?;
        let mut chain = 0;
        loop {
            let start = expr.span;
            let next = if self.eat(&Token::LParen) {
                let args = self.parse_call_args()?;
                let end = self.prev_span();
                Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(expr),
                        args,
                    },
                    span: join(start, end),
                }
            } else if self.eat(&Token::LBracket) {
                let first = self.parse_expr()?;
                if self.eat(&Token::DotDot) {
                    // `xs[a..b]` is `slice(xs, a, b)`.
                    let end_expr = self.parse_expr()?;
                    let end = self.expect(&Token::RBracket)?;
                    let span = join(start, end);
                    Expr {
                        kind: builtin_call("slice", vec![expr, first, end_expr], span),
                        span,
                    }
                } else {
                    let end = self.expect(&Token::RBracket)?;
                    Expr {
                        kind: ExprKind::Index {
                            target: Box::new(expr),
                            index: Box::new(first),
                        },
                        span: join(start, end),
                    }
                }
            } else if self.eat(&Token::Dot) {
                let (name, name_span) = self.expect_ident()?;
                let (kind, end) = if self.eat(&Token::LParen) {
                    // `Shape.Circle(1.0)` calls the variant constructor stored in the
                    // enum's map (no method sugar). Other `recv.name(a, b)` is
                    // `name(recv, a, b)`; calls on the standard module objects (`nn`,
                    // `gpu`, `train`, `ai`) are redirected to a module-private symbol
                    // so they never collide with each other or with local variables
                    // of the same name.
                    let rest = self.parse_call_args()?;
                    let end = self.prev_span();
                    let is_enum_ctor =
                        matches!(&expr.kind, ExprKind::Ident { name: recv, .. } if self.enums.contains_key(recv));
                    if is_enum_ctor {
                        let index = Expr {
                            kind: ExprKind::Str(name.into()),
                            span: name_span,
                        };
                        let callee = Expr {
                            kind: ExprKind::Index {
                                target: Box::new(expr),
                                index: Box::new(index),
                            },
                            span: start,
                        };
                        (
                            ExprKind::Call {
                                callee: Box::new(callee),
                                args: rest,
                            },
                            end,
                        )
                    } else {
                    let callee_name = match &expr.kind {
                        ExprKind::Ident { name: recv, .. }
                            if matches!(recv.as_str(), "ai" | "train" | "nn" | "gpu" | "regex") =>
                        {
                            format!("__std_{recv}_{name}")
                        }
                        _ => name,
                    };
                    let callee = Expr {
                        kind: ExprKind::Ident {
                            name: callee_name,
                            slot: Cell::new(Slot::UNRESOLVED),
                        },
                        span: name_span,
                    };
                    let mut args = vec![expr];
                    args.extend(rest);
                    (
                        ExprKind::Call {
                            callee: Box::new(callee),
                            args,
                        },
                        end,
                    )
                    }
                } else {
                    // `recv.name` is `recv["name"]`.
                    let index = Expr {
                        kind: ExprKind::Str(name.into()),
                        span: name_span,
                    };
                    (
                        ExprKind::Index {
                            target: Box::new(expr),
                            index: Box::new(index),
                        },
                        name_span,
                    )
                };
                Expr {
                    kind,
                    span: join(start, end),
                }
            } else {
                break;
            };
            expr = next;
            self.enter()?;
            chain += 1;
        }
        self.depth -= chain;
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, Error> {
        let t = self.advance();
        let kind = match t.tok {
            Token::Int(n) => match i64::try_from(n) {
                Ok(n) => ExprKind::Int(n),
                Err(_) => return Err(Error::parse(t.span, "integer literal too large")),
            },
            Token::Float(x) => ExprKind::Float(x),
            Token::Interp(template) => return self.interpolate(&template, t.span),
            Token::Duration(ms) => {
                let ms = i64::try_from(ms).map_err(|_| Error::parse(t.span, "duration too large"))?;
                let amount = Expr {
                    kind: ExprKind::Int(ms),
                    span: t.span,
                };
                builtin_call("@ms", vec![amount], t.span)
            }
            Token::Str(s) => ExprKind::Str(s.into()),
            Token::True => ExprKind::Bool(true),
            Token::False => ExprKind::Bool(false),
            Token::Nil => ExprKind::Nil,
            Token::Ident(name) if self.peek() == &Token::Bang && self.peek_next() == &Token::LParen => {
                let (tokens, site, is_expr) = self.expand_tokens(&name, t.span)?;
                if !is_expr {
                    let msg = format!("macro '{name}' is a statement and cannot be used as a value");
                    return Err(Error::parse(site, msg));
                }
                return self.parse_expansion(tokens, site, Self::parse_expr);
            }
            Token::Ident(name) => ExprKind::Ident {
                name,
                slot: Cell::new(Slot::UNRESOLVED),
            },
            Token::LParen => {
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                return Ok(inner);
            }
            Token::LBracket => ExprKind::List(self.parse_list_of(&Token::RBracket, Self::parse_expr)?),
            Token::LBrace => ExprKind::Map(self.parse_list_of(&Token::RBrace, |p| {
                let key = p.parse_expr()?;
                p.expect(&Token::Colon)?;
                Ok((key, p.parse_expr()?))
            })?),
            Token::Fn => ExprKind::Lambda(self.parse_fn_rest(None, t.span)?.0),
            other => {
                return Err(Error::parse(
                    t.span,
                    format!("expected an expression, got {}", other.describe()),
                ))
            }
        };
        Ok(Expr {
            kind,
            span: join(t.span, self.prev_span()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::tokenize;

    fn parse_src(src: &str) -> Result<Vec<Stmt>, Error> {
        parse(tokenize(src)?)
    }

    #[test]
    fn nesting_limit_is_an_error_not_a_crash() {
        crate::with_big_stack(|| {
            let deep_parens = format!("{}1{}", "(".repeat(100_000), ")".repeat(100_000));
            assert!(parse_src(&deep_parens).unwrap_err().msg.contains("nesting too deep"));
            let long_chain = format!("{}1", "1 + ".repeat(100_000));
            assert!(parse_src(&long_chain).unwrap_err().msg.contains("nesting too deep"));
            let negations = format!("{}1", "-".repeat(100_000));
            assert!(parse_src(&negations).is_err());
            let else_ifs = format!("if true {{}}{}", " else if true {}".repeat(100_000));
            assert!(parse_src(&else_ifs).is_err());
            // Moderate nesting is fine.
            assert!(parse_src(&format!("{}1{}", "(".repeat(50), ")".repeat(50))).is_ok());
        });
    }

    #[test]
    fn i64_min_literal() {
        let stmts = parse_src("-9223372036854775808").unwrap();
        assert!(matches!(
            &stmts[0].kind,
            StmtKind::Expr(Expr { kind: ExprKind::Int(i64::MIN), .. })
        ));
        assert!(parse_src("9223372036854775808").is_err());
    }

    #[test]
    fn assignment_targets_and_spans() {
        assert!(parse_src("xs[0] += 1;").is_ok());
        assert_eq!(parse_src("1 = 2;").unwrap_err().msg, "invalid assignment target");
        let err = parse_src("let x = ;").unwrap_err();
        assert_eq!((err.span.line, err.span.col), (1, 9));
    }
}
