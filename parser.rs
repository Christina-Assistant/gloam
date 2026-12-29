//! Recursive-descent parser.
//!
//! Precedence, loosest first: `||`, `&&`, `== !=`, `< <= > >=`, `+ -`, `* / %`,
//! unary `- !`, postfix call `f(x)` / index `xs[i]` / method call `x.f(y)`.
//!
//! Sugar, rewritten here so that the checker and both backends never see it:
//! `x.f(y)` is `f(x, y)`, and `fn(..) => e` is `fn(..) { return e; }`.
//! `x.name` is `x["name"]`. `struct S` becomes a function `S(fields..)` returning a
//! map, and `enum E` becomes `let E = {"A": "E.A", ..}`.

use crate::ast::*;
use crate::error::{Error, Span};
use crate::lexer::{Tok, Token};
use std::cell::{Cell, OnceCell};
use std::rc::Rc;

/// Deepest allowed nesting of expressions, blocks and types, counting operator chains
/// (`1 + 1 + ...` builds a deep tree too). Keeps the parser, the type checker and the
/// evaluator from overflowing the native stack on hostile input (P0-2).
pub const MAX_NESTING: usize = 256;

pub fn parse(tokens: Vec<Tok>) -> Result<Vec<Stmt>, Error> {
    Parser::new(tokens).parse_program()
}

pub struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
    depth: usize,
}

/// Span from the start of `a` to the end of `b` (only when both are on one line).
fn join(a: Span, b: Span) -> Span {
    if a.line == b.line && b.col + b.len >= a.col {
        Span::new(a.line, a.col, b.col + b.len - a.col)
    } else {
        a
    }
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
                "bool" => Ok(Type::Bool),
                "str" => Ok(Type::Str),
                "any" => Ok(Type::Any),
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
            stmts.push(match self.peek() {
                Token::Struct => self.parse_struct()?,
                Token::Enum => self.parse_enum()?,
                _ => self.parse_stmt()?,
            });
        }
        Ok(stmts)
    }

    fn expect_type_name(&mut self) -> Result<String, Error> {
        let (name, span) = self.expect_ident()?;
        if matches!(name.as_str(), "int" | "float" | "bool" | "str" | "any") {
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
            params.push(Param { name: field, ty, span });
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RBrace)?;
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
            is_ctor: true,
        };
        Ok(Stmt {
            kind: StmtKind::Fn(Rc::new(decl)),
            span: start,
        })
    }

    /// `enum Name { A, B, .. }`
    fn parse_enum(&mut self) -> Result<Stmt, Error> {
        let start = self.advance().span;
        let name = self.expect_type_name()?;
        self.expect(&Token::LBrace)?;
        let mut seen: Vec<String> = Vec::new();
        let mut entries: Vec<(Expr, Expr)> = Vec::new();
        while self.peek() != &Token::RBrace {
            let (variant, span) = self.expect_ident()?;
            if seen.contains(&variant) {
                return Err(Error::parse(span, format!("duplicate variant '{variant}'")));
            }
            let key = Expr {
                kind: ExprKind::Str(variant.as_str().into()),
                span,
            };
            let value = Expr {
                kind: ExprKind::Str(format!("{name}.{variant}").into()),
                span,
            };
            entries.push((key, value));
            seen.push(variant);
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RBrace)?;
        if entries.is_empty() {
            return Err(Error::parse(start, format!("enum '{name}' needs at least one variant")));
        }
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

    /// `(a: int, b, c: [str])`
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
            params.push(Param { name, ty, span });
            if !self.eat(&Token::Comma) {
                break;
            }
        }
        self.expect(&Token::RParen)?;
        Ok(params)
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
        let r = self.parse_or();
        self.leave();
        r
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
        self.binary_level(Self::parse_equality, |t| (t == &Token::AndAnd).then_some(BinOp::And))
    }

    fn parse_equality(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_comparison, |t| match t {
            Token::EqEq => Some(BinOp::Eq),
            Token::BangEq => Some(BinOp::Ne),
            _ => None,
        })
    }

    fn parse_comparison(&mut self) -> Result<Expr, Error> {
        self.binary_level(Self::parse_term, |t| match t {
            Token::Lt => Some(BinOp::Lt),
            Token::LtEq => Some(BinOp::Le),
            Token::Gt => Some(BinOp::Gt),
            Token::GtEq => Some(BinOp::Ge),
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
            let kind = if self.eat(&Token::LParen) {
                let args = self.parse_list_of(&Token::RParen, Self::parse_expr)?;
                ExprKind::Call {
                    callee: Box::new(expr),
                    args,
                }
            } else if self.eat(&Token::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&Token::RBracket)?;
                ExprKind::Index {
                    target: Box::new(expr),
                    index: Box::new(index),
                }
            } else if self.eat(&Token::Dot) {
                let (name, name_span) = self.expect_ident()?;
                if self.eat(&Token::LParen) {
                    // `recv.name(a, b)` is `name(recv, a, b)`.
                    let rest = self.parse_list_of(&Token::RParen, Self::parse_expr)?;
                    let callee = Expr {
                        kind: ExprKind::Ident {
                            name,
                            slot: Cell::new(Slot::UNRESOLVED),
                        },
                        span: name_span,
                    };
                    let mut args = vec![expr];
                    args.extend(rest);
                    ExprKind::Call {
                        callee: Box::new(callee),
                        args,
                    }
                } else {
                    // `recv.name` is `recv["name"]`.
                    let index = Expr {
                        kind: ExprKind::Str(name.into()),
                        span: name_span,
                    };
                    ExprKind::Index {
                        target: Box::new(expr),
                        index: Box::new(index),
                    }
                }
            } else {
                break;
            };
            expr = Expr {
                kind,
                span: join(start, self.prev_span()),
            };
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
            Token::Str(s) => ExprKind::Str(s.into()),
            Token::True => ExprKind::Bool(true),
            Token::False => ExprKind::Bool(false),
            Token::Nil => ExprKind::Nil,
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
