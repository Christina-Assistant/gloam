//! Variable resolution (P1-2).
//!
//! Runs after the type checker and before execution. Every variable reference is
//! annotated with a [`Slot`]: how many environments up the chain it lives, and its
//! index there. Environments are then plain `Vec`s (see `value::Env`), so a lookup
//! is a few pointer hops plus an index instead of hashing the name in every scope.
//!
//! The scopes here mirror exactly the environments the backends create:
//!
//! | construct | environment |
//! | --- | --- |
//! | program (REPL session) | the global environment, kept across runs |
//! | function call | one per call: parameters are slots `0..n`, then the body's declarations |
//! | `if` / `while` block | one per execution, **only if** the block declares something (`ast::declares`) |
//! | `for` loop | one per iteration: the loop variable is slot 0 |
//!
//! Names are resolved lexically, in program order, like the type checker: a function
//! body sees the bindings visible where the function is written. Re-declaring a name
//! in the same scope reuses its slot (the old binding is replaced, as before).

use crate::ast::*;
use crate::builtins;
use crate::error::Error;
use std::collections::HashMap;

#[derive(Default)]
struct Scope {
    names: HashMap<String, u32>,
    next: u32,
}

impl Scope {
    fn declare(&mut self, name: &str) -> u32 {
        if let Some(&index) = self.names.get(name) {
            return index;
        }
        let index = self.next;
        self.next += 1;
        self.names.insert(name.to_string(), index);
        index
    }
}

/// Holds the global scope, so slots stay stable across REPL inputs.
pub struct Resolver {
    globals: Scope,
}

impl Default for Resolver {
    fn default() -> Self {
        Self::new()
    }
}

impl Resolver {
    /// Builtins occupy global slots `0..NATIVES.len()`, in table order.
    pub fn new() -> Self {
        let mut globals = Scope::default();
        for native in builtins::NATIVES {
            globals.declare(native.name);
        }
        Self { globals }
    }

    /// Annotate `stmts` in place (through the `Cell`s in the AST).
    ///
    /// A global slot handed out for a `let` that then fails at runtime simply stays
    /// empty; the type checker's rollback (P0-5) already forbids reading it.
    pub fn resolve_program(&mut self, stmts: &[Stmt]) -> Result<(), Error> {
        let mut pass = Pass {
            scopes: vec![std::mem::take(&mut self.globals)],
        };
        let result = pass.block(stmts);
        self.globals = pass.scopes.swap_remove(0);
        result
    }
}

struct Pass {
    scopes: Vec<Scope>,
}

impl Pass {
    fn current(&mut self) -> &mut Scope {
        self.scopes.last_mut().expect("the global scope is always present")
    }

    fn lookup(&self, name: &str) -> Option<Slot> {
        self.scopes.iter().rev().enumerate().find_map(|(depth, scope)| {
            scope.names.get(name).map(|&index| Slot {
                depth: depth as u32,
                index,
            })
        })
    }

    fn with_scope(&mut self, f: impl FnOnce(&mut Self) -> Result<(), Error>) -> Result<(), Error> {
        self.scopes.push(Scope::default());
        let result = f(self);
        self.scopes.pop();
        result
    }

    /// Statements in the current scope. Functions are hoisted first (P0-4), exactly
    /// like the backends define them on block entry.
    fn block(&mut self, stmts: &[Stmt]) -> Result<(), Error> {
        for stmt in stmts {
            if let StmtKind::Fn(decl) = &stmt.kind {
                let index = self.current().declare(decl.name.as_deref().unwrap_or_default());
                decl.slot.set(index);
            }
        }
        stmts.iter().try_for_each(|s| self.stmt(s))
    }

    fn scoped(&mut self, stmts: &[Stmt]) -> Result<(), Error> {
        if declares(stmts) {
            self.with_scope(|p| p.block(stmts))
        } else {
            self.block(stmts)
        }
    }

    fn function(&mut self, decl: &FnDecl) -> Result<(), Error> {
        self.with_scope(|p| {
            // Parameters are declared in order so a default expression can use
            // earlier parameters (but not later ones).
            for param in &decl.params {
                if let Some(default) = &param.default {
                    p.expr(default)?;
                }
                p.current().declare(&param.name);
            }
            p.block(&decl.body)
        })
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<(), Error> {
        match &stmt.kind {
            StmtKind::Let { name, expr, slot, .. } => {
                // The initializer is resolved first: in `let x = x + 1` the right-hand
                // `x` is the outer one (unless `x` already exists in this scope).
                self.expr(expr)?;
                slot.set(self.current().declare(name));
                Ok(())
            }
            StmtKind::Assign { target, value, .. } => {
                self.expr(target)?;
                self.expr(value)
            }
            StmtKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.expr(cond)?;
                self.scoped(then_branch)?;
                self.scoped(else_branch)
            }
            StmtKind::While { cond, body } => {
                self.expr(cond)?;
                self.scoped(body)
            }
            StmtKind::For { var, iter, body } => {
                match iter {
                    ForIter::Range(start, end) => {
                        self.expr(start)?;
                        self.expr(end)?;
                    }
                    ForIter::Each(collection) => self.expr(collection)?,
                }
                self.with_scope(|p| {
                    let index = p.current().declare(var);
                    debug_assert_eq!(index, 0, "the loop variable must be slot 0");
                    p.block(body)
                })
            }
            StmtKind::Fn(decl) => self.function(decl),
            StmtKind::Try { body, name, handler } => {
                self.scoped(body)?;
                self.with_scope(|p| {
                    p.current().declare(name);
                    p.block(handler)
                })
            }
            StmtKind::ValueMatch { subject, arms, subject_slot } => {
                self.expr(subject)?;
                subject_slot.set(self.current().declare("@subject"));
                for arm in arms {
                    self.with_scope(|p| {
                        let mut bindings = Vec::new();
                        pattern_bindings(&arm.pattern, &mut bindings);
                        for (name, slot) in bindings {
                            slot.set(p.current().declare(name));
                        }
                        p.block(&arm.body)
                    })?;
                }
                Ok(())
            }
            StmtKind::Return(Some(expr)) | StmtKind::Expr(expr) => self.expr(expr),
            StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => Ok(()),
        }
    }

    fn expr(&mut self, expr: &Expr) -> Result<(), Error> {
        match &expr.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) | ExprKind::Nil => Ok(()),
            ExprKind::Ident { name, slot } => match self.lookup(name) {
                Some(found) => {
                    slot.set(found);
                    Ok(())
                }
                // The type checker reports this first; kept as a safety net.
                None => Err(Error::ty(expr.span, format!("undefined variable '{name}'"))),
            },
            ExprKind::List(items) => items.iter().try_for_each(|e| self.expr(e)),
            ExprKind::Map(entries) => entries.iter().try_for_each(|(k, v)| {
                self.expr(k)?;
                self.expr(v)
            }),
            ExprKind::Index { target, index } => {
                self.expr(target)?;
                self.expr(index)
            }
            ExprKind::Unary { rhs, .. } => self.expr(rhs),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.expr(lhs)?;
                self.expr(rhs)
            }
            ExprKind::Call { callee, args } => {
                self.expr(callee)?;
                args.iter().try_for_each(|a| self.expr(a))
            }
            ExprKind::NamedArg { value, .. } => self.expr(value),
            ExprKind::Lambda(decl) => self.function(decl),
        }
    }
}
