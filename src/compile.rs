//! AST -> bytecode for the VM backend (P1-4).
//!
//! The VM keeps the tree-walker's runtime model (slot-addressed environments from
//! `resolve.rs`, the same values, the same cycle collector), so the two backends can
//! be compared program by program. What changes is execution: flat instruction
//! arrays with jumps instead of recursive AST walking, and Gloam calls that push a
//! VM frame instead of recursing on the native stack.
//!
//! Stack discipline: an expression leaves one value. A statement compiled with
//! `want = true` leaves its value (the last statement of a block is the block's
//! value, and a function without `return` returns it, as in the tree-walker);
//! with `want = false` it leaves nothing. `break` / `continue` only occur at
//! statement level, so at a jump the stack holds exactly the enclosing loops' state.

use crate::ast::*;
use crate::error::Span;
use crate::value::Value;
use std::rc::Rc;

#[derive(Debug, Clone, Copy)]
pub enum Op {
    /// Push `consts[i]`.
    Const(u32),
    Nil,
    True,
    False,
    Pop,
    /// `[a, b] -> [a, b, a, b]` (compound index assignment evaluates `xs[i]` once).
    Dup2,
    /// Push a variable; the `u32` names it for the error message.
    Load(Slot, u32),
    /// Pop into an existing variable.
    Store(Slot, u32),
    /// Pop into slot `i` of the current scope.
    Define(u32),
    /// Peek: check against `types[ty]` for `let names[name]: ty` (P0-6).
    CheckLet { ty: u32, name: u32 },
    /// Peek: the value must be usable as a map key.
    CheckKey,
    /// Push a closure of `fns[i]` over the current environment.
    Closure(u32),
    PushScope,
    PopScope,
    Unary(UnOp),
    Binary(BinOp),
    /// Replace the top with `bool(truthy)` (the right operand of `&&` / `||`).
    ToBool,
    /// Pop `n` items -> list.
    List(u32),
    /// Pop `n` key/value pairs -> map.
    Map(u32),
    /// `[container, key] -> [value]`
    Index,
    /// `[container, key, value] -> []`
    StoreIndex,
    Jump(u32),
    /// Pop; jump if falsy.
    JumpIfFalse(u32),
    /// Pop; jump if truthy.
    JumpIfTrue(u32),
    /// Peek: a range bound must be an int.
    ExpectInt,
    /// `[i, end]`: if `i < end`, bump `i` and push the old value; else jump.
    RangeNext(u32),
    /// `[collection] -> [snapshot list, 0]`
    IterInit,
    /// `[items, i]`: if `i < len`, bump `i` and push `items[i]`; else jump.
    IterNext(u32),
    /// `[callee, args...] -> [result]`
    Call(u32),
    /// Like `Call`, with the parameter name (or `None`) of each argument taken
    /// from `chunk.call_specs[spec]` (named arguments).
    CallNamed(u32, u32),
    /// Pop a value; push whether it matches `chunk.patterns[i]`.
    PatternTest(u32),
    /// Pop a subject; push the k-th binding captured by `chunk.patterns[i]`.
    PatternBind(u32, u32),
    Return,
    /// Until `PopTry`, a runtime error resumes at the target with its message pushed.
    PushTry(u32),
    PopTry,
    /// Let the cycle collector run (loop back-edges; calls collect on their own).
    Safepoint,
}

/// Compiled code of one function or one top-level program.
#[derive(Debug, Default)]
pub struct Chunk {
    pub code: Vec<Op>,
    /// Source location of each instruction, for error messages.
    pub spans: Vec<Span>,
    pub consts: Vec<Value>,
    pub names: Vec<Rc<str>>,
    pub types: Vec<Type>,
    pub fns: Vec<Rc<FnDecl>>,
    /// Argument names for each `Op::CallNamed` site (one entry per argument).
    pub call_specs: Vec<Rc<Vec<Option<Rc<str>>>>>,
    /// Patterns of structured `match` arms (for `PatternTest` / `PatternBind`).
    pub patterns: Vec<Rc<Pattern>>,
    /// Top-level chunks only: first instruction of each statement, so a runtime
    /// error can be mapped back to the statement that failed (P0-5).
    pub stmt_starts: Vec<usize>,
}

struct Loop {
    /// Scope depth outside the loop: `break` pops back to it.
    break_depth: usize,
    /// Scope depth at the continue label.
    continue_depth: usize,
    breaks: Vec<usize>,
    continues: Vec<usize>,
}

struct Compiler {
    chunk: Chunk,
    /// Scopes pushed so far in this function.
    depth: usize,
    loops: Vec<Loop>,
}

/// Compile a program (already type-checked and resolved).
pub fn compile_program(stmts: &[Stmt]) -> Chunk {
    let mut c = Compiler::new();
    c.hoist(stmts);
    for (i, stmt) in stmts.iter().enumerate() {
        c.chunk.stmt_starts.push(c.chunk.code.len());
        c.stmt(stmt, i + 1 == stmts.len());
    }
    if stmts.is_empty() {
        c.emit(Op::Nil, Span::default());
    }
    c.emit(Op::Return, Span::default());
    c.chunk
}

/// Compile a function body. Parameters are already in slots `0..n` of the call
/// environment when it starts.
pub fn compile_function(decl: &FnDecl) -> Chunk {
    let mut c = Compiler::new();
    c.block(&decl.body, true);
    c.emit(Op::Return, decl.span);
    c.chunk
}

impl Compiler {
    fn new() -> Self {
        Self {
            chunk: Chunk::default(),
            depth: 0,
            loops: Vec::new(),
        }
    }

    fn emit(&mut self, op: Op, span: Span) -> usize {
        self.chunk.code.push(op);
        self.chunk.spans.push(span);
        self.chunk.code.len() - 1
    }

    fn here(&self) -> u32 {
        self.chunk.code.len() as u32
    }

    /// Point the jump at `at` to the current position.
    fn patch(&mut self, at: usize) {
        let target = self.here();
        match &mut self.chunk.code[at] {
            Op::Jump(t)
            | Op::JumpIfFalse(t)
            | Op::JumpIfTrue(t)
            | Op::RangeNext(t)
            | Op::IterNext(t)
            | Op::PushTry(t) => *t = target,
            other => unreachable!("patching a non-jump instruction {other:?}"),
        }
    }

    fn constant(&mut self, value: Value, span: Span) {
        self.chunk.consts.push(value);
        let i = self.chunk.consts.len() as u32 - 1;
        self.emit(Op::Const(i), span);
    }

    fn name(&mut self, name: &str) -> u32 {
        self.chunk.names.push(name.into());
        self.chunk.names.len() as u32 - 1
    }

    fn function(&mut self, decl: &Rc<FnDecl>, span: Span) {
        self.chunk.fns.push(Rc::clone(decl));
        let i = self.chunk.fns.len() as u32 - 1;
        self.emit(Op::Closure(i), span);
    }

    fn pop_scopes_to(&mut self, depth: usize, span: Span) {
        for _ in depth..self.depth {
            self.emit(Op::PopScope, span);
        }
    }

    /// Define the block's functions up front (P0-4), as the tree-walker does.
    fn hoist(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            if let StmtKind::Fn(decl) = &stmt.kind {
                self.function(decl, stmt.span);
                self.emit(Op::Define(decl.slot.get()), stmt.span);
            }
        }
    }

    fn block(&mut self, stmts: &[Stmt], want: bool) {
        self.hoist(stmts);
        for (i, stmt) in stmts.iter().enumerate() {
            self.stmt(stmt, want && i + 1 == stmts.len());
        }
        if want && stmts.is_empty() {
            self.emit(Op::Nil, Span::default());
        }
    }

    /// A block that gets its own scope only if it declares something (P1-3).
    fn scoped(&mut self, stmts: &[Stmt], want: bool, span: Span) {
        if declares(stmts) {
            self.emit(Op::PushScope, span);
            self.depth += 1;
            self.block(stmts, want);
            self.depth -= 1;
            self.emit(Op::PopScope, span);
        } else {
            self.block(stmts, want);
        }
    }

    /// Loop body in a fresh per-iteration scope, with the pushed value as slot 0.
    /// `top` is where the next iteration starts; returns the exit jumps to patch.
    fn iteration(&mut self, body: &[Stmt], top: u32, span: Span) -> Vec<usize> {
        let outer = self.depth;
        self.emit(Op::PushScope, span);
        self.emit(Op::Define(0), span);
        self.depth += 1;
        self.loops.push(Loop {
            break_depth: outer,
            continue_depth: self.depth,
            breaks: Vec::new(),
            continues: Vec::new(),
        });
        self.block(body, false);
        let lp = self.loops.pop().expect("loop context");
        for at in lp.continues {
            self.patch(at);
        }
        self.depth -= 1;
        self.emit(Op::PopScope, span);
        self.emit(Op::Jump(top), span);
        lp.breaks
    }

    fn stmt(&mut self, stmt: &Stmt, want: bool) {
        let span = stmt.span;
        match &stmt.kind {
            StmtKind::Let { name, ty, expr, slot } => {
                self.expr(expr);
                if let Some(ty) = ty {
                    self.chunk.types.push(ty.clone());
                    let ty = self.chunk.types.len() as u32 - 1;
                    let name = self.name(name);
                    self.emit(Op::CheckLet { ty, name }, expr.span);
                }
                self.emit(Op::Define(slot.get()), span);
            }
            StmtKind::Assign { target, op, value } => self.assign(target, *op, value),
            StmtKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.expr(cond);
                let to_else = self.emit(Op::JumpIfFalse(0), span);
                self.scoped(then_branch, want, span);
                let to_end = self.emit(Op::Jump(0), span);
                self.patch(to_else);
                self.scoped(else_branch, want, span);
                self.patch(to_end);
                return; // the branches already produced the value
            }
            StmtKind::While { cond, body } => {
                let top = self.here();
                self.emit(Op::Safepoint, span);
                self.expr(cond);
                let exit = self.emit(Op::JumpIfFalse(0), span);
                let outer = self.depth;
                let own_scope = declares(body);
                if own_scope {
                    self.emit(Op::PushScope, span);
                    self.depth += 1;
                }
                self.loops.push(Loop {
                    break_depth: outer,
                    continue_depth: self.depth,
                    breaks: Vec::new(),
                    continues: Vec::new(),
                });
                self.block(body, false);
                let lp = self.loops.pop().expect("loop context");
                for at in lp.continues {
                    self.patch(at);
                }
                if own_scope {
                    self.depth -= 1;
                    self.emit(Op::PopScope, span);
                }
                self.emit(Op::Jump(top), span);
                self.patch(exit);
                for at in lp.breaks {
                    self.patch(at);
                }
            }
            StmtKind::For { iter, body, .. } => {
                let next = match iter {
                    ForIter::Range(start, end) => {
                        self.expr(start);
                        self.emit(Op::ExpectInt, start.span);
                        self.expr(end);
                        self.emit(Op::ExpectInt, end.span);
                        Op::RangeNext(0)
                    }
                    ForIter::Each(collection) => {
                        self.expr(collection);
                        self.emit(Op::IterInit, collection.span);
                        Op::IterNext(0)
                    }
                };
                let outer = self.depth;
                // Without closures in the body nothing can capture the per-iteration
                // scope, so one environment is pushed once and reused (the loop
                // variable is redefined in slot 0 every iteration).
                let reuse = !block_has_closure(body);
                if reuse {
                    self.emit(Op::PushScope, span);
                    self.depth += 1;
                }
                let top = self.here();
                self.emit(Op::Safepoint, span);
                let exit = self.emit(next, span);
                let breaks;
                if reuse {
                    self.emit(Op::Define(0), span);
                    self.loops.push(Loop {
                        break_depth: outer,
                        continue_depth: self.depth,
                        breaks: Vec::new(),
                        continues: Vec::new(),
                    });
                    self.block(body, false);
                    let lp = self.loops.pop().expect("loop context");
                    for at in lp.continues {
                        self.patch(at);
                    }
                    self.emit(Op::Jump(top), span);
                    // Only the exhausted path reaches the scope pop; `break`
                    // already popped the scope itself (pop_scopes_to).
                    self.patch(exit);
                    self.depth -= 1;
                    self.emit(Op::PopScope, span);
                    breaks = lp.breaks;
                } else {
                    breaks = self.iteration(body, top, span);
                    self.patch(exit);
                }
                for at in breaks {
                    self.patch(at);
                }
                // drop the loop state
                self.emit(Op::Pop, span);
                self.emit(Op::Pop, span);
            }
            StmtKind::Fn(_) => {} // hoisted
            StmtKind::Return(expr) => {
                match expr {
                    Some(e) => self.expr(e),
                    None => {
                        self.emit(Op::Nil, span);
                    }
                }
                self.emit(Op::Return, span);
            }
            StmtKind::Break | StmtKind::Continue => {
                let is_break = matches!(stmt.kind, StmtKind::Break);
                let lp = self.loops.last().expect("checker rejects break/continue outside loops");
                let depth = if is_break { lp.break_depth } else { lp.continue_depth };
                self.pop_scopes_to(depth, span);
                let at = self.emit(Op::Jump(0), span);
                let lp = self.loops.last_mut().expect("loop context");
                if is_break {
                    lp.breaks.push(at);
                } else {
                    lp.continues.push(at);
                }
            }
            StmtKind::Try { body, handler, .. } => {
                let to_handler = self.emit(Op::PushTry(0), span);
                self.scoped(body, want, span);
                self.emit(Op::PopTry, span);
                let to_end = self.emit(Op::Jump(0), span);
                self.patch(to_handler);
                // The message is on the stack and becomes slot 0 of the handler.
                self.emit(Op::PushScope, span);
                self.emit(Op::Define(0), span);
                self.depth += 1;
                self.block(handler, want);
                self.depth -= 1;
                self.emit(Op::PopScope, span);
                self.patch(to_end);
                return;
            }
            StmtKind::ValueMatch { subject, arms, subject_slot } => {
                self.expr(subject);
                let slot = subject_slot.get();
                let name = self.name("@subject");
                self.emit(Op::Define(slot), span);
                let mut end_jumps = Vec::new();
                for arm in arms {
                    self.chunk.patterns.push(Rc::new(arm.pattern.clone()));
                    let pi = self.chunk.patterns.len() as u32 - 1;
                    self.emit(Op::Load(Slot { depth: 0, index: slot }, name), span);
                    self.emit(Op::PatternTest(pi), arm.pattern.span);
                    let to_next = self.emit(Op::JumpIfFalse(0), span);
                    self.emit(Op::PushScope, span);
                    self.depth += 1;
                    let mut bindings = Vec::new();
                    pattern_bindings(&arm.pattern, &mut bindings);
                    for (k, (_, var_slot)) in bindings.into_iter().enumerate() {
                        // The arm scope is a child of the scope holding the subject.
                        self.emit(Op::Load(Slot { depth: 1, index: slot }, name), arm.pattern.span);
                        self.emit(Op::PatternBind(pi, k as u32), arm.pattern.span);
                        self.emit(Op::Define(var_slot.get()), arm.pattern.span);
                    }
                    self.block(&arm.body, want);
                    self.depth -= 1;
                    self.emit(Op::PopScope, span);
                    end_jumps.push(self.emit(Op::Jump(0), span));
                    self.patch(to_next);
                }
                if want {
                    self.emit(Op::Nil, span);
                }
                for at in end_jumps {
                    self.patch(at);
                }
                return;
            }
            StmtKind::Expr(expr) => {
                self.expr(expr);
                if !want {
                    self.emit(Op::Pop, span);
                }
                return;
            }
        }
        // Every statement other than `if` and expressions evaluates to nil.
        if want {
            self.emit(Op::Nil, span);
        }
    }

    fn assign(&mut self, target: &Expr, op: Option<BinOp>, value: &Expr) {
        let span = target.span;
        match &target.kind {
            ExprKind::Ident { name, slot } => {
                let slot = slot.get();
                let name = self.name(name);
                if let Some(op) = op {
                    self.emit(Op::Load(slot, name), span);
                    self.expr(value);
                    self.emit(Op::Binary(op), span);
                } else {
                    self.expr(value);
                }
                self.emit(Op::Store(slot, name), span);
            }
            ExprKind::Index { target: base, index } => {
                self.expr(base);
                self.expr(index);
                if let Some(op) = op {
                    self.emit(Op::Dup2, span);
                    self.emit(Op::Index, span);
                    self.expr(value);
                    self.emit(Op::Binary(op), span);
                } else {
                    self.expr(value);
                }
                self.emit(Op::StoreIndex, span);
            }
            _ => unreachable!("the parser only allows identifiers and index expressions"),
        }
    }

    fn expr(&mut self, expr: &Expr) {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Int(n) => self.constant(Value::Int(*n), span),
            ExprKind::Float(x) => self.constant(Value::Float(*x), span),
            ExprKind::Str(s) => self.constant(Value::Str(Rc::clone(s)), span),
            ExprKind::Bool(b) => {
                self.emit(if *b { Op::True } else { Op::False }, span);
            }
            ExprKind::Nil => {
                self.emit(Op::Nil, span);
            }
            ExprKind::Ident { name, slot } => {
                let name = self.name(name);
                self.emit(Op::Load(slot.get(), name), span);
            }
            ExprKind::List(items) => {
                items.iter().for_each(|e| self.expr(e));
                self.emit(Op::List(items.len() as u32), span);
            }
            ExprKind::Map(entries) => {
                for (k, v) in entries {
                    self.expr(k);
                    self.emit(Op::CheckKey, k.span);
                    self.expr(v);
                }
                self.emit(Op::Map(entries.len() as u32), span);
            }
            ExprKind::Index { target, index } => {
                self.expr(target);
                self.expr(index);
                self.emit(Op::Index, span);
            }
            ExprKind::Lambda(decl) => self.function(decl, span),
            ExprKind::Unary { op, rhs } => {
                self.expr(rhs);
                self.emit(Op::Unary(*op), span);
            }
            ExprKind::Binary { op: op @ (BinOp::And | BinOp::Or), lhs, rhs } => {
                // a && b  ==>  a; JumpIfFalse short; b; ToBool; Jump end; short: false; end:
                self.expr(lhs);
                let short = if *op == BinOp::And {
                    self.emit(Op::JumpIfFalse(0), span)
                } else {
                    self.emit(Op::JumpIfTrue(0), span)
                };
                self.expr(rhs);
                self.emit(Op::ToBool, span);
                let end = self.emit(Op::Jump(0), span);
                self.patch(short);
                self.emit(if *op == BinOp::And { Op::False } else { Op::True }, span);
                self.patch(end);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                self.expr(lhs);
                self.expr(rhs);
                self.emit(Op::Binary(*op), span);
            }
            ExprKind::Call { callee, args } => {
                self.expr(callee);
                let mut names: Vec<Option<Rc<str>>> = Vec::with_capacity(args.len());
                let mut has_named = false;
                for arg in args {
                    match &arg.kind {
                        ExprKind::NamedArg { name, value } => {
                            has_named = true;
                            names.push(Some(name.as_str().into()));
                            self.expr(value);
                        }
                        _ => {
                            names.push(None);
                            self.expr(arg);
                        }
                    }
                }
                if has_named {
                    self.chunk.call_specs.push(Rc::new(names));
                    let spec = self.chunk.call_specs.len() as u32 - 1;
                    self.emit(Op::CallNamed(args.len() as u32, spec), span);
                } else {
                    self.emit(Op::Call(args.len() as u32), span);
                }
            }
            ExprKind::NamedArg { value, .. } => self.expr(value),
        }
    }
}
