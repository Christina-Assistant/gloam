//! Bytecode virtual machine (P1-4): runs the output of `compile.rs`.
//!
//! Same values, environments and collector as the tree-walker, and the same
//! semantic helpers (`interp::binary`, `interp::check_args`, ...), so both backends
//! give identical results and error messages; the tests run every program on both.
//!
//! Differences that matter:
//! - dispatch is a loop over a flat `Vec<Op>` instead of recursion over the AST;
//! - a Gloam call pushes a [`Frame`] instead of recursing natively, so deep
//!   recursion costs heap, not native stack. `MAX_CALL_DEPTH` still applies, to give
//!   both backends the same limit;
//! - function bodies are compiled on their first call and cached in the `FnDecl`.

use crate::ast::{BinOp, FnDecl, Stmt};
use crate::compile::{compile_function, compile_program, Chunk, Op};
use crate::error::{Error, Span};
use crate::gc;
use crate::interp::{self, MAX_CALL_DEPTH};
use crate::value::{Env, EnvRef, Key, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

struct Frame {
    chunk: Rc<Chunk>,
    /// Next instruction.
    ip: usize,
    /// Innermost scope; `PushScope` / `PopScope` move it.
    env: EnvRef,
    /// Stack height when the frame was entered (the callee and its arguments are
    /// already gone): `Return` truncates back to it.
    base: usize,
    /// The function and call site, for the return-type check. `None` for the script.
    call: Option<(Rc<FnDecl>, Span)>,
    /// For closure-free calls: a handle to the call scope, reused via `Env::recycle`.
    pool_env: Option<EnvRef>,
}

/// Where to resume if an error is raised inside a `try` block.
struct Handler {
    /// Suspended frames at the `try`, which identifies its frame.
    frames: usize,
    stack: usize,
    env: EnvRef,
    target: usize,
}

struct Vm {
    handlers: Vec<Handler>,
    stack: Vec<Value>,
    /// Suspended callers; the script frame is at the bottom.
    frames: Vec<Frame>,
    /// The running frame.
    frame: Frame,
}

fn rt(span: Span, msg: impl Into<String>) -> Error {
    Error::runtime(span, msg)
}

/// Run top-level statements (type-checked and resolved) in `env`. Like
/// `interp::exec_program`, an error comes with the index of the top-level
/// statement that was running, for the REPL's rollback (P0-5).
pub fn run_program(stmts: &[Stmt], env: &EnvRef) -> Result<Value, (usize, Error)> {
    let chunk = Rc::new(compile_program(stmts));
    let mut vm = Vm {
        handlers: Vec::new(),
        stack: Vec::with_capacity(256),
        frames: Vec::new(),
        frame: Frame {
            chunk: Rc::clone(&chunk),
            ip: 0,
            env: Rc::clone(env),
            base: 0,
            call: None,
            pool_env: None,
        },
    };
    vm.run().map_err(|mut err| {
        // Every frame but the script's is an active call; innermost first.
        let active = std::iter::once(&vm.frame).chain(vm.frames.iter().rev());
        for (decl, call_span) in active.filter_map(|f| f.call.as_ref()) {
            err.push_frame(decl.name.as_deref(), *call_span);
        }
        // The script frame's ip is just past the failing instruction (or, if the
        // error happened inside a call, past the `Call`).
        let script = vm.frames.first().unwrap_or(&vm.frame);
        let op = script.ip.saturating_sub(1);
        let stmt = chunk.stmt_starts.partition_point(|&s| s <= op).saturating_sub(1);
        (stmt, err)
    })
}

impl Vm {
    fn pop(&mut self) -> Value {
        self.stack.pop().expect("compiler keeps the stack balanced")
    }

    fn peek(&self) -> &Value {
        self.stack.last().expect("compiler keeps the stack balanced")
    }

    fn run(&mut self) -> Result<Value, Error> {
        loop {
            match self.execute() {
                Ok(value) => return Ok(value),
                Err(error) => self.unwind(error)?,
            }
        }
    }

    /// Resume at the innermost `catch`; without one the error ends the run.
    fn unwind(&mut self, error: Error) -> Result<(), Error> {
        let Some(handler) = self.handlers.pop() else { return Err(error) };
        while self.frames.len() > handler.frames {
            self.frame = self.frames.pop().expect("counted by the loop condition");
        }
        self.stack.truncate(handler.stack);
        self.frame.env = handler.env;
        self.frame.ip = handler.target;
        self.stack.push(Value::Str(error.msg.into()));
        Ok(())
    }

    fn execute(&mut self) -> Result<Value, Error> {
        loop {
            let ip = self.frame.ip;
            let op = self.frame.chunk.code[ip];
            let span = self.frame.chunk.spans[ip];
            self.frame.ip = ip + 1;
            match op {
                Op::Const(i) => {
                    let v = self.frame.chunk.consts[i as usize].clone();
                    self.stack.push(v);
                }
                Op::Nil => self.stack.push(Value::Nil),
                Op::True => self.stack.push(Value::Bool(true)),
                Op::False => self.stack.push(Value::Bool(false)),
                Op::Pop => {
                    self.pop();
                }
                Op::Dup2 => {
                    let n = self.stack.len();
                    let (a, b) = (self.stack[n - 2].clone(), self.stack[n - 1].clone());
                    self.stack.push(a);
                    self.stack.push(b);
                }
                Op::Load(slot, name) => {
                    let found = self.frame.env.borrow().get(slot);
                    match found {
                        Some(v) => self.stack.push(v),
                        None => return Err(self.undefined(name, span)),
                    }
                }
                Op::Store(slot, name) => {
                    let v = self.pop();
                    // The old value is dropped after the borrow is released.
                    let old = self.frame.env.borrow_mut().assign(slot, v);
                    if old.is_none() {
                        return Err(self.undefined(name, span));
                    }
                }
                Op::Define(i) => {
                    let v = self.pop();
                    self.frame.env.borrow_mut().define(i, v);
                }
                Op::CheckLet { ty, name } => {
                    let chunk = &self.frame.chunk;
                    interp::check_let(&chunk.names[name as usize], &chunk.types[ty as usize], self.peek(), span)?;
                }
                Op::CheckKey => {
                    Key::from_value(self.peek()).map_err(|msg| rt(span, msg))?;
                }
                Op::Closure(i) => {
                    let decl = Rc::clone(&self.frame.chunk.fns[i as usize]);
                    let closure = Value::new_closure(decl, Rc::clone(&self.frame.env));
                    self.stack.push(closure);
                }
                Op::PushScope => {
                    let scope = Env::new(Some(Rc::clone(&self.frame.env)));
                    self.frame.env = scope;
                }
                Op::PopScope => {
                    let parent = self.frame.env.borrow().parent.clone();
                    self.frame.env = parent.expect("PopScope matches a PushScope");
                }
                Op::Unary(op) => {
                    let v = self.pop();
                    self.stack.push(interp::unary(op, v, span)?);
                }
                Op::Binary(op) => {
                    let r = self.pop();
                    let l = self.pop();
                    // Inline the common scalar cases; `interp::binary` handles the
                    // rest (tensors, strings, checked division, error messages).
                    let out = match (op, l, r) {
                        (BinOp::Add, Value::Int(a), Value::Int(b)) => match a.checked_add(b) {
                            Some(v) => Value::Int(v),
                            None => return Err(rt(span, "integer overflow")),
                        },
                        (BinOp::Sub, Value::Int(a), Value::Int(b)) => match a.checked_sub(b) {
                            Some(v) => Value::Int(v),
                            None => return Err(rt(span, "integer overflow")),
                        },
                        (BinOp::Mul, Value::Int(a), Value::Int(b)) => match a.checked_mul(b) {
                            Some(v) => Value::Int(v),
                            None => return Err(rt(span, "integer overflow")),
                        },
                        (BinOp::Lt, Value::Int(a), Value::Int(b)) => Value::Bool(a < b),
                        (BinOp::Le, Value::Int(a), Value::Int(b)) => Value::Bool(a <= b),
                        (BinOp::Gt, Value::Int(a), Value::Int(b)) => Value::Bool(a > b),
                        (BinOp::Ge, Value::Int(a), Value::Int(b)) => Value::Bool(a >= b),
                        (BinOp::Add, Value::Float(a), Value::Float(b)) => Value::Float(a + b),
                        (BinOp::Sub, Value::Float(a), Value::Float(b)) => Value::Float(a - b),
                        (BinOp::Mul, Value::Float(a), Value::Float(b)) => Value::Float(a * b),
                        (BinOp::Div, Value::Float(a), Value::Float(b)) if b != 0.0 => Value::Float(a / b),
                        (op, l, r) => interp::binary(op, l, r, span)?,
                    };
                    self.stack.push(out);
                }
                Op::ToBool => {
                    let b = self.pop().is_truthy();
                    self.stack.push(Value::Bool(b));
                }
                Op::List(n) => {
                    let items = self.stack.split_off(self.stack.len() - n as usize);
                    self.stack.push(Value::new_list(items));
                }
                Op::Map(n) => {
                    let flat = self.stack.split_off(self.stack.len() - 2 * n as usize);
                    let mut map = BTreeMap::new();
                    let mut it = flat.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        // CheckKey already validated the key.
                        let key = Key::from_value(&k).map_err(|msg| rt(span, msg))?;
                        map.insert(key, v);
                    }
                    self.stack.push(Value::new_map(map));
                }
                Op::Index => {
                    let key = self.pop();
                    let container = self.pop();
                    self.stack.push(interp::index_value(&container, &key, span)?);
                }
                Op::StoreIndex => {
                    let v = self.pop();
                    let key = self.pop();
                    let container = self.pop();
                    interp::store(&container, key, v, span)?;
                }
                Op::Jump(t) => self.frame.ip = t as usize,
                Op::JumpIfFalse(t) => {
                    if !self.pop().is_truthy() {
                        self.frame.ip = t as usize;
                    }
                }
                Op::JumpIfTrue(t) => {
                    if self.pop().is_truthy() {
                        self.frame.ip = t as usize;
                    }
                }
                Op::ExpectInt => {
                    interp::range_bound(self.peek(), span)?;
                }
                Op::RangeNext(t) => {
                    let n = self.stack.len();
                    let (Value::Int(i), Value::Int(end)) = (&self.stack[n - 2], &self.stack[n - 1]) else {
                        unreachable!("ExpectInt checked the range bounds");
                    };
                    let (i, end) = (*i, *end);
                    if i < end {
                        self.stack[n - 2] = Value::Int(i + 1); // i < end, so no overflow
                        self.stack.push(Value::Int(i));
                    } else {
                        self.frame.ip = t as usize;
                    }
                }
                Op::IterInit => {
                    let collection = self.pop();
                    let items = interp::iter_items(&collection, span)?;
                    // Internal snapshot, never visible to Gloam code: not registered
                    // with the collector, so its elements just count as rooted (like
                    // the tree-walker's Rust `Vec`).
                    self.stack.push(Value::List(Rc::new(RefCell::new(items))));
                    self.stack.push(Value::Int(0));
                }
                Op::IterNext(t) => {
                    let n = self.stack.len();
                    let (Value::List(items), Value::Int(i)) = (&self.stack[n - 2], &self.stack[n - 1]) else {
                        unreachable!("IterInit pushed the iteration state");
                    };
                    let i = *i;
                    let next = items.borrow().get(i as usize).cloned();
                    match next {
                        Some(item) => {
                            self.stack[n - 1] = Value::Int(i + 1);
                            self.stack.push(item);
                        }
                        None => self.frame.ip = t as usize,
                    }
                }
                Op::Call(argc) => self.call(argc as usize, span, None)?,
                Op::CallNamed(argc, spec) => {
                    let names = Rc::clone(&self.frame.chunk.call_specs[spec as usize]);
                    self.call(argc as usize, span, Some(&names))?;
                }
                Op::PatternTest(i) => {
                    let value = self.pop();
                    let pattern = Rc::clone(&self.frame.chunk.patterns[i as usize]);
                    let ok = crate::match_value::capture(&pattern, &value).is_some();
                    self.stack.push(Value::Bool(ok));
                }
                Op::PatternBind(i, k) => {
                    let value = self.pop();
                    let pattern = Rc::clone(&self.frame.chunk.patterns[i as usize]);
                    let bound = crate::match_value::capture(&pattern, &value)
                        .and_then(|values| values.get(k as usize).cloned())
                        .ok_or_else(|| rt(span, "internal error: missing pattern binding"))?;
                    self.stack.push(bound);
                }
                Op::PushTry(target) => self.handlers.push(Handler {
                    frames: self.frames.len(),
                    stack: self.stack.len(),
                    env: Rc::clone(&self.frame.env),
                    target: target as usize,
                }),
                Op::PopTry => {
                    self.handlers.pop();
                }
                Op::Return => {
                    // `return` inside `try` leaves the handler behind; drop it.
                    while self.handlers.last().is_some_and(|h| h.frames >= self.frames.len()) {
                        self.handlers.pop();
                    }
                    let value = self.pop();
                    let Some((decl, call_span)) = self.frame.call.take() else {
                        return Ok(value); // end of the script
                    };
                    self.stack.truncate(self.frame.base);
                    let old = std::mem::replace(
                        &mut self.frame,
                        self.frames.pop().expect("a function frame has a caller"),
                    );
                    // Drop the frame's scope chain first, then recycle the call scope.
                    let Frame { env: old_env, pool_env, .. } = old;
                    drop(old_env);
                    if let Some(call_env) = pool_env {
                        Env::recycle(call_env);
                    }
                    let value = if decl.ret_ty.is_none() {
                        value
                    } else {
                        interp::check_return(&decl, value, call_span)?
                    };
                    self.stack.push(value);
                }
                Op::Safepoint => gc::maybe_collect(),
            }
        }
    }

    fn undefined(&self, name: u32, span: Span) -> Error {
        let name = &self.frame.chunk.names[name as usize];
        rt(span, format!("undefined variable '{name}'"))
    }

    /// `[callee, args...]`: natives run right away; closures get a new frame.
    fn call(
        &mut self,
        argc: usize,
        span: Span,
        arg_names: Option<&[Option<Rc<str>>]>,
    ) -> Result<(), Error> {
        let base = self.stack.len() - argc;
        // Move the callee out instead of cloning it; the slot becomes `Nil` and is
        // discarded together with the arguments.
        let callee = std::mem::replace(&mut self.stack[base - 1], Value::Nil);
        match callee {
            Value::Native(native) => {
                if arg_names.is_some_and(|names| names.iter().any(|n| n.is_some())) {
                    return Err(rt(span, format!("{}() does not accept named arguments", native.name)));
                }
                // Natives read the arguments straight off the stack: no Vec per call.
                let result = (native.f)(&self.stack[base..]).map_err(|msg| rt(span, msg))?;
                self.stack.truncate(base - 1);
                self.stack.push(result);
                return Ok(());
            }
            Value::Func(closure) => {
                let decl = Rc::clone(&closure.decl);
                let has_named = arg_names.is_some_and(|names| names.iter().any(|n| n.is_some()));
                let all_required = decl.params.iter().all(|p| p.default.is_none());
                // Fast path: positional call of a function without defaults. Validate
                // on the stack, then build parameter slots directly (no argument Vec,
                // no binding-map Vec).
                if !has_named && all_required {
                    let n = decl.params.len();
                    if argc != n {
                        return Err(rt(span, format!("expected {n} arguments, got {argc}")));
                    }
                    for (i, param) in decl.params.iter().enumerate() {
                        if let Some(ty) = &param.ty {
                            let arg = &self.stack[base + i];
                            if !arg.conforms(ty) {
                                return Err(rt(
                                    span,
                                    format!("argument {} expects {ty}, got {}", i + 1, arg.type_name()),
                                ));
                            }
                        }
                    }
                    if self.frames.len() >= MAX_CALL_DEPTH {
                        return Err(interp::depth_exceeded(span));
                    }
                    gc::maybe_collect();
                    let parent = Rc::clone(&closure.env);
                    let poolable = !decl.body_has_closure();
                    let env = if poolable {
                        let env = Env::new_call_pooled(parent, n);
                        {
                            let mut scope = env.borrow_mut();
                            for (i, slot) in scope.slots.iter_mut().enumerate() {
                                *slot = Some(self.stack[base + i].clone());
                            }
                        }
                        env
                    } else {
                        let mut slots: Vec<Option<Value>> = Vec::with_capacity(n);
                        for i in 0..n {
                            slots.push(Some(self.stack[base + i].clone()));
                        }
                        Env::new_with_slots(Some(parent), slots)
                    };
                    let pool_env = if poolable { Some(Rc::clone(&env)) } else { None };
                    let chunk = Rc::clone(decl.code.get_or_init(|| Rc::new(compile_function(&decl))));
                    let frame = Frame {
                        chunk,
                        ip: 0,
                        env,
                        base: base - 1,
                        call: Some((decl, span)),
                        pool_env,
                    };
                    // Drop the callee and its arguments from the stack.
                    self.stack.truncate(base - 1);
                    self.frames.push(std::mem::replace(&mut self.frame, frame));
                    return Ok(());
                }
                // General path: named arguments and/or defaults.
                let args = self.stack.split_off(base);
                self.stack.pop();
                let names: Vec<Option<&str>> = match arg_names {
                    Some(list) => list.iter().map(|name| name.as_deref()).collect(),
                    None => Vec::new(),
                };
                // Same order of checks as `interp::call_closure`.
                let bound = interp::validate_call(&decl, &args, &names, span)?;
                if self.frames.len() >= MAX_CALL_DEPTH {
                    return Err(interp::depth_exceeded(span));
                }
                gc::maybe_collect();
                let env = Env::new(Some(Rc::clone(&closure.env)));
                interp::bind_call(&decl, &args, &bound, &env, span)?;
                let chunk = Rc::clone(decl.code.get_or_init(|| Rc::new(compile_function(&decl))));
                let frame = Frame {
                    chunk,
                    ip: 0,
                    env,
                    base: self.stack.len(),
                    call: Some((decl, span)),
                    pool_env: None,
                };
                self.frames.push(std::mem::replace(&mut self.frame, frame));
                Ok(())
            }
            other => Err(rt(
                span,
                format!("cannot call a value of type {}", other.type_name()),
            )),
        }
    }
}
