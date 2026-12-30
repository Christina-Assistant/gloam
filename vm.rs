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

use crate::ast::{FnDecl, Stmt};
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
                    self.stack.push(interp::binary(op, l, r, span)?);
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
                Op::Call(argc) => self.call(argc as usize, span)?,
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
                    self.frame = self.frames.pop().expect("a function frame has a caller");
                    let value = interp::check_return(&decl, value, call_span)?;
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
    fn call(&mut self, argc: usize, span: Span) -> Result<(), Error> {
        let args = self.stack.split_off(self.stack.len() - argc);
        let callee = self.pop();
        let closure = match callee {
            Value::Native(native) => {
                let result = (native.f)(&args).map_err(|msg| rt(span, msg))?;
                self.stack.push(result);
                return Ok(());
            }
            Value::Func(closure) => closure,
            other => {
                return Err(rt(
                    span,
                    format!("cannot call a value of type {}", other.type_name()),
                ))
            }
        };

        // Same order of checks as `interp::call_closure`.
        let decl = Rc::clone(&closure.decl);
        interp::check_args(&decl, &args, span)?;
        // Every frame except the script's is an active Gloam call, so `frames.len()`
        // (suspended frames, script included) is the current call depth.
        if self.frames.len() >= MAX_CALL_DEPTH {
            return Err(interp::depth_exceeded(span));
        }
        gc::maybe_collect();

        let env = Env::new(Some(Rc::clone(&closure.env)));
        {
            let mut scope = env.borrow_mut();
            for (i, arg) in args.into_iter().enumerate() {
                scope.define(i as u32, arg);
            }
        }
        let chunk = Rc::clone(decl.code.get_or_init(|| Rc::new(compile_function(&decl))));
        let frame = Frame {
            chunk,
            ip: 0,
            env,
            base: self.stack.len(),
            call: Some((decl, span)),
        };
        self.frames.push(std::mem::replace(&mut self.frame, frame));
        Ok(())
    }
}
