//! Gloam: a small embeddable scripting language with gradual typing.
//!
//! Pipeline: [`lexer`] -> [`parser`] -> [`types`] (static check, before anything
//! runs) -> [`resolve`] (variables to slots) -> a backend:
//!
//! - [`Backend::Vm`] (default): [`compile`] to bytecode, run by [`vm`];
//! - [`Backend::Tree`]: the tree-walking evaluator in [`interp`], kept as the
//!   reference implementation. The tests run every program on both and compare.
//!
//! Values are reference counted, with a cycle collector in [`gc`].
//!
//! ```no_run
//! let mut gloam = gloam_lang::Interpreter::new();
//! gloam.run("fn sq(x: int) -> int { return x * x; } print(sq(7));").unwrap();
//! ```
//!
//! The VM does not recurse natively for Gloam calls. The tree-walker does, so run it
//! on a thread with a large stack ([`with_big_stack`]); otherwise deep (but legal)
//! recursion may overflow the default 1-8 MB main-thread stack before
//! [`interp::MAX_CALL_DEPTH`] is reached.

pub mod ai;
pub mod ast;
pub mod builtins;
pub mod compile;
pub mod error;
pub mod gc;
pub mod gemm;
pub mod gpu;
pub mod interp;
pub mod json;
pub mod lexer;
pub mod manifest;
pub mod match_value;
pub mod modules;
pub mod nn;
pub mod parser;
pub mod pattern;
pub mod regex;
pub mod resolve;
pub mod tensor;
pub mod timeline;
pub mod train;
pub mod types;
pub mod value;
pub mod vm;

pub use error::{Error, ErrorKind, Source, Span, TraceFrame};
pub use interp::STACK_SIZE;
pub use value::Value;

use ast::{Stmt, Type};
use resolve::Resolver;
use types::TypeEnv;
use value::{Env, EnvRef};

/// Which engine executes programs. Both give the same results and errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    /// Bytecode compiler + virtual machine (P1-4).
    #[default]
    Vm,
    /// Tree-walking evaluator: the reference implementation.
    Tree,
}

impl Backend {
    pub const ALL: [Backend; 2] = [Backend::Vm, Backend::Tree];

    pub fn name(self) -> &'static str {
        match self {
            Backend::Vm => "vm",
            Backend::Tree => "tree",
        }
    }
}

/// Tokenize and parse a program.
pub fn parse(src: &str) -> Result<Vec<Stmt>, Error> {
    parser::parse(lexer::tokenize(src)?)
}

/// A persistent session: variables and functions survive between [`run`](Self::run)
/// calls, as in the REPL.
pub struct Interpreter {
    backend: Backend,
    tenv: TypeEnv,
    resolver: Resolver,
    env: EnvRef,
    session: parser::Session,
    /// Imported files, indexed by `Span::file - 1`.
    sources: Vec<Source>,
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpreter {
    pub fn new() -> Self {
        Self::with_backend(Backend::default())
    }

    pub fn with_backend(backend: Backend) -> Self {
        let env = Env::new(None);
        // Builtins are global slots 0..n, in the order `Resolver::new` declares them.
        for (i, native) in builtins::NATIVES.iter().enumerate() {
            env.borrow_mut().define(i as u32, Value::Native(*native));
        }
        let mut resolver = Resolver::new();
        load_prelude(backend, &mut resolver, &env);
        Self {
            backend,
            tenv: TypeEnv::with_builtins(),
            resolver,
            env,
            session: parser::Session::default(),
            sources: Vec::new(),
        }
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// The path of the script about to run; relative imports start next to it.
    pub fn set_path(&mut self, path: &str) {
        self.session.script = Some(path.into());
    }

    /// Render an error from [`run`](Self::run), quoting imported files too.
    pub fn render(&self, error: &Error, src: &str, file: &str) -> String {
        error.render_with(src, file, &self.sources)
    }

    /// Type-check and run `src`; returns the value of the last statement.
    ///
    /// Nothing runs if the type check fails. If execution fails at statement `k`,
    /// statements before it have already taken effect, so the type environment is
    /// rebuilt from exactly those statements (P0-5): a `let` that never ran does not
    /// leave behind a variable the checker believes exists.
    pub fn run(&mut self, src: &str) -> Result<Value, Error> {
        let mut session = self.session.clone();
        let stmts = parser::parse_with(lexer::tokenize(src)?, &mut session, &mut self.sources)?;
        let mut checked = self.tenv.clone();
        types::check_program(&stmts, &mut checked)?;
        self.resolver.resolve_program(&stmts)?;
        self.session = session;
        let result = match self.backend {
            Backend::Vm => vm::run_program(&stmts, &self.env),
            Backend::Tree => interp::exec_program(&stmts, &self.env),
        };
        match result {
            Ok(value) => {
                self.tenv = checked;
                Ok(value)
            }
            Err((failed_at, err)) => {
                // Mirrors both backends: functions are hoisted, then statements run in
                // order. All of this already passed the full check above.
                let mut rolled = self.tenv.clone();
                let rebuilt = types::hoist(&stmts, &mut rolled).and_then(|()| {
                    stmts[..failed_at]
                        .iter()
                        .try_for_each(|s| types::check_stmt(s, &mut rolled).map(drop))
                });
                if rebuilt.is_ok() {
                    self.tenv = rolled;
                }
                Err(err)
            }
        }
    }

    /// Type-check `src` against the current session without running it or keeping
    /// any of its definitions.
    pub fn check(&mut self, src: &str) -> Result<Type, Error> {
        let mut session = self.session.clone();
        let stmts = parser::parse_with(lexer::tokenize(src)?, &mut session, &mut self.sources)?;
        let mut tenv = self.tenv.clone();
        types::check_program(&stmts, &mut tenv)
    }

    /// Static type of an expression (the REPL's `:type`).
    pub fn type_of(&mut self, src: &str) -> Result<Type, Error> {
        self.check(src)
    }

    /// Forget every variable and function defined so far (keeps the backend).
    pub fn reset(&mut self) {
        *self = Self::with_backend(self.backend);
    }
}

/// Define the built-ins that are written in Gloam. Their spans are blank, so no error
/// message points into source the user cannot see.
fn load_prelude(backend: Backend, resolver: &mut Resolver, env: &EnvRef) {
    let mut tokens = lexer::tokenize(builtins::PRELUDE).expect("the prelude lexes");
    for token in &mut tokens {
        token.span = Span::default();
    }
    let stmts = parser::parse(tokens).expect("the prelude parses");
    resolver.resolve_program(&stmts).expect("the prelude resolves");
    let result = match backend {
        Backend::Vm => vm::run_program(&stmts, env),
        Backend::Tree => interp::exec_program(&stmts, env),
    };
    assert!(result.is_ok(), "the prelude only defines functions");
}

/// Run `f` on a fresh thread with a [`STACK_SIZE`] stack and wait for it.
/// Panics from `f` are propagated to the caller.
pub fn with_big_stack<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    std::thread::Builder::new()
        .name("gloam".into())
        .stack_size(STACK_SIZE)
        .spawn(f)
        .expect("failed to spawn the interpreter thread")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// Run a program on a big stack; `Ok` holds the debug form of its last value
/// (strings quoted), `Err` the error message. Used by tests.
pub fn eval_to_string(src: &str) -> Result<String, String> {
    eval_to_string_with(Backend::default(), src)
}

pub fn eval_to_string_with(backend: Backend, src: &str) -> Result<String, String> {
    let src = src.to_string();
    with_big_stack(move || {
        Interpreter::with_backend(backend)
            .run(&src)
            .map(|v| format!("{v:?}"))
            .map_err(|e| e.msg)
    })
}

/// Run a program on a big stack, capturing what it prints. On error, the rendered
/// error is appended to the output. Used by the snapshot tests.
pub fn run_captured(src: &str, file: &str) -> String {
    run_captured_with(Backend::default(), src, file)
}

pub fn run_captured_with(backend: Backend, src: &str, file: &str) -> String {
    let (src, file) = (src.to_string(), file.to_string());
    with_big_stack(move || {
        builtins::start_capture();
        let mut gloam = Interpreter::with_backend(backend);
        gloam.set_path(&file);
        let result = gloam.run(&src);
        let mut out = builtins::take_capture();
        if let Err(e) = result {
            out.push_str(&gloam.render(&e, &src, &file));
        }
        out
    })
}
