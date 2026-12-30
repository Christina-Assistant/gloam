//! `gloam` command-line interface.

use gloam_lang::lexer::{self, Token};
use gloam_lang::manifest::Manifest;
use gloam_lang::{with_big_stack, Backend, Interpreter, Value};
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

const DEMO: &str = include_str!("../examples/demo.glm");
const VERSION: &str = env!("CARGO_PKG_VERSION");

const USAGE: &str = "\
usage:
  gloam                 run the demo, then start the REPL
  gloam <file> [args]   run a script; it reads them with args()
  gloam run <file> [args]
  gloam check <file>    type-check a script without running it
  gloam repl            start the REPL
  gloam fetch           download the git packages listed in gloam.toml
  gloam skills list     list saved AI skills under .gloam/skills
  gloam skills show <name>
  gloam skills verify <name>
  gloam skills remove <name>
  gloam --version

options (before the script path; everything after the path goes to the script):
  --vm                  run on the bytecode VM (default)
  --tree                run on the tree-walking interpreter (reference backend)";

const REPL_HELP: &str = "\
  :type <expr>   show the static type of an expression
  :reset         forget all definitions
  :help          show this help
  :exit, :quit   leave the REPL (Ctrl+D / Ctrl+Z also works)
Unclosed brackets or strings continue on the next line; an empty line submits.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // The tree-walker recurses natively: give it a big stack (see `with_big_stack`).
    ExitCode::from(with_big_stack(move || cli(&args)))
}

fn cli(args: &[String]) -> u8 {
    let mut backend = Backend::default();
    let mut rest = Vec::new();
    let mut script_args = Vec::new();
    for arg in args {
        if has_script(&rest) {
            script_args.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "--vm" => backend = Backend::Vm,
            "--tree" => backend = Backend::Tree,
            other => rest.push(other),
        }
    }
    gloam_lang::builtins::set_args(script_args);
    match rest.as_slice() {
        [] => {
            run_source(backend, DEMO, "examples/demo.glm", false);
            repl(backend)
        }
        ["repl"] => repl(backend),
        ["fetch"] => fetch(),
        ["-h" | "--help" | "help"] => {
            println!("{USAGE}");
            0
        }
        ["-V" | "--version" | "version"] => {
            println!("gloam {VERSION}");
            0
        }
        ["run", file] => run_file(backend, file, false),
        ["check", file] => run_file(backend, file, true),
        ["skills", rest @ ..] => skills(rest),
        [file] if !file.starts_with('-') => run_file(backend, file, false),
        _ => {
            eprintln!("{USAGE}");
            2
        }
    }
}

fn fetch() -> u8 {
    let fetched = Manifest::find(std::path::Path::new(".")).and_then(|manifest| manifest.fetch());
    match fetched {
        Ok(lines) if lines.is_empty() => println!("no git packages in gloam.toml"),
        Ok(lines) => lines.iter().for_each(|line| println!("{line}")),
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    }
    0
}

/// `gloam skills ...` — manage the verified AI skill library (see `gloam-ai`).
fn skills(args: &[&str]) -> u8 {
    use gloam_ai::skill::SkillStore;

    const USAGE: &str = "\
usage:
  gloam skills list
  gloam skills show <name>
  gloam skills verify <name>
  gloam skills remove <name>";

    let store = SkillStore::in_project(std::path::Path::new("."));
    let result: Result<(), String> = match args {
        [] => {
            eprintln!("{USAGE}");
            return 2;
        }
        ["list"] => store.list().map(|skills| {
            if skills.is_empty() {
                println!("no skills saved in {}", store.root().display());
            }
            for skill in skills {
                println!("{}\t{}\t{}", skill.name, skill.status.as_str(), skill.description);
            }
        }),
        ["show", name] => store.load(name).map(|skill| {
            println!("{}", skill.name);
            println!("  signature:    {}", skill.signature);
            println!("  status:       {}", skill.status.as_str());
            println!(
                "  capabilities: {}",
                if skill.capabilities.is_empty() {
                    "(none)".to_owned()
                } else {
                    skill.capabilities.join(", ")
                }
            );
            println!("  description:  {}", skill.description);
            println!(
                "  provenance:   {} / {} / {} ({})",
                skill.provenance.origin.as_str(),
                skill.provenance.model,
                skill.provenance.prompt_version,
                skill.provenance.source_hash
            );
            println!("  source:       {}", store.root().join(format!("{}.glm", skill.name)).display());
        }),
        ["verify", name] => store.verify(name).and_then(|ok| {
            if ok {
                println!("{name}: ok");
                Ok(())
            } else {
                Err("source does not match the saved hash".to_owned())
            }
        }),
        ["remove", name] => store.remove(name).map(|()| println!("removed {name}")),
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match result {
        Ok(()) => 0,
        Err(message) => {
            eprintln!("error: {message}");
            1
        }
    }
}

/// Do these words already name the script to run?
fn has_script(words: &[&str]) -> bool {
    match words {
        ["run" | "check", _] => true,
        [word] => {
            !matches!(*word, "run" | "check" | "repl" | "fetch" | "skills" | "help" | "version")
                && !word.starts_with('-')
        }
        _ => false,
    }
}

fn run_file(backend: Backend, path: &str, check_only: bool) -> u8 {
    match std::fs::read_to_string(path) {
        Ok(src) => run_source(backend, &src, path, check_only),
        Err(e) => {
            eprintln!("error: cannot read '{path}': {e}");
            1
        }
    }
}

fn run_source(backend: Backend, src: &str, file: &str, check_only: bool) -> u8 {
    let mut gloam = Interpreter::with_backend(backend);
    gloam.set_path(file);
    let result = if check_only {
        gloam.check(src).map(|_| println!("{file}: ok"))
    } else {
        gloam.run(src).map(drop)
    };
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprint!("{}", gloam.render(&e, src, file));
            1
        }
    }
}

/// Is the input unfinished: an open bracket, string or block comment?
fn needs_more(src: &str) -> bool {
    match lexer::tokenize(src) {
        Ok(tokens) => {
            let mut depth: i64 = 0;
            for t in &tokens {
                match t.tok {
                    Token::LParen | Token::LBrace | Token::LBracket => depth += 1,
                    Token::RParen | Token::RBrace | Token::RBracket => depth -= 1,
                    _ => {}
                }
            }
            depth > 0
        }
        Err(e) => e.msg.starts_with("unterminated"),
    }
}

fn repl(backend: Backend) -> u8 {
    println!(
        "\nGloam {VERSION} REPL ({}) - between dynamic and static (:help for commands)",
        backend.name()
    );
    let mut gloam = Interpreter::with_backend(backend);
    let stdin = io::stdin();
    let mut buf = String::new();
    loop {
        print!("{}", if buf.is_empty() { "gloam> " } else { "  ...> " });
        io::stdout().flush().ok();

        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => {
                println!();
                return 0;
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("error: {e}");
                return 1;
            }
        }

        if buf.is_empty() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(cmd) = trimmed.strip_prefix(':') {
                if !command(cmd.trim(), &mut gloam) {
                    return 0;
                }
                continue;
            }
        }

        buf.push_str(&line);
        // An empty line submits whatever is there, so a typo can't trap the user.
        if needs_more(&buf) && !line.trim().is_empty() {
            continue;
        }
        let src = std::mem::take(&mut buf);
        match gloam.run(&src) {
            Ok(Value::Nil) => {}
            Ok(value) => println!("{value:?}"),
            Err(e) => eprint!("{}", gloam.render(&e, &src, "<repl>")),
        }
    }
}

/// Handle a `:command`; returns `false` to leave the REPL.
fn command(cmd: &str, gloam: &mut Interpreter) -> bool {
    let (name, arg) = cmd.split_once(char::is_whitespace).unwrap_or((cmd, ""));
    match name {
        "exit" | "quit" | "q" => return false,
        "help" | "h" | "?" => println!("{REPL_HELP}"),
        "reset" => {
            gloam.reset();
            println!("environment reset");
        }
        "type" | "t" if !arg.trim().is_empty() => match gloam.type_of(arg) {
            Ok(ty) => println!("{ty}"),
            Err(e) => eprint!("{}", gloam.render(&e, arg, "<repl>")),
        },
        "type" | "t" => eprintln!("usage: :type <expr>"),
        other => eprintln!("unknown command ':{other}' (try :help)"),
    }
    true
}

#[cfg(test)]
mod tests {
    use super::has_script;

    #[test]
    fn words_after_the_script_path_belong_to_the_script() {
        assert!(has_script(&["a.glm"]));
        assert!(has_script(&["run", "a.glm"]));
        assert!(!has_script(&[]));
        assert!(!has_script(&["run"]));
        assert!(!has_script(&["repl"]));
        assert!(!has_script(&["--help"]));
    }
}
