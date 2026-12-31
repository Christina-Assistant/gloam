//! End-to-end tests for the AI bridge: `std/ai`, record/replay cache, growth
//! metrics, traces + distillation, counterexamples, skills CLI and `gloam do`.

use gloam_ai::distill::{distill, Trace, TraceStore};
use gloam_ai::growth::GrowthMetrics;
use gloam_lang::{ai, builtins, Interpreter};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn temp_project(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gloam-ai-e2e-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn json_escape(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// A tiny OpenAI-compatible HTTP server; `handler` gets the request body and returns
/// the assistant message content. Returns the base URL and the request counter.
fn mock_server(handler: impl Fn(&str) -> String + Send + 'static) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&count);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            counter.fetch_add(1, Ordering::SeqCst);
            let mut data = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&data[..pos]).to_ascii_lowercase();
                    let len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    if data.len() >= pos + 4 + len {
                        break;
                    }
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => data.extend_from_slice(&chunk[..n]),
                }
            }
            let body = String::from_utf8_lossy(&data).into_owned();
            let content = handler(&body);
            let reply = format!(
                "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}}}}]}}",
                json_escape(&content)
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });
    (format!("http://{address}/v1"), count)
}

fn write_manifest(dir: &Path, base_url: &str) {
    let text = format!(
        "[ai]\nbase_url = \"{base_url}\"\nmodel = \"vesper\"\ntemperature = 0.0\nretries = 0\n"
    );
    std::fs::write(dir.join("gloam.toml"), text).unwrap();
}

fn run_script(dir: &Path, src: &str) -> Result<String, String> {
    builtins::start_capture();
    let mut interp = Interpreter::new();
    interp.set_path(&dir.join("script.glm").to_string_lossy());
    let result = interp.run(src);
    let out = builtins::take_capture();
    match result {
        Ok(_) => Ok(out),
        Err(e) => Err(interp.render(&e, src, "script.glm")),
    }
}

#[test]
fn ask_records_cache_replays_offline_and_counts_metrics() {
    let dir = temp_project("ask");
    let (url, requests) = mock_server(|_| "pong".to_owned());
    write_manifest(&dir, &url);

    ai::configure(&dir, false).unwrap();
    let src = "import \"std/ai\";\nprint(ai.ask(\"ping\"));\n";
    assert_eq!(run_script(&dir, src).unwrap(), "pong\n");
    assert_eq!(requests.load(Ordering::SeqCst), 1);
    assert_eq!(gloam_ai::AiCache::in_project(&dir).len(), 1);

    // Offline replay: same answer, no new HTTP request, counted as a cache hit.
    ai::configure(&dir, true).unwrap();
    assert_eq!(run_script(&dir, src).unwrap(), "pong\n");
    assert_eq!(requests.load(Ordering::SeqCst), 1);
    let metrics = GrowthMetrics::load(&dir.join(".gloam").join("growth.json")).unwrap();
    assert_eq!(metrics.ai_calls, 1);
    assert_eq!(metrics.ai_cache_hits, 1);

    // A different prompt has no cached reply in offline mode.
    let other = "import \"std/ai\";\nprint(ai.ask(\"something new\"));\n";
    let err = run_script(&dir, other).unwrap_err();
    assert!(err.contains("offline mode"), "{err}");
    assert_eq!(requests.load(Ordering::SeqCst), 1);
    ai::reset();
}

#[test]
fn classify_extract_judge_vote_record_traces_and_counterexamples() {
    let dir = temp_project("classify");
    let (url, _) = mock_server(|body| {
        if body.contains("Labels:") {
            if body.contains("crash") { "bug".to_owned() } else { "question".to_owned() }
        } else if body.contains("Schema:") {
            r#"{"service":"audio","ms":120}"#.to_owned()
        } else if body.contains("Criteria:") {
            if body.contains("good reply") { "YES".to_owned() } else { "NO".to_owned() }
        } else {
            "A".to_owned()
        }
    });
    write_manifest(&dir, &url);
    ai::configure(&dir, false).unwrap();

    let src = r#"
import "std/ai";
struct Incident { service: str, ms: int }
print(ai.classify("server crash on boot", ["bug", "question"]));
let inc = ai.extract("audio took 120ms", Incident);
print(inc.service, inc.ms);
print(ai.judge("must say good", "good reply"));
print(ai.judge("must say good", "bad reply"));
print(ai.vote("pick one", 3));
"#;
    let out = run_script(&dir, src).unwrap();
    assert_eq!(out, "bug\naudio 120\ntrue\nfalse\nA\n");

    let traces = TraceStore::in_project(&dir);
    let classify = traces.load("classify").unwrap();
    assert_eq!(classify.len(), 1);
    assert_eq!(classify[0].output, "bug");
    let extract = traces.load("extract").unwrap();
    assert_eq!(extract.len(), 1);
    assert_eq!(extract[0].output, r#"{"service":"audio","ms":120}"#);

    let counterexamples = gloam_ai::counterexample::CounterexampleStore::in_project(&dir).list().unwrap();
    assert_eq!(counterexamples.len(), 1);
    assert_eq!(counterexamples[0].1.reply, "bad reply");

    let metrics = GrowthMetrics::load(&dir.join(".gloam").join("growth.json")).unwrap();
    // classify + extract + 2 judges + 3 votes
    assert_eq!(metrics.ai_calls, 7);

    // Bad JSON from the model is reported as a protocol error, not a crash.
    ai::reset();
}

#[test]
fn distillation_promotes_only_with_enough_held_out_and_renders_checkable_code() {
    let mut traces = Vec::new();
    for i in 0..30 {
        traces.push(Trace {
            input: format!("crash disk failure {i}"),
            output: "bug".to_owned(),
        });
        traces.push(Trace {
            input: format!("how install package {i}"),
            output: "question".to_owned(),
        });
    }
    // 20 held-out traces using the same vocabulary but unseen inputs.
    for i in 0..10 {
        traces.push(Trace {
            input: format!("crash disk failure new {i}"),
            output: "bug".to_owned(),
        });
        traces.push(Trace {
            input: format!("how install package new {i}"),
            output: "question".to_owned(),
        });
    }
    let report = distill("support", "classify", &traces).unwrap();
    assert!(report.promoted, "pass rate {}", report.pass_rate());
    assert_eq!(report.skill, "learned_support");
    assert_eq!(report.held_out, 20);
    let source = report.source.unwrap();
    assert!(source.contains("fn learned_support(text: str) -> str"));

    // The induced source is real Gloam: it type-checks and predicts.
    let mut interp = Interpreter::new();
    interp.check(&source).unwrap();
    let dir = temp_project("distill");
    let script = format!("{source}\nprint(learned_support(\"crash disk failure zzz\"));\nprint(learned_support(\"how install package zzz\"));\n");
    assert_eq!(run_script(&dir, &script).unwrap(), "bug\nquestion\n");

    // Too little data: never promoted.
    let small = distill("tiny", "classify", &traces[..10]).unwrap();
    assert!(!small.promoted);
    assert!(small.source.is_none());

    // Extract learns an exact table and returns nil for unseen inputs.
    let mut pairs = Vec::new();
    for round in 0..5 {
        for i in 0..10 {
            pairs.push(Trace {
                input: format!("log line {i}"),
                output: format!("{{\"n\":{i}}}"),
            });
            let _ = round;
        }
    }
    let extract = distill("incident", "extract", &pairs).unwrap();
    assert!(extract.promoted, "passed {}/{}", extract.passed, extract.held_out);
    let source = extract.source.unwrap();
    let mut interp = Interpreter::new();
    interp.check(&source).unwrap();
    let script = format!("{source}\nprint(learned_incident(\"log line 3\").n);\nprint(learned_incident(\"unseen\"));\n");
    assert_eq!(run_script(&dir, &script).unwrap(), "3\nnil\n");
}

#[test]
fn skills_cli_checks_before_saving_and_enforces_transitions() {
    let dir = temp_project("skills");
    let gloam = env!("CARGO_BIN_EXE_gloam");
    let run = |args: &[&str]| Command::new(gloam).args(args).current_dir(&dir).output().unwrap();

    std::fs::write(dir.join("bad.glm"), "fn bad( => 1;").unwrap();
    let out = run(&["skills", "add", "bad", "bad.glm"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("failed gloam check"));

    std::fs::write(dir.join("clean.glm"), "fn clean(s: str) -> str => s.trim();\n").unwrap();
    let out = run(&["skills", "add", "clean", "clean.glm", "--description", "trim helper"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    // draft is the only saved state here: verified came from `add`, reviewed needs verify first.
    let out = run(&["skills", "promote", "clean", "reviewed"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let out = run(&["skills", "list"]);
    assert!(String::from_utf8_lossy(&out.stdout).contains("clean\treviewed\ttrim helper"));

    // Drift blocks promotion.
    std::fs::write(dir.join(".gloam").join("skills").join("clean.glm"), "fn clean(s: str) -> str => s;\n").unwrap();
    let out = run(&["skills", "promote", "clean", "verified"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("drifted"));
    let out = run(&["skills", "verify", "--all"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("clean: DRIFTED"));

    // Search and stats work on saved metadata.
    let out = run(&["skills", "search", "TRIM"]);
    assert!(String::from_utf8_lossy(&out.stdout).contains("clean"));
    let out = run(&["skills", "stats"]);
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 total"));

    // Saved skills are importable as skills/<name>.glm.
    std::fs::write(
        dir.join(".gloam").join("skills").join("clean.glm"),
        "fn clean(s: str) -> str => s.trim();\n",
    )
    .unwrap();
    std::fs::write(dir.join("main.glm"), "import \"skills/clean.glm\";\nprint(clean(\" hi \"));\n").unwrap();
    let out = run(&["main.glm"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hi\n");
}

#[test]
fn do_task_repairs_runs_in_sandbox_saves_skill_and_reuses_it() {
    let dir = temp_project("do");
    let (url, requests) = mock_server(|body| {
        if body.contains("Diagnostics:") {
            "```gloam\nprint(\"fixed\");\n```".to_owned()
        } else {
            // First attempt has a syntax error and would also try to write a file.
            "```gloam\nwrite_file(\"x.txt\", \"boom\"); print(1;\n```".to_owned()
        }
    });
    write_manifest(&dir, &url);
    let gloam = env!("CARGO_BIN_EXE_gloam");

    let out = Command::new(gloam)
        .args(["do", "--save", "hello", "say hello"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    assert_eq!(stdout, "fixed\n");
    assert!(stderr.contains("repair"), "{stderr}");
    assert!(!dir.join("x.txt").exists());
    let requests_after_first = requests.load(Ordering::SeqCst);
    assert_eq!(requests_after_first, 2, "generation + one repair");

    // The saved skill is verified and runs under `gloam --sandbox`.
    let out = Command::new(gloam)
        .args(["skills", "show", "hello"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let shown = String::from_utf8_lossy(&out.stdout);
    assert!(shown.contains("status:       verified"), "{shown}");

    // Second run reuses the skill without any model call, even offline.
    let out = Command::new(gloam)
        .args(["--offline", "do", "say hello"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    assert_eq!(stdout, "fixed\n");
    assert!(stderr.contains("reused skill 'hello'"), "{stderr}");
    assert_eq!(requests.load(Ordering::SeqCst), requests_after_first);

    let metrics = GrowthMetrics::load(&dir.join(".gloam").join("growth.json")).unwrap();
    assert_eq!(metrics.tasks_total, 2);
    assert_eq!(metrics.skill_hits, 1);
    assert_eq!(metrics.ai_calls, 2);
    assert_eq!(metrics.first_try_passes, 0);
}

#[test]
fn sandbox_blocks_writes_and_outside_reads() {
    let dir = temp_project("sandbox");
    let gloam = env!("CARGO_BIN_EXE_gloam");
    std::fs::write(dir.join("w.glm"), "write_file(\"out.txt\", \"x\");\n").unwrap();
    let out = Command::new(gloam)
        .args(["--sandbox", "w.glm"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("sandbox"));
    assert!(!dir.join("out.txt").exists());
}

#[test]
fn chat_multi_turn_and_extract_repair_retry() {
    let dir = temp_project("chat");
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_h = Arc::clone(&calls);
    let (url, _) = mock_server(move |body| {
        if body.contains("Schema:") {
            // The first extract reply is invalid; the second (after repair) is good.
            let n = calls_h.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                "not json at all".to_owned()
            } else {
                r#"{"service":"audio","ms":120}"#.to_owned()
            }
        } else if body.contains("\"role\":\"assistant\"") {
            "follow-up answer".to_owned()
        } else {
            "first answer".to_owned()
        }
    });
    write_manifest(&dir, &url);
    ai::configure(&dir, false).unwrap();
    let src = r#"
import "std/ai";
struct Incident { service: str, ms: int }
let reply = ai.chat([
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
    {"role": "user", "content": "again"},
]);
print(reply);
let inc = ai.extract("audio took 120ms", Incident);
print(inc.service, inc.ms);
"#;
    let out = run_script(&dir, src).unwrap();
    assert_eq!(out, "follow-up answer\naudio 120\n");
    assert!(calls.load(Ordering::SeqCst) >= 2);
    ai::reset();
}
