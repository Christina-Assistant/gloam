//! Optional AI bridge: `[ai]` config, record/replay cache, growth metrics and the
//! natives behind `import "std/ai";`.
//!
//! AI is always an optional effect: the runtime is configured lazily from the
//! nearest `gloam.toml` (or the current directory) and every call goes through the
//! record/replay cache, so a script that ran once can be replayed with `--offline`.

use crate::ast::Type;
use crate::json;
use crate::manifest::Manifest;
use crate::value::{Key, Value};
use gloam_ai::cache::AiCache;
use gloam_ai::counterexample::CounterexampleStore;
use gloam_ai::distill::TraceStore;
use gloam_ai::growth::GrowthMetrics;
use gloam_ai::provider::{AiConfig, ChatRequest, Provider};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

struct Runtime {
    config: AiConfig,
    cache: AiCache,
    offline: bool,
    project: PathBuf,
}

thread_local! {
    static RUNTIME: RefCell<Option<Runtime>> = const { RefCell::new(None) };
}

fn parse_u32(key: &str, value: &str) -> Result<u32, String> {
    value
        .parse()
        .map_err(|_| format!("[ai] {key} must be a non-negative integer, got {value:?}"))
}

fn parse_f64(key: &str, value: &str) -> Result<f64, String> {
    value
        .parse()
        .map_err(|_| format!("[ai] {key} must be a number, got {value:?}"))
}

/// Build the AI configuration for `project`: `gloam.toml` `[ai]` first, then
/// environment variables, then defaults. The API key is read from the variable
/// named by `api_key_env`, falling back to `GLOAM_AI_API_KEY`, `VESPER_API_KEY`
/// and `OPENAI_API_KEY`.
pub fn load_config(project: &Path) -> Result<AiConfig, String> {
    let manifest = Manifest::find(project)?;
    let ai = manifest.ai();
    let mut config = AiConfig::default();
    if let Ok(url) = std::env::var("GLOAM_AI_BASE_URL") {
        if !url.trim().is_empty() {
            config.base_url = url;
        }
    }
    if let Ok(model) = std::env::var("GLOAM_AI_MODEL") {
        if !model.trim().is_empty() {
            config.model = model;
        }
    }
    if let Some(url) = ai.get("base_url") {
        config.base_url = url.clone();
    }
    if let Some(model) = ai.get("model") {
        config.model = model.clone();
    }
    if let Some(version) = ai.get("prompt_version") {
        config.prompt_version = version.clone();
    }
    if let Some(t) = ai.get("temperature") {
        config.temperature = Some(parse_f64("temperature", t)?);
    }
    if let Some(n) = ai.get("max_tokens") {
        config.max_tokens = Some(parse_u32("max_tokens", n)?);
    }
    if let Some(secs) = ai.get("timeout_secs") {
        config.timeout = Duration::from_secs(u64::from(parse_u32("timeout_secs", secs)?));
    }
    if let Some(n) = ai.get("retries") {
        config.retries = parse_u32("retries", n)?;
    }
    let key_env = ai.get("api_key_env").cloned().unwrap_or_else(|| "VESPER_API_KEY".to_owned());
    config.api_key = std::env::var(&key_env)
        .ok()
        .or_else(|| std::env::var("GLOAM_AI_API_KEY").ok())
        .or_else(|| std::env::var("VESPER_API_KEY").ok())
        .or_else(|| std::env::var("OPENAI_API_KEY").ok())
        .filter(|key| !key.trim().is_empty());
    Ok(config)
}

fn build_runtime(project: &Path, offline: bool) -> Result<Runtime, String> {
    Ok(Runtime {
        config: load_config(project)?,
        cache: AiCache::in_project(project),
        offline,
        project: project.to_path_buf(),
    })
}

/// Configure the AI runtime for `project`. Called by the CLI before running a
/// script or `gloam do`.
pub fn configure(project: &Path, offline: bool) -> Result<(), String> {
    let runtime = build_runtime(project, offline)?;
    RUNTIME.with(|cell| *cell.borrow_mut() = Some(runtime));
    Ok(())
}

/// Configure from the current directory (the default for embedded use and tests).
pub fn configure_here(offline: bool) -> Result<(), String> {
    let dir = std::env::current_dir().map_err(|e| format!("cannot find the current directory: {e}"))?;
    configure(&dir, offline)
}

/// Forget the current configuration (used by tests).
pub fn reset() {
    RUNTIME.with(|cell| *cell.borrow_mut() = None);
}

fn ensure_runtime() -> Result<(), String> {
    let missing = RUNTIME.with(|cell| cell.borrow().is_none());
    if missing {
        configure_here(false)?;
    }
    Ok(())
}

fn project() -> Result<PathBuf, String> {
    ensure_runtime()?;
    RUNTIME.with(|cell| cell.borrow().as_ref().map(|rt| rt.project.clone()).ok_or_else(|| "AI runtime is not configured".to_owned()))
}

fn bump(project: &Path, f: impl FnOnce(&mut GrowthMetrics)) {
    let path = project.join(".gloam").join("growth.json");
    let mut metrics = GrowthMetrics::load(&path).unwrap_or_default();
    f(&mut metrics);
    let _ = metrics.save(&path);
}

/// Update the project's growth metrics (`<project>/.gloam/growth.json`).
pub fn record_metric(project: &Path, f: impl FnOnce(&mut GrowthMetrics)) {
    bump(project, f);
}

/// Model name from the current configuration (for generated-file provenance).
pub fn model_name() -> String {
    RUNTIME
        .with(|cell| cell.borrow().as_ref().map(|rt| rt.config.model.clone()))
        .unwrap_or_else(|| "vesper".to_owned())
}

/// One model call through the record/replay cache. A cache hit costs nothing and
/// counts as `ai_cache_hits`; a real call counts as `ai_calls` and is recorded.
pub fn complete(system: Option<&str>, prompt: &str) -> Result<String, String> {
    complete_inner(system, prompt, Vec::new(), prompt)
}

fn complete_inner(
    system: Option<&str>,
    prompt: &str,
    messages: Vec<(String, String)>,
    cache_prompt: &str,
) -> Result<String, String> {
    ensure_runtime()?;
    RUNTIME.with(|cell| {
        let borrowed = cell.borrow();
        let rt = borrowed.as_ref().ok_or_else(|| "AI runtime is not configured".to_owned())?;
        let cfg = &rt.config;
        let key = AiCache::key_for(
            &cfg.model,
            &cfg.prompt_version,
            system,
            cache_prompt,
            "",
            cfg.temperature,
            cfg.max_tokens,
        );
        if let Some(cached) = rt.cache.get(&key) {
            bump(&rt.project, |m| m.ai_cache_hits += 1);
            return Ok(cached);
        }
        if rt.offline {
            return Err(
                "offline mode: no cached AI response for this request (run once online to record it)".to_owned(),
            );
        }
        let request = ChatRequest {
            model: cfg.model.clone(),
            system: system.map(str::to_owned),
            prompt: prompt.to_owned(),
            messages,
            temperature: cfg.temperature,
            max_tokens: cfg.max_tokens,
        };
        match cfg.provider().complete(&request) {
            Ok(reply) => {
                bump(&rt.project, |m| m.ai_calls += 1);
                rt.cache
                    .put(&key, &cfg.model, &cfg.prompt_version, &reply)
                    .map_err(|e| format!("cannot write AI cache: {e}"))?;
                Ok(reply)
            }
            Err(error) => {
                bump(&rt.project, |m| m.ai_calls += 1);
                Err(error.to_string())
            }
        }
    })
}

/// Multi-turn chat: `messages` is a list of `(role, content)` pairs with roles
/// `system`, `user` or `assistant`.
pub fn chat(messages: &[(String, String)]) -> Result<String, String> {
    if messages.is_empty() {
        return Err("ai.chat: messages must not be empty".to_owned());
    }
    for (role, _) in messages {
        if !matches!(role.as_str(), "system" | "user" | "assistant") {
            return Err(format!(
                "ai.chat: unknown role '{role}' (expected system, user or assistant)"
            ));
        }
    }
    let transcript: String = messages
        .iter()
        .map(|(role, content)| format!("{role}:{content}\n"))
        .collect();
    complete_inner(None, "", messages.to_vec(), &transcript)
}

fn value_text<'a>(name: &str, value: &'a Value) -> Result<&'a str, String> {
    match value {
        Value::Str(s) => Ok(s),
        other => Err(format!("{name}() expects a str, got {}", other.type_name())),
    }
}

fn record_trace(task: &str, input: &str, output: &str) {
    if let Ok(project) = project() {
        let _ = TraceStore::in_project(&project).record(task, input, output);
    }
}

pub fn ask(prompt: &str) -> Result<String, String> {
    complete(None, prompt)
}

pub fn classify(text: &str, labels: &[String], task: &str) -> Result<String, String> {
    if labels.is_empty() {
        return Err("ai.classify: labels must not be empty".to_owned());
    }
    let system = "You are a text classifier. Reply with exactly one label from the list and nothing else.";
    let prompt = format!("Labels: {}\n\nText:\n{text}", labels.join(", "));
    let reply = complete(Some(system), &prompt)?;
    let trimmed = reply.trim().trim_matches(|c| matches!(c, '.' | '"' | '\'' | '`')).trim();
    let lower = trimmed.to_lowercase();
    let found = labels
        .iter()
        .find(|label| label.as_str() == trimmed)
        .or_else(|| labels.iter().find(|label| label.to_lowercase() == lower))
        .or_else(|| labels.iter().find(|label| lower.contains(&label.to_lowercase())))
        .cloned()
        .ok_or_else(|| format!("ai.classify: model replied {trimmed:?}, which is not one of the labels"))?;
    record_trace(task, text, &found);
    Ok(found)
}

fn schema_fields(schema: &Value) -> Result<Vec<(String, Type)>, String> {
    match schema {
        Value::Func(closure) if closure.decl.is_ctor => Ok(closure
            .decl
            .params
            .iter()
            .map(|p| (p.name.clone(), p.ty.clone().unwrap_or(Type::Any)))
            .collect()),
        Value::Func(_) => Err("ai.extract: the schema must be a struct constructor (e.g. Incident)".to_owned()),
        other => Err(format!(
            "ai.extract: the schema must be a struct constructor, got {}",
            other.type_name()
        )),
    }
}

fn type_schema(ty: &Type) -> Value {
    let mut map = BTreeMap::new();
    let put = |map: &mut BTreeMap<Key, Value>, key: &str, value: Value| {
        map.insert(Key::Str(key.into()), value);
    };
    match ty {
        Type::Int | Type::Duration => put(&mut map, "type", Value::str("integer")),
        Type::Float => put(&mut map, "type", Value::str("number")),
        Type::Bool => put(&mut map, "type", Value::str("boolean")),
        Type::Str | Type::Datetime => put(&mut map, "type", Value::str("string")),
        Type::List(item) => {
            put(&mut map, "type", Value::str("array"));
            put(&mut map, "items", type_schema(item));
        }
        Type::Map(_, value) => {
            put(&mut map, "type", Value::str("object"));
            put(&mut map, "additionalProperties", type_schema(value));
        }
        Type::Named(_) => put(&mut map, "type", Value::str("object")),
        _ => {}
    }
    Value::new_map(map)
}

fn schema_json(fields: &[(String, Type)]) -> Result<String, String> {
    let mut properties = BTreeMap::new();
    let mut required = Vec::new();
    for (name, ty) in fields {
        properties.insert(Key::Str(name.as_str().into()), type_schema(ty));
        required.push(Value::str(name));
    }
    let mut root = BTreeMap::new();
    root.insert(Key::Str("type".into()), Value::str("object"));
    root.insert(Key::Str("properties".into()), Value::new_map(properties));
    root.insert(Key::Str("required".into()), Value::new_list(required));
    json::encode(&Value::new_map(root))
}

fn json_type_ok(value: &Value, ty: &Type) -> bool {
    match (ty, value) {
        (Type::Any, _) => true,
        (Type::Int | Type::Duration, Value::Int(_)) => true,
        (Type::Float, Value::Float(_) | Value::Int(_)) => true,
        (Type::Bool, Value::Bool(_)) => true,
        (Type::Str | Type::Datetime, Value::Str(_)) => true,
        (Type::List(item), Value::List(items)) => items.borrow().iter().all(|v| json_type_ok(v, item)),
        (Type::Map(_, item), Value::Map(entries)) => entries.borrow().values().all(|v| json_type_ok(v, item)),
        (Type::Named(_), Value::Map(_) | Value::Str(_)) => true,
        _ => false,
    }
}

/// Pull the first balanced `{...}` object out of a model reply (which may be fenced).
fn extract_json_object(reply: &str) -> Result<String, String> {
    let bytes = reply.as_bytes();
    let start = reply
        .find('{')
        .ok_or_else(|| format!("ai.extract: model reply contains no JSON object: {reply:?}"))?;
    let mut depth = 0i64;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &byte) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(reply[start..=i].to_owned());
                }
            }
            _ => {}
        }
    }
    Err(format!("ai.extract: unterminated JSON object in model reply: {reply:?}"))
}

fn parse_extract_reply(fields: &[(String, Type)], reply: &str) -> Result<(String, Value), String> {
    let object = extract_json_object(reply)?;
    let value = json::decode(&object).map_err(|e| format!("ai.extract: model reply is not valid JSON: {e}"))?;
    let Value::Map(entries) = &value else {
        return Err("ai.extract: model reply is not a JSON object".to_owned());
    };
    for (name, ty) in fields {
        let key = Key::Str(name.as_str().into());
        let Some(field) = entries.borrow().get(&key).cloned() else {
            return Err(format!("ai.extract: model reply is missing field '{name}'"));
        };
        if !json_type_ok(&field, ty) {
            return Err(format!(
                "ai.extract: field '{name}' expects {ty}, got {}",
                field.type_name()
            ));
        }
    }
    Ok((object, value))
}

pub fn extract(text: &str, schema: &Value, task: &str) -> Result<Value, String> {
    let fields = schema_fields(schema)?;
    let schema_text = schema_json(&fields)?;
    let system = "You extract structured data. Reply with a single JSON object that matches the schema and nothing else.";
    let base_prompt = format!("Schema:\n{schema_text}\n\nText:\n{text}");
    let mut prompt = base_prompt.clone();
    let mut last_error = String::new();
    // Up to two repair rounds: validation errors are fed back to the model.
    for attempt in 0..=2 {
        let reply = complete(Some(system), &prompt)?;
        match parse_extract_reply(&fields, &reply) {
            Ok((object, value)) => {
                record_trace(task, text, &object);
                return Ok(value);
            }
            Err(error) => {
                if attempt == 2 {
                    last_error = error;
                    break;
                }
                prompt = format!(
                    "{base_prompt}\n\nYour previous reply did not match the schema.\nPrevious reply:\n{reply}\nProblem: {error}\nReply again with only one corrected JSON object and nothing else."
                );
            }
        }
    }
    Err(last_error)
}

pub fn judge(criteria: &str, reply: &str) -> Result<bool, String> {
    let system = "You are a strict judge. Answer with YES or NO only.";
    let prompt = format!("Criteria:\n{criteria}\n\nReply:\n{reply}");
    let answer = complete(Some(system), &prompt)?;
    let word: String = answer
        .trim()
        .chars()
        .take_while(|c| c.is_alphabetic())
        .collect::<String>()
        .to_lowercase();
    match word.as_str() {
        "yes" | "true" | "pass" => Ok(true),
        "no" | "false" | "fail" => {
            if let Ok(project) = project() {
                let _ = CounterexampleStore::in_project(&project).record(criteria, reply);
            }
            Ok(false)
        }
        _ => Err(format!("ai.judge: expected YES or NO, got {answer:?}")),
    }
}

pub fn vote(prompt: &str, n: i64) -> Result<String, String> {
    if n <= 0 {
        return Err("ai.vote: the number of votes must be positive".to_owned());
    }
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for i in 1..=n {
        let reply = complete(None, &format!("{prompt}\n\n(independent sample {i})"))?;
        let answer = reply.trim().to_owned();
        *counts.entry(answer).or_default() += 1;
    }
    counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(answer, _)| answer)
        .ok_or_else(|| "ai.vote: no votes".to_owned())
}

// ---- natives (`@ai_*`), called from the `std/ai` module ----

pub(crate) fn builtin_ask(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("ai.ask() expects 1 argument, got {}", args.len()));
    }
    ask(value_text("ai.ask", &args[0])?).map(|s| Value::str(&s))
}

pub(crate) fn builtin_classify(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("ai.classify() expects 3 arguments, got {}", args.len()));
    }
    let text = value_text("ai.classify", &args[0])?;
    let Value::List(items) = &args[1] else {
        return Err("ai.classify() expects a list of labels".to_owned());
    };
    let mut labels = Vec::new();
    for item in items.borrow().iter() {
        labels.push(value_text("ai.classify", item)?.to_owned());
    }
    let task = value_text("ai.classify", &args[2])?;
    classify(text, &labels, task).map(|s| Value::str(&s))
}

pub(crate) fn builtin_extract(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("ai.extract() expects 3 arguments, got {}", args.len()));
    }
    let text = value_text("ai.extract", &args[0])?;
    let task = value_text("ai.extract", &args[2])?;
    extract(text, &args[1], task)
}

pub(crate) fn builtin_judge(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("ai.judge() expects 2 arguments, got {}", args.len()));
    }
    let criteria = value_text("ai.judge", &args[0])?;
    let reply = value_text("ai.judge", &args[1])?;
    judge(criteria, reply).map(Value::Bool)
}

pub(crate) fn builtin_vote(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("ai.vote() expects 2 arguments, got {}", args.len()));
    }
    let prompt = value_text("ai.vote", &args[0])?;
    let Value::Int(n) = args[1] else {
        return Err("ai.vote() expects an int count".to_owned());
    };
    vote(prompt, n).map(|s| Value::str(&s))
}

pub(crate) fn builtin_chat(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("ai.chat() expects 1 argument, got {}", args.len()));
    }
    let Value::List(items) = &args[0] else {
        return Err(format!("ai.chat() expects a list of {{role, content}} maps, got {}", args[0].type_name()));
    };
    let mut messages = Vec::new();
    for (i, item) in items.borrow().iter().enumerate() {
        let Value::Map(map) = item else {
            return Err(format!("ai.chat: message {i} must be a map with 'role' and 'content'"));
        };
        let borrowed = map.borrow();
        let role = match borrowed.get(&Key::Str("role".into())) {
            Some(Value::Str(s)) => s.to_string(),
            _ => return Err(format!("ai.chat: message {i} needs a string 'role'")),
        };
        let content = match borrowed.get(&Key::Str("content".into())) {
            Some(Value::Str(s)) => s.to_string(),
            _ => return Err(format!("ai.chat: message {i} needs a string 'content'")),
        };
        messages.push((role, content));
    }
    chat(&messages).map(|s| Value::str(&s))
}

/// The `std/ai` module: `import "std/ai";` makes `ai.ask`, `ai.classify`,
/// `ai.extract`, `ai.judge` and `ai.vote` available. Method syntax `ai.ask(x)` is
/// sugar for `ask(ai, x)`, so the module defines top-level functions that ignore
/// the receiver.
pub const STD_AI: &str = r#"
fn __std_ai_ask(_ai: any, prompt: str) -> str => __ai_ask(prompt);
fn __std_ai_classify(_ai: any, text: str, labels: [str]) -> str => __ai_classify(text, labels, "classify");
fn __std_ai_classify_as(_ai: any, text: str, labels: [str], task: str) -> str => __ai_classify(text, labels, task);
fn __std_ai_extract(_ai: any, text: str, schema: any) -> any => __ai_extract(text, schema, "extract");
fn __std_ai_extract_as(_ai: any, text: str, schema: any, task: str) -> any => __ai_extract(text, schema, task);
fn __std_ai_judge(_ai: any, criteria: str, reply: str) -> bool => __ai_judge(criteria, reply);
fn __std_ai_vote(_ai: any, prompt: str, n: int) -> str => __ai_vote(prompt, n);
fn __std_ai_chat(_ai: any, messages: [any]) -> str => __ai_chat(messages);
let ai = {};
"#;

pub fn std_module(path: &str) -> Option<&'static str> {
    match path {
        "std/ai" => Some(STD_AI),
        _ => None,
    }
}
