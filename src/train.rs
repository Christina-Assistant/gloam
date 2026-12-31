//! M0 training orchestration + M1-lite training:
//!
//! - `train.start/exec/metric/finish/runs` describe an experiment as a value, each one
//!   a directory under `runs/` holding its config, metadata (seed, config hash, data
//!   hash), command log, metrics and result. The actual training can stay in an
//!   external script (Python / Vesper / whatever) that `gloam` launches and records.
//! - `train.fit/models/model/params/predict` train a small MLP classifier in-process
//!   (see `gloam_ai::model`) and inspect the saved model under `.gloam/models/`.

use crate::json;
use crate::value::{Key, Value};
use gloam_ai::json::Json as AiJson;
use gloam_ai::model::{self, ModelStore, TrainConfig};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn text<'a>(name: &str, value: &'a Value) -> Result<&'a str, String> {
    match value {
        Value::Str(s) => Ok(s),
        other => Err(format!("{name}: expects a str, got {}", other.type_name())),
    }
}

fn map_of(entries: Vec<(&str, Value)>) -> Value {
    let mut map = BTreeMap::new();
    for (key, value) in entries {
        map.insert(Key::Str(key.into()), value);
    }
    Value::new_map(map)
}

fn get_cloned(value: &Value, key: &str) -> Option<Value> {
    match value {
        Value::Map(map) => map.borrow().get(&Key::Str(key.into())).cloned(),
        _ => None,
    }
}

fn string_field(value: &Value, key: &str) -> Option<String> {
    match value {
        Value::Map(map) => match map.borrow().get(&Key::Str(key.into())) {
            Some(Value::Str(s)) => Some(s.to_string()),
            _ => None,
        },
        _ => None,
    }
}

fn validate_name(name: &str) -> Result<(), String> {
    if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.')) {
        Ok(())
    } else {
        Err(format!("invalid experiment name '{name}': use letters, digits, '_', '-' or '.'"))
    }
}

/// Collect string paths under `config["data"]` (a path, a list of paths, or the
/// values of a map) and fingerprint their contents.
fn data_hash(config: &Value) -> String {
    let Some(data) = get_cloned(config, "data") else {
        return String::new();
    };
    let mut paths: Vec<String> = Vec::new();
    fn collect(value: &Value, out: &mut Vec<String>) {
        match value {
            Value::Str(path) => out.push(path.to_string()),
            Value::List(items) => items.borrow().iter().for_each(|v| collect(v, out)),
            Value::Map(entries) => entries.borrow().values().for_each(|v| collect(v, out)),
            _ => {}
        }
    }
    collect(&data, &mut paths);
    let mut buffer = Vec::new();
    for path in paths {
        if let Ok(bytes) = fs::read(&path) {
            buffer.extend_from_slice(path.as_bytes());
            buffer.push(0);
            buffer.extend_from_slice(&bytes);
            buffer.push(0);
        }
    }
    if buffer.is_empty() {
        String::new()
    } else {
        gloam_ai::provenance::source_hash(&String::from_utf8_lossy(&buffer))
    }
}

fn pick_dir(base: &Path, name: &str) -> PathBuf {
    let first = base.join(name);
    if !first.exists() {
        return first;
    }
    let mut n = 2;
    loop {
        let candidate = base.join(format!("{name}-{n}"));
        if !candidate.exists() {
            return candidate;
        }
        n += 1;
    }
}

/// `__train_start(name, config)` → experiment map; creates `runs/<name>/`.
pub(crate) fn builtin_start(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("train.start() expects 2 arguments, got {}", args.len()));
    }
    let name = text("train.start", &args[0])?;
    validate_name(name)?;
    if !matches!(args[1], Value::Map(_)) {
        return Err(format!("train.start(): config must be a map, got {}", args[1].type_name()));
    }
    let config = &args[1];
    let config_json = json::encode(config)?;
    let base = PathBuf::from("runs");
    fs::create_dir_all(&base).map_err(|e| format!("cannot create {}: {e}", base.display()))?;
    let dir = pick_dir(&base, name);
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;

    let dir_text = dir.display().to_string();
    let config_path = dir.join("config.json");
    fs::write(&config_path, &config_json).map_err(|e| format!("cannot write {}: {e}", config_path.display()))?;

    let started_at = now_unix();
    let seed = get_cloned(config, "seed").unwrap_or(Value::Nil);
    let config_hash = gloam_ai::provenance::source_hash(&config_json);
    let data_hash = data_hash(config);
    let meta = map_of(vec![
        ("name", Value::str(name)),
        ("dir", Value::str(&dir_text)),
        ("started_at", Value::Int(started_at as i64)),
        ("seed", seed.clone()),
        ("config_hash", Value::str(&config_hash)),
        ("data_hash", Value::str(&data_hash)),
    ]);
    let meta_path = dir.join("meta.json");
    fs::write(&meta_path, json::encode(&meta)?).map_err(|e| format!("cannot write {}: {e}", meta_path.display()))?;

    // One line per experiment in runs/index.jsonl, for `gloam train list`.
    let index_path = base.join("index.jsonl");
    let mut index = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&index_path)
        .map_err(|e| format!("cannot open {}: {e}", index_path.display()))?;
    writeln!(index, "{}", json::encode(&meta)?).map_err(|e| format!("cannot write {}: {e}", index_path.display()))?;

    let experiment = map_of(vec![
        ("name", Value::str(name)),
        ("dir", Value::str(&dir_text)),
        ("started_at", Value::Int(started_at as i64)),
        ("seed", seed),
        ("config_hash", Value::str(&config_hash)),
        ("data_hash", Value::str(&data_hash)),
        ("config_path", Value::str(&config_path.display().to_string())),
        ("meta_path", Value::str(&meta_path.display().to_string())),
        ("log_path", Value::str(&dir.join("command.log").display().to_string())),
        ("metrics_path", Value::str(&dir.join("metrics.jsonl").display().to_string())),
        ("result_path", Value::str(&dir.join("result.json").display().to_string())),
    ]);
    Ok(experiment)
}

/// `__train_exec(dir, command, args)` → `{code, stdout, stderr}`; also appends the
/// command and its output to `<dir>/command.log`.
/// Run a command and capture its output. Blocked in sandbox mode.
pub(crate) fn run_command(command: &str, argv: &[String]) -> Result<(i32, String, String), String> {
    if crate::builtins::sandbox_enabled() {
        return Err("sandbox: running commands is disabled".to_owned());
    }
    let output = Command::new(command).args(argv).output();
    match output {
        Ok(output) => Ok((
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )),
        Err(e) => Err(format!("cannot run '{command}': {e}")),
    }
}

/// The user-facing `exec(command, args)` → `{code, stdout, stderr}`.
pub(crate) fn builtin_exec_plain(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("exec() expects 2 arguments, got {}", args.len()));
    }
    let command = text("exec", &args[0])?;
    let Value::List(items) = &args[1] else {
        return Err("exec(): args must be a list of str".to_owned());
    };
    let mut argv = Vec::new();
    for item in items.borrow().iter() {
        argv.push(text("exec", item)?.to_string());
    }
    let (code, stdout, stderr) = run_command(command, &argv)?;
    Ok(map_of(vec![
        ("code", Value::Int(code as i64)),
        ("stdout", Value::str(&stdout)),
        ("stderr", Value::str(&stderr)),
    ]))
}

pub(crate) fn builtin_exec(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("train.exec() expects 3 arguments, got {}", args.len()));
    }
    let dir = text("train.exec", &args[0])?;
    let command = text("train.exec", &args[1])?;
    let Value::List(items) = &args[2] else {
        return Err("train.exec(): args must be a list of str".to_owned());
    };
    let mut argv = Vec::new();
    for item in items.borrow().iter() {
        argv.push(text("train.exec", item)?.to_string());
    }
    let manifest_dir = PathBuf::from(dir);
    fs::create_dir_all(&manifest_dir).map_err(|e| format!("cannot create {dir}: {e}"))?;
    let log_path = manifest_dir.join("command.log");
    let mut log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| format!("cannot open {}: {e}", log_path.display()))?;
    let _ = writeln!(log, "$ {command} {}", argv.join(" "));
    let (code, stdout, stderr) = match run_command(command, &argv) {
        Ok(result) => result,
        Err(message) => {
            let _ = writeln!(log, "[error] {message}");
            return Err(message);
        }
    };
    let _ = log.write_all(stdout.as_bytes());
    if !stdout.is_empty() && !stdout.ends_with('\n') {
        let _ = writeln!(log);
    }
    let _ = log.write_all(stderr.as_bytes());
    if !stderr.is_empty() && !stderr.ends_with('\n') {
        let _ = writeln!(log);
    }
    let _ = writeln!(log, "[exit {code}]");
    Ok(map_of(vec![
        ("code", Value::Int(code as i64)),
        ("stdout", Value::str(&stdout)),
        ("stderr", Value::str(&stderr)),
    ]))
}

/// `__train_metric(dir, step, name, value)`: append one JSON line to metrics.jsonl.
pub(crate) fn builtin_metric(args: &[Value]) -> Result<Value, String> {
    if args.len() != 4 {
        return Err(format!("train.metric() expects 4 arguments, got {}", args.len()));
    }
    let dir = text("train.metric", &args[0])?;
    let Value::Int(step) = args[1] else {
        return Err("train.metric(): step must be an int".to_owned());
    };
    let name = text("train.metric", &args[2])?;
    let entry = map_of(vec![
        ("step", Value::Int(step)),
        ("name", Value::str(name)),
        ("value", args[3].clone()),
        ("time", Value::Int(now_unix() as i64)),
    ]);
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {dir}: {e}"))?;
    let path = Path::new(dir).join("metrics.jsonl");
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    writeln!(file, "{}", json::encode(&entry)?).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(Value::Nil)
}

/// `__train_finish(dir, result)`: write result.json (with `finished_at`).
pub(crate) fn builtin_finish(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("train.finish() expects 2 arguments, got {}", args.len()));
    }
    let dir = text("train.finish", &args[0])?;
    let Value::Map(entries) = &args[1] else {
        return Err("train.finish(): result must be a map".to_owned());
    };
    let mut result = entries.borrow().clone();
    result.insert(Key::Str("finished_at".into()), Value::Int(now_unix() as i64));
    let path = Path::new(dir).join("result.json");
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {dir}: {e}"))?;
    fs::write(&path, json::encode(&Value::new_map(result))?)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(Value::Nil)
}

/// `__train_runs()` → list of experiment metadata maps from `runs/index.jsonl`.
pub(crate) fn builtin_runs(args: &[Value]) -> Result<Value, String> {
    if !args.is_empty() {
        return Err(format!("train.runs() expects 0 arguments, got {}", args.len()));
    }
    let path = Path::new("runs").join("index.jsonl");
    let Ok(text) = fs::read_to_string(&path) else {
        return Ok(Value::new_list(Vec::new()));
    };
    let mut runs = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        runs.push(json::decode(line)?);
    }
    Ok(Value::new_list(runs))
}

/// Human-readable lines for `gloam train list`, one per recorded experiment.
pub fn list_runs() -> Result<Vec<String>, String> {
    let path = Path::new("runs").join("index.jsonl");
    let Ok(text) = fs::read_to_string(&path) else {
        return Ok(Vec::new());
    };
    let mut lines = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let value = json::decode(line)?;
        let field = |key: &str| string_field(&value, key).unwrap_or_default();
        let seed = match get_cloned(&value, "seed") {
            Some(Value::Int(n)) => n.to_string(),
            _ => "-".to_owned(),
        };
        let config_hash = field("config_hash");
        let data_hash = field("data_hash");
        lines.push(format!(
            "{}\tseed {}\tconfig {}\tdata {}\t{}",
            field("name"),
            seed,
            &config_hash[..config_hash.len().min(8)],
            &data_hash[..data_hash.len().min(8)],
            field("dir"),
        ));
    }
    Ok(lines)
}

// ---- in-process model training / inspection (gloam_ai::model) ----

fn model_store() -> Result<ModelStore, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cannot find the current directory: {e}"))?;
    Ok(ModelStore::in_project(&cwd))
}

fn cell_text(caller: &str, value: &Value) -> Result<String, String> {
    match value {
        Value::Str(s) => Ok(s.to_string()),
        Value::Int(n) => Ok(n.to_string()),
        Value::Float(x) => Ok(x.to_string()),
        Value::Bool(b) => Ok(b.to_string()),
        other => Err(format!("{caller}: a {} cannot be used as a table cell", other.type_name())),
    }
}

fn map_key_text(key: &Key) -> String {
    match key {
        Key::Str(s) => s.to_string(),
        Key::Int(n) => n.to_string(),
        Key::Bool(b) => b.to_string(),
    }
}

fn rows_from_value(caller: &str, value: &Value) -> Result<Vec<BTreeMap<String, String>>, String> {
    let Value::List(items) = value else {
        return Err(format!("{caller}: rows must be a list of maps (e.g. from read_csv)"));
    };
    let mut rows = Vec::new();
    for (index, item) in items.borrow().iter().enumerate() {
        let Value::Map(entries) = item else {
            return Err(format!("{caller}: row {index} must be a map, got {}", item.type_name()));
        };
        let mut row = BTreeMap::new();
        for (key, cell) in entries.borrow().iter() {
            let text = cell_text(caller, cell).map_err(|e| format!("{e} (row {index}, column '{}')", map_key_text(key)))?;
            row.insert(map_key_text(key), text);
        }
        rows.push(row);
    }
    Ok(rows)
}

fn row_from_value(caller: &str, value: &Value) -> Result<BTreeMap<String, String>, String> {
    let Value::Map(entries) = value else {
        return Err(format!("{caller}: row must be a map of feature values, got {}", value.type_name()));
    };
    let mut row = BTreeMap::new();
    for (key, cell) in entries.borrow().iter() {
        let text = cell_text(caller, cell)?;
        row.insert(map_key_text(key), text);
    }
    Ok(row)
}

fn value_to_ai_json(value: &Value) -> Result<AiJson, String> {
    AiJson::parse(&json::encode(value)?)
}

fn ai_json_to_value(value: &AiJson) -> Result<Value, String> {
    json::decode(&value.compact())
}

fn summary_value(model: &model::Model, store: &ModelStore) -> Result<Value, String> {
    let value = ai_json_to_value(&model.summary_json())?;
    if let Value::Map(entries) = &value {
        entries
            .borrow_mut()
            .insert(Key::Str("path".into()), Value::str(&store.path_for(&model.name).display().to_string()));
    }
    Ok(value)
}

/// `__train_fit(name, rows, config)` → model summary map; trains and saves `.gloam/models/<name>.json`.
pub(crate) fn builtin_fit(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("train.fit() expects 3 arguments, got {}", args.len()));
    }
    let name = text("train.fit", &args[0])?;
    let rows = rows_from_value("train.fit", &args[1])?;
    let config_json = value_to_ai_json(&args[2]).map_err(|e| format!("train.fit: invalid config: {e}"))?;
    let config = TrainConfig::from_json(&config_json)?;
    let fitted = model::fit(name, &rows, &config)?;
    let store = model_store()?;
    store.save(&fitted).map_err(|e| format!("train.fit: {e}"))?;
    summary_value(&fitted, &store)
}

/// `__train_models()` → list of model summary maps under `.gloam/models/`.
pub(crate) fn builtin_models(args: &[Value]) -> Result<Value, String> {
    if !args.is_empty() {
        return Err(format!("train.models() expects 0 arguments, got {}", args.len()));
    }
    let store = model_store()?;
    let mut models = Vec::new();
    for model in store.list()? {
        models.push(summary_value(&model, &store)?);
    }
    Ok(Value::new_list(models))
}

/// `__train_model(name)` → model summary map (architecture, hyperparameters, metrics).
pub(crate) fn builtin_model(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("train.model() expects 1 argument, got {}", args.len()));
    }
    let name = text("train.model", &args[0])?;
    let store = model_store()?;
    let model = store.load(name)?;
    summary_value(&model, &store)
}

/// `__train_weights(name, layer)`: layer < 0 means all layers; raw weights and biases.
pub(crate) fn builtin_params(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("train.weights() expects 2 arguments, got {}", args.len()));
    }
    let name = text("train.weights", &args[0])?;
    let Value::Int(layer) = args[1] else {
        return Err("train.weights(): layer must be an int (-1 for all layers)".to_owned());
    };
    let selected = if layer < 0 { None } else { Some(layer as usize) };
    let store = model_store()?;
    let model = store.load(name)?;
    ai_json_to_value(&model.params_json(selected)?)
}

/// `__train_predict(name, row)` → `{label, confidence, probs: {class: p}}`.
pub(crate) fn builtin_predict(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("train.predict() expects 2 arguments, got {}", args.len()));
    }
    let name = text("train.predict", &args[0])?;
    let row = row_from_value("train.predict", &args[1])?;
    let store = model_store()?;
    let model = store.load(name)?;
    let prediction = model.predict_row(&row).map_err(|e| format!("train.predict: {e}"))?;
    let mut probs = BTreeMap::new();
    for (class, prob) in model.classes.iter().zip(prediction.probs.iter()) {
        probs.insert(Key::Str(class.as_str().into()), Value::Float(*prob));
    }
    Ok(map_of(vec![
        ("label", Value::str(&prediction.label)),
        ("confidence", Value::Float(prediction.confidence)),
        ("probs", Value::new_map(probs)),
    ]))
}

/// `std/train` module: `import "std/train";` exposes `train.*`. Method syntax
/// `train.start(n, c)` is sugar for `start(train, n, c)`, so the module defines
/// top-level functions that ignore the receiver.
pub const STD_TRAIN: &str = r#"
fn __std_train_start(_train: any, name: str, config: any) -> any => __train_start(name, config);
fn __std_train_exec(_train: any, exp: any, command: str, args: [str]) -> any => __train_exec(exp["dir"], command, args);
fn __std_train_metric(_train: any, exp: any, step: int, name: str, value: any) -> nil => __train_metric(exp["dir"], step, name, value);
fn __std_train_finish(_train: any, exp: any, result: any) -> nil => __train_finish(exp["dir"], result);
fn __std_train_metrics(_train: any, exp: any) -> [any] => read_jsonl(exp["metrics_path"]);
fn __std_train_runs(_train: any) -> [any] => __train_runs();
fn __std_train_run(_train: any, name: str, config: any, command: str, args: [str]) -> any {
    let exp = __train_start(name, config);
    let r = __train_exec(exp["dir"], command, args);
    __train_finish(exp["dir"], {"exit_code": r["code"]});
    return {"experiment": exp, "exit_code": r["code"], "stdout": r["stdout"], "stderr": r["stderr"]};
}
// In-process MLP classifier training on tables (`read_csv` rows); models are saved
// under .gloam/models/<name>.json.
fn __std_train_fit(_train: any, name: str, rows: [any], config: any) -> any => __train_fit(name, rows, config);
fn __std_train_models(_train: any) -> [any] => __train_models();
fn __std_train_model(_train: any, name: str) -> any => __train_model(name);
fn __std_train_weights(_train: any, name: str) -> any => __train_weights(name, -1);
// Backwards-compatible aliases from when `weights` was called `params`.
fn __std_train_params(_train: any, name: str) -> any => __train_weights(name, -1);
fn __std_train_layer_params(_train: any, name: str, index: int) -> any => __train_weights(name, index);
fn __std_train_layer_weights(_train: any, name: str, index: int) -> any => __train_weights(name, index);
fn __std_train_predict(_train: any, name: str, row: any) -> any => __train_predict(name, row);
let train = {};
"#;

pub fn std_module(path: &str) -> Option<&'static str> {
    match path {
        "std/train" => Some(STD_TRAIN),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_names() {
        assert!(validate_name("iris_mlp-1").is_ok());
        assert!(validate_name("").is_err());
        assert!(validate_name("../x").is_err());
        assert!(validate_name("a b").is_err());
        assert_eq!(string_field(&map_of(vec![("a", Value::str("x"))]), "a").as_deref(), Some("x"));
    }
}
