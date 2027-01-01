//! Built-in functions: runtime implementations and their static typing rules.
//!
//! | name | type rule |
//! | --- | --- |
//! | `print(...)` | any arguments -> nil |
//! | `len(x)` | str / [T] / {K: V} -> int |
//! | `typeof(x)`, `str(x)` | any -> str |
//! | `to_float(x)`, `to_int(x)` | int / float / str -> float / int |
//! | `push(xs, x)` | [T], T -> nil |
//! | `pop(xs)` | [T] -> T |
//! | `keys(m)` | {K: V} -> [K] |
//! | `contains(c, x)` | [T], T / {K: V}, K / str, str -> bool |
//! | `read_lines(path)` | str -> [str] |
//! | `args()` | -> [str], what follows the script path on the command line |
//! | `split(s, sep)` | str, str -> [str] |
//! | `trim(s)`, `replace(s, from, to)` | str... -> str |
//! | `starts_with(s, prefix)` | str, str -> bool |
//! | `sum(xs)`, `avg(xs)` | [T] -> T for int / float / duration; int averages truncate |
//! | `min(xs)`, `max(xs)` | [T] -> T for int / float / duration / str |
//! | `sort(xs)` | [T] -> [T], a sorted copy |
//!
//! `sum`, `avg`, `min` and `max` reject an empty list: its element type is unknown
//! at run time.
//!
//! | `map(xs, f)`, `filter(xs, f)`, `reduce(xs, start, f)` | written in Gloam, see `PRELUDE` |
//! | `fail(msg)` | raises a runtime error |
//! | `write_file(path, text)`, `append_file(path, text)` | str, str -> nil |
//! | `to_json(x)`, `from_json(s)` | any -> str, str -> any |
//!
//! `@str` (f-strings), `@ms`, `@match` and `@timeline` are what `3s`, `match` and `expect timeline`
//! are rewritten to.

use crate::ast::Type;
use crate::error::{Error, Span};
use crate::json;
use crate::pattern;
use crate::timeline;
use crate::value::{Key, Native, Value};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

pub const NATIVES: &[Native] = &[
    Native { name: "print", f: print },
    Native { name: "len", f: len },
    Native { name: "typeof", f: type_of },
    Native { name: "str", f: to_str },
    Native { name: "to_float", f: to_float },
    Native { name: "to_int", f: to_int },
    Native { name: "push", f: push },
    Native { name: "pop", f: pop },
    Native { name: "keys", f: keys },
    Native { name: "contains", f: contains },
    Native { name: "read_lines", f: read_lines },
    Native { name: "args", f: script_args },
    Native { name: "split", f: split },
    Native { name: "trim", f: trim },
    Native { name: "starts_with", f: starts_with },
    Native { name: "replace", f: replace },
    Native { name: "ends_with", f: ends_with },
    Native { name: "upper", f: upper },
    Native { name: "lower", f: lower },
    Native { name: "find", f: find },
    Native { name: "index_of", f: index_of },
    Native { name: "join", f: join },
    Native { name: "chars", f: chars },
    Native { name: "repeat", f: repeat },
    Native { name: "ord", f: ord },
    Native { name: "chr", f: chr },
    Native { name: "slice", f: slice },
    Native { name: "values", f: values },
    Native { name: "entries", f: entries },
    Native { name: "delete", f: delete },
    Native { name: "concat", f: concat },
    Native { name: "unique", f: unique },
    Native { name: "zip", f: zip },
    Native { name: "enumerate", f: enumerate },
    Native { name: "abs", f: abs },
    Native { name: "floor", f: floor },
    Native { name: "ceil", f: ceil },
    Native { name: "round", f: round },
    Native { name: "sqrt", f: sqrt },
    Native { name: "sin", f: sin },
    Native { name: "cos", f: cos },
    Native { name: "pow", f: pow },
    Native { name: "now", f: now },
    Native { name: "parse_time", f: parse_time },
    Native { name: "format_time", f: format_time },
    Native { name: "sleep", f: sleep },
    Native { name: "sum", f: sum },
    Native { name: "avg", f: avg },
    Native { name: "min", f: min },
    Native { name: "max", f: max },
    Native { name: "sort", f: sort },
    // `@` cannot appear in a Gloam identifier, so user code cannot shadow these.
    Native { name: "@ms", f: as_duration },
    Native { name: "@str", f: to_str },
    Native { name: "@fmt", f: format_value },
    // Placeholders: the prelude replaces them, since natives cannot call closures.
    Native { name: "map", f: from_prelude },
    Native { name: "filter", f: from_prelude },
    Native { name: "reduce", f: from_prelude },
    Native { name: "sort_by", f: from_prelude },
    Native { name: "fail", f: fail },
    Native { name: "write_file", f: write_file },
    Native { name: "append_file", f: append_file },
    Native { name: "to_json", f: to_json },
    Native { name: "from_json", f: from_json },
    Native { name: "@match", f: match_line },
    Native { name: "@timeline", f: expect_timeline },
    Native { name: "__ai_ask", f: crate::ai::builtin_ask },
    Native { name: "__ai_classify", f: crate::ai::builtin_classify },
    Native { name: "__ai_extract", f: crate::ai::builtin_extract },
    Native { name: "__ai_judge", f: crate::ai::builtin_judge },
    Native { name: "__ai_vote", f: crate::ai::builtin_vote },
    Native { name: "__ai_chat", f: crate::ai::builtin_chat },
    Native { name: "exec", f: exec_command },
    Native { name: "env", f: env_var },
    Native { name: "exists", f: path_exists },
    Native { name: "mkdir", f: make_dir },
    Native { name: "read_text", f: read_text },
    Native { name: "read_csv", f: read_csv },
    Native { name: "read_jsonl", f: read_jsonl },
    Native { name: "write_jsonl", f: write_jsonl },
    Native { name: "__train_start", f: crate::train::builtin_start },
    Native { name: "__train_exec", f: crate::train::builtin_exec },
    Native { name: "__train_metric", f: crate::train::builtin_metric },
    Native { name: "__train_finish", f: crate::train::builtin_finish },
    Native { name: "__train_runs", f: crate::train::builtin_runs },
    Native { name: "__train_fit", f: crate::train::builtin_fit },
    Native { name: "__train_models", f: crate::train::builtin_models },
    Native { name: "__train_model", f: crate::train::builtin_model },
    Native { name: "__train_weights", f: crate::train::builtin_params },
    Native { name: "__train_predict", f: crate::train::builtin_predict },
    Native { name: "__nn_tensor", f: crate::nn::builtin_tensor },
    Native { name: "__nn_zeros", f: crate::nn::builtin_zeros },
    Native { name: "__nn_ones", f: crate::nn::builtin_ones },
    Native { name: "__nn_shape", f: crate::nn::builtin_shape },
    Native { name: "__nn_item", f: crate::nn::builtin_item },
    Native { name: "__nn_tolist", f: crate::nn::builtin_tolist },
    Native { name: "__nn_matmul", f: crate::nn::builtin_matmul },
    Native { name: "__nn_transpose", f: crate::nn::builtin_transpose },
    Native { name: "__nn_relu", f: crate::nn::builtin_relu },
    Native { name: "__nn_tanh", f: crate::nn::builtin_tanh },
    Native { name: "__nn_softmax", f: crate::nn::builtin_softmax },
    Native { name: "__nn_cross_entropy", f: crate::nn::builtin_cross_entropy },
    Native { name: "__nn_linear", f: crate::nn::builtin_linear },
    Native { name: "__nn_sequential", f: crate::nn::builtin_sequential },
    Native { name: "__nn_forward", f: crate::nn::builtin_forward },
    Native { name: "__nn_params", f: crate::nn::builtin_params },
    Native { name: "__nn_grad", f: crate::nn::builtin_grad },
    Native { name: "__nn_sgd", f: crate::nn::builtin_sgd },
    Native { name: "__nn_adamw", f: crate::nn::builtin_adamw },
    Native { name: "__nn_step", f: crate::nn::builtin_step },
    Native { name: "__nn_accuracy", f: crate::nn::builtin_accuracy },
    Native { name: "__nn_seed", f: crate::nn::builtin_seed },
    Native { name: "__nn_f32", f: crate::nn::builtin_f32 },
    Native { name: "__nn_f64", f: crate::nn::builtin_f64 },
    Native { name: "__nn_reshape", f: crate::nn::builtin_reshape },
    Native { name: "__nn_permute", f: crate::nn::builtin_permute },
    Native { name: "__nn_matmul_t", f: crate::nn::builtin_matmul_t },
    Native { name: "__nn_batched_matmul", f: crate::nn::builtin_batched_matmul },
    Native { name: "__nn_slice", f: crate::nn::builtin_slice },
    Native { name: "__nn_concat", f: crate::nn::builtin_concat },
    Native { name: "__nn_mean", f: crate::nn::builtin_mean },
    Native { name: "__nn_sigmoid", f: crate::nn::builtin_sigmoid },
    Native { name: "__nn_sqrt", f: crate::nn::builtin_sqrt },
    Native { name: "__nn_ones_param", f: crate::nn::builtin_ones_param },
    Native { name: "__nn_rms_norm", f: crate::nn::builtin_rms_norm },
    Native { name: "__nn_rope", f: crate::nn::builtin_rope },
    Native { name: "__nn_swiglu", f: crate::nn::builtin_swiglu },
    Native { name: "__regex_is_match", f: crate::regex::builtin_is_match },
    Native { name: "__regex_find", f: crate::regex::builtin_find },
    Native { name: "__regex_find_all", f: crate::regex::builtin_find_all },
    Native { name: "__regex_replace", f: crate::regex::builtin_replace },
    Native { name: "__regex_split", f: crate::regex::builtin_split },
    Native { name: "__nn_table", f: crate::nn::builtin_table },
    Native { name: "__nn_select", f: crate::nn::builtin_select },
    Native { name: "__nn_randperm", f: crate::nn::builtin_randperm },
    Native { name: "__nn_save", f: crate::nn::builtin_save },
    Native { name: "__nn_load", f: crate::nn::builtin_load },
    Native { name: "__nn_pos_embed", f: crate::nn::builtin_pos_embed },
    Native { name: "__nn_generate", f: crate::nn::builtin_generate },
    Native { name: "__nn_bpe", f: crate::nn::builtin_bpe },
    Native { name: "__nn_gelu", f: crate::nn::builtin_gelu },
    Native { name: "__nn_flatten", f: crate::nn::builtin_flatten },
    Native { name: "__nn_layer_norm", f: crate::nn::builtin_layer_norm },
    Native { name: "__nn_embedding", f: crate::nn::builtin_embedding },
    Native { name: "__nn_attention", f: crate::nn::builtin_attention },
    Native { name: "__nn_transformer_block", f: crate::nn::builtin_transformer_block },
    Native { name: "__nn_conv2d", f: crate::nn::builtin_conv2d },
    Native { name: "__nn_dropout", f: crate::nn::builtin_dropout },
    Native { name: "__nn_train", f: crate::nn::builtin_train },
    Native { name: "__nn_eval", f: crate::nn::builtin_eval },
    Native { name: "__nn_tokenizer", f: crate::nn::builtin_tokenizer },
    Native { name: "__nn_encode", f: crate::nn::builtin_encode },
    Native { name: "__nn_decode", f: crate::nn::builtin_decode },
    Native { name: "__nn_save_tokenizer", f: crate::nn::builtin_save_tokenizer },
    Native { name: "__nn_load_tokenizer", f: crate::nn::builtin_load_tokenizer },
    Native { name: "__nn_save_safetensors", f: crate::nn::builtin_save_safetensors },
    Native { name: "__nn_load_safetensors", f: crate::nn::builtin_load_safetensors },
    Native { name: "__gpu_available", f: crate::gpu::builtin_available },
    Native { name: "__gpu_device", f: crate::gpu::builtin_device },
    Native { name: "__gpu_device_count", f: crate::gpu::builtin_device_count },
    Native { name: "__gpu_from_list", f: crate::gpu::builtin_from_list },
    Native { name: "__gpu_upload", f: crate::gpu::builtin_upload },
    Native { name: "__gpu_download", f: crate::gpu::builtin_download },
    Native { name: "__gpu_dims", f: crate::gpu::builtin_dims },
    Native { name: "__gpu_value", f: crate::gpu::builtin_value },
    Native { name: "__gpu_to_list", f: crate::gpu::builtin_to_list },
    Native { name: "__gpu_mm", f: crate::gpu::builtin_mm },
    Native { name: "__gpu_activation", f: crate::gpu::builtin_activation },
    Native { name: "__gpu_normalize", f: crate::gpu::builtin_normalize },
    Native { name: "__gpu_loss", f: crate::gpu::builtin_loss },
    Native { name: "__gpu_view", f: crate::gpu::builtin_view },
    Native { name: "__gpu_transpose", f: crate::gpu::builtin_transpose },
    Native { name: "__gpu_set_seed", f: crate::gpu::builtin_set_seed },
    Native { name: "__gpu_dense", f: crate::gpu::builtin_dense },
    Native { name: "__gpu_norm", f: crate::gpu::builtin_norm },
    Native { name: "__gpu_net", f: crate::gpu::builtin_net },
    Native { name: "__gpu_fwd", f: crate::gpu::builtin_fwd },
    Native { name: "__gpu_trainable", f: crate::gpu::builtin_trainable },
    Native { name: "__gpu_opt_sgd", f: crate::gpu::builtin_opt_sgd },
    Native { name: "__gpu_opt_adamw", f: crate::gpu::builtin_opt_adamw },
    Native { name: "__gpu_update", f: crate::gpu::builtin_update },
    Native { name: "__gpu_score", f: crate::gpu::builtin_score },
    Native { name: "__gpu_dataset", f: crate::gpu::builtin_dataset },
    Native { name: "__gpu_batch", f: crate::gpu::builtin_batch },
    Native { name: "__gpu_perm", f: crate::gpu::builtin_perm },
    Native { name: "__gpu_conv", f: crate::gpu::builtin_conv },
    Native { name: "__gpu_embed", f: crate::gpu::builtin_embed },
    Native { name: "__gpu_self_attention", f: crate::gpu::builtin_self_attention },
    Native { name: "__gpu_block", f: crate::gpu::builtin_block },
    Native { name: "__gpu_drop", f: crate::gpu::builtin_drop },
    Native { name: "__gpu_set_training", f: crate::gpu::builtin_set_training },
    Native { name: "__gpu_pos_embed", f: crate::gpu::builtin_pos_embed },
    Native { name: "__gpu_generate", f: crate::gpu::builtin_generate },
    Native { name: "__gpu_set_lr", f: crate::gpu::builtin_set_lr },
    Native { name: "__gpu_set_clip", f: crate::gpu::builtin_set_clip },
    Native { name: "__gpu_rms_norm", f: crate::gpu::builtin_rms_norm },
    Native { name: "__gpu_vesper_block", f: crate::gpu::builtin_vesper_block },
    Native { name: "__gpu_tied_head", f: crate::gpu::builtin_tied_head },
];

/// Built-ins written in Gloam. It is not type checked; `check_call` types its functions.
pub const PRELUDE: &str = "
fn map(xs, f) { let out = []; for x in xs { out.push(f(x)); } return out; }
fn filter(xs, f) { let out = []; for x in xs { if f(x) { out.push(x); } } return out; }
fn reduce(xs, total, f) { for x in xs { total = f(total, x); } return total; }
fn sort_by(xs, cmp) {
    let n = len(xs);
    if n <= 1 { return xs; }
    let mid = n / 2;
    let left = sort_by(slice(xs, 0, mid), cmp);
    let right = sort_by(slice(xs, mid, n), cmp);
    let out = [];
    let i = 0;
    let j = 0;
    while i < len(left) && j < len(right) {
        if cmp(left[i], right[j]) <= 0 { out.push(left[i]); i += 1; }
        else { out.push(right[j]); j += 1; }
    }
    while i < len(left) { out.push(left[i]); i += 1; }
    while j < len(right) { out.push(right[j]); j += 1; }
    return out;
}
";

thread_local! {
    static CAPTURE: RefCell<Option<String>> = const { RefCell::new(None) };
    static ARGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static SANDBOX: Cell<bool> = const { Cell::new(false) };
}

/// Sandbox mode (`gloam --sandbox`, `gloam do`): file writes are refused and reads
/// must stay under the current directory.
pub fn set_sandbox(on: bool) {
    SANDBOX.with(|s| s.set(on));
}

pub fn sandbox_enabled() -> bool {
    SANDBOX.with(Cell::get)
}

fn check_read_path(path: &str) -> Result<(), String> {
    if !sandbox_enabled() {
        return Ok(());
    }
    let cwd = std::env::current_dir().map_err(|e| format!("cannot find the current directory: {e}"))?;
    let cwd = cwd.canonicalize().map_err(|e| format!("cannot resolve current directory: {e}"))?;
    let target = Path::new(path)
        .canonicalize()
        .map_err(|e| format!("sandbox: cannot read '{path}': {e}"))?;
    if target.starts_with(&cwd) {
        Ok(())
    } else {
        Err(format!("sandbox: reading '{path}' outside the working directory is not allowed"))
    }
}

/// What `args()` returns to scripts run on the current thread.
pub fn set_args(args: Vec<String>) {
    ARGS.with(|a| *a.borrow_mut() = args);
}

/// Send `print` output to a buffer instead of stdout (tests, embedding).
pub fn start_capture() {
    CAPTURE.with(|c| *c.borrow_mut() = Some(String::new()));
}

/// Stop capturing and return what was printed.
pub fn take_capture() -> String {
    CAPTURE.with(|c| c.borrow_mut().take().unwrap_or_default())
}

fn emit(line: &str) {
    CAPTURE.with(|c| match c.borrow_mut().as_mut() {
        Some(buf) => {
            buf.push_str(line);
            buf.push('\n');
        }
        None => println!("{line}"),
    });
}

fn arity(name: &str, args: &[Value], n: usize) -> Result<(), String> {
    if args.len() == n {
        Ok(())
    } else {
        Err(format!(
            "{name}() expects {n} argument{}, got {}",
            if n == 1 { "" } else { "s" },
            args.len()
        ))
    }
}

fn wrong(name: &str, want: &str, got: &Value) -> String {
    format!("{name}() expects {want}, got {}", got.type_name())
}

fn print(args: &[Value]) -> Result<Value, String> {
    let parts: Vec<String> = args.iter().map(|v| v.to_string()).collect();
    emit(&parts.join(" "));
    Ok(Value::Nil)
}

fn len(args: &[Value]) -> Result<Value, String> {
    arity("len", args, 1)?;
    let n = match &args[0] {
        Value::Str(s) => s.chars().count(),
        Value::List(l) => l.borrow().len(),
        Value::Map(m) => m.borrow().len(),
        other => return Err(wrong("len", "str, list or map", other)),
    };
    Ok(Value::Int(n as i64))
}

fn type_of(args: &[Value]) -> Result<Value, String> {
    arity("typeof", args, 1)?;
    Ok(Value::str(args[0].type_name()))
}

fn to_str(args: &[Value]) -> Result<Value, String> {
    arity("str", args, 1)?;
    Ok(Value::Str(args[0].to_string().into()))
}

fn format_value(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("@fmt expects 2 arguments, got {}", args.len()));
    }
    let Value::Str(spec) = &args[1] else {
        return Err(format!("@fmt: format spec must be a str, got {}", args[1].type_name()));
    };
    Ok(Value::str(&format_with_spec(&args[0], spec)?))
}

#[derive(Default)]
struct FormatSpec {
    fill: Option<char>,
    align: Option<char>,
    sign: Option<char>,
    width: Option<usize>,
    precision: Option<usize>,
    kind: Option<char>,
}

fn parse_format_spec(spec: &str) -> Result<FormatSpec, String> {
    let chars: Vec<char> = spec.chars().collect();
    let mut i = 0;
    let mut out = FormatSpec::default();
    if chars.len() >= 2 && matches!(chars[1], '<' | '>' | '^') {
        out.fill = Some(chars[0]);
        out.align = Some(chars[1]);
        i = 2;
    } else if i < chars.len() && matches!(chars[i], '<' | '>' | '^') {
        out.align = Some(chars[i]);
        i += 1;
    }
    if i < chars.len() && matches!(chars[i], '+' | '-' | ' ') {
        out.sign = Some(chars[i]);
        i += 1;
    }
    if i < chars.len() && chars[i] == '0' {
        if out.fill.is_none() {
            out.fill = Some('0');
        }
        if out.align.is_none() {
            out.align = Some('>');
        }
        i += 1;
    }
    let start = i;
    while i < chars.len() && chars[i].is_ascii_digit() {
        i += 1;
    }
    if i > start {
        let text: String = chars[start..i].iter().collect();
        out.width = Some(text.parse().map_err(|_| format!("invalid format spec '{spec}'"))?);
    }
    if i < chars.len() && chars[i] == '.' {
        i += 1;
        let start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return Err(format!("invalid format spec '{spec}': '.' needs digits"));
        }
        let text: String = chars[start..i].iter().collect();
        out.precision = Some(text.parse().map_err(|_| format!("invalid format spec '{spec}'"))?);
    }
    if i < chars.len() {
        let kind = chars[i];
        if "fFeEgGdsxX%".contains(kind) {
            out.kind = Some(kind);
            i += 1;
        } else {
            return Err(format!("invalid format spec '{spec}': unexpected '{kind}'"));
        }
    }
    if i != chars.len() {
        return Err(format!("invalid format spec '{spec}'"));
    }
    Ok(out)
}

fn format_exp(x: f64, precision: usize, upper: bool) -> String {
    let text = format!("{:.*e}", precision, x);
    if upper {
        text.to_uppercase()
    } else {
        text
    }
}

fn format_general(x: f64, precision: usize, upper: bool) -> String {
    let abs = x.abs();
    let text = if abs != 0.0 && (abs < 1e-4 || abs >= 10f64.powi(precision as i32)) {
        format_exp(x, precision.saturating_sub(1), upper)
    } else {
        format!("{:.*}", precision, x)
    };
    if upper {
        text.to_uppercase()
    } else {
        text
    }
}

fn format_with_spec(value: &Value, spec: &str) -> Result<String, String> {
    let s = parse_format_spec(spec)?;
    let mut numeric = false;
    let mut raw: String = match (&s.kind, value) {
        (Some('s'), Value::Str(text)) => text.to_string(),
        (Some('s'), other) => other.to_string(),
        (None, Value::Str(text)) => {
            if s.precision.is_some() {
                return Err(format!("precision is not allowed for str with spec '{spec}'"));
            }
            text.to_string()
        }
        (None, Value::Bool(b)) => b.to_string(),
        (None, Value::Nil) => "nil".to_owned(),
        (None, Value::Int(n)) if s.precision.is_none() => {
            numeric = true;
            n.to_string()
        }
        (None, Value::Float(x)) if s.precision.is_none() => {
            numeric = true;
            crate::value::format_float(*x)
        }
        (None, Value::Float(x)) => {
            numeric = true;
            format!("{:.*}", s.precision.unwrap_or(6), x)
        }
        (kind, Value::Int(n)) => {
            numeric = true;
            match kind.unwrap_or('d') {
                'd' => n.to_string(),
                'x' => format!("{:x}", n),
                'X' => format!("{:X}", n),
                'f' | 'F' => format!("{:.*}", s.precision.unwrap_or(6), *n as f64),
                'e' => format_exp(*n as f64, s.precision.unwrap_or(6), false),
                'E' => format_exp(*n as f64, s.precision.unwrap_or(6), true),
                'g' => format_general(*n as f64, s.precision.unwrap_or(6), false),
                'G' => format_general(*n as f64, s.precision.unwrap_or(6), true),
                '%' => format!("{:.*}%", s.precision.unwrap_or(6), *n as f64 * 100.0),
                other => return Err(format!("invalid format type '{other}' for int")),
            }
        }
        (kind, Value::Float(x)) => {
            numeric = true;
            match kind.unwrap_or('f') {
                'f' | 'F' => format!("{:.*}", s.precision.unwrap_or(6), x),
                'e' => format_exp(*x, s.precision.unwrap_or(6), false),
                'E' => format_exp(*x, s.precision.unwrap_or(6), true),
                'g' => format_general(*x, s.precision.unwrap_or(6), false),
                'G' => format_general(*x, s.precision.unwrap_or(6), true),
                '%' => format!("{:.*}%", s.precision.unwrap_or(6), x * 100.0),
                'd' => return Err(format!("cannot format float with spec '{spec}'")),
                other => return Err(format!("invalid format type '{other}' for float")),
            }
        }
        (kind, other) => {
            if kind.is_some() || s.precision.is_some() {
                return Err(format!(
                    "cannot format {} with spec '{spec}'",
                    other.type_name()
                ));
            }
            other.to_string()
        }
    };
    if numeric && !raw.starts_with('-') {
        match s.sign {
            Some('+') => raw = format!("+{raw}"),
            Some(' ') => raw = format!(" {raw}"),
            _ => {}
        }
    }
    let len = raw.chars().count();
    let width = s.width.unwrap_or(0);
    if len >= width {
        return Ok(raw);
    }
    let pad = width - len;
    let fill = s.fill.unwrap_or(' ');
    let align = s.align.unwrap_or(if numeric { '>' } else { '<' });
    Ok(match align {
        '<' => format!("{raw}{}", fill.to_string().repeat(pad)),
        '^' => {
            let left = pad / 2;
            let right = pad - left;
            format!(
                "{}{raw}{}",
                fill.to_string().repeat(left),
                fill.to_string().repeat(right)
            )
        }
        _ => {
            if fill == '0' && numeric {
                if let Some(rest) = raw.strip_prefix('-') {
                    format!("-{}{rest}", "0".repeat(pad))
                } else if let Some(rest) = raw.strip_prefix('+') {
                    format!("+{}{rest}", "0".repeat(pad))
                } else {
                    format!("{}{raw}", "0".repeat(pad))
                }
            } else {
                format!("{}{raw}", fill.to_string().repeat(pad))
            }
        }
    })
}

fn to_float(args: &[Value]) -> Result<Value, String> {
    arity("to_float", args, 1)?;
    match &args[0] {
        Value::Int(n) => Ok(Value::Float(*n as f64)),
        Value::Float(x) => Ok(Value::Float(*x)),
        Value::Str(s) => s
            .trim()
            .parse::<f64>()
            .map(Value::Float)
            .map_err(|_| format!("cannot parse {s:?} as float")),
        other => Err(wrong("to_float", "int, float or str", other)),
    }
}

fn to_int(args: &[Value]) -> Result<Value, String> {
    arity("to_int", args, 1)?;
    match &args[0] {
        Value::Int(n) => Ok(Value::Int(*n)),
        // Truncates toward zero; NaN, infinities and out-of-range values are errors
        // instead of being silently saturated.
        Value::Float(x) if x.is_finite() && *x >= i64::MIN as f64 && *x < -(i64::MIN as f64) => {
            Ok(Value::Int(*x as i64))
        }
        Value::Float(x) => Err(format!("cannot convert {x} to int")),
        Value::Str(s) => s
            .trim()
            .parse::<i64>()
            .map(Value::Int)
            .map_err(|_| format!("cannot parse {s:?} as int")),
        other => Err(wrong("to_int", "int, float or str", other)),
    }
}

fn push(args: &[Value]) -> Result<Value, String> {
    arity("push", args, 2)?;
    match &args[0] {
        Value::List(l) => {
            l.borrow_mut().push(args[1].clone());
            Ok(Value::Nil)
        }
        other => Err(wrong("push", "a list", other)),
    }
}

fn pop(args: &[Value]) -> Result<Value, String> {
    arity("pop", args, 1)?;
    match &args[0] {
        Value::List(l) => l.borrow_mut().pop().ok_or_else(|| "pop from empty list".to_string()),
        other => Err(wrong("pop", "a list", other)),
    }
}

fn keys(args: &[Value]) -> Result<Value, String> {
    arity("keys", args, 1)?;
    match &args[0] {
        Value::Map(m) => Ok(Value::new_list(m.borrow().keys().map(Key::to_value).collect())),
        other => Err(wrong("keys", "a map", other)),
    }
}

fn contains(args: &[Value]) -> Result<Value, String> {
    arity("contains", args, 2)?;
    let found = match (&args[0], &args[1]) {
        (Value::List(l), x) => l.borrow().contains(x),
        (Value::Map(m), k) => match Key::from_value(k) {
            Ok(key) => m.borrow().contains_key(&key),
            Err(_) => false,
        },
        (Value::Str(s), Value::Str(sub)) => s.contains(&**sub),
        (Value::Str(_), other) => return Err(wrong("contains", "a str to search for", other)),
        (other, _) => return Err(wrong("contains", "list, map or str", other)),
    };
    Ok(Value::Bool(found))
}

fn read_lines(args: &[Value]) -> Result<Value, String> {
    arity("read_lines", args, 1)?;
    match &args[0] {
        Value::Str(path) => {
            check_read_path(path)?;
            // Logs often contain stray bytes, so invalid UTF-8 is replaced, not rejected.
            let bytes = std::fs::read(&**path).map_err(|e| format!("cannot read {path}: {e}"))?;
            let text = String::from_utf8_lossy(&bytes);
            Ok(Value::new_list(text.lines().map(Value::str).collect()))
        }
        other => Err(wrong("read_lines", "a str path", other)),
    }
}

fn as_duration(args: &[Value]) -> Result<Value, String> {
    arity("@ms", args, 1)?;
    Ok(args[0].clone())
}

/// The captures of `line` against `pattern` as a map, or nil if it does not match.
fn match_line(args: &[Value]) -> Result<Value, String> {
    arity("match", args, 2)?;
    match (&args[0], &args[1]) {
        (Value::Str(line), Value::Str(text)) => {
            let pieces = pattern::parse_cached(text)?;
            Ok(match pattern::matches(&pieces, line) {
                Some(found) => Value::new_map(
                    found
                        .into_iter()
                        .map(|(name, value)| (Key::Str(name.into()), value))
                        .collect(),
                ),
                None => Value::Nil,
            })
        }
        (other, _) => Err(wrong("match", "a str", other)),
    }
}

fn script_args(args: &[Value]) -> Result<Value, String> {
    arity("args", args, 0)?;
    let values: Vec<Value> = ARGS.with(|a| a.borrow().iter().map(|s| Value::str(s)).collect());
    Ok(Value::new_list(values))
}

fn text<'a>(name: &str, value: &'a Value) -> Result<&'a str, String> {
    match value {
        Value::Str(s) => Ok(s),
        other => Err(wrong(name, "a str", other)),
    }
}

fn split(args: &[Value]) -> Result<Value, String> {
    arity("split", args, 2)?;
    let (s, sep) = (text("split", &args[0])?, text("split", &args[1])?);
    if sep.is_empty() {
        return Err("split() separator must not be empty".to_string());
    }
    Ok(Value::new_list(s.split(sep).map(Value::str).collect()))
}

fn trim(args: &[Value]) -> Result<Value, String> {
    arity("trim", args, 1)?;
    Ok(Value::str(text("trim", &args[0])?.trim()))
}

fn starts_with(args: &[Value]) -> Result<Value, String> {
    arity("starts_with", args, 2)?;
    let (s, prefix) = (text("starts_with", &args[0])?, text("starts_with", &args[1])?);
    Ok(Value::Bool(s.starts_with(prefix)))
}

fn replace(args: &[Value]) -> Result<Value, String> {
    arity("replace", args, 3)?;
    let s = text("replace", &args[0])?;
    let (from, to) = (text("replace", &args[1])?, text("replace", &args[2])?);
    Ok(Value::str(&s.replace(from, to)))
}

/// A copy of the only argument, which must be a list.
fn list_arg(name: &str, args: &[Value]) -> Result<Vec<Value>, String> {
    arity(name, args, 1)?;
    match &args[0] {
        Value::List(l) => Ok(l.borrow().clone()),
        other => Err(wrong(name, "a list", other)),
    }
}

fn order(name: &str, a: &Value, b: &Value) -> Result<Ordering, String> {
    match (a, b) {
        (Value::Int(a), Value::Int(b)) => Ok(a.cmp(b)),
        (Value::Float(a), Value::Float(b)) => Ok(a.total_cmp(b)),
        (Value::Str(a), Value::Str(b)) => Ok(a.cmp(b)),
        (a, b) => Err(format!("{name}() cannot compare {} and {}", a.type_name(), b.type_name())),
    }
}

/// The first element that no other one beats in the direction of `wanted`.
fn extreme(name: &str, args: &[Value], wanted: Ordering) -> Result<Value, String> {
    let mut items = list_arg(name, args)?.into_iter();
    let mut best = items.next().ok_or_else(|| format!("{name}() of an empty list"))?;
    order(name, &best, &best)?; // a single element must be comparable too
    for item in items {
        if order(name, &item, &best)? == wanted {
            best = item;
        }
    }
    Ok(best)
}

fn min(args: &[Value]) -> Result<Value, String> {
    extreme("min", args, Ordering::Less)
}

fn max(args: &[Value]) -> Result<Value, String> {
    extreme("max", args, Ordering::Greater)
}

fn sort(args: &[Value]) -> Result<Value, String> {
    let mut items = list_arg("sort", args)?;
    if let Some(first) = items.first() {
        for item in &items {
            order("sort", first, item)?;
        }
    }
    items.sort_by(|a, b| order("sort", a, b).unwrap_or(Ordering::Equal));
    Ok(Value::new_list(items))
}

fn total(name: &str, items: &[Value]) -> Result<Value, String> {
    let mut rest = items.iter();
    match rest.next() {
        None => Err(format!("{name}() of an empty list")),
        Some(Value::Int(first)) => rest
            .try_fold(*first, |acc, v| match v {
                Value::Int(n) => acc.checked_add(*n).ok_or_else(|| "integer overflow".to_string()),
                other => Err(wrong(name, "numbers of one type", other)),
            })
            .map(Value::Int),
        Some(Value::Float(first)) => rest
            .try_fold(*first, |acc, v| match v {
                Value::Float(x) => Ok(acc + x),
                other => Err(wrong(name, "numbers of one type", other)),
            })
            .map(Value::Float),
        Some(other) => Err(wrong(name, "a list of numbers", other)),
    }
}

fn sum(args: &[Value]) -> Result<Value, String> {
    total("sum", &list_arg("sum", args)?)
}

fn avg(args: &[Value]) -> Result<Value, String> {
    let items = list_arg("avg", args)?;
    match total("avg", &items)? {
        Value::Int(t) => Ok(Value::Int(t / items.len() as i64)),
        Value::Float(t) => Ok(Value::Float(t / items.len() as f64)),
        other => Ok(other),
    }
}

/// `@timeline(source, step, limit, step, limit, ..)`; a negative limit means none.
fn expect_timeline(args: &[Value]) -> Result<Value, String> {
    let lines: Vec<String> = match args.first() {
        Some(Value::Str(path)) => {
            check_read_path(path)?;
            let bytes = std::fs::read(&**path).map_err(|e| format!("cannot read {path}: {e}"))?;
            String::from_utf8_lossy(&bytes).lines().map(str::to_string).collect()
        }
        Some(Value::List(items)) => items.borrow().iter().map(|v| v.to_string()).collect(),
        _ => return Err("a timeline needs a log path or a list of lines".to_string()),
    };
    let mut steps = Vec::new();
    for pair in args[1..].chunks(2) {
        let (Value::Str(step), Some(Value::Int(limit))) = (&pair[0], pair.get(1)) else {
            return Err("a timeline step needs a text and a duration".to_string());
        };
        steps.push(timeline::Step {
            text: step.to_string(),
            within_ms: (*limit >= 0).then_some(*limit),
        });
    }
    timeline::check(&lines, &steps)
        .map(|()| Value::Nil)
        .map_err(|problem| format!("timeline: {problem}"))
}

fn ends_with(args: &[Value]) -> Result<Value, String> {
    arity("ends_with", args, 2)?;
    let (s, suffix) = (text("ends_with", &args[0])?, text("ends_with", &args[1])?);
    Ok(Value::Bool(s.ends_with(suffix)))
}

fn upper(args: &[Value]) -> Result<Value, String> {
    arity("upper", args, 1)?;
    Ok(Value::str(&text("upper", &args[0])?.to_uppercase()))
}

fn lower(args: &[Value]) -> Result<Value, String> {
    arity("lower", args, 1)?;
    Ok(Value::str(&text("lower", &args[0])?.to_lowercase()))
}

/// Character index of `needle` in `haystack`, or -1.
fn find(args: &[Value]) -> Result<Value, String> {
    arity("find", args, 2)?;
    let (haystack, needle) = (text("find", &args[0])?, text("find", &args[1])?);
    let index = match haystack.find(needle) {
        Some(byte) => haystack[..byte].chars().count() as i64,
        None => -1,
    };
    Ok(Value::Int(index))
}

fn index_of(args: &[Value]) -> Result<Value, String> {
    find(args)
}

fn join(args: &[Value]) -> Result<Value, String> {
    arity("join", args, 2)?;
    let sep = text("join", &args[1])?;
    let Value::List(items) = &args[0] else {
        return Err(wrong("join", "a list of str", &args[0]));
    };
    let items = items.borrow();
    let mut out = String::new();
    for (i, item) in items.iter().enumerate() {
        let Value::Str(s) = item else {
            return Err(wrong("join", "a list of str", item));
        };
        if i > 0 {
            out.push_str(sep);
        }
        out.push_str(s);
    }
    Ok(Value::str(&out))
}

fn chars(args: &[Value]) -> Result<Value, String> {
    arity("chars", args, 1)?;
    let s = text("chars", &args[0])?;
    Ok(Value::new_list(s.chars().map(|c| Value::str(&c.to_string())).collect()))
}

fn repeat(args: &[Value]) -> Result<Value, String> {
    arity("repeat", args, 2)?;
    let s = text("repeat", &args[0])?;
    let Value::Int(n) = args[1] else {
        return Err(wrong("repeat", "an int", &args[1]));
    };
    if n < 0 {
        return Err("repeat() count must not be negative".to_string());
    }
    let n = usize::try_from(n).map_err(|_| "repeat() count too large".to_string())?;
    Ok(Value::str(&s.repeat(n)))
}

fn ord(args: &[Value]) -> Result<Value, String> {
    arity("ord", args, 1)?;
    let s = text("ord", &args[0])?;
    match s.chars().next() {
        Some(c) => Ok(Value::Int(c as i64)),
        None => Err("ord() of an empty string".to_string()),
    }
}

fn chr(args: &[Value]) -> Result<Value, String> {
    arity("chr", args, 1)?;
    let Value::Int(n) = args[0] else {
        return Err(wrong("chr", "an int", &args[0]));
    };
    u32::try_from(n)
        .ok()
        .and_then(char::from_u32)
        .map(|c| Value::str(&c.to_string()))
        .ok_or_else(|| format!("chr(): {n} is not a Unicode code point"))
}

/// Resolve Python-style slice bounds against `len`.
fn slice_bounds(start: i64, end: i64, len: usize) -> (usize, usize) {
    let clamp = |i: i64| {
        let i = if i < 0 { i.saturating_add(len as i64) } else { i };
        i.clamp(0, len as i64) as usize
    };
    let (a, b) = (clamp(start), clamp(end));
    (a, b.max(a))
}

/// `slice(xs, start, end)`, also written `xs[start..end]`. Negative bounds count
/// from the end; out-of-range bounds are clamped.
fn slice(args: &[Value]) -> Result<Value, String> {
    arity("slice", args, 3)?;
    let (Value::Int(start), Value::Int(end)) = (&args[1], &args[2]) else {
        return Err("slice() bounds must be int".to_string());
    };
    match &args[0] {
        Value::List(l) => {
            let items = l.borrow();
            let (a, b) = slice_bounds(*start, *end, items.len());
            Ok(Value::new_list(items[a..b].to_vec()))
        }
        Value::Str(s) => {
            let char_len = s.chars().count();
            let (a, b) = slice_bounds(*start, *end, char_len);
            let part: String = s.chars().skip(a).take(b - a).collect();
            Ok(Value::str(&part))
        }
        other => Err(wrong("slice", "a list or str", other)),
    }
}

fn values(args: &[Value]) -> Result<Value, String> {
    arity("values", args, 1)?;
    match &args[0] {
        Value::Map(m) => Ok(Value::new_list(m.borrow().values().cloned().collect())),
        other => Err(wrong("values", "a map", other)),
    }
}

fn entries(args: &[Value]) -> Result<Value, String> {
    arity("entries", args, 1)?;
    match &args[0] {
        Value::Map(m) => Ok(Value::new_list(
            m.borrow()
                .iter()
                .map(|(k, v)| Value::new_list(vec![k.to_value(), v.clone()]))
                .collect(),
        )),
        other => Err(wrong("entries", "a map", other)),
    }
}

/// Remove a key from a map; returns whether it was present.
fn delete(args: &[Value]) -> Result<Value, String> {
    arity("delete", args, 2)?;
    match &args[0] {
        Value::Map(m) => {
            let key = Key::from_value(&args[1]).map_err(|msg| format!("delete(): {msg}"))?;
            let removed = m.borrow_mut().remove(&key).is_some();
            Ok(Value::Bool(removed))
        }
        other => Err(wrong("delete", "a map", other)),
    }
}

fn concat(args: &[Value]) -> Result<Value, String> {
    arity("concat", args, 2)?;
    match (&args[0], &args[1]) {
        (Value::List(a), Value::List(b)) => {
            let mut items = a.borrow().clone();
            items.extend(b.borrow().iter().cloned());
            Ok(Value::new_list(items))
        }
        (Value::Str(a), Value::Str(b)) => {
            let mut s = String::with_capacity(a.len() + b.len());
            s.push_str(a);
            s.push_str(b);
            Ok(Value::str(&s))
        }
        (a, b) => Err(format!(
            "concat() expects two lists or two strs, got {} and {}",
            a.type_name(),
            b.type_name()
        )),
    }
}

fn unique(args: &[Value]) -> Result<Value, String> {
    let items = list_arg("unique", args)?;
    // Scalar values (the common case) dedupe through a hash set; only composite
    // values fall back to equality comparison against earlier composites.
    let mut seen: HashSet<Key> = HashSet::new();
    let mut others: Vec<Value> = Vec::new();
    let mut out: Vec<Value> = Vec::with_capacity(items.len());
    for item in items {
        match Key::from_value(&item) {
            Ok(key) => {
                if seen.insert(key) {
                    out.push(item);
                }
            }
            Err(_) => {
                if !others.contains(&item) {
                    others.push(item.clone());
                    out.push(item);
                }
            }
        }
    }
    Ok(Value::new_list(out))
}

fn lists_of<'a>(name: &str, args: &'a [Value]) -> Result<(Vec<Value>, Vec<Value>), String> {
    arity(name, args, 2)?;
    let (Value::List(a), Value::List(b)) = (&args[0], &args[1]) else {
        return Err(wrong(name, "two lists", &args[0]));
    };
    Ok((a.borrow().clone(), b.borrow().clone()))
}

fn zip(args: &[Value]) -> Result<Value, String> {
    let (a, b) = lists_of("zip", args)?;
    let pairs = a
        .into_iter()
        .zip(b)
        .map(|(x, y)| Value::new_list(vec![x, y]))
        .collect();
    Ok(Value::new_list(pairs))
}

fn enumerate(args: &[Value]) -> Result<Value, String> {
    let items = list_arg("enumerate", args)?;
    let pairs = items
        .into_iter()
        .enumerate()
        .map(|(i, x)| Value::new_list(vec![Value::Int(i as i64), x]))
        .collect();
    Ok(Value::new_list(pairs))
}

fn abs(args: &[Value]) -> Result<Value, String> {
    arity("abs", args, 1)?;
    match &args[0] {
        Value::Int(n) => n.checked_abs().map(Value::Int).ok_or_else(|| "integer overflow".to_string()),
        Value::Float(x) => Ok(Value::Float(x.abs())),
        other => Err(wrong("abs", "int or float", other)),
    }
}

fn float_arg(name: &str, args: &[Value]) -> Result<f64, String> {
    match &args[0] {
        Value::Float(x) => Ok(*x),
        Value::Int(n) => Ok(*n as f64),
        other => Err(wrong(name, "a number", other)),
    }
}

fn sin(args: &[Value]) -> Result<Value, String> {
    arity("sin", args, 1)?;
    Ok(Value::Float(float_arg("sin", args)?.sin()))
}

fn cos(args: &[Value]) -> Result<Value, String> {
    arity("cos", args, 1)?;
    Ok(Value::Float(float_arg("cos", args)?.cos()))
}

fn to_int_result(name: &str, x: f64) -> Result<Value, String> {
    if x.is_finite() && x >= i64::MIN as f64 && x < -(i64::MIN as f64) {
        Ok(Value::Int(x as i64))
    } else {
        Err(format!("{name}(): result {x} is out of int range"))
    }
}

fn floor(args: &[Value]) -> Result<Value, String> {
    arity("floor", args, 1)?;
    match &args[0] {
        Value::Int(n) => Ok(Value::Int(*n)),
        _ => to_int_result("floor", float_arg("floor", args)?.floor()),
    }
}

fn ceil(args: &[Value]) -> Result<Value, String> {
    arity("ceil", args, 1)?;
    match &args[0] {
        Value::Int(n) => Ok(Value::Int(*n)),
        _ => to_int_result("ceil", float_arg("ceil", args)?.ceil()),
    }
}

fn round(args: &[Value]) -> Result<Value, String> {
    arity("round", args, 1)?;
    match &args[0] {
        Value::Int(n) => Ok(Value::Int(*n)),
        _ => to_int_result("round", float_arg("round", args)?.round()),
    }
}

fn sqrt(args: &[Value]) -> Result<Value, String> {
    arity("sqrt", args, 1)?;
    let x = float_arg("sqrt", args)?;
    if x < 0.0 {
        return Err("sqrt() of a negative number".to_string());
    }
    Ok(Value::Float(x.sqrt()))
}

fn pow(args: &[Value]) -> Result<Value, String> {
    arity("pow", args, 2)?;
    let (base, exp) = (float_arg("pow", args)?, float_arg("pow", &args[1..])?);
    Ok(Value::Float(base.powf(exp)))
}

fn epoch_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Current time as a `datetime` (milliseconds since the Unix epoch, UTC).
fn now(args: &[Value]) -> Result<Value, String> {
    arity("now", args, 0)?;
    Ok(Value::Int(epoch_ms()))
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        _ => 28,
    }
}

/// Days since 1970-01-01 for a proleptic Gregorian date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// The inverse of [`days_from_civil`]: (year, month, day).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Parse `YYYY-MM-DD`, optionally followed by ` HH:MM[:SS[.fff]]`, with an optional
/// trailing `Z`. The result is UTC milliseconds since the Unix epoch.
fn parse_datetime(input: &str) -> Result<i64, String> {
    let bad = || format!("cannot parse time {input:?} (expected YYYY-MM-DD[ HH:MM[:SS]])");
    let text = input.trim();
    let text = text.strip_suffix('Z').unwrap_or(text);
    let (date_part, time_part) = match text.split_once(|c| c == ' ' || c == 'T') {
        Some((d, t)) => (d, Some(t)),
        None => (text, None),
    };
    let date: Vec<&str> = date_part.split('-').collect();
    if date.len() != 3 || date[0].len() != 4 || date[1].is_empty() || date[2].is_empty() {
        return Err(bad());
    }
    let y: i64 = date[0].parse().map_err(|_| bad())?;
    let m: i64 = date[1].parse().map_err(|_| bad())?;
    let d: i64 = date[2].parse().map_err(|_| bad())?;
    if !(1..=12).contains(&m) || d < 1 || d > days_in_month(y, m) {
        return Err(bad());
    }
    let (mut h, mut mi, mut sec, mut frac_ms) = (0i64, 0i64, 0i64, 0i64);
    if let Some(t) = time_part {
        let (clock, frac) = match t.split_once('.') {
            Some((c, f)) => (c, Some(f)),
            None => (t, None),
        };
        let parts: Vec<&str> = clock.split(':').collect();
        if !(2..=3).contains(&parts.len()) {
            return Err(bad());
        }
        h = parts[0].parse().map_err(|_| bad())?;
        mi = parts[1].parse().map_err(|_| bad())?;
        if parts.len() == 3 {
            sec = parts[2].parse().map_err(|_| bad())?;
        }
        if !(0..24).contains(&h) || !(0..60).contains(&mi) || !(0..60).contains(&sec) {
            return Err(bad());
        }
        if let Some(f) = frac {
            if f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad());
            }
            let digits: String = f.chars().chain(std::iter::repeat('0')).take(3).collect();
            frac_ms = digits.parse().map_err(|_| bad())?;
        }
    }
    let days = days_from_civil(y, m, d);
    let secs = days
        .checked_mul(86_400)
        .and_then(|s| s.checked_add(h * 3600 + mi * 60 + sec))
        .ok_or_else(bad)?;
    secs.checked_mul(1000)
        .and_then(|ms| ms.checked_add(frac_ms))
        .ok_or_else(bad)
}

fn parse_time(args: &[Value]) -> Result<Value, String> {
    arity("parse_time", args, 1)?;
    parse_datetime(text("parse_time", &args[0])?).map(Value::Int)
}

/// `format_time(dt, "%Y-%m-%d %H:%M:%S")`; also `%F`, `%T`, `%%`.
fn format_time(args: &[Value]) -> Result<Value, String> {
    arity("format_time", args, 2)?;
    let Value::Int(ms) = args[0] else {
        return Err(wrong("format_time", "a datetime", &args[0]));
    };
    let fmt = text("format_time", &args[1])?;
    let days = ms.div_euclid(86_400_000);
    let rem = ms.rem_euclid(86_400_000);
    let (y, mo, d) = civil_from_days(days);
    let h = rem / 3_600_000;
    let mi = (rem / 60_000) % 60;
    let s = (rem / 1000) % 60;
    let date = format!("{y:04}-{mo:02}-{d:02}");
    let clock = format!("{h:02}:{mi:02}:{s:02}");
    let mut out = String::new();
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{y:04}")),
            Some('m') => out.push_str(&format!("{mo:02}")),
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('H') => out.push_str(&format!("{h:02}")),
            Some('M') => out.push_str(&format!("{mi:02}")),
            Some('S') => out.push_str(&format!("{s:02}")),
            Some('F') => out.push_str(&date),
            Some('T') => out.push_str(&clock),
            Some('%') => out.push('%'),
            Some(other) => return Err(format!("format_time(): unknown format code '%{other}'")),
            None => return Err("format_time(): format ends with '%'".to_string()),
        }
    }
    Ok(Value::str(&out))
}

fn sleep(args: &[Value]) -> Result<Value, String> {
    arity("sleep", args, 1)?;
    let Value::Int(ms) = args[0] else {
        return Err(wrong("sleep", "a duration", &args[0]));
    };
    if ms < 0 {
        return Err("sleep() duration must not be negative".to_string());
    }
    std::thread::sleep(std::time::Duration::from_millis(ms as u64));
    Ok(Value::Nil)
}

fn exec_command(args: &[Value]) -> Result<Value, String> {
    crate::train::builtin_exec_plain(args)
}

fn env_var(args: &[Value]) -> Result<Value, String> {
    arity("env", args, 1)?;
    let name = text("env", &args[0])?;
    match std::env::var(name) {
        Ok(value) => Ok(Value::str(&value)),
        Err(_) => Ok(Value::Nil),
    }
}

fn path_exists(args: &[Value]) -> Result<Value, String> {
    arity("exists", args, 1)?;
    let path = text("exists", &args[0])?;
    Ok(Value::Bool(Path::new(path).exists()))
}

fn make_dir(args: &[Value]) -> Result<Value, String> {
    arity("mkdir", args, 1)?;
    if sandbox_enabled() {
        return Err("sandbox: creating directories is disabled".to_string());
    }
    let path = text("mkdir", &args[0])?;
    std::fs::create_dir_all(path).map_err(|e| format!("cannot create {path}: {e}"))?;
    Ok(Value::Nil)
}

fn read_text(args: &[Value]) -> Result<Value, String> {
    arity("read_text", args, 1)?;
    let path = text("read_text", &args[0])?;
    check_read_path(path)?;
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    Ok(Value::str(&String::from_utf8_lossy(&bytes)))
}

/// Split CSV text into rows of fields. Supports quoted fields (with `""` escapes
/// and embedded commas/newlines) and both LF and CRLF line endings.
fn parse_csv_records(input: &str) -> Result<Vec<Vec<String>>, String> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut rows = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
            continue;
        }
        match c {
            '"' if field.is_empty() => in_quotes = true,
            ',' => {
                row.push(std::mem::take(&mut field));
            }
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                row.push(std::mem::take(&mut field));
                if !(row.len() == 1 && row[0].is_empty()) {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
            }
            '\n' => {
                row.push(std::mem::take(&mut field));
                if !(row.len() == 1 && row[0].is_empty()) {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
            }
            other => field.push(other),
        }
    }
    if in_quotes {
        return Err("unterminated quoted field in CSV".to_string());
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    Ok(rows)
}

/// `read_csv(path)` → list of maps keyed by the header row. Cells are strings.
fn read_csv(args: &[Value]) -> Result<Value, String> {
    arity("read_csv", args, 1)?;
    let path = text("read_csv", &args[0])?;
    check_read_path(path)?;
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let text = String::from_utf8_lossy(&bytes);
    let mut records = parse_csv_records(&text)?.into_iter();
    let Some(header) = records.next() else {
        return Ok(Value::new_list(Vec::new()));
    };
    let mut out = Vec::new();
    for row in records {
        let mut map = std::collections::BTreeMap::new();
        for (i, name) in header.iter().enumerate() {
            let value = row.get(i).cloned().unwrap_or_default();
            map.insert(Key::Str(name.as_str().into()), Value::str(&value));
        }
        out.push(Value::new_map(map));
    }
    Ok(Value::new_list(out))
}

fn read_jsonl(args: &[Value]) -> Result<Value, String> {
    arity("read_jsonl", args, 1)?;
    let path = text("read_jsonl", &args[0])?;
    check_read_path(path)?;
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let text = String::from_utf8_lossy(&bytes);
    let mut items = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value = json::decode(line).map_err(|e| format!("{path}:{}: {e}", i + 1))?;
        items.push(value);
    }
    Ok(Value::new_list(items))
}

fn write_jsonl(args: &[Value]) -> Result<Value, String> {
    arity("write_jsonl", args, 2)?;
    if sandbox_enabled() {
        return Err("sandbox: writing files is disabled".to_string());
    }
    let path = text("write_jsonl", &args[0])?;
    let Value::List(items) = &args[1] else {
        return Err(wrong("write_jsonl", "a list of values", &args[1]));
    };
    let mut out = String::new();
    for item in items.borrow().iter() {
        out.push_str(&json::encode(item)?);
        out.push('\n');
    }
    std::fs::write(path, out).map_err(|e| format!("cannot write {path}: {e}"))?;
    Ok(Value::Nil)
}

fn from_prelude(_: &[Value]) -> Result<Value, String> {
    Err("this function is defined by the prelude".to_string())
}

fn fail(args: &[Value]) -> Result<Value, String> {
    arity("fail", args, 1)?;
    Err(args[0].to_string())
}

fn write_file(args: &[Value]) -> Result<Value, String> {
    arity("write_file", args, 2)?;
    if sandbox_enabled() {
        return Err("sandbox: writing files is disabled".to_string());
    }
    let (path, content) = (text("write_file", &args[0])?, text("write_file", &args[1])?);
    std::fs::write(path, content).map_err(|e| format!("cannot write {path}: {e}"))?;
    Ok(Value::Nil)
}

fn append_file(args: &[Value]) -> Result<Value, String> {
    arity("append_file", args, 2)?;
    if sandbox_enabled() {
        return Err("sandbox: writing files is disabled".to_string());
    }
    let (path, content) = (text("append_file", &args[0])?, text("append_file", &args[1])?);
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(content.as_bytes()))
        .map_err(|e| format!("cannot append to {path}: {e}"))?;
    Ok(Value::Nil)
}

fn to_json(args: &[Value]) -> Result<Value, String> {
    arity("to_json", args, 1)?;
    Ok(Value::str(&json::encode(&args[0])?))
}

fn from_json(args: &[Value]) -> Result<Value, String> {
    arity("from_json", args, 1)?;
    json::decode(text("from_json", &args[0])?)
}

/// Static typing rule for a call to builtin `name`; `args` are (type, span) pairs.
pub fn check_call(name: &str, args: &[(Type, Span)], call: Span) -> Result<Type, Error> {
    let arity = |n: usize| {
        if args.len() == n {
            Ok(())
        } else {
            Err(Error::ty(
                call,
                format!(
                    "{name}() expects {n} argument{}, got {}",
                    if n == 1 { "" } else { "s" },
                    args.len()
                ),
            ))
        }
    };
    let bad = |i: usize, want: &str| {
        Error::ty(
            args[i].1,
            format!("argument {} of {name}() expects {want}, got {}", i + 1, args[i].0),
        )
    };
    let string = |i: usize| match &args[i].0 {
        Type::Str | Type::Any => Ok(()),
        _ => Err(bad(i, "str")),
    };
    let list_item = || match &args[0].0 {
        Type::List(t) => Ok((**t).clone()),
        Type::Any => Ok(Type::Any),
        _ => Err(bad(0, "a list")),
    };
    // The result type of the function at `args[i]`, called with values of `given` types.
    let callback = |i: usize, given: &[Type]| match &args[i].0 {
        Type::Any | Type::Builtin(_) => Ok(Type::Any),
        Type::Fn { params, ret, .. }
            if params.len() == given.len() && params.iter().zip(given).all(|(p, g)| p.is_compatible(g)) =>
        {
            Ok((**ret).clone())
        }
        _ => {
            let types: Vec<String> = given.iter().map(ToString::to_string).collect();
            Err(bad(i, &format!("a function taking ({})", types.join(", "))))
        }
    };
    match name {
        "map" => {
            arity(2)?;
            let item = list_item()?;
            Ok(Type::List(Box::new(callback(1, &[item])?)))
        }
        "filter" => {
            arity(2)?;
            let item = list_item()?;
            let keep = callback(1, std::slice::from_ref(&item))?;
            if !Type::Bool.is_compatible(&keep) {
                return Err(bad(1, "a function returning bool"));
            }
            Ok(Type::List(Box::new(item)))
        }
        "reduce" => {
            arity(3)?;
            let item = list_item()?;
            let start = args[1].0.clone();
            let next = callback(2, &[start.clone(), item])?;
            if !start.is_compatible(&next) {
                return Err(bad(2, &format!("a function returning {start}")));
            }
            Ok(if start == Type::Any { next } else { start })
        }
        // `any`, so that a function may end in `fail(..)` whatever it returns.
        "fail" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Any)
        }
        "write_file" | "append_file" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::Nil)
        }
        "to_json" => {
            arity(1)?;
            Ok(Type::Str)
        }
        "from_json" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Any)
        }
        "@str" => Ok(Type::Str),
        "@fmt" => {
            arity(2)?;
            string(1)?;
            Ok(Type::Str)
        }
        "print" => Ok(Type::Nil),
        "args" => {
            arity(0)?;
            Ok(Type::List(Box::new(Type::Str)))
        }
        "split" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::List(Box::new(Type::Str)))
        }
        "trim" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Str)
        }
        "starts_with" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::Bool)
        }
        "replace" => {
            arity(3)?;
            string(0)?;
            string(1)?;
            string(2)?;
            Ok(Type::Str)
        }
        "sum" | "avg" | "min" | "max" | "sort" => {
            arity(1)?;
            let item = match &args[0].0 {
                Type::List(t) => (**t).clone(),
                Type::Any => Type::Any,
                _ => return Err(bad(0, "a list")),
            };
            let numeric = matches!(item, Type::Int | Type::Float | Type::Duration | Type::Any);
            let ordered_text = item == Type::Str && matches!(name, "min" | "max" | "sort");
            if !numeric && !ordered_text {
                return Err(bad(0, "a list of numbers"));
            }
            Ok(if name == "sort" { Type::List(Box::new(item)) } else { item })
        }
        "len" => {
            arity(1)?;
            match &args[0].0 {
                Type::Str | Type::List(_) | Type::Map(..) | Type::Any => Ok(Type::Int),
                _ => Err(bad(0, "str, list or map")),
            }
        }
        "typeof" | "str" => {
            arity(1)?;
            Ok(Type::Str)
        }
        "to_float" | "to_int" => {
            arity(1)?;
            match &args[0].0 {
                Type::Duration if name == "to_int" => Ok(Type::Int),
                Type::Int | Type::Float | Type::Str | Type::Any if name == "to_float" => Ok(Type::Float),
                Type::Int | Type::Float | Type::Str | Type::Any => Ok(Type::Int),
                _ => Err(bad(0, "int, float or str")),
            }
        }
        "push" => {
            arity(2)?;
            match &args[0].0 {
                Type::List(t) if t.is_compatible(&args[1].0) => Ok(Type::Nil),
                Type::List(t) => Err(bad(1, &t.to_string())),
                Type::Any => Ok(Type::Nil),
                _ => Err(bad(0, "a list")),
            }
        }
        "pop" => {
            arity(1)?;
            match &args[0].0 {
                Type::List(t) => Ok((**t).clone()),
                Type::Any => Ok(Type::Any),
                _ => Err(bad(0, "a list")),
            }
        }
        "keys" => {
            arity(1)?;
            match &args[0].0 {
                Type::Map(k, _) => Ok(Type::List(k.clone())),
                Type::Any => Ok(Type::List(Box::new(Type::Any))),
                _ => Err(bad(0, "a map")),
            }
        }
        "contains" => {
            arity(2)?;
            match (&args[0].0, &args[1].0) {
                (Type::List(t), x) if t.is_compatible(x) => Ok(Type::Bool),
                (Type::Map(k, _), x) if k.is_compatible(x) => Ok(Type::Bool),
                (Type::Str, Type::Str | Type::Any) | (Type::Any, _) => Ok(Type::Bool),
                (Type::List(t), _) => Err(bad(1, &t.to_string())),
                (Type::Map(k, _), _) => Err(bad(1, &k.to_string())),
                (Type::Str, _) => Err(bad(1, "str")),
                _ => Err(bad(0, "list, map or str")),
            }
        }
        "read_lines" => {
            arity(1)?;
            match &args[0].0 {
                Type::Str | Type::Any => Ok(Type::List(Box::new(Type::Str))),
                _ => Err(bad(0, "a str path")),
            }
        }
        "@ms" => Ok(Type::Duration),
        "@timeline" => {
            match &args[0].0 {
                Type::Str | Type::Any => {}
                Type::List(t) if matches!(**t, Type::Str | Type::Any) => {}
                other => {
                    let msg = format!("a timeline reads a path or a list of lines, got {other}");
                    return Err(Error::ty(args[0].1, msg));
                }
            }
            // Arguments after the source alternate between step text and limit.
            for (ty, span) in args.iter().skip(2).step_by(2) {
                if !Type::Duration.is_compatible(ty) {
                    return Err(Error::ty(*span, format!("within expects a duration, got {ty}")));
                }
            }
            Ok(Type::Nil)
        }
        "@match" => match &args[0].0 {
            Type::Str | Type::Any => Ok(Type::Any),
            other => Err(Error::ty(args[0].1, format!("match expects a str, got {other}"))),
        },
        "ends_with" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::Bool)
        }
        "upper" | "lower" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Str)
        }
        "find" | "index_of" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::Int)
        }
        "join" => {
            arity(2)?;
            match &args[0].0 {
                Type::List(t) if matches!(**t, Type::Str | Type::Any) => {}
                Type::Any => {}
                _ => return Err(bad(0, "a list of str")),
            }
            string(1)?;
            Ok(Type::Str)
        }
        "chars" => {
            arity(1)?;
            string(0)?;
            Ok(Type::List(Box::new(Type::Str)))
        }
        "repeat" => {
            arity(2)?;
            string(0)?;
            match &args[1].0 {
                Type::Int | Type::Any => Ok(Type::Str),
                _ => Err(bad(1, "int")),
            }
        }
        "ord" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Int)
        }
        "chr" => {
            arity(1)?;
            match &args[0].0 {
                Type::Int | Type::Any => Ok(Type::Str),
                _ => Err(bad(0, "int")),
            }
        }
        "slice" => {
            arity(3)?;
            for i in [1, 2] {
                if !matches!(args[i].0, Type::Int | Type::Any) {
                    return Err(bad(i, "int"));
                }
            }
            match &args[0].0 {
                Type::Str => Ok(Type::Str),
                Type::List(t) => Ok(Type::List(t.clone())),
                Type::Any => Ok(Type::Any),
                _ => Err(bad(0, "a list or str")),
            }
        }
        "values" => {
            arity(1)?;
            match &args[0].0 {
                Type::Map(_, v) => Ok(Type::List(v.clone())),
                Type::Any => Ok(Type::List(Box::new(Type::Any))),
                _ => Err(bad(0, "a map")),
            }
        }
        "entries" => {
            arity(1)?;
            match &args[0].0 {
                Type::Map(..) | Type::Any => Ok(Type::List(Box::new(Type::List(Box::new(Type::Any))))),
                _ => Err(bad(0, "a map")),
            }
        }
        "delete" => {
            arity(2)?;
            match (&args[0].0, &args[1].0) {
                (Type::Map(k, _), x) if k.is_compatible(x) => Ok(Type::Bool),
                (Type::Map(k, _), _) => Err(bad(1, &k.to_string())),
                (Type::Any, _) => Ok(Type::Bool),
                _ => Err(bad(0, "a map")),
            }
        }
        "concat" => {
            arity(2)?;
            match (&args[0].0, &args[1].0) {
                (Type::Str, Type::Str) | (Type::Str, Type::Any) | (Type::Any, Type::Str) => Ok(Type::Str),
                (Type::List(a), Type::List(b)) if a.is_compatible(b) => {
                    Ok(Type::List(if **a == Type::Any { b.clone() } else { a.clone() }))
                }
                (Type::List(a), Type::Any) | (Type::Any, Type::List(a)) => Ok(Type::List(a.clone())),
                (Type::Any, Type::Any) => Ok(Type::Any),
                _ => Err(bad(0, "two lists or two strs")),
            }
        }
        "unique" => {
            arity(1)?;
            match &args[0].0 {
                Type::List(t) => Ok(Type::List(t.clone())),
                Type::Any => Ok(Type::List(Box::new(Type::Any))),
                _ => Err(bad(0, "a list")),
            }
        }
        "zip" | "enumerate" => {
            if name == "zip" {
                arity(2)?;
                for i in 0..2 {
                    if !matches!(args[i].0, Type::List(_) | Type::Any) {
                        return Err(bad(i, "a list"));
                    }
                }
            } else {
                arity(1)?;
                if !matches!(args[0].0, Type::List(_) | Type::Any) {
                    return Err(bad(0, "a list"));
                }
            }
            Ok(Type::List(Box::new(Type::List(Box::new(Type::Any)))))
        }
        "sort_by" => {
            arity(2)?;
            let item = list_item()?;
            let ord = callback(1, &[item.clone(), item.clone()])?;
            if !Type::Int.is_compatible(&ord) {
                return Err(bad(1, "a comparison function returning int"));
            }
            Ok(Type::List(Box::new(item)))
        }
        "abs" => {
            arity(1)?;
            match &args[0].0 {
                Type::Int | Type::Duration => Ok(args[0].0.clone()),
                Type::Float => Ok(Type::Float),
                Type::Any => Ok(Type::Any),
                _ => Err(bad(0, "int, float or duration")),
            }
        }
        "floor" | "ceil" | "round" => {
            arity(1)?;
            match &args[0].0 {
                Type::Float | Type::Int | Type::Any => Ok(Type::Int),
                _ => Err(bad(0, "a number")),
            }
        }
        "sqrt" | "sin" | "cos" => {
            arity(1)?;
            match &args[0].0 {
                Type::Float | Type::Int | Type::Any => Ok(Type::Float),
                _ => Err(bad(0, "a number")),
            }
        }
        "pow" => {
            arity(2)?;
            for i in 0..2 {
                if !matches!(args[i].0, Type::Float | Type::Int | Type::Any) {
                    return Err(bad(i, "a number"));
                }
            }
            Ok(Type::Float)
        }
        "now" => {
            arity(0)?;
            Ok(Type::Datetime)
        }
        "parse_time" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Datetime)
        }
        "format_time" => {
            arity(2)?;
            match &args[0].0 {
                Type::Datetime | Type::Any => {}
                _ => return Err(bad(0, "a datetime")),
            }
            string(1)?;
            Ok(Type::Str)
        }
        "sleep" => {
            arity(1)?;
            match &args[0].0 {
                Type::Duration | Type::Any => Ok(Type::Nil),
                _ => Err(bad(0, "a duration")),
            }
        }
        "__ai_ask" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Str)
        }
        "__ai_classify" => {
            arity(3)?;
            string(0)?;
            match &args[1].0 {
                Type::List(t) if matches!(**t, Type::Str | Type::Any) => {}
                Type::Any => {}
                _ => return Err(bad(1, "a list of str labels")),
            }
            string(2)?;
            Ok(Type::Str)
        }
        "__ai_extract" => {
            arity(3)?;
            string(0)?;
            string(2)?;
            Ok(Type::Any)
        }
        "__ai_judge" => {
            arity(2)?;
            string(0)?;
            string(1)?;
            Ok(Type::Bool)
        }
        "__ai_vote" => {
            arity(2)?;
            string(0)?;
            match &args[1].0 {
                Type::Int | Type::Any => Ok(Type::Str),
                _ => Err(bad(1, "int")),
            }
        }
        "__ai_chat" => {
            arity(1)?;
            match &args[0].0 {
                Type::List(_) | Type::Any => Ok(Type::Str),
                _ => Err(bad(0, "a list of {role, content} maps")),
            }
        }
        "exec" => {
            arity(2)?;
            string(0)?;
            match &args[1].0 {
                Type::List(t) if matches!(**t, Type::Str | Type::Any) => {}
                Type::Any => {}
                _ => return Err(bad(1, "a list of argument strings")),
            }
            Ok(Type::Map(Box::new(Type::Str), Box::new(Type::Any)))
        }
        "env" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Any)
        }
        "exists" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Bool)
        }
        "mkdir" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Nil)
        }
        "read_text" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Str)
        }
        "read_csv" => {
            arity(1)?;
            string(0)?;
            Ok(Type::List(Box::new(Type::Map(Box::new(Type::Str), Box::new(Type::Str)))))
        }
        "read_jsonl" => {
            arity(1)?;
            string(0)?;
            Ok(Type::List(Box::new(Type::Any)))
        }
        "write_jsonl" => {
            arity(2)?;
            string(0)?;
            match &args[1].0 {
                Type::List(_) | Type::Any => Ok(Type::Nil),
                _ => Err(bad(1, "a list")),
            }
        }
        "__train_start" => {
            arity(2)?;
            string(0)?;
            Ok(Type::Map(Box::new(Type::Str), Box::new(Type::Any)))
        }
        "__train_exec" => {
            arity(3)?;
            string(0)?;
            string(1)?;
            match &args[2].0 {
                Type::List(t) if matches!(**t, Type::Str | Type::Any) => {}
                Type::Any => {}
                _ => return Err(bad(2, "a list of argument strings")),
            }
            Ok(Type::Map(Box::new(Type::Str), Box::new(Type::Any)))
        }
        "__train_metric" => {
            arity(4)?;
            string(0)?;
            string(2)?;
            Ok(Type::Nil)
        }
        "__train_finish" => {
            arity(2)?;
            string(0)?;
            Ok(Type::Nil)
        }
        "__train_runs" => {
            arity(0)?;
            Ok(Type::List(Box::new(Type::Any)))
        }
        "__train_fit" => {
            arity(3)?;
            string(0)?;
            match &args[1].0 {
                Type::List(_) | Type::Any => {}
                _ => return Err(bad(1, "a list of row maps")),
            }
            Ok(Type::Map(Box::new(Type::Str), Box::new(Type::Any)))
        }
        "__train_models" => {
            arity(0)?;
            Ok(Type::List(Box::new(Type::Any)))
        }
        "__train_model" => {
            arity(1)?;
            string(0)?;
            Ok(Type::Map(Box::new(Type::Str), Box::new(Type::Any)))
        }
        "__train_weights" => {
            arity(2)?;
            string(0)?;
            match &args[1].0 {
                Type::Int | Type::Any => {}
                _ => return Err(bad(1, "int")),
            }
            Ok(Type::Map(Box::new(Type::Str), Box::new(Type::Any)))
        }
        "__train_predict" => {
            arity(2)?;
            string(0)?;
            Ok(Type::Map(Box::new(Type::Str), Box::new(Type::Any)))
        }
        _ => Ok(Type::Any),
    }
}
