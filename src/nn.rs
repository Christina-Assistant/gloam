//! `std/nn`: neural-network building blocks on top of [`crate::tensor`].
//!
//! Layers and models are plain Gloam maps (`{"kind": "linear", "w": ..., "b": ...}`,
//! `{"kind": "sequential", "layers": [...]}`), parameters are tensors that take
//! part in the gradient graph, and optimizers are maps holding their state. The
//! training loop itself is written in Gloam:
//!
//! ```text
//! let net = nn.sequential([nn.linear(4, 16), "relu", nn.linear(16, 3)]);
//! let params = nn.params(net);
//! let opt = nn.adamw(params, 0.05, 0.0001);
//! let logits = nn.forward(net, batch["x"]);
//! let loss = nn.cross_entropy(logits, batch["y"]);
//! nn.step(opt, nn.grad(loss, params));
//! ```

use crate::json as value_json;
use crate::tensor::{self, TensorRef};
use crate::value::{Key, Value};
use gloam_ai::json::Json as AiJson;
use gloam_ai::model::{
    self as ai_model, Activation as ModelActivation, Layer as ModelLayer, Metrics as ModelMetrics,
    ModelStore,
};
use gloam_ai::safetensors;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::rc::Rc;

thread_local! {
    /// Parameter initialisation seed; deterministic by default (`nn.seed(n)` resets it).
    static RNG: Cell<u64> = const { Cell::new(0x5EED_1234_ABCD_0001) };
    /// Causal attention masks `[t, t]`, constant across calls.
    static MASK_CACHE: RefCell<HashMap<usize, TensorRef>> = RefCell::new(HashMap::new());
}

/// The `[t, t]` additive causal mask (`-1e9` above the diagonal, constant).
fn causal_mask(t: usize) -> Result<TensorRef, String> {
    if let Some(hit) = MASK_CACHE.with(|cache| cache.borrow().get(&t).cloned()) {
        return Ok(hit);
    }
    let mut mask = vec![0.0; t * t];
    for i in 0..t {
        for j in i + 1..t {
            mask[i * t + j] = -1e9;
        }
    }
    let tensor = tensor::constant(vec![t, t], mask)?;
    MASK_CACHE.with(|cache| cache.borrow_mut().insert(t, Rc::clone(&tensor)));
    Ok(tensor)
}

fn map_of(entries: Vec<(&str, Value)>) -> Value {
    let mut map = BTreeMap::new();
    for (key, value) in entries {
        map.insert(Key::Str(key.into()), value);
    }
    Value::new_map(map)
}

fn get_field(value: &Value, key: &str) -> Option<Value> {
    match value {
        Value::Map(map) => map.borrow().get(&Key::Str(key.into())).cloned(),
        _ => None,
    }
}

fn kind_of(caller: &str, value: &Value) -> Result<String, String> {
    match get_field(value, "kind") {
        Some(Value::Str(s)) => Ok(s.to_string()),
        _ => Err(format!("{caller}: expected a layer or model map with a string 'kind'")),
    }
}

fn tensor_arg(caller: &str, value: &Value) -> Result<TensorRef, String> {
    match value {
        Value::Tensor(t) => Ok(Rc::clone(t)),
        other => Err(format!("{caller}: expected a Tensor, got {}", other.type_name())),
    }
}

fn int_arg(caller: &str, value: &Value, what: &str) -> Result<i64, String> {
    match value {
        Value::Int(n) => Ok(*n),
        other => Err(format!("{caller}: {what} must be an int, got {}", other.type_name())),
    }
}

fn float_arg(caller: &str, value: &Value, what: &str) -> Result<f64, String> {
    match value {
        Value::Float(x) => Ok(*x),
        Value::Int(n) => Ok(*n as f64),
        other => Err(format!("{caller}: {what} must be a number, got {}", other.type_name())),
    }
}

fn shape_arg(caller: &str, value: &Value) -> Result<Vec<usize>, String> {
    let Value::List(items) = value else {
        return Err(format!("{caller}: shape must be a list of ints, got {}", value.type_name()));
    };
    let mut shape = Vec::new();
    for item in items.borrow().iter() {
        let dim = int_arg(caller, item, "a shape dimension")?;
        if dim < 0 {
            return Err(format!("{caller}: shape dimensions must be non-negative, got {dim}"));
        }
        shape.push(dim as usize);
    }
    Ok(shape)
}

fn tensor_list(caller: &str, value: &Value) -> Result<Vec<TensorRef>, String> {
    let Value::List(items) = value else {
        return Err(format!("{caller}: expected a list of Tensors, got {}", value.type_name()));
    };
    items
        .borrow()
        .iter()
        .map(|item| tensor_arg(caller, item))
        .collect()
}

// ---------------------------------------------------------------- tensor construction / viewing

pub(crate) fn nested_numbers(
    caller: &str,
    value: &Value,
    depth: usize,
    data: &mut Vec<f64>,
) -> Result<Vec<usize>, String> {
    if depth > 16 {
        return Err(format!("{caller}: nested list is too deep"));
    }
    match value {
        Value::Int(n) => {
            data.push(*n as f64);
            Ok(Vec::new())
        }
        Value::Float(x) => {
            data.push(*x);
            Ok(Vec::new())
        }
        Value::List(items) => {
            let items: Vec<Value> = items.borrow().clone();
            if items.is_empty() {
                return Err(format!("{caller}: an empty list has no shape"));
            }
            let mut child: Option<Vec<usize>> = None;
            for item in &items {
                let shape = nested_numbers(caller, item, depth + 1, data)?;
                match &child {
                    None => child = Some(shape),
                    Some(expected) if *expected != shape => {
                        return Err(format!("{caller}: nested lists must be rectangular"));
                    }
                    _ => {}
                }
            }
            let mut shape = vec![items.len()];
            shape.extend(child.unwrap_or_default());
            Ok(shape)
        }
        other => Err(format!(
            "{caller}: expected a number or a nested list of numbers, got {}",
            other.type_name()
        )),
    }
}

pub(crate) fn nested_value(data: &[f64], shape: &[usize], dim: usize, offset: &mut usize) -> Value {
    if dim == shape.len() {
        let value = data[*offset];
        *offset += 1;
        return Value::Float(value);
    }
    let mut items = Vec::with_capacity(shape[dim]);
    for _ in 0..shape[dim] {
        items.push(nested_value(data, shape, dim + 1, offset));
    }
    Value::new_list(items)
}

fn zeros_like(t: &TensorRef) -> TensorRef {
    tensor::zeros(t.shape.clone())
}

/// Next SplitMix64 output from the thread-local parameter RNG (seeded by `nn.seed`).
fn next_u64() -> u64 {
    RNG.with(|rng| {
        let state = rng.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        rng.set(state);
        z
    })
}

/// `count` uniform values in `[-limit, limit)` from the deterministic RNG.
fn random_weights(count: usize, limit: f64) -> Vec<f64> {
    (0..count)
        .map(|_| {
            let unit = (next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (unit * 2.0 - 1.0) * limit
        })
        .collect()
}

fn int_field(caller: &str, value: &Value, key: &str) -> Result<i64, String> {
    match get_field(value, key) {
        Some(Value::Int(n)) => Ok(n),
        Some(other) => Err(format!("{caller}: '{key}' must be an int, got {}", other.type_name())),
        None => Err(format!("{caller}: missing '{key}'")),
    }
}

fn float_field(caller: &str, value: &Value, key: &str) -> Result<f64, String> {
    match get_field(value, key) {
        Some(v) => float_arg(caller, &v, key),
        None => Err(format!("{caller}: missing '{key}'")),
    }
}

fn bool_field(caller: &str, value: &Value, key: &str) -> Result<bool, String> {
    match get_field(value, key) {
        Some(Value::Bool(b)) => Ok(b),
        Some(other) => Err(format!("{caller}: '{key}' must be a bool, got {}", other.type_name())),
        None => Err(format!("{caller}: missing '{key}'")),
    }
}

fn tensor_field(caller: &str, value: &Value, key: &str) -> Result<TensorRef, String> {
    let field = get_field(value, key).ok_or_else(|| format!("{caller}: missing '{key}'"))?;
    tensor_arg(caller, &field)
}

/// `nn.tensor(nested_lists)` → Tensor.
pub(crate) fn builtin_tensor(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.tensor() expects 1 argument, got {}", args.len()));
    }
    let mut data = Vec::new();
    let shape = nested_numbers("nn.tensor", &args[0], 0, &mut data)?;
    Ok(Value::Tensor(tensor::constant(shape, data)?))
}

pub(crate) fn builtin_zeros(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.zeros() expects 1 argument, got {}", args.len()));
    }
    let shape = shape_arg("nn.zeros", &args[0])?;
    Ok(Value::Tensor(tensor::zeros(shape)))
}

pub(crate) fn builtin_ones(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.ones() expects 1 argument, got {}", args.len()));
    }
    let shape = shape_arg("nn.ones", &args[0])?;
    Ok(Value::Tensor(tensor::ones(shape)))
}

fn int_list(caller: &str, value: &Value) -> Result<Vec<i64>, String> {
    let Value::List(items) = value else {
        return Err(format!("{caller}: expected a list of ints, got {}", value.type_name()));
    };
    let mut out = Vec::new();
    for item in items.borrow().iter() {
        let Value::Int(n) = item else {
            return Err(format!("{caller}: expected ints, got {}", item.type_name()));
        };
        out.push(*n);
    }
    Ok(out)
}

/// `nn.rms_norm(x, weight[, eps])` → fused RMSNorm over the last axis.
pub(crate) fn builtin_rms_norm(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 && args.len() != 3 {
        return Err(format!(
            "nn.rms_norm() expects 2 or 3 arguments (x, weight[, eps]), got {}",
            args.len()
        ));
    }
    let x = tensor_arg("nn.rms_norm", &args[0])?;
    let w = tensor_arg("nn.rms_norm", &args[1])?;
    let eps = if args.len() == 3 {
        float_arg("nn.rms_norm", &args[2], "eps")?
    } else {
        1e-6
    };
    Ok(Value::Tensor(tensor::rms_norm(&x, &w, eps)?))
}

/// `nn.rope(x, cos, sin)` → fused RoPE on the last axis.
pub(crate) fn builtin_rope(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("nn.rope() expects 3 arguments (x, cos, sin), got {}", args.len()));
    }
    let x = tensor_arg("nn.rope", &args[0])?;
    let cos_t = tensor_arg("nn.rope", &args[1])?;
    let sin_t = tensor_arg("nn.rope", &args[2])?;
    Ok(Value::Tensor(tensor::apply_rope(&x, &cos_t, &sin_t)?))
}

/// `nn.swiglu(x, w_gate, w_up, w_down)` → fused SwiGLU MLP.
pub(crate) fn builtin_swiglu(args: &[Value]) -> Result<Value, String> {
    if args.len() != 4 {
        return Err(format!("nn.swiglu() expects 4 arguments (x, w_gate, w_up, w_down), got {}", args.len()));
    }
    let x = tensor_arg("nn.swiglu", &args[0])?;
    let wg = tensor_arg("nn.swiglu", &args[1])?;
    let wu = tensor_arg("nn.swiglu", &args[2])?;
    let wd = tensor_arg("nn.swiglu", &args[3])?;
    Ok(Value::Tensor(tensor::swiglu(&x, &wg, &wu, &wd)?))
}

/// `nn.reshape(t, shape)` → tensor with the same flat data and a new shape.
pub(crate) fn builtin_reshape(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.reshape() expects 2 arguments, got {}", args.len()));
    }
    let t = tensor_arg("nn.reshape", &args[0])?;
    let shape = shape_arg("nn.reshape", &args[1])?;
    Ok(Value::Tensor(tensor::reshape(&t, shape)?))
}

/// `nn.permute(t, order)` → reordered axes, `out.shape[i] == t.shape[order[i]]`.
pub(crate) fn builtin_permute(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.permute() expects 2 arguments, got {}", args.len()));
    }
    let t = tensor_arg("nn.permute", &args[0])?;
    let raw = int_list("nn.permute", &args[1])?;
    let rank = t.rank() as i64;
    let mut order = Vec::with_capacity(raw.len());
    for axis in raw {
        let a = if axis < 0 { axis + rank } else { axis };
        if a < 0 || a >= rank {
            return Err(format!("nn.permute: axis {axis} is out of range for rank {rank}"));
        }
        order.push(a as usize);
    }
    Ok(Value::Tensor(tensor::permute(&t, &order)?))
}

/// `nn.matmul_t(a, b)` → `a @ bᵀ` (bias-free linear layer when `b` is `[out, in]`).
pub(crate) fn builtin_matmul_t(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.matmul_t() expects 2 arguments, got {}", args.len()));
    }
    let a = tensor_arg("nn.matmul_t", &args[0])?;
    let b = tensor_arg("nn.matmul_t", &args[1])?;
    Ok(Value::Tensor(tensor::matmul_t(&a, &b)?))
}

/// `nn.batched_matmul(a, b)` → batched matrix multiply over the last two axes.
pub(crate) fn builtin_batched_matmul(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.batched_matmul() expects 2 arguments, got {}", args.len()));
    }
    let a = tensor_arg("nn.batched_matmul", &args[0])?;
    let b = tensor_arg("nn.batched_matmul", &args[1])?;
    Ok(Value::Tensor(tensor::batched_matmul(&a, &b)?))
}

/// `nn.slice(t, axis, start, end)` → slice along one axis (negative indices count from the end).
pub(crate) fn builtin_slice(args: &[Value]) -> Result<Value, String> {
    if args.len() != 4 {
        return Err(format!("nn.slice() expects 4 arguments (t, axis, start, end), got {}", args.len()));
    }
    let t = tensor_arg("nn.slice", &args[0])?;
    let axis = int_arg("nn.slice", &args[1], "axis")?;
    let start = int_arg("nn.slice", &args[2], "start")?;
    let end = int_arg("nn.slice", &args[3], "end")?;
    Ok(Value::Tensor(tensor::slice_axis(&t, axis, start, end)?))
}

/// `nn.concat([t, ...], axis)` → concatenate tensors along one axis.
pub(crate) fn builtin_concat(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.concat() expects 2 arguments (tensors, axis), got {}", args.len()));
    }
    let parts = tensor_list("nn.concat", &args[0])?;
    let axis = int_arg("nn.concat", &args[1], "axis")?;
    Ok(Value::Tensor(tensor::concat(&parts, axis)?))
}

/// `nn.mean(t, axis)` → mean over one axis, keeping the axis as size 1 (broadcastable).
pub(crate) fn builtin_mean(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.mean() expects 2 arguments (t, axis), got {}", args.len()));
    }
    let t = tensor_arg("nn.mean", &args[0])?;
    let axis = int_arg("nn.mean", &args[1], "axis")?;
    Ok(Value::Tensor(tensor::mean_axis(&t, axis)?))
}

/// `nn.sigmoid(t)` → elementwise logistic sigmoid.
pub(crate) fn builtin_sigmoid(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.sigmoid() expects 1 argument, got {}", args.len()));
    }
    let t = tensor_arg("nn.sigmoid", &args[0])?;
    Ok(Value::Tensor(tensor::sigmoid(&t)?))
}

/// `nn.sqrt(t)` → elementwise square root.
pub(crate) fn builtin_sqrt(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.sqrt() expects 1 argument, got {}", args.len()));
    }
    let t = tensor_arg("nn.sqrt", &args[0])?;
    Ok(Value::Tensor(tensor::sqrt(&t)?))
}

/// `nn.ones_param(shape)` → trainable parameter initialized to ones (e.g. RMSNorm weight).
pub(crate) fn builtin_ones_param(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.ones_param() expects 1 argument, got {}", args.len()));
    }
    let shape = shape_arg("nn.ones_param", &args[0])?;
    let n = tensor::shape_size(&shape);
    Ok(Value::Tensor(tensor::param(shape, vec![1.0; n])?))
}

pub(crate) fn builtin_shape(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.shape() expects 1 argument, got {}", args.len()));
    }
    let t = tensor_arg("nn.shape", &args[0])?;
    Ok(Value::new_list(t.shape.iter().map(|d| Value::Int(*d as i64)).collect()))
}

pub(crate) fn builtin_item(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.item() expects 1 argument, got {}", args.len()));
    }
    let t = tensor_arg("nn.item", &args[0])?;
    if t.numel() != 1 {
        return Err(format!(
            "nn.item() expects a tensor with one element, got shape {}",
            tensor::fmt_shape(&t.shape)
        ));
    }
    Ok(Value::Float(t.values()[0]))
}

pub(crate) fn builtin_tolist(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.tolist() expects 1 argument, got {}", args.len()));
    }
    let t = tensor_arg("nn.tolist", &args[0])?;
    let data = t.values();
    let mut offset = 0;
    Ok(nested_value(&data, &t.shape, 0, &mut offset))
}

// ---------------------------------------------------------------- differentiable ops

pub(crate) fn builtin_matmul(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.matmul() expects 2 arguments, got {}", args.len()));
    }
    let a = tensor_arg("nn.matmul", &args[0])?;
    let b = tensor_arg("nn.matmul", &args[1])?;
    Ok(Value::Tensor(tensor::matmul(&a, &b)?))
}

pub(crate) fn builtin_transpose(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.transpose() expects 1 argument, got {}", args.len()));
    }
    let a = tensor_arg("nn.transpose", &args[0])?;
    Ok(Value::Tensor(tensor::transpose(&a)?))
}

pub(crate) fn builtin_relu(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.relu() expects 1 argument, got {}", args.len()));
    }
    let a = tensor_arg("nn.relu", &args[0])?;
    Ok(Value::Tensor(tensor::relu(&a)?))
}

pub(crate) fn builtin_tanh(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.tanh() expects 1 argument, got {}", args.len()));
    }
    let a = tensor_arg("nn.tanh", &args[0])?;
    Ok(Value::Tensor(tensor::tanh(&a)?))
}

pub(crate) fn builtin_softmax(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.softmax() expects 1 argument, got {}", args.len()));
    }
    let a = tensor_arg("nn.softmax", &args[0])?;
    Ok(Value::Tensor(tensor::softmax(&a)?))
}

pub(crate) fn builtin_cross_entropy(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.cross_entropy() expects 2 arguments, got {}", args.len()));
    }
    let logits = tensor_arg("nn.cross_entropy", &args[0])?;
    let targets = tensor_arg("nn.cross_entropy", &args[1])?;
    Ok(Value::Tensor(tensor::cross_entropy(&logits, &targets)?))
}

fn bool_arg(caller: &str, value: &Value, what: &str) -> Result<bool, String> {
    match value {
        Value::Bool(b) => Ok(*b),
        other => Err(format!("{caller}: {what} must be a bool, got {}", other.type_name())),
    }
}

/// Elementwise GELU (tanh approximation).
pub(crate) fn builtin_gelu(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.gelu() expects 1 argument, got {}", args.len()));
    }
    let a = tensor_arg("nn.gelu", &args[0])?;
    Ok(Value::Tensor(tensor::gelu(&a)?))
}

/// Flatten every axis after the batch axis: `[B, ...] -> [B, rest]`.
pub(crate) fn builtin_flatten(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.flatten() expects 1 argument, got {}", args.len()));
    }
    let a = tensor_arg("nn.flatten", &args[0])?;
    if a.rank() < 2 {
        return Err(format!(
            "nn.flatten expects a tensor of rank >= 2, got {}",
            tensor::fmt_shape(&a.shape)
        ));
    }
    let batch = a.shape[0];
    let rest: usize = a.shape[1..].iter().product();
    Ok(Value::Tensor(tensor::reshape(&a, vec![batch, rest])?))
}

// ---------------------------------------------------------------- layers and models

fn build_layer_norm(d_model: usize) -> Result<Value, String> {
    let gamma = tensor::param(vec![d_model], vec![1.0; d_model])?;
    let beta = tensor::param(vec![d_model], vec![0.0; d_model])?;
    Ok(map_of(vec![
        ("kind", Value::str("layer_norm")),
        ("d_model", Value::Int(d_model as i64)),
        ("eps", Value::Float(1e-5)),
        ("gamma", Value::Tensor(gamma)),
        ("beta", Value::Tensor(beta)),
    ]))
}

fn build_attention(d_model: usize, heads: usize, causal: bool) -> Result<Value, String> {
    if d_model == 0 || heads == 0 || d_model % heads != 0 {
        return Err(format!(
            "nn.attention: d_model ({d_model}) must be a positive multiple of heads ({heads})"
        ));
    }
    let limit = 1.0 / (d_model as f64).sqrt();
    let mut entries = vec![
        ("kind", Value::str("attention")),
        ("d_model", Value::Int(d_model as i64)),
        ("heads", Value::Int(heads as i64)),
        ("causal", Value::Bool(causal)),
    ];
    for key in ["wq", "wk", "wv", "wo"] {
        let w = tensor::param(vec![d_model, d_model], random_weights(d_model * d_model, limit))?;
        entries.push((key, Value::Tensor(w)));
    }
    Ok(map_of(entries))
}

/// `nn.layer_norm(d_model)` → layer-normalization layer over the last axis.
pub(crate) fn builtin_layer_norm(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.layer_norm() expects 1 argument, got {}", args.len()));
    }
    let d = int_arg("nn.layer_norm", &args[0], "d_model")?;
    if d <= 0 {
        return Err(format!("nn.layer_norm: d_model must be positive, got {d}"));
    }
    build_layer_norm(d as usize)
}

/// `nn.embedding(vocab, dim)` → token embedding table `[vocab, dim]`.
pub(crate) fn builtin_embedding(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.embedding() expects 2 arguments, got {}", args.len()));
    }
    let vocab = int_arg("nn.embedding", &args[0], "vocab")?;
    let dim = int_arg("nn.embedding", &args[1], "dim")?;
    if vocab <= 0 || dim <= 0 {
        return Err(format!(
            "nn.embedding: vocab and dim must be positive, got {vocab} and {dim}"
        ));
    }
    let (vocab, dim) = (vocab as usize, dim as usize);
    let weight = tensor::param(vec![vocab, dim], random_weights(vocab * dim, 0.02))?;
    Ok(map_of(vec![
        ("kind", Value::str("embedding")),
        ("vocab", Value::Int(vocab as i64)),
        ("dim", Value::Int(dim as i64)),
        ("weight", Value::Tensor(weight)),
    ]))
}

/// `nn.attention(d_model, heads, causal)` → multi-head self-attention layer.
pub(crate) fn builtin_attention(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("nn.attention() expects 3 arguments, got {}", args.len()));
    }
    let d_model = int_arg("nn.attention", &args[0], "d_model")?;
    let heads = int_arg("nn.attention", &args[1], "heads")?;
    let causal = bool_arg("nn.attention", &args[2], "causal")?;
    if d_model <= 0 || heads <= 0 {
        return Err(format!(
            "nn.attention: d_model and heads must be positive, got {d_model} and {heads}"
        ));
    }
    build_attention(d_model as usize, heads as usize, causal)
}

/// `nn.transformer_block(d_model, heads, ff, causal)` → pre-LN Transformer block
/// (attention + residual, then GELU feed-forward + residual).
pub(crate) fn builtin_transformer_block(args: &[Value]) -> Result<Value, String> {
    if args.len() != 4 {
        return Err(format!(
            "nn.transformer_block() expects 4 arguments, got {}",
            args.len()
        ));
    }
    let d_model = int_arg("nn.transformer_block", &args[0], "d_model")?;
    let heads = int_arg("nn.transformer_block", &args[1], "heads")?;
    let ff = int_arg("nn.transformer_block", &args[2], "ff")?;
    let causal = bool_arg("nn.transformer_block", &args[3], "causal")?;
    if d_model <= 0 || heads <= 0 || ff <= 0 {
        return Err(format!(
            "nn.transformer_block: d_model, heads and ff must be positive, got {d_model}, {heads}, {ff}"
        ));
    }
    let (d, h, f) = (d_model as usize, heads as usize, ff as usize);
    let attn = build_attention(d, h, causal)?;
    let ln1 = build_layer_norm(d)?;
    let ln2 = build_layer_norm(d)?;
    let limit = (6.0 / (d + f) as f64).sqrt();
    let ff1_w = tensor::param(vec![f, d], random_weights(f * d, limit))?;
    let ff1_b = tensor::param(vec![f], vec![0.0; f])?;
    let ff2_w = tensor::param(vec![d, f], random_weights(d * f, limit))?;
    let ff2_b = tensor::param(vec![d], vec![0.0; d])?;
    Ok(map_of(vec![
        ("kind", Value::str("transformer_block")),
        ("d_model", Value::Int(d as i64)),
        ("heads", Value::Int(h as i64)),
        ("ff", Value::Int(f as i64)),
        ("causal", Value::Bool(causal)),
        ("attn", attn),
        ("ln1", ln1),
        ("ln2", ln2),
        ("ff1_w", Value::Tensor(ff1_w)),
        ("ff1_b", Value::Tensor(ff1_b)),
        ("ff2_w", Value::Tensor(ff2_w)),
        ("ff2_b", Value::Tensor(ff2_b)),
    ]))
}

/// `nn.conv2d(in_channels, out_channels, kernel)` → 2D convolution layer (NHWC input
/// `[batch, channels, height, width]`, stride 1, no padding).
pub(crate) fn builtin_conv2d(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("nn.conv2d() expects 3 arguments, got {}", args.len()));
    }
    let in_ch = int_arg("nn.conv2d", &args[0], "in_channels")?;
    let out_ch = int_arg("nn.conv2d", &args[1], "out_channels")?;
    let kernel = int_arg("nn.conv2d", &args[2], "kernel")?;
    if in_ch <= 0 || out_ch <= 0 || kernel <= 0 {
        return Err(format!(
            "nn.conv2d: in_channels, out_channels and kernel must be positive, got {in_ch}, {out_ch}, {kernel}"
        ));
    }
    let (ic, oc, k) = (in_ch as usize, out_ch as usize, kernel as usize);
    let limit = (6.0 / ((ic + oc) * k * k) as f64).sqrt();
    let w = tensor::param(vec![oc, ic, k, k], random_weights(oc * ic * k * k, limit))?;
    let b = tensor::param(vec![oc], vec![0.0; oc])?;
    Ok(map_of(vec![
        ("kind", Value::str("conv2d")),
        ("in_channels", Value::Int(ic as i64)),
        ("out_channels", Value::Int(oc as i64)),
        ("kernel", Value::Int(k as i64)),
        ("w", Value::Tensor(w)),
        ("b", Value::Tensor(b)),
    ]))
}

/// `nn.dropout(p)` → inverted-dropout layer, active until `nn.eval(model)`.
pub(crate) fn builtin_dropout(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.dropout() expects 1 argument, got {}", args.len()));
    }
    let p = float_arg("nn.dropout", &args[0], "p")?;
    if !(0.0..1.0).contains(&p) {
        return Err(format!("nn.dropout: p must be in [0, 1), got {p}"));
    }
    Ok(map_of(vec![
        ("kind", Value::str("dropout")),
        ("p", Value::Float(p)),
        ("training", Value::Bool(true)),
    ]))
}

fn set_training(value: &Value, on: bool) {
    match value {
        Value::Map(map) => {
            let kind = match map.borrow().get(&Key::Str("kind".into())) {
                Some(Value::Str(kind)) => Some(kind.to_string()),
                _ => None,
            };
            if kind.as_deref() == Some("dropout") {
                map.borrow_mut().insert(Key::Str("training".into()), Value::Bool(on));
                return;
            }
            let children: Vec<Value> = map.borrow().values().cloned().collect();
            for child in &children {
                set_training(child, on);
            }
        }
        Value::List(items) => {
            let items: Vec<Value> = items.borrow().clone();
            for item in &items {
                set_training(item, on);
            }
        }
        _ => {}
    }
}

/// `nn.train(model)` → dropout layers enabled (returns the model).
pub(crate) fn builtin_train(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.train() expects 1 argument, got {}", args.len()));
    }
    set_training(&args[0], true);
    Ok(args[0].clone())
}

/// `nn.eval(model)` → dropout layers disabled (returns the model).
pub(crate) fn builtin_eval(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.eval() expects 1 argument, got {}", args.len()));
    }
    set_training(&args[0], false);
    Ok(args[0].clone())
}

/// `nn.pos_embed(max_len, dim)` → learned position embedding table added to
/// `[batch, seq, dim]` inputs (used by language models).
pub(crate) fn builtin_pos_embed(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.pos_embed() expects 2 arguments, got {}", args.len()));
    }
    let max_len = int_arg("nn.pos_embed", &args[0], "max_len")?;
    let dim = int_arg("nn.pos_embed", &args[1], "dim")?;
    if max_len <= 0 || dim <= 0 {
        return Err(format!(
            "nn.pos_embed: max_len and dim must be positive, got {max_len} and {dim}"
        ));
    }
    let (max_len, dim) = (max_len as usize, dim as usize);
    let weight = tensor::param(vec![max_len, dim], random_weights(max_len * dim, 0.02))?;
    Ok(map_of(vec![
        ("kind", Value::str("pos_embed")),
        ("max_len", Value::Int(max_len as i64)),
        ("dim", Value::Int(dim as i64)),
        ("weight", Value::Tensor(weight)),
    ]))
}

fn check_layer(layer: &Value) -> Result<Value, String> {
    const KINDS: [&str; 14] = [
        "linear",
        "conv2d",
        "relu",
        "tanh",
        "gelu",
        "softmax",
        "flatten",
        "flat_tokens",
        "dropout",
        "layer_norm",
        "embedding",
        "pos_embed",
        "attention",
        "transformer_block",
    ];
    match layer {
        Value::Str(name) => match &**name {
            "relu" | "tanh" | "gelu" | "softmax" | "flatten" | "flat_tokens" => {
                Ok(map_of(vec![("kind", Value::str(name))]))
            }
            other => Err(format!(
                "nn.sequential: unknown layer '{other}' (expected a layer map or one of \"relu\", \"tanh\", \"gelu\", \"softmax\", \"flatten\")"
            )),
        },
        Value::Map(_) => match kind_of("nn.sequential", layer)?.as_str() {
            kind if KINDS.contains(&kind) => Ok(layer.clone()),
            other => Err(format!("nn.sequential: unknown layer kind '{other}'")),
        },
        other => Err(format!(
            "nn.sequential: expected a layer map or activation name, got {}",
            other.type_name()
        )),
    }
}

/// `nn.linear(inputs, outputs)` → a linear layer with Glorot-uniform weights and zero bias.
pub(crate) fn builtin_linear(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.linear() expects 2 arguments, got {}", args.len()));
    }
    let inputs = int_arg("nn.linear", &args[0], "inputs")?;
    let outputs = int_arg("nn.linear", &args[1], "outputs")?;
    if inputs <= 0 || outputs <= 0 {
        return Err(format!(
            "nn.linear: inputs and outputs must be positive, got {inputs} and {outputs}"
        ));
    }
    let (inputs, outputs) = (inputs as usize, outputs as usize);
    let limit = (6.0 / (inputs + outputs) as f64).sqrt();
    let weights = random_weights(inputs * outputs, limit);
    let w = tensor::param(vec![outputs, inputs], weights)?;
    let b = tensor::param(vec![outputs], vec![0.0; outputs])?;
    Ok(map_of(vec![
        ("kind", Value::str("linear")),
        ("inputs", Value::Int(inputs as i64)),
        ("outputs", Value::Int(outputs as i64)),
        ("w", Value::Tensor(w)),
        ("b", Value::Tensor(b)),
    ]))
}

/// `nn.sequential([layer, ...])` → a model map; activations may be layer maps or
/// the strings `"relu"`, `"tanh"`, `"softmax"`.
pub(crate) fn builtin_sequential(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.sequential() expects 1 argument, got {}", args.len()));
    }
    let Value::List(items) = &args[0] else {
        return Err(format!(
            "nn.sequential() expects a list of layers, got {}",
            args[0].type_name()
        ));
    };
    if items.borrow().is_empty() {
        return Err("nn.sequential() needs at least one layer".to_owned());
    }
    let mut layers = Vec::new();
    for item in items.borrow().iter() {
        layers.push(check_layer(item)?);
    }
    Ok(map_of(vec![
        ("kind", Value::str("sequential")),
        ("layers", Value::new_list(layers)),
    ]))
}

fn apply_linear(layer: &Value, x: &TensorRef) -> Result<TensorRef, String> {
    let w = tensor_arg("nn.forward", &get_field(layer, "w").ok_or("nn.forward: linear layer has no 'w'")?)?;
    let b = tensor_arg("nn.forward", &get_field(layer, "b").ok_or("nn.forward: linear layer has no 'b'")?)?;
    tensor::linear(x, &w, &b)
}

fn apply_layer_norm_map(layer: &Value, x: &TensorRef) -> Result<TensorRef, String> {
    let gamma = tensor_field("nn.forward", layer, "gamma")?;
    let beta = tensor_field("nn.forward", layer, "beta")?;
    let eps = match get_field(layer, "eps") {
        Some(v) => float_arg("nn.forward", &v, "eps")?,
        None => 1e-5,
    };
    tensor::layer_norm(x, &gamma, &beta, eps)
}

fn apply_attention(layer: &Value, x: &TensorRef) -> Result<TensorRef, String> {
    let d_model = int_field("nn.forward", layer, "d_model")? as usize;
    let heads = int_field("nn.forward", layer, "heads")? as usize;
    let causal = bool_field("nn.forward", layer, "causal")?;
    if heads == 0 || d_model % heads != 0 {
        return Err(format!(
            "nn.forward: attention d_model {d_model} is not divisible by heads {heads}"
        ));
    }
    if x.rank() != 3 || x.shape[2] != d_model {
        return Err(format!(
            "nn.forward: attention expects input [batch, seq, {d_model}], got {}",
            tensor::fmt_shape(&x.shape)
        ));
    }
    let (b, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    let dh = d / heads;
    let wq = tensor_field("nn.forward", layer, "wq")?;
    let wk = tensor_field("nn.forward", layer, "wk")?;
    let wv = tensor_field("nn.forward", layer, "wv")?;
    let wo = tensor_field("nn.forward", layer, "wo")?;
    let flat = tensor::reshape(x, vec![b * t, d])?;
    let project = |w: &TensorRef| -> Result<TensorRef, String> {
        let y = tensor::matmul_t(&flat, w)?;
        let split = tensor::reshape(&y, vec![b, t, heads, dh])?;
        tensor::permute(&split, &[0, 2, 1, 3]) // [B, H, T, Dh]
    };
    let q = project(&wq)?;
    let k = project(&wk)?;
    let v = project(&wv)?;
    let kt = tensor::swap_last(&k)?; // [B, H, Dh, T]
    let scores = tensor::batched_matmul(&q, &kt)?; // [B, H, T, T]
    let scale = 1.0 / (dh as f64).sqrt();
    let mut scores = tensor::mul(&scores, &tensor::scalar(scale))?;
    if causal {
        scores = tensor::add(&scores, &causal_mask(t)?)?;
    }
    let weights = tensor::softmax(&scores)?;
    let ctx = tensor::batched_matmul(&weights, &v)?; // [B, H, T, Dh]
    let merged = tensor::permute(&ctx, &[0, 2, 1, 3])?; // [B, T, H, Dh]
    let merged = tensor::reshape(&merged, vec![b * t, d])?;
    let out = tensor::matmul_t(&merged, &wo)?;
    tensor::reshape(&out, vec![b, t, d])
}

fn apply_transformer_block(layer: &Value, x: &TensorRef) -> Result<TensorRef, String> {
    let d_model = int_field("nn.forward", layer, "d_model")? as usize;
    if x.rank() != 3 || x.shape[2] != d_model {
        return Err(format!(
            "nn.forward: transformer_block expects input [batch, seq, {d_model}], got {}",
            tensor::fmt_shape(&x.shape)
        ));
    }
    let (b, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    let attn = get_field(layer, "attn").ok_or("nn.forward: transformer_block has no 'attn'")?;
    let ln1 = get_field(layer, "ln1").ok_or("nn.forward: transformer_block has no 'ln1'")?;
    let ln2 = get_field(layer, "ln2").ok_or("nn.forward: transformer_block has no 'ln2'")?;
    let h = apply_layer_norm_map(&ln1, x)?;
    let a = apply_attention(&attn, &h)?;
    let y = tensor::add(x, &a)?;
    let h2 = apply_layer_norm_map(&ln2, &y)?;
    let flat = tensor::reshape(&h2, vec![b * t, d])?;
    let ff1_w = tensor_field("nn.forward", layer, "ff1_w")?;
    let ff1_b = tensor_field("nn.forward", layer, "ff1_b")?;
    let ff2_w = tensor_field("nn.forward", layer, "ff2_w")?;
    let ff2_b = tensor_field("nn.forward", layer, "ff2_b")?;
    let ff = tensor::linear(&flat, &ff1_w, &ff1_b)?;
    let ff = tensor::gelu(&ff)?;
    let out = tensor::linear(&ff, &ff2_w, &ff2_b)?;
    let out = tensor::reshape(&out, vec![b, t, d])?;
    tensor::add(&y, &out)
}

fn apply_layer(layer: &Value, x: &TensorRef) -> Result<TensorRef, String> {
    match kind_of("nn.forward", layer)?.as_str() {
        "linear" => apply_linear(layer, x),
        "relu" => tensor::relu(x),
        "tanh" => tensor::tanh(x),
        "gelu" => tensor::gelu(x),
        "softmax" => tensor::softmax(x),
        "flatten" => {
            if x.rank() < 2 {
                return Err(format!(
                    "nn.forward: flatten expects rank >= 2, got {}",
                    tensor::fmt_shape(&x.shape)
                ));
            }
            let batch = x.shape[0];
            let rest: usize = x.shape[1..].iter().product();
            tensor::reshape(x, vec![batch, rest])
        }
        "dropout" => {
            let p = float_field("nn.forward", layer, "p")?;
            let training = bool_field("nn.forward", layer, "training")?;
            if training && p > 0.0 {
                let mut rng = tensor::Rng::new(next_u64());
                tensor::dropout(x, p, &mut rng)
            } else {
                Ok(Rc::clone(x))
            }
        }
        "conv2d" => {
            let w = tensor_field("nn.forward", layer, "w")?;
            let b = tensor_field("nn.forward", layer, "b")?;
            tensor::conv2d(x, &w, &b, 1, 0)
        }
        "layer_norm" => apply_layer_norm_map(layer, x),
        "embedding" => {
            let weight = tensor_field("nn.forward", layer, "weight")?;
            tensor::embedding(&weight, x)
        }
        "pos_embed" => {
            let weight = tensor_field("nn.forward", layer, "weight")?;
            tensor::add_position(x, &weight)
        }
        "flat_tokens" => {
            if x.rank() < 3 {
                return Err(format!(
                    "nn.forward: flat_tokens expects rank >= 3, got {}",
                    tensor::fmt_shape(&x.shape)
                ));
            }
            let rows = x.shape[0] * x.shape[1];
            let rest: usize = x.shape[2..].iter().product();
            tensor::reshape(x, vec![rows, rest])
        }
        "attention" => apply_attention(layer, x),
        "transformer_block" => apply_transformer_block(layer, x),
        other => Err(format!("nn.forward: unknown layer kind '{other}'")),
    }
}

fn forward_tensor(model: &Value, x: &TensorRef) -> Result<TensorRef, String> {
    let mut current = Rc::clone(x);
    match kind_of("nn.forward", model)?.as_str() {
        "sequential" => {
            let Some(Value::List(layers)) = get_field(model, "layers") else {
                return Err("nn.forward: sequential model has no 'layers' list".to_owned());
            };
            let layers: Vec<Value> = layers.borrow().clone();
            for layer in &layers {
                current = apply_layer(layer, &current)?;
            }
        }
        _ => current = apply_layer(model, &current)?,
    }
    Ok(current)
}

/// `nn.forward(model, x)` → the model output tensor.
pub(crate) fn builtin_forward(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.forward() expects 2 arguments, got {}", args.len()));
    }
    let x = tensor_arg("nn.forward", &args[1])?;
    Ok(Value::Tensor(forward_tensor(&args[0], &x)?))
}

/// Sample one index from a logit row with temperature / top-k.
pub(crate) fn sample_index(
    row: &[f64],
    temperature: f64,
    top_k: usize,
    rng: &mut tensor::Rng,
) -> Result<usize, String> {
    if row.is_empty() {
        return Err("cannot sample from an empty distribution".to_owned());
    }
    if temperature < 0.0 || !temperature.is_finite() {
        return Err(format!("temperature must be non-negative, got {temperature}"));
    }
    if temperature == 0.0 {
        let mut best = 0;
        for (i, value) in row.iter().enumerate() {
            if *value > row[best] {
                best = i;
            }
        }
        return Ok(best);
    }
    let scaled: Vec<f64> = row.iter().map(|v| v / temperature).collect();
    let mut eligible: Vec<usize> = (0..row.len()).collect();
    if top_k > 0 && top_k < row.len() {
        eligible.sort_by(|&a, &b| {
            scaled[b]
                .partial_cmp(&scaled[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        eligible.truncate(top_k);
    }
    let max = eligible
        .iter()
        .map(|&i| scaled[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = eligible.iter().map(|&i| (scaled[i] - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Ok(eligible[0]);
    }
    let mut r = rng.next_f64() * sum;
    for (idx, &w) in weights.iter().enumerate() {
        if r < w {
            return Ok(eligible[idx]);
        }
        r -= w;
    }
    Ok(*eligible.last().expect("eligible is not empty"))
}

/// `nn.generate(model, prompt_ids, max_new, temperature, top_k)` → token ids
/// (prompt followed by `max_new` sampled ids). The model must produce `[seq, vocab]`
/// logits (embedding → pos_embed → blocks → "flat_tokens" → linear).
pub(crate) fn builtin_generate(args: &[Value]) -> Result<Value, String> {
    if args.len() != 5 {
        return Err(format!(
            "nn.generate() expects 5 arguments (model, prompt_ids, max_new, temperature, top_k), got {}",
            args.len()
        ));
    }
    let model = &args[0];
    let prompt = tensor_arg("nn.generate", &args[1])?;
    let max_new = int_arg("nn.generate", &args[2], "max_new")?;
    let temperature = float_arg("nn.generate", &args[3], "temperature")?;
    let top_k = int_arg("nn.generate", &args[4], "top_k")?;
    if max_new < 0 || top_k < 0 {
        return Err("nn.generate: max_new and top_k must be non-negative".to_owned());
    }
    let shape = prompt.shape.clone();
    if !(shape.len() == 1 || (shape.len() == 2 && shape[0] == 1)) {
        return Err(format!(
            "nn.generate: prompt must have shape [seq] or [1, seq], got {}",
            tensor::fmt_shape(&shape)
        ));
    }
    let mut ids: Vec<f64> = prompt.values();
    for (i, raw) in ids.iter().enumerate() {
        if raw.fract() != 0.0 || *raw < 0.0 {
            return Err(format!("nn.generate: prompt[{i}] = {raw} is not a token id"));
        }
    }
    if ids.is_empty() {
        return Err("nn.generate: prompt is empty".to_owned());
    }
    let mut rng = tensor::Rng::new(next_u64());
    for _ in 0..max_new {
        let t = ids.len();
        let input = tensor::constant(vec![1, t], ids.clone())?;
        // Sampling never backpropagates: skip building the gradient graph.
        let out = tensor::without_grad(|| forward_tensor(model, &input))?;
        let out_shape = out.shape.clone();
        let vocab = match out_shape.as_slice() {
            [rows, v] if *rows == t => *v,
            other => {
                return Err(format!(
                    "nn.generate: model must output [seq, vocab] (got {} for seq {t}); end the model with flat_tokens + a dense vocabulary projection",
                    tensor::fmt_shape(other)
                ))
            }
        };
        let values = out.values();
        let row = &values[(t - 1) * vocab..t * vocab];
        let next = sample_index(row, temperature, top_k as usize, &mut rng)?;
        ids.push(next as f64);
    }
    Ok(Value::new_list(ids.iter().map(|v| Value::Int(*v as i64)).collect()))
}

fn collect_params(model: &Value, out: &mut Vec<Value>) -> Result<(), String> {
    match kind_of("nn.params", model)?.as_str() {
        "sequential" => {
            let Some(Value::List(layers)) = get_field(model, "layers") else {
                return Err("nn.params: sequential model has no 'layers' list".to_owned());
            };
            let layers: Vec<Value> = layers.borrow().clone();
            for layer in &layers {
                collect_params(layer, out)?;
            }
            Ok(())
        }
        "linear" => {
            for key in ["w", "b"] {
                let tensor = get_field(model, key)
                    .ok_or_else(|| format!("nn.params: linear layer has no '{key}'"))?;
                tensor_arg("nn.params", &tensor)?;
                out.push(Value::Tensor(tensor_arg("nn.params", &tensor)?));
            }
            Ok(())
        }
        "conv2d" | "embedding" | "layer_norm" | "attention" | "transformer_block" => {
            let keys: &[&str] = match kind_of("nn.params", model)?.as_str() {
                "conv2d" => &["w", "b"],
                "embedding" => &["weight"],
                "layer_norm" => &["gamma", "beta"],
                "attention" => &["wq", "wk", "wv", "wo"],
                _ => &["ff1_w", "ff1_b", "ff2_w", "ff2_b"],
            };
            if kind_of("nn.params", model)? == "transformer_block" {
                for nested in ["attn", "ln1", "ln2"] {
                    let child = get_field(model, nested)
                        .ok_or_else(|| format!("nn.params: transformer_block has no '{nested}'"))?;
                    collect_params(&child, out)?;
                }
            }
            for key in keys {
                match get_field(model, key) {
                    Some(Value::Tensor(t)) => out.push(Value::Tensor(t)),
                    Some(other) => {
                        return Err(format!(
                            "nn.params: layer field '{key}' must be a Tensor, got {}",
                            other.type_name()
                        ))
                    }
                    None => return Err(format!("nn.params: layer has no '{key}'")),
                }
            }
            Ok(())
        }
        "pos_embed" => {
            let field = get_field(model, "weight").ok_or("nn.params: pos_embed layer has no 'weight'")?;
            let weight = tensor_arg("nn.params", &field)?;
            out.push(Value::Tensor(weight));
            Ok(())
        }
        "relu" | "tanh" | "gelu" | "softmax" | "flatten" | "flat_tokens" | "dropout" => Ok(()),
        other => Err(format!("nn.params: unknown layer kind '{other}'")),
    }
}

/// `nn.params(model)` → list of parameter tensors (weights and biases in layer order).
pub(crate) fn builtin_params(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.params() expects 1 argument, got {}", args.len()));
    }
    let mut out = Vec::new();
    collect_params(&args[0], &mut out)?;
    Ok(Value::new_list(out))
}

// ---------------------------------------------------------------- gradients and optimizers

/// `nn.grad(loss, params)` → one gradient tensor per parameter.
pub(crate) fn builtin_grad(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.grad() expects 2 arguments, got {}", args.len()));
    }
    let loss = tensor_arg("nn.grad", &args[0])?;
    let params = tensor_list("nn.grad", &args[1])?;
    let grads = tensor::grad(&loss, &params)?;
    Ok(Value::new_list(grads.into_iter().map(Value::Tensor).collect()))
}

/// `nn.sgd(params, lr)` → optimizer map.
pub(crate) fn builtin_sgd(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.sgd() expects 2 arguments, got {}", args.len()));
    }
    tensor_list("nn.sgd", &args[0])?;
    let lr = float_arg("nn.sgd", &args[1], "lr")?;
    if lr < 0.0 {
        return Err(format!("nn.sgd: lr must be non-negative, got {lr}"));
    }
    Ok(map_of(vec![
        ("kind", Value::str("sgd")),
        ("params", args[0].clone()),
        ("lr", Value::Float(lr)),
    ]))
}

/// `nn.adamw(params, lr, weight_decay)` → optimizer map with first/second moment buffers.
pub(crate) fn builtin_adamw(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("nn.adamw() expects 3 arguments, got {}", args.len()));
    }
    let params = tensor_list("nn.adamw", &args[0])?;
    let lr = float_arg("nn.adamw", &args[1], "lr")?;
    let weight_decay = float_arg("nn.adamw", &args[2], "weight_decay")?;
    if lr < 0.0 || weight_decay < 0.0 {
        return Err("nn.adamw: lr and weight_decay must be non-negative".to_owned());
    }
    let m: Vec<Value> = params.iter().map(|p| Value::Tensor(zeros_like(p))).collect();
    let v: Vec<Value> = params.iter().map(|p| Value::Tensor(zeros_like(p))).collect();
    Ok(map_of(vec![
        ("kind", Value::str("adamw")),
        ("params", args[0].clone()),
        ("lr", Value::Float(lr)),
        ("weight_decay", Value::Float(weight_decay)),
        ("m", Value::new_list(m)),
        ("v", Value::new_list(v)),
        ("t", Value::Int(0)),
    ]))
}

/// `nn.step(opt, grads)` → update the parameters in place.
pub(crate) fn builtin_step(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.step() expects 2 arguments, got {}", args.len()));
    }
    let opt = &args[0];
    let kind = kind_of("nn.step", opt)?;
    let params_value = get_field(opt, "params").ok_or("nn.step: optimizer has no 'params'")?;
    let params = tensor_list("nn.step", &params_value)?;
    let grads = tensor_list("nn.step", &args[1])?;
    if params.len() != grads.len() {
        return Err(format!(
            "nn.step: optimizer has {} parameters but got {} gradients",
            params.len(),
            grads.len()
        ));
    }
    let lr = float_arg("nn.step", &get_field(opt, "lr").ok_or("nn.step: optimizer has no 'lr'")?, "lr")?;
    match kind.as_str() {
        "sgd" => {
            for (p, g) in params.iter().zip(&grads) {
                if p.shape != g.shape {
                    return Err(format!(
                        "nn.step: gradient shape {} does not match parameter shape {}",
                        tensor::fmt_shape(&g.shape),
                        tensor::fmt_shape(&p.shape)
                    ));
                }
                tensor::sgd_in_place(p, g, lr).map_err(|msg| format!("nn.step: {msg}"))?;
            }
        }
        "adamw" => {
            let weight_decay = float_arg(
                "nn.step",
                &get_field(opt, "weight_decay").ok_or("nn.step: adamw has no 'weight_decay'")?,
                "weight_decay",
            )?;
            let step = match get_field(opt, "t") {
                Some(Value::Int(n)) => n + 1,
                _ => 1,
            };
            let Some(Value::List(m_list)) = get_field(opt, "m") else {
                return Err("nn.step: adamw optimizer has no 'm' list".to_owned());
            };
            let Some(Value::List(v_list)) = get_field(opt, "v") else {
                return Err("nn.step: adamw optimizer has no 'v' list".to_owned());
            };
            if m_list.borrow().len() != params.len() || v_list.borrow().len() != params.len() {
                return Err("nn.step: optimizer moment buffers do not match its parameters".to_owned());
            }
            let (beta1, beta2, eps) = (0.9_f64, 0.999_f64, 1e-8_f64);
            for (i, (p, g)) in params.iter().zip(&grads).enumerate() {
                if p.shape != g.shape {
                    return Err(format!(
                        "nn.step: gradient shape {} does not match parameter shape {}",
                        tensor::fmt_shape(&g.shape),
                        tensor::fmt_shape(&p.shape)
                    ));
                }
                let m = tensor_arg("nn.step", &m_list.borrow()[i])?;
                let v = tensor_arg("nn.step", &v_list.borrow()[i])?;
                // AdamW: decoupled weight decay, then the adaptive step; updates in place.
                tensor::adamw_in_place(p, g, &m, &v, lr, weight_decay, beta1, beta2, step, eps)
                    .map_err(|msg| format!("nn.step: {msg}"))?;
            }
            if let Value::Map(map) = opt {
                map.borrow_mut().insert(Key::Str("t".into()), Value::Int(step));
            }
        }
        other => return Err(format!("nn.step: unknown optimizer '{other}'")),
    }
    Ok(Value::Nil)
}

/// `nn.accuracy(logits, targets)` → fraction of correct argmax predictions.
pub(crate) fn builtin_accuracy(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.accuracy() expects 2 arguments, got {}", args.len()));
    }
    let logits = tensor_arg("nn.accuracy", &args[0])?;
    let targets = tensor_arg("nn.accuracy", &args[1])?;
    if logits.rank() != 2 {
        return Err(format!(
            "nn.accuracy: logits must be 2D [batch, classes], got {}",
            tensor::fmt_shape(&logits.shape)
        ));
    }
    let (n, c) = (logits.shape[0], logits.shape[1]);
    if n == 0 {
        return Err("nn.accuracy: empty batch".to_owned());
    }
    let lv = logits.values();
    let tv = targets.values();
    let mut correct = 0usize;
    let argmax = |row: &[f64]| -> usize {
        let mut best = 0;
        for (j, value) in row.iter().enumerate() {
            if *value > row[best] {
                best = j;
            }
        }
        best
    };
    if targets.shape == vec![n] {
        for i in 0..n {
            let pred = argmax(&lv[i * c..(i + 1) * c]);
            let target = tv[i];
            if target.fract() == 0.0 && pred as f64 == target {
                correct += 1;
            }
        }
    } else if targets.shape == logits.shape {
        for i in 0..n {
            let pred = argmax(&lv[i * c..(i + 1) * c]);
            let target = argmax(&tv[i * c..(i + 1) * c]);
            if pred == target {
                correct += 1;
            }
        }
    } else {
        return Err(format!(
            "nn.accuracy: targets must have shape [{n}] or {}, got {}",
            tensor::fmt_shape(&logits.shape),
            tensor::fmt_shape(&targets.shape)
        ));
    }
    Ok(Value::Float(correct as f64 / n as f64))
}

/// `nn.f32()`: create tensors as f32 and run matrix products with the f32 kernel
/// (half the memory traffic, twice the SIMD width). Elementwise ops compute in f64
/// and store back as f32. Call it before building the model.
pub(crate) fn builtin_f32(_args: &[Value]) -> Result<Value, String> {
    tensor::set_f32_mode(true);
    Ok(Value::Nil)
}

/// `nn.f64()`: back to the default f64 tensors.
pub(crate) fn builtin_f64(_args: &[Value]) -> Result<Value, String> {
    tensor::set_f32_mode(false);
    Ok(Value::Nil)
}

pub(crate) fn builtin_seed(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.seed() expects 1 argument, got {}", args.len()));
    }
    let seed = int_arg("nn.seed", &args[0], "seed")?;
    RNG.with(|rng| rng.set(seed as u64));
    Ok(Value::Nil)
}

// ---------------------------------------------------------------- data helpers

fn cell_text(caller: &str, value: &Value) -> Result<String, String> {
    match value {
        Value::Str(s) => Ok(s.to_string()),
        Value::Int(n) => Ok(n.to_string()),
        Value::Float(x) => Ok(x.to_string()),
        Value::Bool(b) => Ok(b.to_string()),
        other => Err(format!("{caller}: a {} cannot be used as a table cell", other.type_name())),
    }
}

/// `nn.table(rows, features, label)` → `{"x": Tensor[N, F], "y": Tensor[N], "classes": [str], "samples": N}`.
/// Classes are sorted; `y` holds class indices into `classes`.
pub(crate) fn builtin_table(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("nn.table() expects 3 arguments, got {}", args.len()));
    }
    let caller = "nn.table";
    let Value::List(rows) = &args[0] else {
        return Err(format!("{caller}: rows must be a list of maps (e.g. from read_csv)"));
    };
    let rows: Vec<Value> = rows.borrow().clone();
    if rows.is_empty() {
        return Err(format!("{caller}: no rows"));
    }
    let Value::List(feature_items) = &args[1] else {
        return Err(format!("{caller}: features must be a list of column names"));
    };
    let mut features = Vec::new();
    for item in feature_items.borrow().iter() {
        match item {
            Value::Str(s) => features.push(s.to_string()),
            other => return Err(format!("{caller}: feature names must be str, got {}", other.type_name())),
        }
    }
    if features.is_empty() {
        return Err(format!("{caller}: needs at least one feature column"));
    }
    let Value::Str(label_col) = &args[2] else {
        return Err(format!("{caller}: label must be a column name string"));
    };

    let mut xs: Vec<f64> = Vec::with_capacity(rows.len() * features.len());
    let mut labels: Vec<String> = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let Value::Map(entries) = row else {
            return Err(format!("{caller}: row {index} must be a map, got {}", row.type_name()));
        };
        let entries = entries.borrow();
        let lookup = |name: &str| -> Option<&Value> {
            entries
                .iter()
                .find(|(k, _)| matches!(k, Key::Str(s) if s.as_ref() == name))
                .map(|(_, v)| v)
        };
        for feature in &features {
            let cell = lookup(feature)
                .ok_or_else(|| format!("{caller}: row {index} has no feature column '{feature}'"))?;
            let text = cell_text(caller, cell)?;
            let value: f64 = text
                .trim()
                .parse()
                .map_err(|_| format!("{caller}: row {index} feature '{feature}' is not a number: {text:?}"))?;
            xs.push(value);
        }
        let label_cell = lookup(label_col)
            .ok_or_else(|| format!("{caller}: row {index} has no label column '{label_col}'"))?;
        let label = cell_text(caller, label_cell)?;
        if label.trim().is_empty() {
            return Err(format!("{caller}: row {index} has an empty label"));
        }
        labels.push(label);
    }
    let classes: Vec<String> = labels.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
    if classes.len() < 2 {
        return Err(format!(
            "{caller}: need at least 2 classes in '{label_col}', found {}",
            classes.len()
        ));
    }
    let ys: Vec<f64> = labels
        .iter()
        .map(|label| classes.binary_search(label).expect("label in class set") as f64)
        .collect();
    let n = rows.len();
    let x = tensor::constant(vec![n, features.len()], xs)?;
    let y = tensor::constant(vec![n], ys)?;
    Ok(map_of(vec![
        ("x", Value::Tensor(x)),
        ("y", Value::Tensor(y)),
        ("classes", Value::new_list(classes.iter().map(|c| Value::str(c)).collect())),
        ("samples", Value::Int(n as i64)),
    ]))
}

/// `nn.select(x, y, indices)` → batch `{"x": x[indices], "y": y[indices]}`.
pub(crate) fn builtin_select(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("nn.select() expects 3 arguments, got {}", args.len()));
    }
    let caller = "nn.select";
    let x = tensor_arg(caller, &args[0])?;
    let y = tensor_arg(caller, &args[1])?;
    if x.rank() == 0 || x.shape[0] != y.numel() || y.shape != vec![x.shape[0]] {
        return Err(format!(
            "{caller}: x {} and y {} must share the same batch size",
            tensor::fmt_shape(&x.shape),
            tensor::fmt_shape(&y.shape)
        ));
    }
    let Value::List(index_items) = &args[2] else {
        return Err(format!("{caller}: indices must be a list of ints"));
    };
    let n = x.shape[0];
    let row_size = x.numel() / n;
    let xv = x.values();
    let yv = y.values();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut indices = Vec::new();
    for item in index_items.borrow().iter() {
        let raw = int_arg(caller, item, "an index")?;
        if raw < 0 || raw >= n as i64 {
            return Err(format!("{caller}: index {raw} out of bounds for batch of {n}"));
        }
        let index = raw as usize;
        indices.push(index);
        xs.extend_from_slice(&xv[index * row_size..(index + 1) * row_size]);
        ys.push(yv[index]);
    }
    let mut x_shape = vec![indices.len()];
    x_shape.extend_from_slice(&x.shape[1..]);
    let bx = tensor::constant(x_shape, xs)?;
    let by = tensor::constant(vec![indices.len()], ys)?;
    Ok(map_of(vec![("x", Value::Tensor(bx)), ("y", Value::Tensor(by))]))
}

pub(crate) fn builtin_randperm(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.randperm() expects 2 arguments, got {}", args.len()));
    }
    let n = int_arg("nn.randperm", &args[0], "n")?;
    let seed = int_arg("nn.randperm", &args[1], "seed")?;
    if n < 0 {
        return Err(format!("nn.randperm: n must be non-negative, got {n}"));
    }
    let order = tensor::randperm(n as usize, seed as u64);
    Ok(Value::new_list(order.into_iter().map(|i| Value::Int(i as i64)).collect()))
}

/// `nn.save(name, model, meta)` → summary map; writes `.gloam/models/<name>.json` so
/// script-trained models show up in `gloam model list|show|params`.
pub(crate) fn builtin_save(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("nn.save() expects 3 arguments, got {}", args.len()));
    }
    let caller = "nn.save";
    let Value::Str(name) = &args[0] else {
        return Err(format!("{caller}: name must be a str, got {}", args[0].type_name()));
    };
    let model = &args[1];
    let layers_value: Vec<Value> = match kind_of(caller, model)?.as_str() {
        "sequential" => match get_field(model, "layers") {
            Some(Value::List(items)) => items.borrow().clone(),
            _ => return Err(format!("{caller}: sequential model has no 'layers' list")),
        },
        _ => vec![model.clone()],
    };
    let mut layers = Vec::new();
    for layer in &layers_value {
        match kind_of(caller, layer)?.as_str() {
            "linear" => {}
            "relu" | "tanh" | "gelu" | "softmax" | "flatten" => continue,
            other => {
                return Err(format!(
                    "{caller}: the JSON model format only stores linear/activation MLP layers, got '{other}'; use nn.save_safetensors for conv/transformer models"
                ))
            }
        }
        let w_value = get_field(layer, "w").ok_or("nn.save: linear layer has no 'w'")?;
        let b_value = get_field(layer, "b").ok_or("nn.save: linear layer has no 'b'")?;
        let w = tensor_arg(caller, &w_value)?;
        let b = tensor_arg(caller, &b_value)?;
        if w.rank() != 2 {
            return Err(format!(
                "{caller}: linear weights must be 2D, got {}",
                tensor::fmt_shape(&w.shape)
            ));
        }
        if b.shape != vec![w.shape[0]] {
            return Err(format!(
                "{caller}: linear bias shape {} does not match weights {}",
                tensor::fmt_shape(&b.shape),
                tensor::fmt_shape(&w.shape)
            ));
        }
        layers.push(ModelLayer {
            inputs: w.shape[1],
            outputs: w.shape[0],
            weights: w.values(),
            bias: b.values(),
        });
    }

    let meta = &args[2];
    if !matches!(meta, Value::Map(_)) {
        return Err(format!("{caller}: meta must be a map, got {}", meta.type_name()));
    }
    let string_list = |key: &str| -> Result<Vec<String>, String> {
        match get_field(meta, key) {
            Some(Value::List(items)) => items
                .borrow()
                .iter()
                .map(|item| match item {
                    Value::Str(s) => Ok(s.to_string()),
                    other => Err(format!(
                        "{caller}: meta '{key}' must contain strings, got {}",
                        other.type_name()
                    )),
                })
                .collect(),
            Some(other) => Err(format!(
                "{caller}: meta '{key}' must be a list of strings, got {}",
                other.type_name()
            )),
            None => Err(format!("{caller}: meta needs '{key}'")),
        }
    };
    let features = string_list("features")?;
    let classes = string_list("classes")?;
    let label = match get_field(meta, "label") {
        Some(Value::Str(s)) => s.to_string(),
        _ => return Err(format!("{caller}: meta needs a 'label' string")),
    };
    let activation = match get_field(meta, "activation") {
        Some(Value::Str(s)) => ModelActivation::parse(&s).map_err(|e| format!("{caller}: {e}"))?,
        None => ModelActivation::Relu,
        Some(other) => {
            return Err(format!(
                "{caller}: meta 'activation' must be a string, got {}",
                other.type_name()
            ))
        }
    };
    let metric = |key: &str| -> Result<Option<f64>, String> {
        match get_field(meta, key) {
            None | Some(Value::Nil) => Ok(None),
            Some(value) => float_arg(caller, &value, key).map(Some),
        }
    };
    let metrics = ModelMetrics {
        loss: metric("loss")?.unwrap_or(0.0),
        accuracy: metric("accuracy")?.unwrap_or(0.0),
        val_loss: metric("val_loss")?,
        val_accuracy: metric("val_accuracy")?,
        history: Vec::new(),
    };
    let samples = match get_field(meta, "samples") {
        Some(Value::Int(n)) if n >= 0 => n as usize,
        None => 0,
        Some(other) => {
            return Err(format!(
                "{caller}: meta 'samples' must be a non-negative int, got {}",
                other.type_name()
            ))
        }
    };
    let data_hash = match get_field(meta, "data_hash") {
        Some(Value::Str(s)) => s.to_string(),
        None => String::new(),
        Some(other) => {
            return Err(format!(
                "{caller}: meta 'data_hash' must be a str, got {}",
                other.type_name()
            ))
        }
    };
    let saved = ai_model::from_script(
        name, features, label, classes, activation, layers, metrics, samples, data_hash,
    )?;
    let cwd = std::env::current_dir().map_err(|e| format!("cannot find the current directory: {e}"))?;
    let store = ModelStore::in_project(&cwd);
    let path = store.save(&saved)?;
    let summary = AiJson::parse(&saved.summary_json().compact())?;
    let value = value_json::decode(&summary.compact())?;
    if let Value::Map(entries) = &value {
        entries
            .borrow_mut()
            .insert(Key::Str("path".into()), Value::str(&path.display().to_string()));
    }
    Ok(value)
}

/// `nn.load(name)` → the saved model as a fresh sequential map. Parameters still
/// require grad, so a loaded model can both predict and keep training. Works for
/// models saved by `nn.save` and by `train.fit`.
pub(crate) fn builtin_load(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.load() expects 1 argument, got {}", args.len()));
    }
    let Value::Str(name) = &args[0] else {
        return Err(format!("nn.load: name must be a str, got {}", args[0].type_name()));
    };
    let cwd = std::env::current_dir().map_err(|e| format!("cannot find the current directory: {e}"))?;
    let store = ModelStore::in_project(&cwd);
    let saved = store.load(name).map_err(|e| format!("nn.load: {e}"))?;
    let mut items = Vec::new();
    for (index, layer) in saved.layers.iter().enumerate() {
        if index > 0 {
            // Same normalised shape `nn.sequential` produces for activation layers.
            items.push(map_of(vec![("kind", Value::str(saved.activation.as_str()))]));
        }
        let w = tensor::param(vec![layer.outputs, layer.inputs], layer.weights.clone())?;
        let b = tensor::param(vec![layer.outputs], layer.bias.clone())?;
        items.push(map_of(vec![
            ("kind", Value::str("linear")),
            ("inputs", Value::Int(layer.inputs as i64)),
            ("outputs", Value::Int(layer.outputs as i64)),
            ("w", Value::Tensor(w)),
            ("b", Value::Tensor(b)),
        ]));
    }
    Ok(map_of(vec![
        ("kind", Value::str("sequential")),
        ("layers", Value::new_list(items)),
        ("features", Value::new_list(saved.features.iter().map(|f| Value::str(f)).collect())),
        ("classes", Value::new_list(saved.classes.iter().map(|c| Value::str(c)).collect())),
        ("label", Value::str(&saved.label)),
    ]))
}

// ---------------------------------------------------------------- tokenizer

fn tokenizer_itos(caller: &str, tok: &Value) -> Result<Vec<String>, String> {
    match get_field(tok, "itos") {
        Some(Value::List(items)) => items
            .borrow()
            .iter()
            .map(|item| match item {
                Value::Str(s) => Ok(s.to_string()),
                other => Err(format!(
                    "{caller}: tokenizer 'itos' must contain strings, got {}",
                    other.type_name()
                )),
            })
            .collect(),
        _ => Err(format!("{caller}: expected a tokenizer map with 'itos'")),
    }
}

fn tokenizer_from_itos(itos: Vec<String>, merges: Option<Vec<(u32, u32)>>) -> Value {
    let mut stoi = BTreeMap::new();
    for (i, token) in itos.iter().enumerate() {
        stoi.insert(Key::Str(token.as_str().into()), Value::Int(i as i64));
    }
    let mut entries = vec![
        ("kind", Value::str("tokenizer")),
        ("itos", Value::new_list(itos.iter().map(|t| Value::str(t)).collect())),
        ("stoi", Value::new_map(stoi)),
    ];
    if let Some(merges) = merges {
        let pairs: Vec<Value> = merges
            .iter()
            .map(|(a, b)| {
                Value::new_list(vec![Value::Int(*a as i64), Value::Int(*b as i64)])
            })
            .collect();
        entries.push(("merges", Value::new_list(pairs)));
    }
    map_of(entries)
}

/// Read the optional BPE merge list from a tokenizer map.
fn tokenizer_merges(caller: &str, tok: &Value) -> Result<Option<Vec<(u32, u32)>>, String> {
    match get_field(tok, "merges") {
        None | Some(Value::Nil) => Ok(None),
        Some(Value::List(items)) => {
            let mut merges = Vec::new();
            for item in items.borrow().iter() {
                let Value::List(pair) = item else {
                    return Err(format!("{caller}: 'merges' must be a list of [a, b] pairs"));
                };
                let pair = pair.borrow();
                if pair.len() != 2 {
                    return Err(format!("{caller}: each merge must be a pair [a, b]"));
                }
                let (Value::Int(a), Value::Int(b)) = (&pair[0], &pair[1]) else {
                    return Err(format!("{caller}: merge ids must be ints"));
                };
                merges.push((*a as u32, *b as u32));
            }
            Ok(Some(merges))
        }
        Some(other) => Err(format!(
            "{caller}: 'merges' must be a list, got {}",
            other.type_name()
        )),
    }
}

fn tokenizer_itos_count(caller: &str, tok: &Value) -> Result<usize, String> {
    Ok(tokenizer_itos(caller, tok)?.len())
}

/// `nn.bpe(texts, vocab_size)` → character-level BPE tokenizer trained on `texts`
/// (deterministic greedy merges; use with `nn.encode` / `nn.decode`).
pub(crate) fn builtin_bpe(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.bpe() expects 2 arguments (texts, vocab_size), got {}", args.len()));
    }
    let Value::List(texts) = &args[0] else {
        return Err(format!(
            "nn.bpe: expected a list of strings, got {}",
            args[0].type_name()
        ));
    };
    let target = int_arg("nn.bpe", &args[1], "vocab_size")?;
    if target < 2 {
        return Err(format!("nn.bpe: vocab_size must be at least 2, got {target}"));
    }
    let target = target as usize;
    let mut chars: BTreeSet<char> = BTreeSet::new();
    let mut corpus: Vec<String> = Vec::new();
    for item in texts.borrow().iter() {
        match item {
            Value::Str(s) => {
                chars.extend(s.chars());
                corpus.push(s.to_string());
            }
            other => {
                return Err(format!("nn.bpe: expected strings, got {}", other.type_name()))
            }
        }
    }
    if chars.is_empty() {
        return Err("nn.bpe: the corpus has no characters".to_owned());
    }
    if target <= chars.len() {
        return Err(format!(
            "nn.bpe: vocab_size {target} must be larger than the alphabet size {}",
            chars.len()
        ));
    }
    let mut itos: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    let char_to_id: BTreeMap<char, u32> = chars
        .iter()
        .enumerate()
        .map(|(i, c)| (*c, i as u32))
        .collect();
    let mut sequences: Vec<Vec<u32>> = corpus
        .iter()
        .map(|text| text.chars().map(|c| char_to_id[&c]).collect())
        .collect();
    let mut merges: Vec<(u32, u32)> = Vec::new();
    while itos.len() < target {
        let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for seq in &sequences {
            for w in seq.windows(2) {
                *counts.entry((w[0], w[1])).or_default() += 1;
            }
        }
        let best = counts
            .iter()
            .max_by(|x, y| x.1.cmp(y.1).then_with(|| y.0.cmp(x.0)))
            .map(|((a, b), count)| ((*a, *b), *count));
        let Some(((a, b), count)) = best else { break };
        if count < 2 {
            break;
        }
        let new_id = itos.len() as u32;
        itos.push(format!("{}{}", itos[a as usize], itos[b as usize]));
        merges.push((a, b));
        for seq in &mut sequences {
            let mut out = Vec::with_capacity(seq.len());
            let mut i = 0;
            while i < seq.len() {
                if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(seq[i]);
                    i += 1;
                }
            }
            *seq = out;
        }
    }
    Ok(tokenizer_from_itos(itos, Some(merges)))
}

/// `nn.tokenizer(texts)` → character-level tokenizer (sorted vocabulary).
pub(crate) fn builtin_tokenizer(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.tokenizer() expects 1 argument, got {}", args.len()));
    }
    let Value::List(texts) = &args[0] else {
        return Err(format!(
            "nn.tokenizer: expected a list of strings, got {}",
            args[0].type_name()
        ));
    };
    let mut chars: BTreeSet<char> = BTreeSet::new();
    for item in texts.borrow().iter() {
        match item {
            Value::Str(s) => chars.extend(s.chars()),
            other => {
                return Err(format!(
                    "nn.tokenizer: expected strings, got {}",
                    other.type_name()
                ))
            }
        }
    }
    if chars.is_empty() {
        return Err("nn.tokenizer: the corpus has no characters".to_owned());
    }
    Ok(tokenizer_from_itos(
        chars.into_iter().map(|c| c.to_string()).collect(),
        None,
    ))
}

/// `nn.encode(tokenizer, text)` → list of token ids.
pub(crate) fn builtin_encode(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.encode() expects 2 arguments, got {}", args.len()));
    }
    let Value::Str(text) = &args[1] else {
        return Err(format!("nn.encode: text must be a str, got {}", args[1].type_name()));
    };
    let Some(Value::Map(stoi)) = get_field(&args[0], "stoi") else {
        return Err("nn.encode: expected a tokenizer map with 'stoi'".to_owned());
    };
    let mut ids: Vec<u32> = Vec::new();
    {
        let table = stoi.borrow();
        for ch in text.chars() {
            let text_ch = ch.to_string();
            let Some(Value::Int(id)) = table.get(&Key::Str(text_ch.as_str().into())) else {
                return Err(format!(
                    "nn.encode: unknown character {:?} (not in the tokenizer vocabulary)",
                    text_ch
                ));
            };
            ids.push(*id as u32);
        }
    }
    if let Some(merges) = tokenizer_merges("nn.encode", &args[0])? {
        // BPE: merged tokens are appended after the base alphabet in merge order.
        let base = tokenizer_itos_count("nn.encode", &args[0])? - merges.len();
        let mut rank: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for (i, pair) in merges.iter().enumerate() {
            rank.entry(*pair).or_insert(i);
        }
        loop {
            let mut best: Option<(usize, u32, u32)> = None;
            for w in ids.windows(2) {
                if let Some(&r) = rank.get(&(w[0], w[1])) {
                    if best.map_or(true, |(br, _, _)| r < br) {
                        best = Some((r, w[0], w[1]));
                    }
                }
            }
            let Some((r, a, b)) = best else { break };
            let new_id = (base + r) as u32;
            let mut out = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    out.push(new_id);
                    i += 2;
                } else {
                    out.push(ids[i]);
                    i += 1;
                }
            }
            ids = out;
        }
    }
    Ok(Value::new_list(ids.into_iter().map(|id| Value::Int(id as i64)).collect()))
}

/// `nn.decode(tokenizer, ids)` → text.
pub(crate) fn builtin_decode(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.decode() expects 2 arguments, got {}", args.len()));
    }
    let itos = tokenizer_itos("nn.decode", &args[0])?;
    let Value::List(items) = &args[1] else {
        return Err(format!("nn.decode: ids must be a list of ints, got {}", args[1].type_name()));
    };
    let mut out = String::new();
    for (i, item) in items.borrow().iter().enumerate() {
        let Value::Int(id) = item else {
            return Err(format!("nn.decode: id at position {i} must be an int, got {}", item.type_name()));
        };
        if *id < 0 || *id as usize >= itos.len() {
            return Err(format!(
                "nn.decode: id {id} at position {i} is out of range (vocab size {})",
                itos.len()
            ));
        }
        out.push_str(&itos[*id as usize]);
    }
    Ok(Value::str(&out))
}

fn tokenizer_path(name: &str) -> Result<std::path::PathBuf, String> {
    if !ai_model::is_valid_model_name(name) {
        return Err(format!(
            "invalid tokenizer name '{name}': use letters, digits, '_' or '-', starting with a letter or '_'"
        ));
    }
    let cwd = std::env::current_dir().map_err(|e| format!("cannot find the current directory: {e}"))?;
    Ok(ModelStore::in_project(&cwd)
        .root()
        .join(format!("{name}.tokenizer.json")))
}

/// `nn.save_tokenizer(name, tokenizer)` → writes `.gloam/models/<name>.tokenizer.json`.
pub(crate) fn builtin_save_tokenizer(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.save_tokenizer() expects 2 arguments, got {}", args.len()));
    }
    let Value::Str(name) = &args[0] else {
        return Err(format!("nn.save_tokenizer: name must be a str, got {}", args[0].type_name()));
    };
    let itos = tokenizer_itos("nn.save_tokenizer", &args[1])?;
    let path = tokenizer_path(name)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let merges = tokenizer_merges("nn.save_tokenizer", &args[1])?;
    let mut entries = vec![
        ("format", AiJson::str("gloam-tokenizer/1")),
        ("itos", AiJson::Array(itos.iter().map(|t| AiJson::str(t)).collect())),
    ];
    if let Some(merges) = merges {
        entries.push((
            "merges",
            AiJson::Array(
                merges
                    .iter()
                    .map(|(a, b)| {
                        AiJson::Array(vec![AiJson::Int(*a as i64), AiJson::Int(*b as i64)])
                    })
                    .collect(),
            ),
        ));
    }
    let json = AiJson::object(entries);
    std::fs::write(&path, json.compact()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(Value::str(&path.display().to_string()))
}

/// `nn.load_tokenizer(name)` → tokenizer map.
pub(crate) fn builtin_load_tokenizer(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.load_tokenizer() expects 1 argument, got {}", args.len()));
    }
    let Value::Str(name) = &args[0] else {
        return Err(format!("nn.load_tokenizer: name must be a str, got {}", args[0].type_name()));
    };
    let path = tokenizer_path(name)?;
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("nn.load_tokenizer: cannot read {}: {e}", path.display()))?;
    let json = AiJson::parse(&text).map_err(|e| format!("nn.load_tokenizer: {}: {e}", path.display()))?;
    let format = json.get("format").and_then(AiJson::as_str).unwrap_or("");
    if format != "gloam-tokenizer/1" {
        return Err(format!("nn.load_tokenizer: {} has unsupported format '{format}'", path.display()));
    }
    let itos: Vec<String> = json
        .get("itos")
        .and_then(AiJson::as_array)
        .ok_or_else(|| format!("nn.load_tokenizer: {} has no 'itos' list", path.display()))?
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "nn.load_tokenizer: 'itos' must contain strings".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let merges = match json.get("merges") {
        None | Some(AiJson::Null) => None,
        Some(AiJson::Array(items)) => {
            let mut merges = Vec::new();
            for item in items {
                let Some(pair) = item.as_array() else {
                    return Err("nn.load_tokenizer: 'merges' must contain [a, b] pairs".to_owned());
                };
                if pair.len() != 2 {
                    return Err("nn.load_tokenizer: each merge needs 2 ids".to_owned());
                }
                let (Some(a), Some(b)) = (pair[0].as_i64(), pair[1].as_i64()) else {
                    return Err("nn.load_tokenizer: merge ids must be ints".to_owned());
                };
                merges.push((a as u32, b as u32));
            }
            Some(merges)
        }
        Some(_) => return Err("nn.load_tokenizer: 'merges' must be an array".to_owned()),
    };
    Ok(tokenizer_from_itos(itos, merges))
}

// ---------------------------------------------------------------- safetensors models

fn current_models_dir() -> Result<std::path::PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cannot find the current directory: {e}"))?;
    Ok(ModelStore::in_project(&cwd).root().to_path_buf())
}

struct ModelMeta {
    features: Vec<String>,
    classes: Vec<String>,
    label: String,
}

fn parse_model_meta(caller: &str, meta: &Value) -> Result<ModelMeta, String> {
    if !matches!(meta, Value::Map(_)) {
        return Err(format!("{caller}: meta must be a map, got {}", meta.type_name()));
    }
    let string_list = |key: &str| -> Result<Vec<String>, String> {
        match get_field(meta, key) {
            Some(Value::List(items)) => items
                .borrow()
                .iter()
                .map(|item| match item {
                    Value::Str(s) => Ok(s.to_string()),
                    other => Err(format!(
                        "{caller}: meta '{key}' must contain strings, got {}",
                        other.type_name()
                    )),
                })
                .collect(),
            Some(other) => Err(format!(
                "{caller}: meta '{key}' must be a list of strings, got {}",
                other.type_name()
            )),
            None => Err(format!("{caller}: meta needs '{key}'")),
        }
    };
    let features = string_list("features")?;
    let classes = string_list("classes")?;
    let label = match get_field(meta, "label") {
        Some(Value::Str(s)) => s.to_string(),
        _ => return Err(format!("{caller}: meta needs a 'label' string")),
    };
    Ok(ModelMeta {
        features,
        classes,
        label,
    })
}

fn layer_descriptor(
    value: &Value,
    path: &str,
    tensors: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
) -> Result<AiJson, String> {
    let Value::Map(map) = value else {
        return Err(format!(
            "nn.save_safetensors: expected a layer map, got {}",
            value.type_name()
        ));
    };
    let entries: Vec<(Key, Value)> = map
        .borrow()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut fields = Vec::new();
    for (key, field) in entries {
        let key_text = match &key {
            Key::Str(s) => s.to_string(),
            Key::Int(n) => n.to_string(),
            Key::Bool(b) => b.to_string(),
        };
        let child_path = if path.is_empty() {
            key_text.clone()
        } else {
            format!("{path}.{key_text}")
        };
        match field {
            Value::Tensor(t) => {
                let shape: Vec<AiJson> = t.shape.iter().map(|d| AiJson::Int(*d as i64)).collect();
                fields.push((
                    key_text,
                    AiJson::object(vec![
                        ("__tensor__", AiJson::str(&child_path)),
                        ("shape", AiJson::Array(shape)),
                    ]),
                ));
                tensors.push((
                    child_path,
                    t.shape.clone(),
                    t.values().into_iter().map(|x| x as f32).collect(),
                ));
            }
            Value::Map(_) => {
                let child = layer_descriptor(&field, &child_path, tensors)?;
                fields.push((key_text, child));
            }
            other => {
                let scalar = match other {
                    Value::Int(n) => AiJson::Int(n),
                    Value::Float(x) => AiJson::Float(x),
                    Value::Bool(b) => AiJson::Bool(b),
                    Value::Str(s) => AiJson::str(&*s),
                    Value::Nil => AiJson::Null,
                    other => {
                        return Err(format!(
                            "nn.save_safetensors: cannot store a {} (field '{key_text}')",
                            other.type_name()
                        ))
                    }
                };
                fields.push((key_text, scalar));
            }
        }
    }
    Ok(AiJson::Object(fields))
}

fn write_safetensors_file(
    path: &Path,
    layers: &[Value],
    features: &[String],
    classes: &[String],
    label: &str,
    name: &str,
) -> Result<(), String> {
    let mut tensors = Vec::new();
    let mut layer_jsons = Vec::with_capacity(layers.len());
    for (i, layer) in layers.iter().enumerate() {
        layer_jsons.push(layer_descriptor(layer, &format!("layer{i}"), &mut tensors)?);
    }
    let descriptor = AiJson::object(vec![
        ("layers", AiJson::Array(layer_jsons)),
        (
            "features",
            AiJson::Array(features.iter().map(|s| AiJson::str(s)).collect()),
        ),
        (
            "classes",
            AiJson::Array(classes.iter().map(|s| AiJson::str(s)).collect()),
        ),
        ("label", AiJson::str(label)),
    ]);
    let mut metadata = BTreeMap::new();
    metadata.insert("gloam.format".to_owned(), "gloam-safetensors-model/1".to_owned());
    metadata.insert("gloam.name".to_owned(), name.to_owned());
    metadata.insert("gloam.model".to_owned(), descriptor.compact());
    safetensors::write_bytes(path, &metadata, &tensors)
}

fn descriptor_to_value(
    json: &AiJson,
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<Value, String> {
    if let AiJson::Object(entries) = json {
        if let Some(name) = json.get("__tensor__").and_then(AiJson::as_str) {
            let (shape, data) = tensors
                .get(name)
                .ok_or_else(|| format!("nn.load_safetensors: missing tensor '{name}'"))?;
            let values: Vec<f64> = data.iter().map(|x| *x as f64).collect();
            return Ok(Value::Tensor(tensor::param(shape.clone(), values)?));
        }
        let mut map = BTreeMap::new();
        for (key, value) in entries {
            map.insert(Key::Str(key.as_str().into()), descriptor_to_value(value, tensors)?);
        }
        return Ok(Value::new_map(map));
    }
    match json {
        AiJson::Int(n) => Ok(Value::Int(*n)),
        AiJson::Float(x) => Ok(Value::Float(*x)),
        AiJson::Bool(b) => Ok(Value::Bool(*b)),
        AiJson::Str(s) => Ok(Value::str(s)),
        AiJson::Null => Ok(Value::Nil),
        AiJson::Array(_) => Err("nn.load_safetensors: unexpected array in a layer descriptor".to_owned()),
        AiJson::Object(_) => unreachable!("objects return above"),
    }
}

fn descriptor_strings(json: &AiJson, key: &str) -> Result<Vec<String>, String> {
    json.get(key)
        .and_then(AiJson::as_array)
        .ok_or_else(|| format!("nn.load_safetensors: descriptor missing '{key}'"))?
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("nn.load_safetensors: '{key}' must contain strings"))
        })
        .collect()
}

/// `nn.save_safetensors(name, model, meta)` → writes `.gloam/models/<name>.safetensors`.
/// Unlike `nn.save` this stores any layer kind (conv2d, transformer_block, ...), with
/// the layer structure and metadata in the safetensors `__metadata__` section.
pub(crate) fn builtin_save_safetensors(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!(
            "nn.save_safetensors() expects 3 arguments, got {}",
            args.len()
        ));
    }
    let caller = "nn.save_safetensors";
    let Value::Str(name) = &args[0] else {
        return Err(format!("{caller}: name must be a str, got {}", args[0].type_name()));
    };
    if !ai_model::is_valid_model_name(name) {
        return Err(format!("{caller}: invalid model name '{name}'"));
    }
    let model = &args[1];
    let layers_value: Vec<Value> = match kind_of(caller, model)?.as_str() {
        "sequential" => match get_field(model, "layers") {
            Some(Value::List(items)) => items.borrow().clone(),
            _ => return Err(format!("{caller}: sequential model has no 'layers' list")),
        },
        _ => vec![model.clone()],
    };
    let meta = parse_model_meta(caller, &args[2])?;
    let path = current_models_dir()?.join(format!("{name}.safetensors"));
    write_safetensors_file(&path, &layers_value, &meta.features, &meta.classes, &meta.label, name)?;
    Ok(Value::str(&path.display().to_string()))
}

/// `nn.load_safetensors(name)` → a sequential model map (parameters require grad).
pub(crate) fn builtin_load_safetensors(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("nn.load_safetensors() expects 1 argument, got {}", args.len()));
    }
    let Value::Str(name) = &args[0] else {
        return Err(format!("nn.load_safetensors: name must be a str, got {}", args[0].type_name()));
    };
    if !ai_model::is_valid_model_name(name) {
        return Err(format!("nn.load_safetensors: invalid model name '{name}'"));
    }
    let path = current_models_dir()?.join(format!("{name}.safetensors"));
    let file = safetensors::read_file(&path)?;
    let descriptor_text = file
        .metadata
        .get("gloam.model")
        .ok_or_else(|| format!("nn.load_safetensors: {} has no 'gloam.model' metadata", path.display()))?;
    let descriptor = AiJson::parse(descriptor_text)
        .map_err(|e| format!("nn.load_safetensors: bad metadata in {}: {e}", path.display()))?;
    let layer_items = descriptor
        .get("layers")
        .and_then(AiJson::as_array)
        .ok_or("nn.load_safetensors: descriptor missing 'layers'")?;
    let features = descriptor_strings(&descriptor, "features")?;
    let classes = descriptor_strings(&descriptor, "classes")?;
    let label = descriptor
        .get("label")
        .and_then(AiJson::as_str)
        .ok_or("nn.load_safetensors: descriptor missing 'label'")?;
    let lookup: BTreeMap<String, (Vec<usize>, Vec<f32>)> = file
        .tensors
        .iter()
        .map(|(name, shape, data)| (name.clone(), (shape.clone(), data.clone())))
        .collect();
    let mut layers = Vec::with_capacity(layer_items.len());
    for item in layer_items {
        layers.push(descriptor_to_value(item, &lookup)?);
    }
    Ok(map_of(vec![
        ("kind", Value::str("sequential")),
        ("layers", Value::new_list(layers)),
        ("features", Value::new_list(features.iter().map(|f| Value::str(f)).collect())),
        ("classes", Value::new_list(classes.iter().map(|c| Value::str(c)).collect())),
        ("label", Value::str(label)),
    ]))
}

/// Write a JSON-store model (`train.fit` / `nn.save`) as a safetensors file that
/// `nn.load_safetensors` can read back. Used by `gloam model export`.
pub fn export_model_to_safetensors(model: &ai_model::Model, path: &Path) -> Result<(), String> {
    let mut layers: Vec<Value> = Vec::new();
    for (index, layer) in model.layers.iter().enumerate() {
        if index > 0 {
            layers.push(map_of(vec![("kind", Value::str(model.activation.as_str()))]));
        }
        let w = tensor::constant(vec![layer.outputs, layer.inputs], layer.weights.clone())?;
        let b = tensor::constant(vec![layer.outputs], layer.bias.clone())?;
        layers.push(map_of(vec![
            ("kind", Value::str("linear")),
            ("inputs", Value::Int(layer.inputs as i64)),
            ("outputs", Value::Int(layer.outputs as i64)),
            ("w", Value::Tensor(w)),
            ("b", Value::Tensor(b)),
        ]));
    }
    write_safetensors_file(path, &layers, &model.features, &model.classes, &model.label, &model.name)
}

/// `std/nn` module source. Method syntax `nn.linear(a, b)` is sugar for
/// `linear(nn, a, b)`, so every function ignores its `_nn` receiver.
pub const STD_NN: &str = r#"
fn __std_nn_tensor(_nn: any, xs: any) -> Tensor => __nn_tensor(xs);
fn __std_nn_zeros(_nn: any, shape: [int]) -> Tensor => __nn_zeros(shape);
fn __std_nn_ones(_nn: any, shape: [int]) -> Tensor => __nn_ones(shape);
fn __std_nn_shape(_nn: any, t: Tensor) -> [int] => __nn_shape(t);
fn __std_nn_item(_nn: any, t: Tensor) -> float => __nn_item(t);
fn __std_nn_tolist(_nn: any, t: Tensor) -> any => __nn_tolist(t);
fn __std_nn_matmul(_nn: any, a: Tensor, b: Tensor) -> Tensor => __nn_matmul(a, b);
fn __std_nn_transpose(_nn: any, t: Tensor) -> Tensor => __nn_transpose(t);
fn __std_nn_relu(_nn: any, t: Tensor) -> Tensor => __nn_relu(t);
fn __std_nn_tanh(_nn: any, t: Tensor) -> Tensor => __nn_tanh(t);
fn __std_nn_softmax(_nn: any, t: Tensor) -> Tensor => __nn_softmax(t);
fn __std_nn_cross_entropy(_nn: any, logits: Tensor, targets: Tensor) -> Tensor => __nn_cross_entropy(logits, targets);
fn __std_nn_linear(_nn: any, inputs: int, outputs: int) -> any => __nn_linear(inputs, outputs);
fn __std_nn_sequential(_nn: any, layers: [any]) -> any => __nn_sequential(layers);
fn __std_nn_forward(_nn: any, model: any, x: Tensor) -> Tensor => __nn_forward(model, x);
fn __std_nn_params(_nn: any, model: any) -> [Tensor] => __nn_params(model);
fn __std_nn_grad(_nn: any, loss: Tensor, params: [Tensor]) -> [Tensor] => __nn_grad(loss, params);
fn __std_nn_sgd(_nn: any, params: [Tensor], lr: float) -> any => __nn_sgd(params, lr);
fn __std_nn_adamw(_nn: any, params: [Tensor], lr: float, weight_decay: float) -> any => __nn_adamw(params, lr, weight_decay);
fn __std_nn_step(_nn: any, opt: any, grads: [Tensor]) -> nil => __nn_step(opt, grads);
fn __std_nn_accuracy(_nn: any, logits: Tensor, targets: Tensor) -> float => __nn_accuracy(logits, targets);
fn __std_nn_seed(_nn: any, n: int) -> nil => __nn_seed(n);
fn __std_nn_f32(_nn: any) -> nil => __nn_f32();
fn __std_nn_f64(_nn: any) -> nil => __nn_f64();
fn __std_nn_table(_nn: any, rows: [any], features: [str], label: str) -> any => __nn_table(rows, features, label);
fn __std_nn_select(_nn: any, x: Tensor, y: Tensor, indices: [int]) -> any => __nn_select(x, y, indices);
fn __std_nn_randperm(_nn: any, n: int, seed: int) -> [int] => __nn_randperm(n, seed);
fn __std_nn_save(_nn: any, name: str, model: any, meta: any) -> any => __nn_save(name, model, meta);
fn __std_nn_load(_nn: any, name: str) -> any => __nn_load(name);
fn __std_nn_gelu(_nn: any, t: Tensor) -> Tensor => __nn_gelu(t);
fn __std_nn_flatten(_nn: any, t: Tensor) -> Tensor => __nn_flatten(t);
fn __std_nn_layer_norm(_nn: any, d_model: int) -> any => __nn_layer_norm(d_model);
fn __std_nn_embedding(_nn: any, vocab: int, dim: int) -> any => __nn_embedding(vocab, dim);
fn __std_nn_attention(_nn: any, d_model: int, heads: int, causal: bool) -> any => __nn_attention(d_model, heads, causal);
fn __std_nn_transformer_block(_nn: any, d_model: int, heads: int, ff: int, causal: bool) -> any => __nn_transformer_block(d_model, heads, ff, causal);
fn __std_nn_conv2d(_nn: any, in_channels: int, out_channels: int, kernel: int) -> any => __nn_conv2d(in_channels, out_channels, kernel);
fn __std_nn_dropout(_nn: any, p: float) -> any => __nn_dropout(p);
fn __std_nn_train(_nn: any, model: any) -> any => __nn_train(model);
fn __std_nn_eval(_nn: any, model: any) -> any => __nn_eval(model);
fn __std_nn_tokenizer(_nn: any, texts: [str]) -> any => __nn_tokenizer(texts);
fn __std_nn_encode(_nn: any, tok: any, text: str) -> [int] => __nn_encode(tok, text);
fn __std_nn_decode(_nn: any, tok: any, ids: [int]) -> str => __nn_decode(tok, ids);
fn __std_nn_save_tokenizer(_nn: any, name: str, tok: any) -> str => __nn_save_tokenizer(name, tok);
fn __std_nn_load_tokenizer(_nn: any, name: str) -> any => __nn_load_tokenizer(name);
fn __std_nn_save_safetensors(_nn: any, name: str, model: any, meta: any) -> str => __nn_save_safetensors(name, model, meta);
fn __std_nn_load_safetensors(_nn: any, name: str) -> any => __nn_load_safetensors(name);
fn __std_nn_pos_embed(_nn: any, max_len: int, dim: int) -> any => __nn_pos_embed(max_len, dim);
fn __std_nn_generate(_nn: any, model: any, prompt: Tensor, max_new: int, temperature: float, top_k: int) -> [int] => __nn_generate(model, prompt, max_new, temperature, top_k);
fn __std_nn_bpe(_nn: any, texts: [str], vocab_size: int) -> any => __nn_bpe(texts, vocab_size);
fn __std_nn_reshape(_nn: any, t: Tensor, shape: [int]) -> Tensor => __nn_reshape(t, shape);
fn __std_nn_permute(_nn: any, t: Tensor, order: [int]) -> Tensor => __nn_permute(t, order);
fn __std_nn_matmul_t(_nn: any, a: Tensor, b: Tensor) -> Tensor => __nn_matmul_t(a, b);
fn __std_nn_batched_matmul(_nn: any, a: Tensor, b: Tensor) -> Tensor => __nn_batched_matmul(a, b);
fn __std_nn_slice(_nn: any, t: Tensor, axis: int, start: int, end: int) -> Tensor => __nn_slice(t, axis, start, end);
fn __std_nn_concat(_nn: any, parts: [Tensor], axis: int) -> Tensor => __nn_concat(parts, axis);
fn __std_nn_mean(_nn: any, t: Tensor, axis: int) -> Tensor => __nn_mean(t, axis);
fn __std_nn_sigmoid(_nn: any, t: Tensor) -> Tensor => __nn_sigmoid(t);
fn __std_nn_sqrt(_nn: any, t: Tensor) -> Tensor => __nn_sqrt(t);
fn __std_nn_ones_param(_nn: any, shape: [int]) -> Tensor => __nn_ones_param(shape);
fn __std_nn_rms_norm(_nn: any, x: Tensor, weight: Tensor, eps: float) -> Tensor => __nn_rms_norm(x, weight, eps);
fn __std_nn_rope(_nn: any, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor => __nn_rope(x, cos, sin);
fn __std_nn_swiglu(_nn: any, x: Tensor, w_gate: Tensor, w_up: Tensor, w_down: Tensor) -> Tensor => __nn_swiglu(x, w_gate, w_up, w_down);
let nn = {};
"#;

pub fn std_module(path: &str) -> Option<&'static str> {
    match path {
        "std/nn" => Some(STD_NN),
        _ => None,
    }
}
