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
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

thread_local! {
    /// Parameter initialisation seed; deterministic by default (`nn.seed(n)` resets it).
    static RNG: Cell<u64> = const { Cell::new(0x5EED_1234_ABCD_0001) };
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

fn nested_numbers(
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

fn nested_value(data: &[f64], shape: &[usize], dim: usize, offset: &mut usize) -> Value {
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

// ---------------------------------------------------------------- layers and models

fn check_layer(layer: &Value) -> Result<Value, String> {
    match layer {
        Value::Str(name) => match &**name {
            "relu" | "tanh" | "softmax" => Ok(map_of(vec![("kind", Value::str(name))])),
            other => Err(format!(
                "nn.sequential: unknown layer '{other}' (expected linear(..), \"relu\", \"tanh\" or \"softmax\")"
            )),
        },
        Value::Map(_) => match kind_of("nn.sequential", layer)?.as_str() {
            "linear" | "relu" | "tanh" | "softmax" => Ok(layer.clone()),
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
    let mut weights = Vec::with_capacity(inputs * outputs);
    RNG.with(|rng| {
        let mut state = rng.get();
        for _ in 0..inputs * outputs {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let unit = (z >> 11) as f64 / (1u64 << 53) as f64;
            weights.push((unit * 2.0 - 1.0) * limit);
        }
        rng.set(state);
    });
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
    let y = tensor::matmul(x, &tensor::transpose(&w)?)?;
    tensor::add(&y, &b)
}

fn apply_layer(layer: &Value, x: &TensorRef) -> Result<TensorRef, String> {
    match kind_of("nn.forward", layer)?.as_str() {
        "linear" => apply_linear(layer, x),
        "relu" => tensor::relu(x),
        "tanh" => tensor::tanh(x),
        "softmax" => tensor::softmax(x),
        other => Err(format!("nn.forward: unknown layer kind '{other}'")),
    }
}

/// `nn.forward(model, x)` → the model output tensor.
pub(crate) fn builtin_forward(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("nn.forward() expects 2 arguments, got {}", args.len()));
    }
    let x = tensor_arg("nn.forward", &args[1])?;
    let model = &args[0];
    let mut current = Rc::clone(&x);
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
    Ok(Value::Tensor(current))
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
        "relu" | "tanh" | "softmax" => Ok(()),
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
                let pv = p.values();
                let gv = g.values();
                p.set_values(pv.iter().zip(&gv).map(|(p, g)| p - lr * g).collect());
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
            let bias1 = 1.0 - beta1.powi(step as i32);
            let bias2 = 1.0 - beta2.powi(step as i32);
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
                let pv = p.values();
                let gv = g.values();
                let mv = m.values();
                let vv = v.values();
                let mut new_p = Vec::with_capacity(pv.len());
                let mut new_m = Vec::with_capacity(pv.len());
                let mut new_v = Vec::with_capacity(pv.len());
                for j in 0..pv.len() {
                    let g = gv[j];
                    let mj = beta1 * mv[j] + (1.0 - beta1) * g;
                    let vj = beta2 * vv[j] + (1.0 - beta2) * g * g;
                    let m_hat = mj / bias1;
                    let v_hat = vj / bias2;
                    // AdamW: decoupled weight decay, then the adaptive step.
                    let decayed = pv[j] * (1.0 - lr * weight_decay);
                    new_p.push(decayed - lr * m_hat / (v_hat.sqrt() + eps));
                    new_m.push(mj);
                    new_v.push(vj);
                }
                p.set_values(new_p);
                m.set_values(new_m);
                v.set_values(new_v);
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
        if kind_of(caller, layer)? != "linear" {
            continue;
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

/// `std/nn` module source. Method syntax `nn.linear(a, b)` is sugar for
/// `linear(nn, a, b)`, so every function ignores its `_nn` receiver.
pub const STD_NN: &str = r#"
fn tensor(_nn: any, xs: any) -> Tensor => __nn_tensor(xs);
fn zeros(_nn: any, shape: [int]) -> Tensor => __nn_zeros(shape);
fn ones(_nn: any, shape: [int]) -> Tensor => __nn_ones(shape);
fn shape(_nn: any, t: Tensor) -> [int] => __nn_shape(t);
fn item(_nn: any, t: Tensor) -> float => __nn_item(t);
fn tolist(_nn: any, t: Tensor) -> any => __nn_tolist(t);
fn matmul(_nn: any, a: Tensor, b: Tensor) -> Tensor => __nn_matmul(a, b);
fn transpose(_nn: any, t: Tensor) -> Tensor => __nn_transpose(t);
fn relu(_nn: any, t: Tensor) -> Tensor => __nn_relu(t);
fn tanh(_nn: any, t: Tensor) -> Tensor => __nn_tanh(t);
fn softmax(_nn: any, t: Tensor) -> Tensor => __nn_softmax(t);
fn cross_entropy(_nn: any, logits: Tensor, targets: Tensor) -> Tensor => __nn_cross_entropy(logits, targets);
fn linear(_nn: any, inputs: int, outputs: int) -> any => __nn_linear(inputs, outputs);
fn sequential(_nn: any, layers: [any]) -> any => __nn_sequential(layers);
fn forward(_nn: any, model: any, x: Tensor) -> Tensor => __nn_forward(model, x);
fn params(_nn: any, model: any) -> [Tensor] => __nn_params(model);
fn grad(_nn: any, loss: Tensor, params: [Tensor]) -> [Tensor] => __nn_grad(loss, params);
fn sgd(_nn: any, params: [Tensor], lr: float) -> any => __nn_sgd(params, lr);
fn adamw(_nn: any, params: [Tensor], lr: float, weight_decay: float) -> any => __nn_adamw(params, lr, weight_decay);
fn step(_nn: any, opt: any, grads: [Tensor]) -> nil => __nn_step(opt, grads);
fn accuracy(_nn: any, logits: Tensor, targets: Tensor) -> float => __nn_accuracy(logits, targets);
fn seed(_nn: any, n: int) -> nil => __nn_seed(n);
fn table(_nn: any, rows: [any], features: [str], label: str) -> any => __nn_table(rows, features, label);
fn select(_nn: any, x: Tensor, y: Tensor, indices: [int]) -> any => __nn_select(x, y, indices);
fn randperm(_nn: any, n: int, seed: int) -> [int] => __nn_randperm(n, seed);
fn save(_nn: any, name: str, model: any, meta: any) -> any => __nn_save(name, model, meta);
fn load(_nn: any, name: str) -> any => __nn_load(name);
let nn = {};
"#;

pub fn std_module(path: &str) -> Option<&'static str> {
    match path {
        "std/nn" => Some(STD_NN),
        _ => None,
    }
}
