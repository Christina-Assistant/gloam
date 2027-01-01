//! GPU tensor library (`std/gpu`), backed by Candle's CUDA backend when built with
//! `--features cuda`. The default build stays dependency-free and CPU-only: in it
//! every constructor/compute function reports a clear "built without CUDA" error and
//! `gpu.available()` returns `false`.
//!
//! A `GpuTensor` is a first-class Gloam value (`Value::GpuTensor`, type annotation
//! `GpuTensor`). It lives on the CUDA device as f32; upload/download between the CPU
//! `Tensor` of `std/nn` and `GpuTensor` is explicit:
//!
//! ```text
//! import "std/gpu";
//! let a = gpu.from_list([[1.0, 2.0], [3.0, 4.0]]);   // upload nested list
//! let b = gpu.from_list([[1.0, 0.0], [0.0, 1.0]]);
//! let c = gpu.mm(a, b) * 2.0 + 1.0;                   // + - * / and unary - work on GPU
//! let y = gpu.activation(c, "gelu");
//! let loss = gpu.loss(gpu.activation(gpu.mm(x, w), "softmax"), targets);
//! print(gpu.to_list(c), gpu.dims(c));
//! let back = gpu.download(c);                         // CPU Tensor for std/nn / save
//! ```
//!
//! Autograd stays in the CPU tensor core; GPU tensors are forward-only values.

use crate::ast::BinOp;
use crate::tensor;
use crate::value::Value;
use std::rc::Rc;

pub struct GpuTensor {
    #[cfg(feature = "cuda")]
    inner: candle_core::Tensor,
    #[cfg(not(feature = "cuda"))]
    _private: (),
}

#[cfg(not(feature = "cuda"))]
const NO_CUDA: &str =
    "this gloam binary was built without CUDA; rebuild with `cargo build --release --features cuda`";

#[cfg(feature = "cuda")]
fn cerr(error: candle_core::Error) -> String {
    format!("gpu: {error}")
}

#[cfg(feature = "cuda")]
fn device() -> Result<&'static candle_core::Device, String> {
    use std::sync::OnceLock;
    static DEVICE: OnceLock<Result<candle_core::Device, String>> = OnceLock::new();
    match DEVICE.get_or_init(|| {
        candle_core::Device::new_cuda(0).map_err(|e| format!("CUDA device unavailable: {e}"))
    }) {
        Ok(dev) => Ok(dev),
        Err(message) => Err(message.clone()),
    }
}

#[cfg(feature = "cuda")]
impl GpuTensor {
    fn wrap(inner: candle_core::Tensor) -> GpuTensor {
        GpuTensor { inner }
    }

    fn from_f64(shape: Vec<usize>, data: Vec<f64>) -> Result<GpuTensor, String> {
        let dev = device()?;
        let values: Vec<f32> = data.into_iter().map(|x| x as f32).collect();
        let t = candle_core::Tensor::from_vec(values, shape, dev).map_err(cerr)?;
        Ok(Self::wrap(t))
    }

    fn to_cpu(&self) -> Result<(Vec<usize>, Vec<f64>), String> {
        let dims = self.inner.dims().to_vec();
        let values = self
            .inner
            .to_dtype(candle_core::DType::F64)
            .map_err(cerr)?
            .flatten_all()
            .map_err(cerr)?
            .to_vec1::<f64>()
            .map_err(cerr)?;
        Ok((dims, values))
    }

    fn shape(&self) -> Vec<usize> {
        self.inner.dims().to_vec()
    }

    pub fn same_values(&self, other: &GpuTensor) -> bool {
        matches!((self.to_cpu(), other.to_cpu()), (Ok(a), Ok(b)) if a == b)
    }

    fn neg(&self) -> Result<GpuTensor, String> {
        self.inner.neg().map_err(cerr).map(Self::wrap)
    }

    fn matmul(&self, other: &GpuTensor) -> Result<GpuTensor, String> {
        if self.inner.dims().len() != 2 || other.inner.dims().len() != 2 {
            return Err(format!(
                "gpu.mm: expects 2D tensors, got {:?} and {:?}",
                self.inner.dims(),
                other.inner.dims()
            ));
        }
        self.inner.matmul(&other.inner).map_err(cerr).map(Self::wrap)
    }

    fn activation(&self, name: &str) -> Result<GpuTensor, String> {
        use candle_core::D;
        let out = match name {
            "relu" => self.inner.relu(),
            "tanh" => self.inner.tanh(),
            "gelu" => self.inner.gelu(),
            "softmax" => (|| {
                let max = self.inner.max_keepdim(D::Minus1)?;
                let shifted = self.inner.broadcast_sub(&max)?;
                let exps = shifted.exp()?;
                let sum = exps.sum_keepdim(D::Minus1)?;
                exps.broadcast_div(&sum)
            })(),
            other => {
                return Err(format!(
                    "gpu.activation: unknown activation '{other}' (expected relu, tanh, gelu or softmax)"
                ))
            }
        }
        .map_err(cerr)?;
        Ok(Self::wrap(out))
    }

    fn layer_norm(&self, weight: &GpuTensor, bias: &GpuTensor) -> Result<GpuTensor, String> {
        use candle_core::D;
        let Some(&cols) = self.inner.dims().last() else {
            return Err("gpu.normalize: input needs at least one dimension".to_owned());
        };
        if weight.inner.dims() != [cols] || bias.inner.dims() != [cols] {
            return Err(format!(
                "gpu.normalize: weight {:?} and bias {:?} must have shape [{cols}]",
                weight.inner.dims(),
                bias.inner.dims()
            ));
        }
        let mean = self.inner.mean_keepdim(D::Minus1).map_err(cerr)?;
        let centered = self.inner.broadcast_sub(&mean).map_err(cerr)?;
        let var = centered.sqr().map_err(cerr)?.mean_keepdim(D::Minus1).map_err(cerr)?;
        let std = var.affine(1.0, 1e-5).map_err(cerr)?.sqrt().map_err(cerr)?;
        let norm = centered.broadcast_div(&std).map_err(cerr)?;
        let scaled = norm.broadcast_mul(&weight.inner).map_err(cerr)?;
        scaled.broadcast_add(&bias.inner).map_err(cerr).map(Self::wrap)
    }

    fn cross_entropy(&self, targets: &GpuTensor) -> Result<GpuTensor, String> {
        use candle_core::{DType, Tensor as CT, D};
        if self.inner.dims().len() != 2 {
            return Err(format!(
                "gpu.loss: logits must be 2D [batch, classes], got {:?}",
                self.inner.dims()
            ));
        }
        let (n, c) = (self.inner.dims()[0], self.inner.dims()[1]);
        if n == 0 || c == 0 {
            return Err("gpu.loss: logits must not be empty".to_owned());
        }
        // log_softmax on the last axis: (x - max) - log(sum(exp(x - max)))
        let max = self.inner.max_keepdim(D::Minus1).map_err(cerr)?;
        let shifted = self.inner.broadcast_sub(&max).map_err(cerr)?;
        let lse = shifted
            .exp()
            .map_err(cerr)?
            .sum_keepdim(D::Minus1)
            .map_err(cerr)?
            .log()
            .map_err(cerr)?;
        let log_probs = shifted.broadcast_sub(&lse).map_err(cerr)?;
        let target_dims = targets.inner.dims().to_vec();
        let onehot = if target_dims == [n] {
            // [N] class indices -> one-hot [N, C] via comparison with arange(0..C).
            let (_, idx) = targets.to_cpu()?;
            let mut ids = Vec::with_capacity(n);
            for (i, raw) in idx.iter().enumerate() {
                if raw.fract() != 0.0 || *raw < 0.0 || *raw >= c as f64 {
                    return Err(format!(
                        "gpu.loss: target[{i}] = {raw} is not a class index in 0..{c}"
                    ));
                }
                ids.push(*raw as u32);
            }
            let dev = self.inner.device();
            let id_tensor = CT::from_vec(ids, (n, 1), dev).map_err(cerr)?;
            let classes = CT::arange(0u32, c as u32, dev)
                .map_err(cerr)?
                .reshape((1, c))
                .map_err(cerr)?;
            id_tensor
                .broadcast_eq(&classes)
                .map_err(cerr)?
                .to_dtype(DType::F32)
                .map_err(cerr)?
        } else if target_dims == [n, c] {
            targets.inner.clone()
        } else {
            return Err(format!(
                "gpu.loss: targets must have shape [{n}] (class indices) or [{n}, {c}] (one-hot), got {target_dims:?}"
            ));
        };
        let summed = onehot
            .broadcast_mul(&log_probs)
            .map_err(cerr)?
            .sum_all()
            .map_err(cerr)?;
        summed.affine(-1.0 / n as f64, 0.0).map_err(cerr).map(Self::wrap)
    }

    fn reshape(&self, shape: Vec<usize>) -> Result<GpuTensor, String> {
        let target = candle_core::Shape::from_dims(&shape);
        self.inner.reshape(target).map_err(cerr).map(Self::wrap)
    }

    fn transpose(&self) -> Result<GpuTensor, String> {
        if self.inner.dims().len() != 2 {
            return Err(format!(
                "gpu.t: expects a 2D tensor, got {:?}",
                self.inner.dims()
            ));
        }
        self.inner.transpose(0, 1).map_err(cerr).map(Self::wrap)
    }
}

#[cfg(not(feature = "cuda"))]
impl GpuTensor {
    fn from_f64(_shape: Vec<usize>, _data: Vec<f64>) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn to_cpu(&self) -> Result<(Vec<usize>, Vec<f64>), String> {
        Err(NO_CUDA.to_owned())
    }

    fn shape(&self) -> Vec<usize> {
        Vec::new()
    }

    pub fn same_values(&self, _other: &GpuTensor) -> bool {
        true
    }

    fn neg(&self) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn matmul(&self, _other: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn activation(&self, _name: &str) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn layer_norm(&self, _weight: &GpuTensor, _bias: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn cross_entropy(&self, _targets: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn reshape(&self, _shape: Vec<usize>) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn transpose(&self) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }
}

impl std::fmt::Display for GpuTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(feature = "cuda")]
        {
            let device = format!("{:?}", self.inner.device());
            write!(f, "gtensor({:?}, {device})", self.inner.dims())
        }
        #[cfg(not(feature = "cuda"))]
        f.write_str("gtensor(no CUDA)")
    }
}

impl std::fmt::Debug for GpuTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

fn gpu_arg(caller: &str, value: &Value) -> Result<Rc<GpuTensor>, String> {
    match value {
        Value::GpuTensor(g) => Ok(Rc::clone(g)),
        other => Err(format!("{caller}: expected a GpuTensor, got {}", other.type_name())),
    }
}

fn tensor_arg(caller: &str, value: &Value) -> Result<Rc<tensor::Tensor>, String> {
    match value {
        Value::Tensor(t) => Ok(Rc::clone(t)),
        other => Err(format!("{caller}: expected a Tensor, got {}", other.type_name())),
    }
}

// ---------------------------------------------------------------- operators

/// `+ - * / == !=` where at least one operand is a `GpuTensor` (broadcasting and
/// scalar operands follow Candle's rules).
pub fn binary_op(op: BinOp, l: &Value, r: &Value) -> Result<Value, String> {
    if matches!(op, BinOp::Eq | BinOp::Ne) {
        let equal = match (l, r) {
            (Value::GpuTensor(a), Value::GpuTensor(b)) => a.same_values(b),
            _ => false,
        };
        return Ok(Value::Bool(if op == BinOp::Eq { equal } else { !equal }));
    }
    #[cfg(feature = "cuda")]
    {
        let dev = match (l, r) {
            (Value::GpuTensor(g), _) => g.inner.device().clone(),
            (_, Value::GpuTensor(g)) => g.inner.device().clone(),
            _ => return Err("gpu binary op needs a GpuTensor operand".to_owned()),
        };
        let to_candle = |v: &Value| -> Result<candle_core::Tensor, String> {
            match v {
                Value::GpuTensor(g) => Ok(g.inner.clone()),
                Value::Float(x) => candle_core::Tensor::new(*x as f32, &dev).map_err(cerr),
                Value::Int(n) => candle_core::Tensor::new(*n as f32, &dev).map_err(cerr),
                other => Err(format!(
                    "cannot apply '{}' to gpu tensor and {}",
                    op.symbol(),
                    other.type_name()
                )),
            }
        };
        let a = to_candle(l)?;
        let b = to_candle(r)?;
        let out = match op {
            BinOp::Add => a.broadcast_add(&b),
            BinOp::Sub => a.broadcast_sub(&b),
            BinOp::Mul => a.broadcast_mul(&b),
            BinOp::Div => a.broadcast_div(&b),
            _ => return Err(format!("cannot apply '{}' to gpu tensors", op.symbol())),
        }
        .map_err(cerr)?;
        Ok(Value::GpuTensor(Rc::new(GpuTensor::wrap(out))))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (l, r);
        Err(format!("{} (operator '{}')", NO_CUDA, op.symbol()))
    }
}

pub fn neg_op(value: &Value) -> Result<Value, String> {
    let g = gpu_arg("gpu", value)?;
    Ok(Value::GpuTensor(Rc::new(g.neg()?)))
}

// ---------------------------------------------------------------- natives

pub(crate) fn builtin_available(args: &[Value]) -> Result<Value, String> {
    if !args.is_empty() {
        return Err(format!("gpu.available() expects 0 arguments, got {}", args.len()));
    }
    #[cfg(feature = "cuda")]
    {
        Ok(Value::Bool(device().is_ok()))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(Value::Bool(false))
    }
}

pub(crate) fn builtin_device(args: &[Value]) -> Result<Value, String> {
    if !args.is_empty() {
        return Err(format!("gpu.device() expects 0 arguments, got {}", args.len()));
    }
    #[cfg(feature = "cuda")]
    {
        Ok(Value::str(&format!("{:?}", device()?)))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(NO_CUDA.to_owned())
    }
}

pub(crate) fn builtin_device_count(args: &[Value]) -> Result<Value, String> {
    if !args.is_empty() {
        return Err(format!("gpu.device_count() expects 0 arguments, got {}", args.len()));
    }
    #[cfg(feature = "cuda")]
    {
        let mut count = 0usize;
        while count < 16 && candle_core::Device::new_cuda(count).is_ok() {
            count += 1;
        }
        Ok(Value::Int(count as i64))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(Value::Int(0))
    }
}

pub(crate) fn builtin_from_list(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.from_list() expects 1 argument, got {}", args.len()));
    }
    let mut data = Vec::new();
    let shape = crate::nn::nested_numbers("gpu.from_list", &args[0], 0, &mut data)?;
    Ok(Value::GpuTensor(Rc::new(GpuTensor::from_f64(shape, data)?)))
}

pub(crate) fn builtin_upload(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.upload() expects 1 argument, got {}", args.len()));
    }
    let t = tensor_arg("gpu.upload", &args[0])?;
    Ok(Value::GpuTensor(Rc::new(GpuTensor::from_f64(t.shape.clone(), t.values())?)))
}

pub(crate) fn builtin_download(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.download() expects 1 argument, got {}", args.len()));
    }
    let g = gpu_arg("gpu.download", &args[0])?;
    let (shape, data) = g.to_cpu()?;
    Ok(Value::Tensor(tensor::constant(shape, data)?))
}

pub(crate) fn builtin_dims(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.dims() expects 1 argument, got {}", args.len()));
    }
    let g = gpu_arg("gpu.dims", &args[0])?;
    Ok(Value::new_list(g.shape().iter().map(|d| Value::Int(*d as i64)).collect()))
}

pub(crate) fn builtin_value(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.value() expects 1 argument, got {}", args.len()));
    }
    let g = gpu_arg("gpu.value", &args[0])?;
    let (shape, data) = g.to_cpu()?;
    if data.len() != 1 {
        return Err(format!(
            "gpu.value() expects a tensor with one element, got shape {shape:?}"
        ));
    }
    Ok(Value::Float(data[0]))
}

pub(crate) fn builtin_to_list(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.to_list() expects 1 argument, got {}", args.len()));
    }
    let g = gpu_arg("gpu.to_list", &args[0])?;
    let (shape, data) = g.to_cpu()?;
    let mut offset = 0;
    Ok(crate::nn::nested_value(&data, &shape, 0, &mut offset))
}

pub(crate) fn builtin_mm(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.mm() expects 2 arguments, got {}", args.len()));
    }
    let a = gpu_arg("gpu.mm", &args[0])?;
    let b = gpu_arg("gpu.mm", &args[1])?;
    Ok(Value::GpuTensor(Rc::new(a.matmul(&b)?)))
}

pub(crate) fn builtin_activation(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.activation() expects 2 arguments, got {}", args.len()));
    }
    let g = gpu_arg("gpu.activation", &args[0])?;
    let Value::Str(name) = &args[1] else {
        return Err(format!(
            "gpu.activation: name must be a str, got {}",
            args[1].type_name()
        ));
    };
    Ok(Value::GpuTensor(Rc::new(g.activation(name)?)))
}

pub(crate) fn builtin_normalize(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("gpu.normalize() expects 3 arguments, got {}", args.len()));
    }
    let x = gpu_arg("gpu.normalize", &args[0])?;
    let weight = gpu_arg("gpu.normalize", &args[1])?;
    let bias = gpu_arg("gpu.normalize", &args[2])?;
    Ok(Value::GpuTensor(Rc::new(x.layer_norm(&weight, &bias)?)))
}

pub(crate) fn builtin_loss(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.loss() expects 2 arguments, got {}", args.len()));
    }
    let logits = gpu_arg("gpu.loss", &args[0])?;
    let targets = gpu_arg("gpu.loss", &args[1])?;
    Ok(Value::GpuTensor(Rc::new(logits.cross_entropy(&targets)?)))
}

pub(crate) fn builtin_view(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.view() expects 2 arguments, got {}", args.len()));
    }
    let g = gpu_arg("gpu.view", &args[0])?;
    let Value::List(items) = &args[1] else {
        return Err(format!(
            "gpu.view: shape must be a list of ints, got {}",
            args[1].type_name()
        ));
    };
    let mut shape = Vec::new();
    for item in items.borrow().iter() {
        let Value::Int(dim) = item else {
            return Err(format!(
                "gpu.view: shape must contain ints, got {}",
                item.type_name()
            ));
        };
        if *dim < 0 {
            return Err(format!("gpu.view: shape dimensions must be non-negative, got {dim}"));
        }
        shape.push(*dim as usize);
    }
    Ok(Value::GpuTensor(Rc::new(g.reshape(shape)?)))
}

pub(crate) fn builtin_transpose(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.t() expects 1 argument, got {}", args.len()));
    }
    let g = gpu_arg("gpu.t", &args[0])?;
    Ok(Value::GpuTensor(Rc::new(g.transpose()?)))
}


// ---------------------------------------------------------------- GPU training

thread_local! {
    static GPU_RNG: std::cell::Cell<u64> = const { std::cell::Cell::new(0x5EED_1234_ABCD_0001) };
}

fn next_u64() -> u64 {
    GPU_RNG.with(|rng| {
        let state = rng.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        rng.set(state);
        z
    })
}

fn random_weights(count: usize, limit: f64) -> Vec<f64> {
    (0..count)
        .map(|_| {
            let unit = (next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            (unit * 2.0 - 1.0) * limit
        })
        .collect()
}

fn map_of(entries: Vec<(&str, Value)>) -> Value {
    let mut map = std::collections::BTreeMap::new();
    for (key, value) in entries {
        map.insert(crate::value::Key::Str(key.into()), value);
    }
    Value::new_map(map)
}

fn get_field(value: &Value, key: &str) -> Option<Value> {
    match value {
        Value::Map(map) => map.borrow().get(&crate::value::Key::Str(key.into())).cloned(),
        _ => None,
    }
}

fn kind_of(caller: &str, value: &Value) -> Result<String, String> {
    match get_field(value, "kind") {
        Some(Value::Str(kind)) => Ok(kind.to_string()),
        _ => Err(format!("{caller}: expected a model or layer map with a string 'kind'")),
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

#[cfg(feature = "cuda")]
impl GpuTensor {
    /// A leaf parameter: a variable tensor so Candle's autograd tracks gradients
    /// through every op that uses it.
    fn from_f64_param(shape: Vec<usize>, data: Vec<f64>) -> Result<GpuTensor, String> {
        let t = Self::from_f64(shape, data)?;
        let var = candle_core::Var::from_tensor(&t.inner).map_err(cerr)?;
        Ok(Self::wrap(var.as_tensor().clone()))
    }

    fn zeros_like(t: &GpuTensor) -> Result<GpuTensor, String> {
        let dev = device()?;
        let z = candle_core::Tensor::zeros(t.inner.dims(), candle_core::DType::F32, dev).map_err(cerr)?;
        Ok(Self::wrap(z))
    }

    /// `y = x @ w^T + b` (linear layer), keeping the autograd graph.
    fn dense(&self, w: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, String> {
        if self.inner.dims().len() != 2 {
            return Err(format!(
                "gpu.fwd: linear layer expects 2D input [batch, features], got {:?}",
                self.inner.dims()
            ));
        }
        let wt = w.inner.transpose(0, 1).map_err(cerr)?;
        let y = self.inner.matmul(&wt).map_err(cerr)?;
        y.broadcast_add(&b.inner).map_err(cerr).map(Self::wrap)
    }

    fn index_rows(&self, ids: &[u32]) -> Result<GpuTensor, String> {
        let dev = self.inner.device();
        let idx = candle_core::Tensor::from_vec(ids.to_vec(), ids.len(), dev).map_err(cerr)?;
        self.inner.index_select(&idx, 0).map_err(cerr).map(Self::wrap)
    }
}

#[cfg(feature = "cuda")]
impl GpuTensor {
    fn add_tensors(&self, other: &GpuTensor) -> Result<GpuTensor, String> {
        self.inner.broadcast_add(&other.inner).map_err(cerr).map(Self::wrap)
    }

    fn conv2d_layer(&self, w: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, String> {
        if self.inner.dims().len() != 4 {
            return Err(format!(
                "gpu.fwd: conv2d expects 4D input [batch, channels, height, width], got {:?}",
                self.inner.dims()
            ));
        }
        if w.inner.dims().len() != 4 {
            return Err(format!("gpu.fwd: conv2d weights must be 4D, got {:?}", w.inner.dims()));
        }
        let out_channels = w.inner.dims()[0];
        let y = self.inner.conv2d(&w.inner, 0, 1, 1, 1).map_err(cerr)?;
        let bias = b
            .inner
            .reshape((1, out_channels, 1, 1))
            .map_err(cerr)?;
        y.broadcast_add(&bias).map_err(cerr).map(Self::wrap)
    }

    fn lookup(&self, weight: &GpuTensor) -> Result<GpuTensor, String> {
        if weight.inner.dims().len() != 2 {
            return Err(format!(
                "gpu.fwd: embedding weights must be 2D [vocab, dim], got {:?}",
                weight.inner.dims()
            ));
        }
        let mut shape = self.inner.dims().to_vec();
        shape.push(weight.inner.dims()[1]);
        let flat = self
            .inner
            .flatten_all()
            .map_err(cerr)?
            .to_dtype(candle_core::DType::U32)
            .map_err(cerr)?;
        let picked = weight.inner.index_select(&flat, 0).map_err(cerr)?;
        let shape = candle_core::Shape::from_dims(&shape);
        picked.reshape(shape).map_err(cerr).map(Self::wrap)
    }

    fn softmax_last(t: &candle_core::Tensor) -> Result<candle_core::Tensor, candle_core::Error> {
        use candle_core::D;
        let max = t.max_keepdim(D::Minus1)?;
        let shifted = t.broadcast_sub(&max)?;
        let exps = shifted.exp()?;
        let sum = exps.sum_keepdim(D::Minus1)?;
        exps.broadcast_div(&sum)
    }

    /// Multi-head self-attention on `[batch, seq, d_model]`, keeping the autograd graph.
    fn self_attention(
        &self,
        wq: &GpuTensor,
        wk: &GpuTensor,
        wv: &GpuTensor,
        wo: &GpuTensor,
        heads: usize,
        causal: bool,
    ) -> Result<GpuTensor, String> {
        if self.inner.dims().len() != 3 {
            return Err(format!(
                "gpu.fwd: attention expects 3D input [batch, seq, d_model], got {:?}",
                self.inner.dims()
            ));
        }
        let (b, t, d) = (self.inner.dims()[0], self.inner.dims()[1], self.inner.dims()[2]);
        if heads == 0 || d % heads != 0 {
            return Err(format!("gpu.fwd: d_model {d} is not divisible by heads {heads}"));
        }
        let dh = d / heads;
        let flat = self.inner.reshape((b * t, d)).map_err(cerr)?;
        let project = |w: &GpuTensor| -> Result<candle_core::Tensor, String> {
            let wt = w.inner.transpose(0, 1).map_err(cerr)?;
            let y = flat.matmul(&wt).map_err(cerr)?;
            y.reshape((b, t, heads, dh))
                .map_err(cerr)?
                .permute((0, 2, 1, 3))
                .map_err(cerr)?
                .contiguous()
                .map_err(cerr)
        };
        let q = project(wq)?;
        let k = project(wk)?;
        let v = project(wv)?;
        let kt = k.transpose(2, 3).map_err(cerr)?.contiguous().map_err(cerr)?;
        let scores = q.matmul(&kt).map_err(cerr)?; // [B, H, T, T]
        let mut scores = scores.affine(1.0 / (dh as f64).sqrt(), 0.0).map_err(cerr)?;
        if causal {
            let mut mask = vec![0.0f32; t * t];
            for i in 0..t {
                for j in 0..t {
                    if j > i {
                        mask[i * t + j] = -1e9;
                    }
                }
            }
            let mask = candle_core::Tensor::from_vec(mask, (t, t), self.inner.device()).map_err(cerr)?;
            scores = scores.broadcast_add(&mask).map_err(cerr)?;
        }
        let weights = Self::softmax_last(&scores).map_err(cerr)?;
        let ctx = weights.matmul(&v).map_err(cerr)?; // [B, H, T, Dh]
        let merged = ctx
            .permute((0, 2, 1, 3))
            .map_err(cerr)?
            .contiguous()
            .map_err(cerr)?
            .reshape((b * t, d))
            .map_err(cerr)?;
        let wo_t = wo.inner.transpose(0, 1).map_err(cerr)?;
        let out = merged.matmul(&wo_t).map_err(cerr)?;
        out.reshape((b, t, d)).map_err(cerr).map(Self::wrap)
    }

    fn dropout(&self, p: f64) -> Result<GpuTensor, String> {
        use candle_core::{DType, Tensor as CT};
        if !(0.0..1.0).contains(&p) {
            return Err(format!("gpu.drop: p must be in [0, 1), got {p}"));
        }
        if p == 0.0 {
            return Ok(Self::wrap(self.inner.clone()));
        }
        let dev = self.inner.device();
        let noise = CT::rand(0f32, 1f32, self.inner.dims(), dev).map_err(cerr)?;
        let threshold = CT::new(p as f32, dev).map_err(cerr)?;
        let keep = noise
            .broadcast_ge(&threshold)
            .map_err(cerr)?
            .to_dtype(DType::F32)
            .map_err(cerr)?
            .affine(1.0 / (1.0 - p), 0.0)
            .map_err(cerr)?;
        self.inner.broadcast_mul(&keep).map_err(cerr).map(Self::wrap)
    }

    fn pos_embed(&self, weight: &GpuTensor) -> Result<GpuTensor, String> {
        let dims = self.inner.dims();
        if dims.len() != 3 {
            return Err(format!("gpu.fwd: pos_embed expects [batch, seq, dim], got {dims:?}"));
        }
        let wdims = weight.inner.dims();
        if wdims.len() != 2 {
            return Err(format!("gpu.fwd: pos_embed weights must be 2D, got {wdims:?}"));
        }
        let (t, d) = (dims[1], dims[2]);
        if wdims[1] != d {
            return Err(format!("gpu.fwd: pos_embed dim {d} does not match table dim {}", wdims[1]));
        }
        if t > wdims[0] {
            return Err(format!("gpu.fwd: sequence length {t} exceeds max_len {}", wdims[0]));
        }
        let pos = weight.inner.narrow(0, 0, t).map_err(cerr)?;
        self.inner.broadcast_add(&pos).map_err(cerr).map(Self::wrap)
    }

    fn flat_tokens(&self) -> Result<GpuTensor, String> {
        let dims = self.inner.dims();
        if dims.len() < 3 {
            return Err(format!("gpu.fwd: flat_tokens expects rank >= 3, got {dims:?}"));
        }
        let rows = dims[0] * dims[1];
        let rest: usize = dims[2..].iter().product();
        self.inner
            .contiguous()
            .map_err(cerr)?
            .reshape((rows, rest))
            .map_err(cerr)
            .map(Self::wrap)
    }

    fn clone_wrap(t: &GpuTensor) -> GpuTensor {
        Self::wrap(t.inner.clone())
    }

    fn flatten_batch(&self) -> Result<GpuTensor, String> {
        if self.inner.dims().len() < 2 {
            return Err(format!(
                "gpu.fwd: flatten expects rank >= 2, got {:?}",
                self.inner.dims()
            ));
        }
        let batch = self.inner.dims()[0];
        let rest: usize = self.inner.dims()[1..].iter().product();
        self.inner.reshape((batch, rest)).map_err(cerr).map(Self::wrap)
    }
}

#[cfg(not(feature = "cuda"))]
impl GpuTensor {
    fn from_f64_param(_shape: Vec<usize>, _data: Vec<f64>) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn zeros_like(_t: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn dense(&self, _w: &GpuTensor, _b: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn index_rows(&self, _ids: &[u32]) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn add_tensors(&self, _other: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn conv2d_layer(&self, _w: &GpuTensor, _b: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn lookup(&self, _weight: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    #[allow(clippy::too_many_arguments)]
    fn self_attention(
        &self,
        _wq: &GpuTensor,
        _wk: &GpuTensor,
        _wv: &GpuTensor,
        _wo: &GpuTensor,
        _heads: usize,
        _causal: bool,
    ) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn dropout(&self, _p: f64) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn flatten_batch(&self) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn pos_embed(&self, _weight: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn flat_tokens(&self) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }

    fn clone_wrap(_t: &GpuTensor) -> GpuTensor {
        GpuTensor { _private: () }
    }
}

/// `gpu.set_seed(n)`: seed for parameter init and `gpu.perm`.
pub(crate) fn builtin_set_seed(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.set_seed() expects 1 argument, got {}", args.len()));
    }
    let n = int_arg("gpu.set_seed", &args[0], "seed")?;
    GPU_RNG.with(|rng| rng.set(n as u64));
    Ok(Value::Nil)
}

/// `gpu.dense(inputs, outputs)` → trainable linear layer.
pub(crate) fn builtin_dense(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.dense() expects 2 arguments, got {}", args.len()));
    }
    let inputs = int_arg("gpu.dense", &args[0], "inputs")?;
    let outputs = int_arg("gpu.dense", &args[1], "outputs")?;
    if inputs <= 0 || outputs <= 0 {
        return Err(format!(
            "gpu.dense: inputs and outputs must be positive, got {inputs} and {outputs}"
        ));
    }
    let (inputs, outputs) = (inputs as usize, outputs as usize);
    let limit = (6.0 / (inputs + outputs) as f64).sqrt();
    let w = GpuTensor::from_f64_param(vec![outputs, inputs], random_weights(inputs * outputs, limit))?;
    let b = GpuTensor::from_f64_param(vec![outputs], vec![0.0; outputs])?;
    Ok(map_of(vec![
        ("kind", Value::str("linear")),
        ("inputs", Value::Int(inputs as i64)),
        ("outputs", Value::Int(outputs as i64)),
        ("w", Value::GpuTensor(Rc::new(w))),
        ("b", Value::GpuTensor(Rc::new(b))),
    ]))
}

/// `gpu.norm(d_model)` → trainable LayerNorm layer over the last axis.
pub(crate) fn builtin_norm(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.norm() expects 1 argument, got {}", args.len()));
    }
    let d = int_arg("gpu.norm", &args[0], "d_model")?;
    if d <= 0 {
        return Err(format!("gpu.norm: d_model must be positive, got {d}"));
    }
    let d = d as usize;
    let gamma = GpuTensor::from_f64_param(vec![d], vec![1.0; d])?;
    let beta = GpuTensor::from_f64_param(vec![d], vec![0.0; d])?;
    Ok(map_of(vec![
        ("kind", Value::str("layer_norm")),
        ("d_model", Value::Int(d as i64)),
        ("gamma", Value::GpuTensor(Rc::new(gamma))),
        ("beta", Value::GpuTensor(Rc::new(beta))),
    ]))
}

/// `gpu.pos_embed(max_len, dim)` → trainable learned position embeddings.
pub(crate) fn builtin_pos_embed(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.pos_embed() expects 2 arguments, got {}", args.len()));
    }
    let max_len = int_arg("gpu.pos_embed", &args[0], "max_len")?;
    let dim = int_arg("gpu.pos_embed", &args[1], "dim")?;
    if max_len <= 0 || dim <= 0 {
        return Err(format!(
            "gpu.pos_embed: max_len and dim must be positive, got {max_len} and {dim}"
        ));
    }
    let (max_len, dim) = (max_len as usize, dim as usize);
    let weight = GpuTensor::from_f64_param(vec![max_len, dim], random_weights(max_len * dim, 0.02))?;
    Ok(map_of(vec![
        ("kind", Value::str("pos_embed")),
        ("max_len", Value::Int(max_len as i64)),
        ("dim", Value::Int(dim as i64)),
        ("weight", Value::GpuTensor(Rc::new(weight))),
    ]))
}

fn check_gpu_layer(layer: &Value) -> Result<Value, String> {
    const KINDS: [&str; 17] = [
        "linear",
        "conv2d",
        "embedding",
        "pos_embed",
        "attention",
        "transformer_block",
        "layer_norm",
        "dropout",
        "flatten",
        "flat_tokens",
        "relu",
        "tanh",
        "gelu",
        "softmax",
        "rms_norm",
        "vesper_block",
        "tied_head",
    ];
    match layer {
        Value::Str(name) => match &**name {
            "relu" | "tanh" | "gelu" | "softmax" | "flatten" | "flat_tokens" => {
                Ok(map_of(vec![("kind", Value::str(name))]))
            }
            other => Err(format!("gpu.net: unknown activation '{other}'")),
        },
        Value::Map(_) => match kind_of("gpu.net", layer)?.as_str() {
            kind if KINDS.contains(&kind) => Ok(layer.clone()),
            other => Err(format!("gpu.net: unknown layer kind '{other}'")),
        },
        other => Err(format!(
            "gpu.net: expected a layer map or activation name, got {}",
            other.type_name()
        )),
    }
}

/// `gpu.net([layers])` → sequential GPU model (dense / norm / activations).
pub(crate) fn builtin_net(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.net() expects 1 argument, got {}", args.len()));
    }
    let Value::List(items) = &args[0] else {
        return Err(format!("gpu.net() expects a list of layers, got {}", args[0].type_name()));
    };
    if items.borrow().is_empty() {
        return Err("gpu.net() needs at least one layer".to_owned());
    }
    let mut layers = Vec::new();
    for item in items.borrow().iter() {
        layers.push(check_gpu_layer(item)?);
    }
    Ok(map_of(vec![
        ("kind", Value::str("sequential")),
        ("layers", Value::new_list(layers)),
    ]))
}

fn apply_gpu_layer(layer: &Value, x: &GpuTensor) -> Result<GpuTensor, String> {
    match kind_of("gpu.fwd", layer)?.as_str() {
        "linear" => {
            let w = gpu_arg("gpu.fwd", &get_field(layer, "w").ok_or("gpu.fwd: linear layer has no 'w'")?)?;
            let b = gpu_arg("gpu.fwd", &get_field(layer, "b").ok_or("gpu.fwd: linear layer has no 'b'")?)?;
            x.dense(&w, &b)
        }
        "relu" => x.activation("relu"),
        "tanh" => x.activation("tanh"),
        "gelu" => x.activation("gelu"),
        "softmax" => x.activation("softmax"),
        "layer_norm" => {
            let gamma = gpu_arg("gpu.fwd", &get_field(layer, "gamma").ok_or("gpu.fwd: norm layer has no 'gamma'")?)?;
            let beta = gpu_arg("gpu.fwd", &get_field(layer, "beta").ok_or("gpu.fwd: norm layer has no 'beta'")?)?;
            x.layer_norm(&gamma, &beta)
        }
        "conv2d" => {
            let w = gpu_arg("gpu.fwd", &get_field(layer, "w").ok_or("gpu.fwd: conv layer has no 'w'")?)?;
            let b = gpu_arg("gpu.fwd", &get_field(layer, "b").ok_or("gpu.fwd: conv layer has no 'b'")?)?;
            x.conv2d_layer(&w, &b)
        }
        "embedding" => {
            let weight = gpu_arg("gpu.fwd", &get_field(layer, "weight").ok_or("gpu.fwd: embedding layer has no 'weight'")?)?;
            x.lookup(&weight)
        }
        "attention" => apply_gpu_attention(layer, x),
        "transformer_block" => apply_gpu_block(layer, x),
        "dropout" => {
            let p = float_arg("gpu.fwd", &get_field(layer, "p").ok_or("gpu.fwd: dropout layer has no 'p'")?, "p")?;
            let training = match get_field(layer, "training") {
                Some(Value::Bool(b)) => b,
                _ => true,
            };
            if training {
                x.dropout(p)
            } else {
                Ok(GpuTensor::clone_wrap(x))
            }
        }
        "flatten" => x.flatten_batch(),
        "rms_norm" => {
            let weight = gpu_arg("gpu.fwd", &get_field(layer, "weight").ok_or("gpu.fwd: rms_norm layer has no 'weight'")?)?;
            let eps = match get_field(layer, "eps") {
                Some(Value::Float(e)) => e,
                Some(Value::Int(n)) => n as f64,
                _ => 1e-6,
            };
            x.rms_norm_apply(&weight, eps)
        }
        "vesper_block" => apply_gpu_vesper_block(layer, x),
        "tied_head" => {
            let weight = gpu_arg("gpu.fwd", &get_field(layer, "weight").ok_or("gpu.fwd: tied_head layer has no 'weight'")?)?;
            x.tied_head_apply(&weight)
        }
        "pos_embed" => {
            let weight = gpu_arg("gpu.fwd", &get_field(layer, "weight").ok_or("gpu.fwd: pos_embed layer has no 'weight'")?)?;
            x.pos_embed(&weight)
        }
        "flat_tokens" => x.flat_tokens(),
        other => Err(format!("gpu.fwd: unknown layer kind '{other}'")),
    }
}

fn apply_gpu_attention(layer: &Value, x: &GpuTensor) -> Result<GpuTensor, String> {
    let d_model = int_arg("gpu.fwd", &get_field(layer, "d_model").ok_or("gpu.fwd: attention layer has no 'd_model'")?, "d_model")? as usize;
    let heads = int_arg("gpu.fwd", &get_field(layer, "heads").ok_or("gpu.fwd: attention layer has no 'heads'")?, "heads")? as usize;
    let causal = match get_field(layer, "causal") {
        Some(Value::Bool(b)) => b,
        Some(other) => return Err(format!("gpu.fwd: 'causal' must be a bool, got {}", other.type_name())),
        None => true,
    };
    if x.shape().last().copied() != Some(d_model) {
        return Err(format!(
            "gpu.fwd: attention expects input [batch, seq, {d_model}], got {:?}",
            x.shape()
        ));
    }
    let wq = gpu_arg("gpu.fwd", &get_field(layer, "wq").ok_or("gpu.fwd: attention layer has no 'wq'")?)?;
    let wk = gpu_arg("gpu.fwd", &get_field(layer, "wk").ok_or("gpu.fwd: attention layer has no 'wk'")?)?;
    let wv = gpu_arg("gpu.fwd", &get_field(layer, "wv").ok_or("gpu.fwd: attention layer has no 'wv'")?)?;
    let wo = gpu_arg("gpu.fwd", &get_field(layer, "wo").ok_or("gpu.fwd: attention layer has no 'wo'")?)?;
    x.self_attention(&wq, &wk, &wv, &wo, heads, causal)
}

fn apply_gpu_block(layer: &Value, x: &GpuTensor) -> Result<GpuTensor, String> {
    let attn = get_field(layer, "attn").ok_or("gpu.fwd: transformer_block has no 'attn'")?;
    let ln1 = get_field(layer, "ln1").ok_or("gpu.fwd: transformer_block has no 'ln1'")?;
    let ln2 = get_field(layer, "ln2").ok_or("gpu.fwd: transformer_block has no 'ln2'")?;
    let h = apply_gpu_layer(&ln1, x)?;
    let a = apply_gpu_attention(&attn, &h)?;
    let y = x.add_tensors(&a)?;
    let dims = x.shape();
    if dims.len() != 3 {
        return Err(format!(
            "gpu.fwd: transformer_block expects input [batch, seq, d_model], got {dims:?}"
        ));
    }
    let (b, t, d) = (dims[0], dims[1], dims[2]);
    let h2 = apply_gpu_layer(&ln2, &y)?;
    let ff1_w = gpu_arg("gpu.fwd", &get_field(layer, "ff1_w").ok_or("gpu.fwd: transformer_block has no 'ff1_w'")?)?;
    let ff1_b = gpu_arg("gpu.fwd", &get_field(layer, "ff1_b").ok_or("gpu.fwd: transformer_block has no 'ff1_b'")?)?;
    let ff2_w = gpu_arg("gpu.fwd", &get_field(layer, "ff2_w").ok_or("gpu.fwd: transformer_block has no 'ff2_w'")?)?;
    let ff2_b = gpu_arg("gpu.fwd", &get_field(layer, "ff2_b").ok_or("gpu.fwd: transformer_block has no 'ff2_b'")?)?;
    // The feed-forward part is a per-position 2D dense layer: [B, T, D] -> [B*T, D] -> [B, T, D].
    let flat = h2.reshape(vec![b * t, d])?;
    let ff = flat.dense(&ff1_w, &ff1_b)?.activation("gelu")?;
    let out = ff.dense(&ff2_w, &ff2_b)?.reshape(vec![b, t, d])?;
    y.add_tensors(&out)
}

/// `gpu.fwd(model, x)` → forward pass keeping the autograd graph.
fn forward_gpu_rc(model: &Value, x: &Rc<GpuTensor>) -> Result<Rc<GpuTensor>, String> {
    let mut current = Rc::clone(x);
    match kind_of("gpu.fwd", model)?.as_str() {
        "sequential" => {
            let Some(Value::List(layers)) = get_field(model, "layers") else {
                return Err("gpu.fwd: sequential model has no 'layers' list".to_owned());
            };
            let layers: Vec<Value> = layers.borrow().clone();
            for layer in &layers {
                current = Rc::new(apply_gpu_layer(layer, &current)?);
            }
        }
        _ => current = Rc::new(apply_gpu_layer(model, &current)?),
    }
    Ok(current)
}

pub(crate) fn builtin_fwd(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.fwd() expects 2 arguments, got {}", args.len()));
    }
    let model = &args[0];
    let x = gpu_arg("gpu.fwd", &args[1])?;
    Ok(Value::GpuTensor(forward_gpu_rc(model, &x)?))
}

/// `gpu.generate(model, prompt_ids, max_new, temperature, top_k)` → token ids
/// (prompt + `max_new` sampled ids). Recomputes the full prefix each step (no KV cache).
pub(crate) fn builtin_generate(args: &[Value]) -> Result<Value, String> {
    if args.len() != 5 {
        return Err(format!(
            "gpu.generate() expects 5 arguments (model, prompt_ids, max_new, temperature, top_k), got {}",
            args.len()
        ));
    }
    let model = &args[0];
    let prompt = gpu_arg("gpu.generate", &args[1])?;
    let max_new = int_arg("gpu.generate", &args[2], "max_new")?;
    let temperature = float_arg("gpu.generate", &args[3], "temperature")?;
    let top_k = int_arg("gpu.generate", &args[4], "top_k")?;
    if max_new < 0 || top_k < 0 {
        return Err("gpu.generate: max_new and top_k must be non-negative".to_owned());
    }
    let shape = prompt.shape();
    if !(shape.len() == 1 || (shape.len() == 2 && shape[0] == 1)) {
        return Err(format!(
            "gpu.generate: prompt must have shape [seq] or [1, seq], got {shape:?}"
        ));
    }
    let (_, mut ids) = prompt.to_cpu()?;
    for (i, raw) in ids.iter().enumerate() {
        if raw.fract() != 0.0 || *raw < 0.0 {
            return Err(format!("gpu.generate: prompt[{i}] = {raw} is not a token id"));
        }
    }
    if ids.is_empty() {
        return Err("gpu.generate: prompt is empty".to_owned());
    }
    let mut rng = tensor::Rng::new(next_u64());
    for _ in 0..max_new {
        let t = ids.len();
        let input = Rc::new(GpuTensor::from_f64(vec![1, t], ids.clone())?);
        let out = forward_gpu_rc(model, &input)?;
        let dims = out.shape();
        let vocab = match dims.as_slice() {
            [rows, vocab] if *rows == t => *vocab,
            other => {
                return Err(format!(
                    "gpu.generate: model must output [seq, vocab] (got {other:?} for seq {t}); end the model with flat_tokens + a dense vocabulary projection"
                ))
            }
        };
        let (_, values) = out.to_cpu()?;
        let row = &values[(t - 1) * vocab..t * vocab];
        let next = crate::nn::sample_index(row, temperature, top_k as usize, &mut rng)?;
        ids.push(next as f64);
    }
    Ok(Value::new_list(ids.into_iter().map(|v| Value::Int(v as i64)).collect()))
}

/// `gpu.set_lr(opt, lr)` → change the learning rate of an optimizer map.
pub(crate) fn builtin_set_lr(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.set_lr() expects 2 arguments, got {}", args.len()));
    }
    let lr = float_arg("gpu.set_lr", &args[1], "lr")?;
    if lr < 0.0 {
        return Err(format!("gpu.set_lr: lr must be non-negative, got {lr}"));
    }
    if let Value::Map(map) = &args[0] {
        map.borrow_mut()
            .insert(crate::value::Key::Str("lr".into()), Value::Float(lr));
        Ok(Value::Nil)
    } else {
        Err("gpu.set_lr: optimizer must be a map".to_owned())
    }
}

/// `gpu.set_clip(opt, max_norm)` → enable global gradient-norm clipping (0 disables).
pub(crate) fn builtin_set_clip(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.set_clip() expects 2 arguments, got {}", args.len()));
    }
    let max_norm = float_arg("gpu.set_clip", &args[1], "max_norm")?;
    if max_norm < 0.0 {
        return Err(format!("gpu.set_clip: max_norm must be non-negative, got {max_norm}"));
    }
    if let Value::Map(map) = &args[0] {
        map.borrow_mut()
            .insert(crate::value::Key::Str("clip".into()), Value::Float(max_norm));
        Ok(Value::Nil)
    } else {
        Err("gpu.set_clip: optimizer must be a map".to_owned())
    }
}

fn collect_trainable(model: &Value, out: &mut Vec<Value>) -> Result<(), String> {
    match kind_of("gpu.trainable", model)?.as_str() {
        "sequential" => {
            let Some(Value::List(layers)) = get_field(model, "layers") else {
                return Err("gpu.trainable: sequential model has no 'layers' list".to_owned());
            };
            let layers: Vec<Value> = layers.borrow().clone();
            for layer in &layers {
                collect_trainable(layer, out)?;
            }
            Ok(())
        }
        "linear" => {
            for key in ["w", "b"] {
                let field = get_field(model, key).ok_or_else(|| format!("gpu.trainable: linear layer has no '{key}'"))?;
                gpu_arg("gpu.trainable", &field)?;
                out.push(field);
            }
            Ok(())
        }
        "layer_norm" => {
            for key in ["gamma", "beta"] {
                let field = get_field(model, key).ok_or_else(|| format!("gpu.trainable: norm layer has no '{key}'"))?;
                gpu_arg("gpu.trainable", &field)?;
                out.push(field);
            }
            Ok(())
        }
        "conv2d" => {
            for key in ["w", "b"] {
                let field = get_field(model, key).ok_or_else(|| format!("gpu.trainable: conv layer has no '{key}'"))?;
                gpu_arg("gpu.trainable", &field)?;
                out.push(field);
            }
            Ok(())
        }
        "embedding" => {
            let field = get_field(model, "weight").ok_or("gpu.trainable: embedding layer has no 'weight'")?;
            gpu_arg("gpu.trainable", &field)?;
            out.push(field);
            Ok(())
        }
        "attention" => {
            for key in ["wq", "wk", "wv", "wo"] {
                let field = get_field(model, key).ok_or_else(|| format!("gpu.trainable: attention layer has no '{key}'"))?;
                gpu_arg("gpu.trainable", &field)?;
                out.push(field);
            }
            Ok(())
        }
        "transformer_block" => {
            for nested in ["attn", "ln1", "ln2"] {
                let child = get_field(model, nested).ok_or_else(|| format!("gpu.trainable: transformer_block has no '{nested}'"))?;
                collect_trainable(&child, out)?;
            }
            for key in ["ff1_w", "ff1_b", "ff2_w", "ff2_b"] {
                let field = get_field(model, key).ok_or_else(|| format!("gpu.trainable: transformer_block has no '{key}'"))?;
                gpu_arg("gpu.trainable", &field)?;
                out.push(field);
            }
            Ok(())
        }
        "pos_embed" => {
            let field = get_field(model, "weight").ok_or("gpu.trainable: pos_embed layer has no 'weight'")?;
            gpu_arg("gpu.trainable", &field)?;
            out.push(field);
            Ok(())
        }
        "rms_norm" => {
            let field = get_field(model, "weight").ok_or("gpu.trainable: rms_norm layer has no 'weight'")?;
            gpu_arg("gpu.trainable", &field)?;
            out.push(field);
            Ok(())
        }
        "vesper_block" => {
            for nested in ["n1", "n2"] {
                let child = get_field(model, nested).ok_or_else(|| format!("gpu.trainable: vesper_block has no '{nested}'"))?;
                collect_trainable(&child, out)?;
            }
            for key in ["wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"] {
                let field = get_field(model, key).ok_or_else(|| format!("gpu.trainable: vesper_block has no '{key}'"))?;
                gpu_arg("gpu.trainable", &field)?;
                out.push(field);
            }
            Ok(())
        }
        "tied_head" => Ok(()),
        "relu" | "tanh" | "gelu" | "softmax" | "flatten" | "flat_tokens" | "dropout" => Ok(()),
        other => Err(format!("gpu.trainable: unknown layer kind '{other}'")),
    }
}

/// `gpu.conv(in_channels, out_channels, kernel)` → trainable 2D convolution layer.
pub(crate) fn builtin_conv(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("gpu.conv() expects 3 arguments, got {}", args.len()));
    }
    let ic = int_arg("gpu.conv", &args[0], "in_channels")?;
    let oc = int_arg("gpu.conv", &args[1], "out_channels")?;
    let k = int_arg("gpu.conv", &args[2], "kernel")?;
    if ic <= 0 || oc <= 0 || k <= 0 {
        return Err(format!(
            "gpu.conv: in_channels, out_channels and kernel must be positive, got {ic}, {oc}, {k}"
        ));
    }
    let (ic, oc, k) = (ic as usize, oc as usize, k as usize);
    let limit = (6.0 / ((ic + oc) * k * k) as f64).sqrt();
    let w = GpuTensor::from_f64_param(vec![oc, ic, k, k], random_weights(oc * ic * k * k, limit))?;
    let b = GpuTensor::from_f64_param(vec![oc], vec![0.0; oc])?;
    Ok(map_of(vec![
        ("kind", Value::str("conv2d")),
        ("in_channels", Value::Int(ic as i64)),
        ("out_channels", Value::Int(oc as i64)),
        ("kernel", Value::Int(k as i64)),
        ("w", Value::GpuTensor(Rc::new(w))),
        ("b", Value::GpuTensor(Rc::new(b))),
    ]))
}

/// `gpu.embed(vocab, dim)` → trainable token embedding table.
pub(crate) fn builtin_embed(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.embed() expects 2 arguments, got {}", args.len()));
    }
    let vocab = int_arg("gpu.embed", &args[0], "vocab")?;
    let dim = int_arg("gpu.embed", &args[1], "dim")?;
    if vocab <= 0 || dim <= 0 {
        return Err(format!("gpu.embed: vocab and dim must be positive, got {vocab} and {dim}"));
    }
    let (vocab, dim) = (vocab as usize, dim as usize);
    let w = GpuTensor::from_f64_param(vec![vocab, dim], random_weights(vocab * dim, 0.02))?;
    Ok(map_of(vec![
        ("kind", Value::str("embedding")),
        ("vocab", Value::Int(vocab as i64)),
        ("dim", Value::Int(dim as i64)),
        ("weight", Value::GpuTensor(Rc::new(w))),
    ]))
}

fn build_gpu_attention(d_model: usize, heads: usize, causal: bool) -> Result<Value, String> {
    if heads == 0 || d_model == 0 || d_model % heads != 0 {
        return Err(format!(
            "gpu.self_attention: d_model ({d_model}) must be a positive multiple of heads ({heads})"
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
        let w = GpuTensor::from_f64_param(vec![d_model, d_model], random_weights(d_model * d_model, limit))?;
        entries.push((key, Value::GpuTensor(Rc::new(w))));
    }
    Ok(map_of(entries))
}

/// `gpu.self_attention(d_model, heads, causal)` → trainable multi-head self-attention.
pub(crate) fn builtin_self_attention(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!(
            "gpu.self_attention() expects 3 arguments, got {}",
            args.len()
        ));
    }
    let d = int_arg("gpu.self_attention", &args[0], "d_model")?;
    let h = int_arg("gpu.self_attention", &args[1], "heads")?;
    let causal = match &args[2] {
        Value::Bool(b) => *b,
        other => return Err(format!("gpu.self_attention: causal must be a bool, got {}", other.type_name())),
    };
    if d <= 0 || h <= 0 {
        return Err(format!("gpu.self_attention: d_model and heads must be positive, got {d} and {h}"));
    }
    build_gpu_attention(d as usize, h as usize, causal)
}

fn build_gpu_layer_norm(d: usize) -> Result<Value, String> {
    let gamma = GpuTensor::from_f64_param(vec![d], vec![1.0; d])?;
    let beta = GpuTensor::from_f64_param(vec![d], vec![0.0; d])?;
    Ok(map_of(vec![
        ("kind", Value::str("layer_norm")),
        ("d_model", Value::Int(d as i64)),
        ("gamma", Value::GpuTensor(Rc::new(gamma))),
        ("beta", Value::GpuTensor(Rc::new(beta))),
    ]))
}

/// `gpu.block(d_model, heads, ff, causal)` → pre-LN Transformer block.
pub(crate) fn builtin_block(args: &[Value]) -> Result<Value, String> {
    if args.len() != 4 {
        return Err(format!("gpu.block() expects 4 arguments, got {}", args.len()));
    }
    let d = int_arg("gpu.block", &args[0], "d_model")?;
    let h = int_arg("gpu.block", &args[1], "heads")?;
    let ff = int_arg("gpu.block", &args[2], "ff")?;
    let causal = match &args[3] {
        Value::Bool(b) => *b,
        other => return Err(format!("gpu.block: causal must be a bool, got {}", other.type_name())),
    };
    if d <= 0 || h <= 0 || ff <= 0 {
        return Err(format!("gpu.block: d_model, heads and ff must be positive, got {d}, {h}, {ff}"));
    }
    let (d, h, ff) = (d as usize, h as usize, ff as usize);
    let attn = build_gpu_attention(d, h, causal)?;
    let ln1 = build_gpu_layer_norm(d)?;
    let ln2 = build_gpu_layer_norm(d)?;
    let limit = (6.0 / (d + ff) as f64).sqrt();
    let ff1_w = GpuTensor::from_f64_param(vec![ff, d], random_weights(ff * d, limit))?;
    let ff1_b = GpuTensor::from_f64_param(vec![ff], vec![0.0; ff])?;
    let ff2_w = GpuTensor::from_f64_param(vec![d, ff], random_weights(d * ff, limit))?;
    let ff2_b = GpuTensor::from_f64_param(vec![d], vec![0.0; d])?;
    Ok(map_of(vec![
        ("kind", Value::str("transformer_block")),
        ("d_model", Value::Int(d as i64)),
        ("heads", Value::Int(h as i64)),
        ("ff", Value::Int(ff as i64)),
        ("causal", Value::Bool(causal)),
        ("attn", attn),
        ("ln1", ln1),
        ("ln2", ln2),
        ("ff1_w", Value::GpuTensor(Rc::new(ff1_w))),
        ("ff1_b", Value::GpuTensor(Rc::new(ff1_b))),
        ("ff2_w", Value::GpuTensor(Rc::new(ff2_w))),
        ("ff2_b", Value::GpuTensor(Rc::new(ff2_b))),
    ]))
}

/// `gpu.drop(p)` → inverted-dropout layer (active until `gpu.set_training(net, false)`).
pub(crate) fn builtin_drop(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.drop() expects 1 argument, got {}", args.len()));
    }
    let p = float_arg("gpu.drop", &args[0], "p")?;
    if !(0.0..1.0).contains(&p) {
        return Err(format!("gpu.drop: p must be in [0, 1), got {p}"));
    }
    Ok(map_of(vec![
        ("kind", Value::str("dropout")),
        ("p", Value::Float(p)),
        ("training", Value::Bool(true)),
    ]))
}

fn set_training_rec(value: &Value, on: bool) {
    match value {
        Value::Map(map) => {
            let kind = match map.borrow().get(&crate::value::Key::Str("kind".into())) {
                Some(Value::Str(kind)) => Some(kind.to_string()),
                _ => None,
            };
            if kind.as_deref() == Some("dropout") {
                map.borrow_mut()
                    .insert(crate::value::Key::Str("training".into()), Value::Bool(on));
                return;
            }
            let children: Vec<Value> = map.borrow().values().cloned().collect();
            for child in &children {
                set_training_rec(child, on);
            }
        }
        Value::List(items) => {
            let items: Vec<Value> = items.borrow().clone();
            for item in &items {
                set_training_rec(item, on);
            }
        }
        _ => {}
    }
}

/// `gpu.set_training(model, on)` → enable/disable dropout layers (returns the model).
pub(crate) fn builtin_set_training(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!(
            "gpu.set_training() expects 2 arguments, got {}",
            args.len()
        ));
    }
    let on = match &args[1] {
        Value::Bool(b) => *b,
        other => return Err(format!("gpu.set_training: on must be a bool, got {}", other.type_name())),
    };
    set_training_rec(&args[0], on);
    Ok(args[0].clone())
}

/// `gpu.trainable(model)` → list of trainable parameter GpuTensors.
pub(crate) fn builtin_trainable(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.trainable() expects 1 argument, got {}", args.len()));
    }
    let mut out = Vec::new();
    collect_trainable(&args[0], &mut out)?;
    Ok(Value::new_list(out))
}

fn gpu_tensor_list(caller: &str, value: &Value) -> Result<Vec<Rc<GpuTensor>>, String> {
    match value {
        Value::List(items) => items.borrow().iter().map(|item| gpu_arg(caller, item)).collect(),
        other => Err(format!("{caller}: expected a list of GpuTensors, got {}", other.type_name())),
    }
}

/// `gpu.opt_sgd(params, lr)` → optimizer map (state kept in the map like `nn.sgd`).
pub(crate) fn builtin_opt_sgd(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.opt_sgd() expects 2 arguments, got {}", args.len()));
    }
    gpu_tensor_list("gpu.opt_sgd", &args[0])?;
    let lr = float_arg("gpu.opt_sgd", &args[1], "lr")?;
    if lr < 0.0 {
        return Err(format!("gpu.opt_sgd: lr must be non-negative, got {lr}"));
    }
    Ok(map_of(vec![
        ("kind", Value::str("sgd")),
        ("params", args[0].clone()),
        ("lr", Value::Float(lr)),
    ]))
}

/// `gpu.opt_adamw(params, lr, weight_decay)` → AdamW optimizer map with moment buffers on the GPU.
pub(crate) fn builtin_opt_adamw(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("gpu.opt_adamw() expects 3 arguments, got {}", args.len()));
    }
    let params = gpu_tensor_list("gpu.opt_adamw", &args[0])?;
    let lr = float_arg("gpu.opt_adamw", &args[1], "lr")?;
    let weight_decay = float_arg("gpu.opt_adamw", &args[2], "weight_decay")?;
    if lr < 0.0 || weight_decay < 0.0 {
        return Err("gpu.opt_adamw: lr and weight_decay must be non-negative".to_owned());
    }
    let mut m = Vec::with_capacity(params.len());
    let mut v = Vec::with_capacity(params.len());
    for p in &params {
        m.push(Value::GpuTensor(Rc::new(GpuTensor::zeros_like(p)?)));
        v.push(Value::GpuTensor(Rc::new(GpuTensor::zeros_like(p)?)));
    }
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

#[cfg(feature = "cuda")]
fn update_with_loss(opt: &Value, loss: &GpuTensor) -> Result<(), String> {
    use candle_core::Var;
    let store = loss.inner.backward().map_err(cerr)?;
    let kind = kind_of("gpu.update", opt)?;
    let params_value = get_field(opt, "params").ok_or("gpu.update: optimizer has no 'params'")?;
    let params = gpu_tensor_list("gpu.update", &params_value)?;
    let lr_value = get_field(opt, "lr").ok_or("gpu.update: optimizer has no 'lr'")?;
    let lr = float_arg("gpu.update", &lr_value, "lr")?;
    let mut grads: Vec<Option<candle_core::Tensor>> = params
        .iter()
        .map(|p| store.get(&p.inner).cloned())
        .collect();
    if let Some(Value::Float(clip)) = get_field(opt, "clip") {
        if clip > 0.0 {
            let mut sq = 0.0f64;
            for g in grads.iter().flatten() {
                let s = g
                    .sqr()
                    .and_then(|t| t.sum_all())
                    .and_then(|t| t.to_scalar::<f32>())
                    .map_err(cerr)?;
                sq += s as f64;
            }
            let norm = sq.sqrt();
            if norm > clip && norm > 0.0 {
                let scale = clip / norm;
                for slot in grads.iter_mut() {
                    if let Some(g) = slot.take() {
                        *slot = Some(g.affine(scale, 0.0).map_err(cerr)?);
                    }
                }
            }
        }
    }
    match kind.as_str() {
        "sgd" => {
            for (i, p) in params.iter().enumerate() {
                if let Some(g) = grads[i].as_ref() {
                    let var = Var::from_tensor(&p.inner).map_err(cerr)?;
                    let step = g.affine(lr, 0.0).map_err(cerr)?;
                    let newp = p.inner.broadcast_sub(&step).map_err(cerr)?;
                    var.set(&newp).map_err(cerr)?;
                }
            }
        }
        "adamw" => {
            let wd_value = get_field(opt, "weight_decay").ok_or("gpu.update: adamw has no 'weight_decay'")?;
            let wd = float_arg("gpu.update", &wd_value, "weight_decay")?;
            let step = match get_field(opt, "t") {
                Some(Value::Int(n)) => n + 1,
                _ => 1,
            };
            let Some(m_value) = get_field(opt, "m") else {
                return Err("gpu.update: adamw optimizer has no 'm' list".to_owned());
            };
            let Some(v_value) = get_field(opt, "v") else {
                return Err("gpu.update: adamw optimizer has no 'v' list".to_owned());
            };
            let m_state = gpu_tensor_list("gpu.update", &m_value)?;
            let v_state = gpu_tensor_list("gpu.update", &v_value)?;
            if m_state.len() != params.len() || v_state.len() != params.len() {
                return Err("gpu.update: optimizer moment buffers do not match its parameters".to_owned());
            }
            let (beta1, beta2, eps) = (0.9_f64, 0.999_f64, 1e-8_f64);
            let bias1 = 1.0 - beta1.powi(step as i32);
            let bias2 = 1.0 - beta2.powi(step as i32);
            let mut new_m = Vec::with_capacity(params.len());
            let mut new_v = Vec::with_capacity(params.len());
            for (i, p) in params.iter().enumerate() {
                let Some(g) = grads[i].as_ref() else {
                    new_m.push(Value::GpuTensor(Rc::clone(&m_state[i])));
                    new_v.push(Value::GpuTensor(Rc::clone(&v_state[i])));
                    continue;
                };
                let m = m_state[i]
                    .inner
                    .affine(beta1, 0.0)
                    .map_err(cerr)?
                    .broadcast_add(&g.affine(1.0 - beta1, 0.0).map_err(cerr)?)
                    .map_err(cerr)?;
                let v = v_state[i]
                    .inner
                    .affine(beta2, 0.0)
                    .map_err(cerr)?
                    .broadcast_add(&g.sqr().map_err(cerr)?.affine(1.0 - beta2, 0.0).map_err(cerr)?)
                    .map_err(cerr)?;
                let m_hat = m.affine(1.0 / bias1, 0.0).map_err(cerr)?;
                let v_hat = v.affine(1.0 / bias2, 0.0).map_err(cerr)?;
                let denom = v_hat.sqrt().map_err(cerr)?.affine(1.0, eps).map_err(cerr)?;
                let upd = m_hat.broadcast_div(&denom).map_err(cerr)?.affine(lr, 0.0).map_err(cerr)?;
                let decayed = p.inner.affine(1.0 - lr * wd, 0.0).map_err(cerr)?;
                let newp = decayed.broadcast_sub(&upd).map_err(cerr)?;
                let var = Var::from_tensor(&p.inner).map_err(cerr)?;
                var.set(&newp).map_err(cerr)?;
                new_m.push(Value::GpuTensor(Rc::new(GpuTensor::wrap(m))));
                new_v.push(Value::GpuTensor(Rc::new(GpuTensor::wrap(v))));
            }
            if let Value::Map(map) = opt {
                let mut borrowed = map.borrow_mut();
                borrowed.insert(crate::value::Key::Str("m".into()), Value::new_list(new_m));
                borrowed.insert(crate::value::Key::Str("v".into()), Value::new_list(new_v));
                borrowed.insert(crate::value::Key::Str("t".into()), Value::Int(step));
            }
        }
        other => return Err(format!("gpu.update: unknown optimizer '{other}'")),
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn update_with_loss(_opt: &Value, _loss: &GpuTensor) -> Result<(), String> {
    Err(NO_CUDA.to_owned())
}

/// `gpu.update(opt, loss)` → backpropagate `loss` and apply one optimizer step on the GPU.
pub(crate) fn builtin_update(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.update() expects 2 arguments, got {}", args.len()));
    }
    let loss = gpu_arg("gpu.update", &args[1])?;
    update_with_loss(&args[0], &loss)?;
    Ok(Value::Nil)
}

/// `gpu.score(logits, targets)` → fraction of correct argmax predictions.
pub(crate) fn builtin_score(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.score() expects 2 arguments, got {}", args.len()));
    }
    let logits = gpu_arg("gpu.score", &args[0])?;
    let targets = gpu_arg("gpu.score", &args[1])?;
    let (logits_shape, lv) = logits.to_cpu()?;
    let (target_shape, tv) = targets.to_cpu()?;
    if logits_shape.len() != 2 {
        return Err(format!("gpu.score: logits must be 2D [batch, classes], got {logits_shape:?}"));
    }
    let (n, c) = (logits_shape[0], logits_shape[1]);
    if n == 0 {
        return Err("gpu.score: empty batch".to_owned());
    }
    let argmax = |row: &[f64]| -> usize {
        let mut best = 0;
        for (j, value) in row.iter().enumerate() {
            if *value > row[best] {
                best = j;
            }
        }
        best
    };
    let mut correct = 0usize;
    if target_shape == [n] {
        for i in 0..n {
            if argmax(&lv[i * c..(i + 1) * c]) as f64 == tv[i] {
                correct += 1;
            }
        }
    } else if target_shape == [n, c] {
        for i in 0..n {
            if argmax(&lv[i * c..(i + 1) * c]) == argmax(&tv[i * c..(i + 1) * c]) {
                correct += 1;
            }
        }
    } else {
        return Err(format!(
            "gpu.score: targets must have shape [{n}] or [{n}, {c}], got {target_shape:?}"
        ));
    }
    Ok(Value::Float(correct as f64 / n as f64))
}

/// `gpu.dataset(rows, features, label)` → uploaded `{x, y, classes, samples}`.
pub(crate) fn builtin_dataset(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("gpu.dataset() expects 3 arguments, got {}", args.len()));
    }
    let table = crate::nn::builtin_table(&[args[0].clone(), args[1].clone(), args[2].clone()])
        .map_err(|e| e.replace("nn.table", "gpu.dataset"))?;
    let x_value = get_field(&table, "x").ok_or("gpu.dataset: table has no 'x'")?;
    let y_value = get_field(&table, "y").ok_or("gpu.dataset: table has no 'y'")?;
    let x = tensor_arg("gpu.dataset", &x_value)?;
    let y = tensor_arg("gpu.dataset", &y_value)?;
    let xg = GpuTensor::from_f64(x.shape.clone(), x.values())?;
    let yg = GpuTensor::from_f64(y.shape.clone(), y.values())?;
    Ok(map_of(vec![
        ("x", Value::GpuTensor(Rc::new(xg))),
        ("y", Value::GpuTensor(Rc::new(yg))),
        ("classes", get_field(&table, "classes").unwrap_or(Value::Nil)),
        ("samples", get_field(&table, "samples").unwrap_or(Value::Int(0))),
    ]))
}

/// `gpu.batch(x, y, indices)` → rows of `x` and `y` gathered on the GPU.
pub(crate) fn builtin_batch(args: &[Value]) -> Result<Value, String> {
    if args.len() != 3 {
        return Err(format!("gpu.batch() expects 3 arguments, got {}", args.len()));
    }
    let x = gpu_arg("gpu.batch", &args[0])?;
    let y = gpu_arg("gpu.batch", &args[1])?;
    let x_shape = x.shape();
    let y_shape = y.shape();
    if x_shape.is_empty() || y_shape != [x_shape[0]] {
        return Err(format!(
            "gpu.batch: x {x_shape:?} and y {y_shape:?} must share the same batch size"
        ));
    }
    let n = x_shape[0];
    let Value::List(items) = &args[2] else {
        return Err("gpu.batch: indices must be a list of ints".to_owned());
    };
    let mut ids = Vec::new();
    for item in items.borrow().iter() {
        let raw = int_arg("gpu.batch", item, "an index")?;
        if raw < 0 || raw >= n as i64 {
            return Err(format!("gpu.batch: index {raw} out of bounds for batch of {n}"));
        }
        ids.push(raw as u32);
    }
    let bx = x.index_rows(&ids)?;
    let by = y.index_rows(&ids)?;
    Ok(map_of(vec![
        ("x", Value::GpuTensor(Rc::new(bx))),
        ("y", Value::GpuTensor(Rc::new(by))),
    ]))
}

/// `gpu.perm(n, seed)` → deterministic permutation of `0..n`.
pub(crate) fn builtin_perm(args: &[Value]) -> Result<Value, String> {
    if args.len() != 2 {
        return Err(format!("gpu.perm() expects 2 arguments, got {}", args.len()));
    }
    let n = int_arg("gpu.perm", &args[0], "n")?;
    let seed = int_arg("gpu.perm", &args[1], "seed")?;
    if n < 0 {
        return Err(format!("gpu.perm: n must be non-negative, got {n}"));
    }
    let order = tensor::randperm(n as usize, seed as u64);
    Ok(Value::new_list(order.into_iter().map(|i| Value::Int(i as i64)).collect()))
}

#[cfg(feature = "cuda")]
impl GpuTensor {
    fn rms_norm_apply(&self, weight: &GpuTensor, eps: f64) -> Result<GpuTensor, String> {
        use candle_core::D;
        let dims = self.inner.dims();
        let Some(&cols) = dims.last() else {
            return Err("gpu.fwd: rms_norm input needs at least one dimension".to_owned());
        };
        if weight.inner.dims() != [cols] {
            return Err(format!(
                "gpu.fwd: rms_norm weight {:?} must have shape [{cols}]",
                weight.inner.dims()
            ));
        }
        let ms = self.inner.sqr().map_err(cerr)?.mean_keepdim(D::Minus1).map_err(cerr)?;
        let denom = ms.affine(1.0, eps).map_err(cerr)?.sqrt().map_err(cerr)?;
        let normed = self.inner.broadcast_div(&denom).map_err(cerr)?;
        normed.broadcast_mul(&weight.inner).map_err(cerr).map(Self::wrap)
    }

    fn swiglu_mlp(&self, w_gate: &GpuTensor, w_up: &GpuTensor, w_down: &GpuTensor) -> Result<GpuTensor, String> {
        let dims = self.inner.dims().to_vec();
        if dims.len() != 3 {
            return Err(format!("gpu.fwd: vesper swiglu expects [batch, seq, dim], got {dims:?}"));
        }
        let (b, t, d) = (dims[0], dims[1], dims[2]);
        let flat = self.inner.reshape((b * t, d)).map_err(cerr)?;
        let wgt = w_gate.inner.transpose(0, 1).map_err(cerr)?;
        let wut = w_up.inner.transpose(0, 1).map_err(cerr)?;
        let wdt = w_down.inner.transpose(0, 1).map_err(cerr)?;
        let gate = flat.matmul(&wgt).map_err(cerr)?;
        let up = flat.matmul(&wut).map_err(cerr)?;
        let h = gate.silu().map_err(cerr)?.broadcast_mul(&up).map_err(cerr)?;
        let out = h.matmul(&wdt).map_err(cerr)?.reshape((b, t, d)).map_err(cerr)?;
        Ok(Self::wrap(out))
    }

    fn apply_rope(&self, cos: &GpuTensor, sin: &GpuTensor) -> Result<GpuTensor, String> {
        use candle_core::D;
        let dims = self.inner.dims().to_vec();
        let Some(&d) = dims.last() else {
            return Err("gpu.fwd: rope needs at least one dimension".to_owned());
        };
        let half = d / 2;
        let x1 = self.inner.narrow(D::Minus1, 0, half).map_err(cerr)?;
        let x2 = self.inner.narrow(D::Minus1, half, half).map_err(cerr)?;
        let y1 = x1
            .broadcast_mul(&cos.inner)
            .map_err(cerr)?
            .broadcast_sub(&x2.broadcast_mul(&sin.inner).map_err(cerr)?)
            .map_err(cerr)?;
        let y2 = x1
            .broadcast_mul(&sin.inner)
            .map_err(cerr)?
            .broadcast_add(&x2.broadcast_mul(&cos.inner).map_err(cerr)?)
            .map_err(cerr)?;
        let cat = candle_core::Tensor::cat(&[&y1, &y2], D::Minus1).map_err(cerr)?;
        Ok(Self::wrap(cat))
    }

    #[allow(clippy::too_many_arguments)]
    fn gqa_attention(
        &self,
        wq: &GpuTensor,
        wk: &GpuTensor,
        wv: &GpuTensor,
        wo: &GpuTensor,
        cos: &GpuTensor,
        sin: &GpuTensor,
        heads: usize,
        kv_heads: usize,
        causal: bool,
    ) -> Result<GpuTensor, String> {
        let dims = self.inner.dims().to_vec();
        if dims.len() != 3 {
            return Err(format!("gpu.fwd: vesper attention expects [batch, seq, dim], got {dims:?}"));
        }
        let (b, t, d) = (dims[0], dims[1], dims[2]);
        if heads == 0 || kv_heads == 0 || d % heads != 0 || heads % kv_heads != 0 {
            return Err(format!("gpu.fwd: invalid heads {heads}/{kv_heads} for dim {d}"));
        }
        let dh = d / heads;
        let flat = self.inner.reshape((b * t, d)).map_err(cerr)?;
        let project = |w: &GpuTensor, nheads: usize| -> Result<candle_core::Tensor, String> {
            let wt = w.inner.transpose(0, 1).map_err(cerr)?;
            let y = flat.matmul(&wt).map_err(cerr)?;
            let y = y.reshape((b, t, nheads, dh)).map_err(cerr)?;
            y.permute((0, 2, 1, 3)).map_err(cerr)?.contiguous().map_err(cerr)
        };
        let q = project(wq, heads)?;
        let k = project(wk, kv_heads)?;
        let v = project(wv, kv_heads)?;
        let cos_t = Self::wrap(cos.inner.narrow(2, 0, t).map_err(cerr)?);
        let sin_t = Self::wrap(sin.inner.narrow(2, 0, t).map_err(cerr)?);
        let q = Self::wrap(q).apply_rope(&cos_t, &sin_t)?.inner;
        let k = Self::wrap(k).apply_rope(&cos_t, &sin_t)?.inner;
        let n_rep = heads / kv_heads;
        let expand = |x: &candle_core::Tensor| -> Result<candle_core::Tensor, String> {
            if n_rep == 1 {
                return Ok(x.clone());
            }
            let x5 = x.reshape((b, kv_heads, 1, t, dh)).map_err(cerr)?;
            x5.expand((b, kv_heads, n_rep, t, dh))
                .map_err(cerr)?
                .contiguous()
                .map_err(cerr)?
                .reshape((b, heads, t, dh))
                .map_err(cerr)
        };
        let k = expand(&k)?;
        let v = expand(&v)?;
        let kt = k.transpose(2, 3).map_err(cerr)?.contiguous().map_err(cerr)?;
        let mut scores = q.matmul(&kt).map_err(cerr)?;
        scores = scores.affine(1.0 / (dh as f64).sqrt(), 0.0).map_err(cerr)?;
        if causal {
            let mut mask = vec![0.0f32; t * t];
            for i in 0..t {
                for j in i + 1..t {
                    mask[i * t + j] = -1e9;
                }
            }
            let mask = candle_core::Tensor::from_vec(mask, (t, t), self.inner.device()).map_err(cerr)?;
            scores = scores.broadcast_add(&mask).map_err(cerr)?;
        }
        let weights = Self::softmax_last(&scores).map_err(cerr)?;
        let ctx = weights.matmul(&v).map_err(cerr)?;
        let merged = ctx
            .permute((0, 2, 1, 3))
            .map_err(cerr)?
            .contiguous()
            .map_err(cerr)?
            .reshape((b * t, d))
            .map_err(cerr)?;
        let wot = wo.inner.transpose(0, 1).map_err(cerr)?;
        let out = merged.matmul(&wot).map_err(cerr)?.reshape((b, t, d)).map_err(cerr)?;
        Ok(Self::wrap(out))
    }

    fn tied_head_apply(&self, weight: &GpuTensor) -> Result<GpuTensor, String> {
        let dims = self.inner.dims().to_vec();
        if dims.len() < 2 {
            return Err(format!("gpu.fwd: tied_head expects at least [seq, dim], got {dims:?}"));
        }
        let d = dims[dims.len() - 1];
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let flat = self.inner.reshape((rows, d)).map_err(cerr)?;
        let wt = weight.inner.transpose(0, 1).map_err(cerr)?;
        flat.matmul(&wt).map_err(cerr).map(Self::wrap)
    }
}

#[cfg(not(feature = "cuda"))]
impl GpuTensor {
    fn rms_norm_apply(&self, _weight: &GpuTensor, _eps: f64) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }
    fn swiglu_mlp(&self, _wg: &GpuTensor, _wu: &GpuTensor, _wd: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }
    #[allow(clippy::too_many_arguments)]
    fn gqa_attention(
        &self,
        _wq: &GpuTensor,
        _wk: &GpuTensor,
        _wv: &GpuTensor,
        _wo: &GpuTensor,
        _cos: &GpuTensor,
        _sin: &GpuTensor,
        _heads: usize,
        _kv_heads: usize,
        _causal: bool,
    ) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }
    fn tied_head_apply(&self, _weight: &GpuTensor) -> Result<GpuTensor, String> {
        Err(NO_CUDA.to_owned())
    }
}

fn gpu_rms_norm_layer(d: usize) -> Result<Value, String> {
    let weight = GpuTensor::from_f64_param(vec![d], vec![1.0; d])?;
    Ok(map_of(vec![
        ("kind", Value::str("rms_norm")),
        ("d_model", Value::Int(d as i64)),
        ("eps", Value::Float(1e-6)),
        ("weight", Value::GpuTensor(Rc::new(weight))),
    ]))
}

/// `gpu.rms_norm(d_model)` → trainable RMSNorm layer over the last axis.
pub(crate) fn builtin_rms_norm(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.rms_norm() expects 1 argument, got {}", args.len()));
    }
    let d = int_arg("gpu.rms_norm", &args[0], "d_model")?;
    if d <= 0 {
        return Err(format!("gpu.rms_norm: d_model must be positive, got {d}"));
    }
    gpu_rms_norm_layer(d as usize)
}

/// `gpu.vesper_block(d_model, heads, kv_heads, ff, causal, max_seq)` → Vesper 风格
/// Pre-Norm Transformer 块：RMSNorm + GQA(RoPE) 因果注意力 + 残差 + RMSNorm + SwiGLU + 残差。
pub(crate) fn builtin_vesper_block(args: &[Value]) -> Result<Value, String> {
    if args.len() != 6 {
        return Err(format!(
            "gpu.vesper_block() expects 6 arguments (d_model, heads, kv_heads, ff, causal, max_seq), got {}",
            args.len()
        ));
    }
    let d = int_arg("gpu.vesper_block", &args[0], "d_model")?;
    let heads = int_arg("gpu.vesper_block", &args[1], "heads")?;
    let kv_heads = int_arg("gpu.vesper_block", &args[2], "kv_heads")?;
    let ff = int_arg("gpu.vesper_block", &args[3], "ff")?;
    let causal = match &args[4] {
        Value::Bool(b) => *b,
        other => return Err(format!("gpu.vesper_block: causal must be a bool, got {}", other.type_name())),
    };
    let max_seq = int_arg("gpu.vesper_block", &args[5], "max_seq")?;
    if d <= 0 || heads <= 0 || kv_heads <= 0 || ff <= 0 || max_seq <= 0 {
        return Err(format!(
            "gpu.vesper_block: d_model, heads, kv_heads, ff and max_seq must be positive, got {d}, {heads}, {kv_heads}, {ff}, {max_seq}"
        ));
    }
    let (d, heads, kv_heads, ff, max_seq) = (d as usize, heads as usize, kv_heads as usize, ff as usize, max_seq as usize);
    if d % heads != 0 || heads % kv_heads != 0 {
        return Err(format!(
            "gpu.vesper_block: d_model {d} must be divisible by heads {heads}, and heads by kv_heads {kv_heads}"
        ));
    }
    let head_dim = d / heads;
    if head_dim % 2 != 0 {
        return Err(format!("gpu.vesper_block: head_dim {head_dim} must be even for RoPE"));
    }
    let kv_dim = kv_heads * head_dim;
    let limit_a = 1.0 / (d as f64).sqrt();
    let wq = GpuTensor::from_f64_param(vec![d, d], random_weights(d * d, limit_a))?;
    let wk = GpuTensor::from_f64_param(vec![kv_dim, d], random_weights(kv_dim * d, limit_a))?;
    let wv = GpuTensor::from_f64_param(vec![kv_dim, d], random_weights(kv_dim * d, limit_a))?;
    let wo = GpuTensor::from_f64_param(vec![d, d], random_weights(d * d, limit_a))?;
    let limit_f = (6.0 / (d + ff) as f64).sqrt();
    let w_gate = GpuTensor::from_f64_param(vec![ff, d], random_weights(ff * d, limit_f))?;
    let w_up = GpuTensor::from_f64_param(vec![ff, d], random_weights(ff * d, limit_f))?;
    let w_down = GpuTensor::from_f64_param(vec![d, ff], random_weights(d * ff, limit_f))?;
    let half = head_dim / 2;
    let mut cos_v = vec![0.0f64; max_seq * half];
    let mut sin_v = vec![0.0f64; max_seq * half];
    for pos in 0..max_seq {
        for k in 0..half {
            let freq = 1.0 / 10000f64.powf((2 * k) as f64 / head_dim as f64);
            let angle = pos as f64 * freq;
            cos_v[pos * half + k] = angle.cos();
            sin_v[pos * half + k] = angle.sin();
        }
    }
    let cos = GpuTensor::from_f64(vec![1, 1, max_seq, half], cos_v)?;
    let sin = GpuTensor::from_f64(vec![1, 1, max_seq, half], sin_v)?;
    let n1 = gpu_rms_norm_layer(d)?;
    let n2 = gpu_rms_norm_layer(d)?;
    Ok(map_of(vec![
        ("kind", Value::str("vesper_block")),
        ("d_model", Value::Int(d as i64)),
        ("heads", Value::Int(heads as i64)),
        ("kv_heads", Value::Int(kv_heads as i64)),
        ("ff", Value::Int(ff as i64)),
        ("causal", Value::Bool(causal)),
        ("n1", n1),
        ("n2", n2),
        ("wq", Value::GpuTensor(Rc::new(wq))),
        ("wk", Value::GpuTensor(Rc::new(wk))),
        ("wv", Value::GpuTensor(Rc::new(wv))),
        ("wo", Value::GpuTensor(Rc::new(wo))),
        ("w_gate", Value::GpuTensor(Rc::new(w_gate))),
        ("w_up", Value::GpuTensor(Rc::new(w_up))),
        ("w_down", Value::GpuTensor(Rc::new(w_down))),
        ("cos", Value::GpuTensor(Rc::new(cos))),
        ("sin", Value::GpuTensor(Rc::new(sin))),
    ]))
}

/// `gpu.tied_head(embed_layer)` → output projection sharing the embedding weight.
pub(crate) fn builtin_tied_head(args: &[Value]) -> Result<Value, String> {
    if args.len() != 1 {
        return Err(format!("gpu.tied_head() expects 1 argument (embed layer), got {}", args.len()));
    }
    let weight = get_field(&args[0], "weight").ok_or("gpu.tied_head: embedding layer has no 'weight'")?;
    gpu_arg("gpu.tied_head", &weight)?;
    Ok(map_of(vec![
        ("kind", Value::str("tied_head")),
        ("weight", weight),
    ]))
}

fn apply_gpu_vesper_block(layer: &Value, x: &GpuTensor) -> Result<GpuTensor, String> {
    let d_model = int_arg("gpu.fwd", &get_field(layer, "d_model").ok_or("gpu.fwd: vesper_block has no 'd_model'")?, "d_model")? as usize;
    let heads = int_arg("gpu.fwd", &get_field(layer, "heads").ok_or("gpu.fwd: vesper_block has no 'heads'")?, "heads")? as usize;
    let kv_heads = int_arg("gpu.fwd", &get_field(layer, "kv_heads").ok_or("gpu.fwd: vesper_block has no 'kv_heads'")?, "kv_heads")? as usize;
    let causal = match get_field(layer, "causal") {
        Some(Value::Bool(b)) => b,
        Some(other) => return Err(format!("gpu.fwd: 'causal' must be a bool, got {}", other.type_name())),
        None => true,
    };
    if x.shape().last().copied() != Some(d_model) {
        return Err(format!(
            "gpu.fwd: vesper_block expects input [batch, seq, {d_model}], got {:?}",
            x.shape()
        ));
    }
    let n1 = get_field(layer, "n1").ok_or("gpu.fwd: vesper_block has no 'n1'")?;
    let n2 = get_field(layer, "n2").ok_or("gpu.fwd: vesper_block has no 'n2'")?;
    let wq = gpu_arg("gpu.fwd", &get_field(layer, "wq").ok_or("gpu.fwd: vesper_block has no 'wq'")?)?;
    let wk = gpu_arg("gpu.fwd", &get_field(layer, "wk").ok_or("gpu.fwd: vesper_block has no 'wk'")?)?;
    let wv = gpu_arg("gpu.fwd", &get_field(layer, "wv").ok_or("gpu.fwd: vesper_block has no 'wv'")?)?;
    let wo = gpu_arg("gpu.fwd", &get_field(layer, "wo").ok_or("gpu.fwd: vesper_block has no 'wo'")?)?;
    let cos = gpu_arg("gpu.fwd", &get_field(layer, "cos").ok_or("gpu.fwd: vesper_block has no 'cos'")?)?;
    let sin = gpu_arg("gpu.fwd", &get_field(layer, "sin").ok_or("gpu.fwd: vesper_block has no 'sin'")?)?;
    let w_gate = gpu_arg("gpu.fwd", &get_field(layer, "w_gate").ok_or("gpu.fwd: vesper_block has no 'w_gate'")?)?;
    let w_up = gpu_arg("gpu.fwd", &get_field(layer, "w_up").ok_or("gpu.fwd: vesper_block has no 'w_up'")?)?;
    let w_down = gpu_arg("gpu.fwd", &get_field(layer, "w_down").ok_or("gpu.fwd: vesper_block has no 'w_down'")?)?;
    let h = apply_gpu_layer(&n1, x)?;
    let a = h.gqa_attention(&wq, &wk, &wv, &wo, &cos, &sin, heads, kv_heads, causal)?;
    let y = x.add_tensors(&a)?;
    let h2 = apply_gpu_layer(&n2, &y)?;
    let m = h2.swiglu_mlp(&w_gate, &w_up, &w_down)?;
    y.add_tensors(&m)
}

/// `std/gpu` module source. Method syntax `gpu.mm(a, b)` is sugar for `mm(gpu, a, b)`.
/// Function names are chosen not to collide with `std/nn` so both can be imported.
pub const STD_GPU: &str = r#"
fn __std_gpu_available(_gpu: any) -> bool => __gpu_available();
fn __std_gpu_device(_gpu: any) -> str => __gpu_device();
fn __std_gpu_device_count(_gpu: any) -> int => __gpu_device_count();
fn __std_gpu_from_list(_gpu: any, xs: any) -> GpuTensor => __gpu_from_list(xs);
fn __std_gpu_upload(_gpu: any, t: Tensor) -> GpuTensor => __gpu_upload(t);
fn __std_gpu_download(_gpu: any, g: GpuTensor) -> Tensor => __gpu_download(g);
fn __std_gpu_dims(_gpu: any, g: GpuTensor) -> [int] => __gpu_dims(g);
fn __std_gpu_value(_gpu: any, g: GpuTensor) -> float => __gpu_value(g);
fn __std_gpu_to_list(_gpu: any, g: GpuTensor) -> any => __gpu_to_list(g);
fn __std_gpu_mm(_gpu: any, a: GpuTensor, b: GpuTensor) -> GpuTensor => __gpu_mm(a, b);
fn __std_gpu_activation(_gpu: any, g: GpuTensor, name: str) -> GpuTensor => __gpu_activation(g, name);
fn __std_gpu_normalize(_gpu: any, x: GpuTensor, weight: GpuTensor, bias: GpuTensor) -> GpuTensor => __gpu_normalize(x, weight, bias);
fn __std_gpu_loss(_gpu: any, logits: GpuTensor, targets: GpuTensor) -> GpuTensor => __gpu_loss(logits, targets);
fn __std_gpu_view(_gpu: any, g: GpuTensor, shape: [int]) -> GpuTensor => __gpu_view(g, shape);
fn __std_gpu_t(_gpu: any, g: GpuTensor) -> GpuTensor => __gpu_transpose(g);
// GPU training
fn __std_gpu_set_seed(_gpu: any, n: int) -> nil => __gpu_set_seed(n);
fn __std_gpu_dense(_gpu: any, inputs: int, outputs: int) -> any => __gpu_dense(inputs, outputs);
fn __std_gpu_norm(_gpu: any, d_model: int) -> any => __gpu_norm(d_model);
fn __std_gpu_net(_gpu: any, layers: [any]) -> any => __gpu_net(layers);
fn __std_gpu_fwd(_gpu: any, model: any, x: GpuTensor) -> GpuTensor => __gpu_fwd(model, x);
fn __std_gpu_trainable(_gpu: any, model: any) -> [GpuTensor] => __gpu_trainable(model);
fn __std_gpu_opt_sgd(_gpu: any, params: [GpuTensor], lr: float) -> any => __gpu_opt_sgd(params, lr);
fn __std_gpu_opt_adamw(_gpu: any, params: [GpuTensor], lr: float, weight_decay: float) -> any => __gpu_opt_adamw(params, lr, weight_decay);
fn __std_gpu_update(_gpu: any, opt: any, loss: GpuTensor) -> nil => __gpu_update(opt, loss);
fn __std_gpu_score(_gpu: any, logits: GpuTensor, targets: GpuTensor) -> float => __gpu_score(logits, targets);
fn __std_gpu_dataset(_gpu: any, rows: [any], features: [str], label: str) -> any => __gpu_dataset(rows, features, label);
fn __std_gpu_batch(_gpu: any, x: GpuTensor, y: GpuTensor, indices: [int]) -> any => __gpu_batch(x, y, indices);
fn __std_gpu_perm(_gpu: any, n: int, seed: int) -> [int] => __gpu_perm(n, seed);
fn __std_gpu_conv(_gpu: any, in_channels: int, out_channels: int, kernel: int) -> any => __gpu_conv(in_channels, out_channels, kernel);
fn __std_gpu_embed(_gpu: any, vocab: int, dim: int) -> any => __gpu_embed(vocab, dim);
fn __std_gpu_self_attention(_gpu: any, d_model: int, heads: int, causal: bool) -> any => __gpu_self_attention(d_model, heads, causal);
fn __std_gpu_block(_gpu: any, d_model: int, heads: int, ff: int, causal: bool) -> any => __gpu_block(d_model, heads, ff, causal);
fn __std_gpu_drop(_gpu: any, p: float) -> any => __gpu_drop(p);
fn __std_gpu_set_training(_gpu: any, model: any, on: bool) -> any => __gpu_set_training(model, on);
fn __std_gpu_pos_embed(_gpu: any, max_len: int, dim: int) -> any => __gpu_pos_embed(max_len, dim);
fn __std_gpu_generate(_gpu: any, model: any, prompt_ids: GpuTensor, max_new: int, temperature: float, top_k: int) -> [int] => __gpu_generate(model, prompt_ids, max_new, temperature, top_k);
fn __std_gpu_set_lr(_gpu: any, opt: any, lr: float) -> nil => __gpu_set_lr(opt, lr);
fn __std_gpu_set_clip(_gpu: any, opt: any, max_norm: float) -> nil => __gpu_set_clip(opt, max_norm);
fn __std_gpu_rms_norm(_gpu: any, d_model: int) -> any => __gpu_rms_norm(d_model);
fn __std_gpu_vesper_block(_gpu: any, d_model: int, heads: int, kv_heads: int, ff: int, causal: bool, max_seq: int) -> any => __gpu_vesper_block(d_model, heads, kv_heads, ff, causal, max_seq);
fn __std_gpu_tied_head(_gpu: any, embed: any) -> any => __gpu_tied_head(embed);
let gpu = {};
"#;

pub fn std_module(path: &str) -> Option<&'static str> {
    match path {
        "std/gpu" => Some(STD_GPU),
        _ => None,
    }
}

/// One-line status used by tests/diagnostics.
pub fn status_line() -> String {
    #[cfg(feature = "cuda")]
    {
        match device() {
            Ok(dev) => format!("CUDA: available ({dev:?})"),
            Err(e) => format!("CUDA: unavailable ({e})"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        "CUDA: not built in".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_constructors_match_cuda_availability() {
        match GpuTensor::from_f64(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]) {
            Ok(a) => {
                // With CUDA: matmul, neg and upload/download round-trip work.
                let b = GpuTensor::from_f64(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap();
                let out = a.matmul(&b).unwrap().to_cpu().unwrap();
                assert_eq!(out.1, vec![19.0, 22.0, 43.0, 50.0]);
                let neg = a.neg().unwrap().to_cpu().unwrap();
                assert_eq!(neg.1, vec![-1.0, -2.0, -3.0, -4.0]);
                let relu = GpuTensor::from_f64(vec![3], vec![-1.0, 0.5, 2.0])
                    .unwrap()
                    .activation("relu")
                    .unwrap()
                    .to_cpu()
                    .unwrap();
                assert_eq!(relu.1, vec![0.0, 0.5, 2.0]);
            }
            Err(message) => {
                // Without the `cuda` feature the error tells how to enable it.
                assert!(message.contains("without CUDA"), "{message}");
                assert!(!builtin_available(&[]).unwrap().is_truthy());
            }
        }
    }
}
