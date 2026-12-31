//! Dense `f64` tensors with reverse-mode automatic differentiation (M1).
//!
//! A tensor is a value (shared by `Rc`, data behind `RefCell` so optimizers can
//! update parameters in place) with a row-major flat buffer and a shape. Operations
//! build an implicit graph: every result of an op whose input requires a gradient
//! remembers its parents and a backward rule. [`grad`] walks that graph from a
//! scalar loss and returns d(loss)/d(param) for each parameter.
//!
//! Scope is the MLP training path: elementwise `+ - * /` with NumPy-style
//! broadcasting, unary negation, 2D `matmul` / `transpose`, `relu`, `tanh`,
//! `softmax` (last axis) and softmax `cross_entropy`. Everything is CPU `f64`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

pub type TensorRef = Rc<Tensor>;

struct Node {
    inputs: Vec<TensorRef>,
    backward: Box<dyn Fn(&[f64]) -> Vec<Vec<f64>>>,
}

pub struct Tensor {
    pub shape: Vec<usize>,
    data: RefCell<Vec<f64>>,
    pub requires_grad: bool,
    node: Option<Rc<Node>>,
}

pub fn shape_size(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn fmt_shape(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", dims.join(", "))
}

impl Tensor {
    pub fn numel(&self) -> usize {
        shape_size(&self.shape)
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// A snapshot of the flat data.
    pub fn values(&self) -> Vec<f64> {
        self.data.borrow().clone()
    }

    /// Replace the data in place (same element count). Used by optimizers.
    pub fn set_values(&self, values: Vec<f64>) {
        debug_assert_eq!(values.len(), self.numel());
        *self.data.borrow_mut() = values;
    }

    pub fn same_values(&self, other: &Tensor) -> bool {
        self.shape == other.shape && *self.data.borrow() == *other.data.borrow()
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.data.borrow();
        if self.shape.is_empty() {
            return write!(f, "tensor({})", fmt_num(data[0]));
        }
        if data.len() <= 40 {
            write!(f, "tensor({}, ", fmt_shape(&self.shape))?;
            write_nested(f, &data, &self.shape, 0, &mut 0)?;
            write!(f, ")")
        } else {
            write!(f, "tensor({}, {} values)", fmt_shape(&self.shape), data.len())
        }
    }
}

fn fmt_num(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

fn write_nested(
    f: &mut fmt::Formatter<'_>,
    data: &[f64],
    shape: &[usize],
    dim: usize,
    offset: &mut usize,
) -> fmt::Result {
    if dim == shape.len() {
        let value = data[*offset];
        *offset += 1;
        return write!(f, "{}", fmt_num(value));
    }
    f.write_str("[")?;
    for i in 0..shape[dim] {
        if i > 0 {
            f.write_str(", ")?;
        }
        write_nested(f, data, shape, dim + 1, offset)?;
    }
    f.write_str("]")
}

fn raw(shape: Vec<usize>, data: Vec<f64>, requires_grad: bool, node: Option<Rc<Node>>) -> TensorRef {
    debug_assert_eq!(shape_size(&shape), data.len());
    Rc::new(Tensor {
        shape,
        data: RefCell::new(data),
        requires_grad,
        node,
    })
}

/// A constant tensor (no gradient).
pub fn constant(shape: Vec<usize>, data: Vec<f64>) -> Result<TensorRef, String> {
    if shape_size(&shape) != data.len() {
        return Err(format!(
            "shape {} needs {} values, got {}",
            fmt_shape(&shape),
            shape_size(&shape),
            data.len()
        ));
    }
    Ok(raw(shape, data, false, None))
}

/// A leaf parameter: it takes part in the gradient graph.
pub fn param(shape: Vec<usize>, data: Vec<f64>) -> Result<TensorRef, String> {
    if shape_size(&shape) != data.len() {
        return Err(format!(
            "shape {} needs {} values, got {}",
            fmt_shape(&shape),
            shape_size(&shape),
            data.len()
        ));
    }
    Ok(raw(shape, data, true, None))
}

pub fn scalar(value: f64) -> TensorRef {
    raw(vec![], vec![value], false, None)
}

pub fn zeros(shape: Vec<usize>) -> TensorRef {
    let n = shape_size(&shape);
    raw(shape, vec![0.0; n], false, None)
}

pub fn ones(shape: Vec<usize>) -> TensorRef {
    let n = shape_size(&shape);
    raw(shape, vec![1.0; n], false, None)
}

/// Attach a gradient node when at least one input takes part in differentiation.
fn make(
    shape: Vec<usize>,
    data: Vec<f64>,
    inputs: Vec<TensorRef>,
    backward: Box<dyn Fn(&[f64]) -> Vec<Vec<f64>>>,
) -> TensorRef {
    if inputs.is_empty() {
        raw(shape, data, false, None)
    } else {
        let node = Rc::new(Node { inputs, backward });
        raw(shape, data, true, Some(node))
    }
}

// ---------------------------------------------------------------- broadcasting

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for (i, slot) in out.iter_mut().enumerate() {
        let da = if i + a.len() < rank { 1 } else { a[i + a.len() - rank] };
        let db = if i + b.len() < rank { 1 } else { b[i + b.len() - rank] };
        *slot = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(format!(
                "shapes {} and {} cannot be broadcast",
                fmt_shape(a),
                fmt_shape(b)
            ));
        };
    }
    Ok(out)
}

/// For each output axis, the stride in the flattened input (0 when broadcast).
fn broadcast_map(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let rank = out_shape.len();
    let offset = rank - in_shape.len();
    let mut strides = vec![1usize; in_shape.len()];
    for i in (0..in_shape.len()).rev() {
        if i + 1 < in_shape.len() {
            strides[i] = strides[i + 1] * in_shape[i + 1];
        }
    }
    let mut map = vec![0usize; rank];
    for (i, slot) in map.iter_mut().enumerate() {
        if i >= offset {
            let dim = in_shape[i - offset];
            *slot = if dim == 1 && out_shape[i] != 1 { 0 } else { strides[i - offset] };
        }
    }
    map
}

fn offset_for(out_shape: &[usize], map: &[usize], mut linear: usize) -> usize {
    let mut offset = 0;
    for i in (0..out_shape.len()).rev() {
        let dim = out_shape[i];
        let coord = linear % dim;
        linear /= dim;
        offset += coord * map[i];
    }
    offset
}

// ---------------------------------------------------------------- elementwise ops

fn binary_op(
    a: &TensorRef,
    b: &TensorRef,
    f: impl Fn(f64, f64) -> f64 + 'static,
    df: impl Fn(f64, f64, f64) -> (f64, f64) + 'static,
) -> Result<TensorRef, String> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let map_a = broadcast_map(&a.shape, &out_shape);
    let map_b = broadcast_map(&b.shape, &out_shape);
    let a_vals = a.values();
    let b_vals = b.values();
    let n = shape_size(&out_shape);
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let av = a_vals[offset_for(&out_shape, &map_a, i)];
        let bv = b_vals[offset_for(&out_shape, &map_b, i)];
        data.push(f(av, bv));
    }
    let a_req = a.requires_grad;
    let b_req = b.requires_grad;
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let a_numel = a.numel();
    let b_numel = b.numel();
    let shape_for_backward = out_shape.clone();
    let backward = move |g: &[f64]| {
        let mut ga = vec![0.0; a_numel];
        let mut gb = vec![0.0; b_numel];
        for i in 0..n {
            let ia = offset_for(&shape_for_backward, &map_a, i);
            let ib = offset_for(&shape_for_backward, &map_b, i);
            let (da, db) = df(g[i], a_vals[ia], b_vals[ib]);
            ga[ia] += da;
            gb[ib] += db;
        }
        let mut out = Vec::new();
        if a_req {
            out.push(ga);
        }
        if b_req {
            out.push(gb);
        }
        out
    };
    Ok(make(out_shape, data, inputs, Box::new(backward)))
}

pub fn add(a: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    binary_op(a, b, |x, y| x + y, |g, _, _| (g, g))
}

pub fn sub(a: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    binary_op(a, b, |x, y| x - y, |g, _, _| (g, -g))
}

pub fn mul(a: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    binary_op(a, b, |x, y| x * y, |g, x, y| (g * y, g * x))
}

pub fn div(a: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    if b.values().iter().any(|v| *v == 0.0) {
        return Err("division by zero in tensor operation".to_owned());
    }
    binary_op(
        a,
        b,
        |x, y| x / y,
        |g, x, y| (g / y, -g * x / (y * y)),
    )
}

pub fn neg(a: &TensorRef) -> TensorRef {
    let data: Vec<f64> = a.values().iter().map(|v| -v).collect();
    let inputs = if a.requires_grad { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| vec![g.iter().map(|v| -v).collect()];
    make(a.shape.clone(), data, inputs, Box::new(backward))
}

// ---------------------------------------------------------------- matrix ops

pub fn matmul(a: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    if a.rank() != 2 || b.rank() != 2 {
        return Err(format!(
            "matmul expects 2D tensors, got {} and {}",
            fmt_shape(&a.shape),
            fmt_shape(&b.shape)
        ));
    }
    let (m, k) = (a.shape[0], a.shape[1]);
    let (k2, n) = (b.shape[0], b.shape[1]);
    if k != k2 {
        return Err(format!(
            "matmul shape mismatch: {} and {}",
            fmt_shape(&a.shape),
            fmt_shape(&b.shape)
        ));
    }
    let av = a.values();
    let bv = b.values();
    let mut data = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = av[i * k + p];
            if aip != 0.0 {
                for j in 0..n {
                    data[i * n + j] += aip * bv[p * n + j];
                }
            }
        }
    }
    let a_req = a.requires_grad;
    let b_req = b.requires_grad;
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let av_for_b = av.clone();
    let bv_for_a = bv.clone();
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if a_req {
            // dA[i,p] = sum_j G[i,j] * B[p,j]
            let mut ga = vec![0.0; m * k];
            for i in 0..m {
                for j in 0..n {
                    let gij = g[i * n + j];
                    if gij != 0.0 {
                        for p in 0..k {
                            ga[i * k + p] += gij * bv_for_a[p * n + j];
                        }
                    }
                }
            }
            out.push(ga);
        }
        if b_req {
            // dB[p,j] = sum_i A[i,p] * G[i,j]
            let mut gb = vec![0.0; k * n];
            for i in 0..m {
                for p in 0..k {
                    let aip = av_for_b[i * k + p];
                    if aip != 0.0 {
                        for j in 0..n {
                            gb[p * n + j] += aip * g[i * n + j];
                        }
                    }
                }
            }
            out.push(gb);
        }
        out
    };
    Ok(make(vec![m, n], data, inputs, Box::new(backward)))
}

pub fn transpose(a: &TensorRef) -> Result<TensorRef, String> {
    if a.rank() != 2 {
        return Err(format!("transpose expects a 2D tensor, got {}", fmt_shape(&a.shape)));
    }
    let (m, n) = (a.shape[0], a.shape[1]);
    let av = a.values();
    let mut data = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            data[j * m + i] = av[i * n + j];
        }
    }
    let inputs = if a.requires_grad { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut ga = vec![0.0; m * n];
        for j in 0..n {
            for i in 0..m {
                ga[i * n + j] = g[j * m + i];
            }
        }
        vec![ga]
    };
    Ok(make(vec![n, m], data, inputs, Box::new(backward)))
}

// ---------------------------------------------------------------- activations

pub fn relu(a: &TensorRef) -> Result<TensorRef, String> {
    let av = a.values();
    let data: Vec<f64> = av.iter().map(|v| v.max(0.0)).collect();
    let inputs = if a.requires_grad { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let ga: Vec<f64> = g
            .iter()
            .zip(av.iter())
            .map(|(gi, x)| if *x > 0.0 { *gi } else { 0.0 })
            .collect();
        vec![ga]
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

pub fn tanh(a: &TensorRef) -> Result<TensorRef, String> {
    let av = a.values();
    let data: Vec<f64> = av.iter().map(|v| v.tanh()).collect();
    let y = data.clone();
    let inputs = if a.requires_grad { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let ga: Vec<f64> = g
            .iter()
            .zip(y.iter())
            .map(|(gi, out)| gi * (1.0 - out * out))
            .collect();
        vec![ga]
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

/// Softmax over the last axis.
pub fn softmax(a: &TensorRef) -> Result<TensorRef, String> {
    let Some(&cols) = a.shape.last() else {
        return Err("softmax expects a tensor with at least one dimension".to_owned());
    };
    if cols == 0 {
        return Err("softmax on an empty axis".to_owned());
    }
    let av = a.values();
    let rows = av.len() / cols;
    let mut data = vec![0.0; av.len()];
    for r in 0..rows {
        let row = &av[r * cols..(r + 1) * cols];
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for (j, value) in row.iter().enumerate() {
            let e = (*value - max).exp();
            data[r * cols + j] = e;
            sum += e;
        }
        for j in 0..cols {
            data[r * cols + j] /= sum;
        }
    }
    let y = data.clone();
    let inputs = if a.requires_grad { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut ga = vec![0.0; g.len()];
        for r in 0..rows {
            let base = r * cols;
            let mut dot = 0.0;
            for j in 0..cols {
                dot += g[base + j] * y[base + j];
            }
            for j in 0..cols {
                ga[base + j] = y[base + j] * (g[base + j] - dot);
            }
        }
        vec![ga]
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

/// Mean softmax cross-entropy. `logits` is `[batch, classes]`; `targets` is either
/// `[batch]` class indices or `[batch, classes]` one-hot / probability rows.
/// Returns a rank-0 (scalar) tensor.
pub fn cross_entropy(logits: &TensorRef, targets: &TensorRef) -> Result<TensorRef, String> {
    if logits.rank() != 2 {
        return Err(format!(
            "cross_entropy: logits must be 2D [batch, classes], got {}",
            fmt_shape(&logits.shape)
        ));
    }
    let (n, c) = (logits.shape[0], logits.shape[1]);
    if n == 0 || c == 0 {
        return Err("cross_entropy: logits must not be empty".to_owned());
    }
    let probs = softmax(logits)?.values();
    let lv = logits.values();
    // Recompute with the same stable formula is unnecessary; softmax() already
    // produced the probabilities the loss needs.
    let _ = lv;
    let tv = targets.values();
    let index_targets: Option<Vec<usize>> = if targets.shape == vec![n] {
        let mut idx = Vec::with_capacity(n);
        for (i, raw) in tv.iter().enumerate() {
            if raw.fract() != 0.0 || *raw < 0.0 || *raw >= c as f64 {
                return Err(format!(
                    "cross_entropy: target[{i}] = {raw} is not a class index in 0..{c}"
                ));
            }
            idx.push(*raw as usize);
        }
        Some(idx)
    } else if targets.shape == logits.shape {
        None
    } else {
        return Err(format!(
            "cross_entropy: targets must have shape [{n}] (class indices) or {} (one-hot), got {}",
            fmt_shape(&logits.shape),
            fmt_shape(&targets.shape)
        ));
    };

    let mut loss = 0.0;
    let mut grad_logits = vec![0.0; n * c];
    match &index_targets {
        Some(idx) => {
            for i in 0..n {
                let row = i * c;
                loss += -probs[row + idx[i]].max(1e-12).ln();
                for j in 0..c {
                    grad_logits[row + j] = probs[row + j];
                }
                grad_logits[row + idx[i]] -= 1.0;
            }
        }
        None => {
            for i in 0..n {
                let row = i * c;
                for j in 0..c {
                    let p = probs[row + j].max(1e-12);
                    loss += -tv[row + j] * p.ln();
                    grad_logits[row + j] = probs[row + j] - tv[row + j];
                }
            }
        }
    }
    let batch = n as f64;
    loss /= batch;
    for value in &mut grad_logits {
        *value /= batch;
    }
    let inputs = if logits.requires_grad { vec![Rc::clone(logits)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let scale = g[0];
        vec![grad_logits.iter().map(|v| v * scale).collect()]
    };
    Ok(make(vec![], vec![loss], inputs, Box::new(backward)))
}

// ---------------------------------------------------------------- gradients

/// Backpropagate from scalar `loss` and return d(loss)/d(param) for every param,
/// shaped like the parameter (all zeros for a parameter the loss does not use).
pub fn grad(loss: &TensorRef, params: &[TensorRef]) -> Result<Vec<TensorRef>, String> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut order: Vec<TensorRef> = Vec::new();
    fn visit(t: &TensorRef, visited: &mut HashSet<usize>, order: &mut Vec<TensorRef>) {
        let Some(node) = &t.node else { return };
        if !visited.insert(Rc::as_ptr(node) as usize) {
            return;
        }
        for input in &node.inputs {
            visit(input, visited, order);
        }
        order.push(Rc::clone(t));
    }
    visit(loss, &mut visited, &mut order);

    let mut grads: HashMap<usize, Vec<f64>> = HashMap::new();
    grads.insert(Rc::as_ptr(loss) as usize, vec![1.0; loss.numel()]);
    for t in order.iter().rev() {
        let key = Rc::as_ptr(t) as usize;
        let Some(g) = grads.get(&key).cloned() else { continue };
        let node = t.node.as_ref().expect("visited tensors carry a node");
        let input_grads = (node.backward)(&g);
        for (input, ig) in node.inputs.iter().zip(input_grads) {
            let entry = grads
                .entry(Rc::as_ptr(input) as usize)
                .or_insert_with(|| vec![0.0; input.numel()]);
            if entry.len() == ig.len() {
                for (acc, value) in entry.iter_mut().zip(ig) {
                    *acc += value;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(params.len());
    for p in params {
        let g = grads
            .get(&(Rc::as_ptr(p) as usize))
            .cloned()
            .unwrap_or_else(|| vec![0.0; p.numel()]);
        out.push(raw(p.shape.clone(), g, false, None));
    }
    Ok(out)
}

// ---------------------------------------------------------------- deterministic RNG

/// SplitMix64, shared by parameter initialisation and `nn.randperm`.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        if items.len() < 2 {
            return;
        }
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            items.swap(i, j);
        }
    }
}

/// A deterministic permutation of `0..n`.
pub fn randperm(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    Rng::new(seed).shuffle(&mut order);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64], eps: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= eps)
    }

    #[test]
    fn broadcasting_and_elementwise_backward() {
        let a = param(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = param(vec![3], vec![10.0, 20.0, 30.0]).unwrap();
        let y = add(&mul(&a, &b).unwrap(), &scalar(1.0)).unwrap();
        assert_eq!(y.shape, vec![2, 3]);
        assert!(close(&y.values(), &[11.0, 41.0, 91.0, 41.0, 101.0, 181.0], 1e-12));
        // Sum of squared? Use loss = sum(y) via matmul with ones.
        let ones = constant(vec![3, 1], vec![1.0, 1.0, 1.0]).unwrap();
        let s = matmul(&y, &ones).unwrap(); // [2, 1]: [143, 323]
        let s2 = matmul(&transpose(&s).unwrap(), &constant(vec![2, 1], vec![1.0, 1.0]).unwrap()).unwrap();
        // s2 has shape [1, 1]; take its scalar through grad of cross-entropy? Just use grad on a scalar op:
        let _ = s2;
        let bias = constant(vec![], vec![0.0]).unwrap();
        let total = add(&matmul(&constant(vec![1, 2], vec![1.0, 1.0]).unwrap(), &s).unwrap(), &bias).unwrap();
        // total shape [1,1], value 466.
        assert!(close(&total.values(), &[466.0], 1e-9));
        let scalar_loss = mul(&total, &constant(vec![], vec![1.0]).unwrap()).unwrap();
        let g = grad(&scalar_loss, &[a.clone(), b.clone()]).unwrap();
        // d(total)/da = b broadcast -> each row equals [10, 20, 30]; d/db = column sums of a = [5, 7, 9].
        assert!(close(&g[0].values(), &[10.0, 20.0, 30.0, 10.0, 20.0, 30.0], 1e-9));
        assert!(close(&g[1].values(), &[5.0, 7.0, 9.0], 1e-9));
    }

    #[test]
    fn matmul_gradients_match_finite_differences() {
        let a = param(vec![2, 3], vec![0.5, -1.0, 0.25, 1.5, 0.0, -0.75]).unwrap();
        let b = param(vec![3, 2], vec![1.0, 0.5, -0.5, 0.25, 0.75, -1.0]).unwrap();
        let y = matmul(&a, &b).unwrap();
        let w = constant(vec![2, 2], vec![1.0, -0.5, 0.25, 2.0]).unwrap();
        let prod = mul(&y, &w).unwrap();
        let loss = mul(&prod, &scalar(1.0)).unwrap();
        let g = grad(&loss, &[a.clone(), b.clone()]).unwrap();
        let eps = 1e-6;
        for (param_index, p) in [&a, &b].into_iter().enumerate() {
            let base = p.values();
            for i in 0..base.len() {
                let mut plus = base.clone();
                plus[i] += eps;
                let mut minus = base.clone();
                minus[i] -= eps;
                let eval = |vals: Vec<f64>| -> f64 {
                    let t = constant(p.shape.clone(), vals).unwrap();
                    let (y, w) = if param_index == 0 {
                        (matmul(&t, &b).unwrap(), w.clone())
                    } else {
                        (matmul(&a, &t).unwrap(), w.clone())
                    };
                    let prod = mul(&y, &w).unwrap();
                    prod.values().iter().sum()
                };
                let numeric = (eval(plus) - eval(minus)) / (2.0 * eps);
                assert!(
                    (numeric - g[param_index].values()[i]).abs() < 1e-5,
                    "param {param_index} index {i}: numeric {numeric} vs analytic {}",
                    g[param_index].values()[i]
                );
            }
        }
    }

    #[test]
    fn relu_softmax_cross_entropy_gradients_match_finite_differences() {
        let logits_data = vec![0.2, -0.4, 0.7, 0.1, 0.3, -0.2];
        let targets = constant(vec![2], vec![1.0, 2.0]).unwrap();
        let loss_of = |vals: Vec<f64>| -> f64 {
            let t = constant(vec![2, 3], vals).unwrap();
            cross_entropy(&t, &targets).unwrap().values()[0]
        };
        let logits = param(vec![2, 3], logits_data.clone()).unwrap();
        let loss = cross_entropy(&logits, &targets).unwrap();
        assert_eq!(loss.shape, Vec::<usize>::new());
        let g = grad(&loss, &[logits.clone()]).unwrap();
        let eps = 1e-6;
        for i in 0..logits_data.len() {
            let mut plus = logits_data.clone();
            plus[i] += eps;
            let mut minus = logits_data.clone();
            minus[i] -= eps;
            let numeric = (loss_of(plus) - loss_of(minus)) / (2.0 * eps);
            assert!((numeric - g[0].values()[i]).abs() < 1e-5, "index {i}");
        }

        // One-hot targets and relu/tanh chains.
        let x = param(vec![2, 2], vec![-1.0, 2.0, 0.5, -0.25]).unwrap();
        let w = param(vec![2, 3], vec![0.1, 0.2, -0.3, 0.4, -0.5, 0.6]).unwrap();
        let onehot = constant(vec![2, 3], vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        let h = relu(&add(&matmul(&x, &w).unwrap(), &constant(vec![3], vec![0.1, 0.0, -0.1]).unwrap()).unwrap()).unwrap();
        let l2 = matmul(&h, &constant(vec![3, 3], vec![0.3, -0.1, 0.2, 0.05, 0.4, -0.2, 0.1, 0.2, 0.3]).unwrap()).unwrap();
        let loss2 = cross_entropy(&l2, &onehot).unwrap();
        let grads = grad(&loss2, &[x.clone(), w.clone()]).unwrap();
        let base_w = w.values();
        for i in 0..base_w.len() {
            let mut plus = base_w.clone();
            plus[i] += eps;
            let mut minus = base_w.clone();
            minus[i] -= eps;
            let eval = |vals: Vec<f64>| -> f64 {
                let w = constant(vec![2, 3], vals).unwrap();
                let h = relu(&add(&matmul(&x, &w).unwrap(), &constant(vec![3], vec![0.1, 0.0, -0.1]).unwrap()).unwrap()).unwrap();
                let l2 = matmul(&h, &constant(vec![3, 3], vec![0.3, -0.1, 0.2, 0.05, 0.4, -0.2, 0.1, 0.2, 0.3]).unwrap()).unwrap();
                cross_entropy(&l2, &onehot).unwrap().values()[0]
            };
            let numeric = (eval(plus) - eval(minus)) / (2.0 * eps);
            assert!((numeric - grads[1].values()[i]).abs() < 1e-5, "w index {i}");
        }

        // tanh + softmax gradient spot check
        let t = param(vec![1, 3], vec![0.3, -0.2, 0.5]).unwrap();
        let th = tanh(&t).unwrap();
        let sm = softmax(&th).unwrap();
        let loss3 = cross_entropy(&sm, &constant(vec![1], vec![0.0]).unwrap()).unwrap();
        let g3 = grad(&loss3, &[t.clone()]).unwrap();
        let base = t.values();
        for i in 0..base.len() {
            let mut plus = base.clone();
            plus[i] += eps;
            let mut minus = base.clone();
            minus[i] -= eps;
            let eval = |vals: Vec<f64>| -> f64 {
                let t = constant(vec![1, 3], vals).unwrap();
                let sm = softmax(&tanh(&t).unwrap()).unwrap();
                cross_entropy(&sm, &constant(vec![1], vec![0.0]).unwrap()).unwrap().values()[0]
            };
            let numeric = (eval(plus) - eval(minus)) / (2.0 * eps);
            assert!((numeric - g3[0].values()[i]).abs() < 1e-5, "t index {i}");
        }
    }

    #[test]
    fn shapes_are_validated() {
        let a = constant(vec![2, 3], vec![0.0; 6]).unwrap();
        let b = constant(vec![4, 2], vec![0.0; 8]).unwrap();
        assert!(matmul(&a, &b).unwrap_err().contains("mismatch"));
        assert!(add(&constant(vec![2, 2], vec![0.0; 4]).unwrap(), &a).is_err());
        assert!(cross_entropy(&a, &constant(vec![2], vec![0.0, 5.0]).unwrap()).is_err());
        assert!(div(&a, &scalar(0.0)).is_err());
        assert_eq!(randperm(5, 1).len(), 5);
        assert_eq!(randperm(5, 1), randperm(5, 1));
        assert_ne!(randperm(5, 1), randperm(5, 2));
    }
}
