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

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

thread_local! {
    /// Set inside [`without_grad`]: ops skip building backward nodes and the data
    /// copies their backward closures would keep (used by generation/inference).
    static NO_GRAD: Cell<bool> = const { Cell::new(false) };
}

/// Whether operations currently record a gradient graph.
pub fn grad_enabled() -> bool {
    NO_GRAD.with(|flag| !flag.get())
}

/// Run `f` with gradient recording turned off; results have `requires_grad = false`
/// and no backward nodes. Nested calls are safe.
pub fn without_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NO_GRAD.with(|flag| flag.set(self.0));
        }
    }
    let previous = NO_GRAD.with(|flag| flag.replace(true));
    let _restore = Restore(previous);
    f()
}

pub type TensorRef = Rc<Tensor>;

struct Node {
    inputs: Vec<TensorRef>,
    backward: Box<dyn Fn(&[f64]) -> Vec<Vec<f64>>>,
}

/// Element storage. `F32` is used while `nn.f32()` mode is on: weights and
/// activations take half the memory and matrix products use the 8-wide AVX2
/// f32 kernel; scalar/elementwise ops still compute in `f64` and store back as f32.
pub enum Storage {
    F64(Vec<f64>),
    F32(Vec<f32>),
}

impl Storage {
    fn as_f64_vec(&self) -> Vec<f64> {
        match self {
            Storage::F64(v) => v.clone(),
            Storage::F32(v) => v.iter().map(|&x| x as f64).collect(),
        }
    }

    fn as_f32_vec(&self) -> Vec<f32> {
        match self {
            Storage::F32(v) => v.clone(),
            Storage::F64(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }
}

thread_local! {
    /// `nn.f32()` mode: new tensors store f32 and matrix products use the f32 kernel.
    static F32_MODE: Cell<bool> = const { Cell::new(false) };
}

/// Switch tensor creation between f32 storage (smaller, faster products) and the
/// default f64 storage. Existing tensors keep their own storage; values are
/// converted on read.
pub fn set_f32_mode(on: bool) {
    F32_MODE.with(|flag| flag.set(on));
}

pub fn f32_mode() -> bool {
    F32_MODE.with(|flag| flag.get())
}

pub struct Tensor {
    pub shape: Vec<usize>,
    data: Rc<RefCell<Storage>>,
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

    /// A snapshot of the flat data as f64 (f32 storage is widened).
    pub fn values(&self) -> Vec<f64> {
        self.data.borrow().as_f64_vec()
    }

    /// A snapshot of the flat data as f32 (f64 storage is narrowed).
    pub fn values_f32(&self) -> Vec<f32> {
        self.data.borrow().as_f32_vec()
    }

    /// Replace the data in place (same element count), keeping the storage type.
    /// Used by optimizers.
    pub fn set_values(&self, values: Vec<f64>) {
        debug_assert_eq!(values.len(), self.numel());
        let mut data = self.data.borrow_mut();
        match &mut *data {
            Storage::F64(v) => *v = values,
            Storage::F32(v) => *v = values.into_iter().map(|x| x as f32).collect(),
        }
    }

    pub fn same_values(&self, other: &Tensor) -> bool {
        self.shape == other.shape && self.values() == other.values()
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.values();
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
    let storage = if f32_mode() {
        Storage::F32(data.into_iter().map(|x| x as f32).collect())
    } else {
        Storage::F64(data)
    };
    Rc::new(Tensor {
        shape,
        data: Rc::new(RefCell::new(storage)),
        requires_grad,
        node,
    })
}

fn raw_f32(shape: Vec<usize>, data: Vec<f32>, requires_grad: bool, node: Option<Rc<Node>>) -> TensorRef {
    debug_assert_eq!(shape_size(&shape), data.len());
    let storage = if f32_mode() {
        Storage::F32(data)
    } else {
        Storage::F64(data.into_iter().map(|x| x as f64).collect())
    };
    Rc::new(Tensor {
        shape,
        data: Rc::new(RefCell::new(storage)),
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
    if inputs.is_empty() || !grad_enabled() {
        raw(shape, data, false, None)
    } else {
        let node = Rc::new(Node { inputs, backward });
        raw(shape, data, true, Some(node))
    }
}

/// Like [`make`], for a result already computed in f32.
fn make_f32(
    shape: Vec<usize>,
    data: Vec<f32>,
    inputs: Vec<TensorRef>,
    backward: Box<dyn Fn(&[f64]) -> Vec<Vec<f64>>>,
) -> TensorRef {
    if inputs.is_empty() || !grad_enabled() {
        raw_f32(shape, data, false, None)
    } else {
        let node = Rc::new(Node { inputs, backward });
        raw_f32(shape, data, true, Some(node))
    }
}

// ---------------------------------------------------------------- f32 fast paths

fn f32_to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

fn f64_to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn transpose_f32_into(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    const BLOCK: usize = 32;
    let mut ii = 0;
    while ii < rows {
        let i_end = (ii + BLOCK).min(rows);
        let mut jj = 0;
        while jj < cols {
            let j_end = (jj + BLOCK).min(cols);
            for i in ii..i_end {
                for j in jj..j_end {
                    unsafe {
                        *dst.get_unchecked_mut(j * rows + i) = *src.get_unchecked(i * cols + j);
                    }
                }
            }
            jj = j_end;
        }
        ii = i_end;
    }
}

fn matmul_f32_tensors(a: &TensorRef, b: &TensorRef, m: usize, k: usize, n: usize) -> TensorRef {
    let av = a.values_f32();
    let bv = b.values_f32();
    let mut data = vec![0.0f32; m * n];
    crate::gemm::matmul_f32(&av, m, k, &bv, n, &mut data);
    let a_req = a.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let av_for_b = if b_req { av } else { Vec::new() };
    let bv_for_a = if a_req { bv } else { Vec::new() };
    let backward = move |g64: &[f64]| {
        let g = f64_to_f32(g64);
        let mut out = Vec::new();
        if a_req {
            let mut bt = vec![0.0f32; n * k];
            transpose_f32_into(&bv_for_a, k, n, &mut bt);
            let mut ga = vec![0.0f32; m * k];
            crate::gemm::matmul_f32(&g, m, n, &bt, k, &mut ga);
            out.push(f32_to_f64(&ga));
        }
        if b_req {
            let mut at = vec![0.0f32; k * m];
            transpose_f32_into(&av_for_b, m, k, &mut at);
            let mut gb = vec![0.0f32; k * n];
            crate::gemm::matmul_f32(&at, k, m, &g, n, &mut gb);
            out.push(f32_to_f64(&gb));
        }
        out
    };
    make_f32(vec![m, n], data, inputs, Box::new(backward))
}

fn matmul_t_f32_tensors(a: &TensorRef, b: &TensorRef, m: usize, k: usize, n: usize) -> TensorRef {
    let av = a.values_f32();
    let bv = b.values_f32();
    let mut bt = vec![0.0f32; k * n];
    transpose_f32_into(&bv, n, k, &mut bt);
    let mut data = vec![0.0f32; m * n];
    crate::gemm::matmul_f32(&av, m, k, &bt, n, &mut data);
    let a_req = a.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let av_for_b = if b_req { av } else { Vec::new() };
    let bv_for_a = if a_req { bv } else { Vec::new() };
    let backward = move |g64: &[f64]| {
        let g = f64_to_f32(g64);
        let mut out = Vec::new();
        if a_req {
            let mut ga = vec![0.0f32; m * k];
            crate::gemm::matmul_f32(&g, m, n, &bv_for_a, k, &mut ga);
            out.push(f32_to_f64(&ga));
        }
        if b_req {
            let mut gt = vec![0.0f32; n * m];
            transpose_f32_into(&g, m, n, &mut gt);
            let mut gb = vec![0.0f32; n * k];
            crate::gemm::matmul_f32(&gt, n, m, &av_for_b, k, &mut gb);
            out.push(f32_to_f64(&gb));
        }
        out
    };
    make_f32(vec![m, n], data, inputs, Box::new(backward))
}

fn linear_f32_tensors(x: &TensorRef, w: &TensorRef, b: &TensorRef, m: usize, k: usize, n: usize) -> TensorRef {
    let xv = x.values_f32();
    let wv = w.values_f32();
    let bv = b.values();
    let mut wt = vec![0.0f32; k * n];
    transpose_f32_into(&wv, n, k, &mut wt);
    let mut data = vec![0.0f32; m * n];
    crate::gemm::matmul_f32(&xv, m, k, &wt, n, &mut data);
    for (idx, value) in data.iter_mut().enumerate() {
        *value += bv[idx % n] as f32;
    }
    let x_req = x.requires_grad && grad_enabled();
    let w_req = w.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if x_req {
        inputs.push(Rc::clone(x));
    }
    if w_req {
        inputs.push(Rc::clone(w));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let xv_for_w = if w_req { xv } else { Vec::new() };
    let wv_for_x = if x_req { wv } else { Vec::new() };
    let backward = move |g64: &[f64]| {
        let g = f64_to_f32(g64);
        let mut out = Vec::new();
        if x_req {
            let mut gx = vec![0.0f32; m * k];
            crate::gemm::matmul_f32(&g, m, n, &wv_for_x, k, &mut gx);
            out.push(f32_to_f64(&gx));
        }
        if w_req {
            let mut gt = vec![0.0f32; n * m];
            transpose_f32_into(&g, m, n, &mut gt);
            let mut gw = vec![0.0f32; n * k];
            crate::gemm::matmul_f32(&gt, n, m, &xv_for_w, k, &mut gw);
            out.push(f32_to_f64(&gw));
        }
        if b_req {
            let mut gb = vec![0.0f64; n];
            for row in g64.chunks(n) {
                for (acc, &v) in gb.iter_mut().zip(row) {
                    *acc += v;
                }
            }
            out.push(gb);
        }
        out
    };
    make_f32(vec![m, n], data, inputs, Box::new(backward))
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
    let a_req = a.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let a_vals = a.values();
    let b_vals = b.values();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    // Same shapes (the common case): no broadcast map, no per-element index math.
    if a.shape == b.shape {
        let data: Vec<f64> = a_vals.iter().zip(&b_vals).map(|(&x, &y)| f(x, y)).collect();
        let backward = move |g: &[f64]| {
            let mut out = Vec::new();
            if a_req {
                out.push(
                    g.iter()
                        .zip(&a_vals)
                        .zip(&b_vals)
                        .map(|((&gi, &x), &y)| df(gi, x, y).0)
                        .collect::<Vec<f64>>(),
                );
            }
            if b_req {
                out.push(
                    g.iter()
                        .zip(&a_vals)
                        .zip(&b_vals)
                        .map(|((&gi, &x), &y)| df(gi, x, y).1)
                        .collect::<Vec<f64>>(),
                );
            }
            out
        };
        return Ok(make(out_shape, data, inputs, Box::new(backward)));
    }
    let map_a = broadcast_map(&a.shape, &out_shape);
    let map_b = broadcast_map(&b.shape, &out_shape);
    let n = shape_size(&out_shape);
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let av = a_vals[offset_for(&out_shape, &map_a, i)];
        let bv = b_vals[offset_for(&out_shape, &map_b, i)];
        data.push(f(av, bv));
    }
    let a_numel = a.numel();
    let b_numel = b.numel();
    let shape_for_backward = out_shape.clone();
    let backward = move |g: &[f64]| {
        let mut ga = if a_req { vec![0.0; a_numel] } else { Vec::new() };
        let mut gb = if b_req { vec![0.0; b_numel] } else { Vec::new() };
        for i in 0..n {
            let ia = offset_for(&shape_for_backward, &map_a, i);
            let ib = offset_for(&shape_for_backward, &map_b, i);
            let (da, db) = df(g[i], a_vals[ia], b_vals[ib]);
            if a_req {
                ga[ia] += da;
            }
            if b_req {
                gb[ib] += db;
            }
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
    if f32_mode() {
        return Ok(matmul_f32_tensors(a, b, m, k, n));
    }
    let av = a.values();
    let bv = b.values();
    let mut data = vec![0.0; m * n];
    crate::gemm::matmul(&av, m, k, &bv, n, &mut data);
    let a_req = a.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let av_for_b = if b_req { av } else { Vec::new() };
    let bv_for_a = if a_req { bv } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if a_req {
            // dA = G @ Bᵀ  (m x k)
            let mut bt = vec![0.0; n * k];
            crate::gemm::transpose_into(&bv_for_a, k, n, &mut bt);
            let mut ga = vec![0.0; m * k];
            crate::gemm::matmul(g, m, n, &bt, k, &mut ga);
            out.push(ga);
        }
        if b_req {
            // dB = Aᵀ @ G  (k x n)
            let mut at = vec![0.0; k * m];
            crate::gemm::transpose_into(&av_for_b, m, k, &mut at);
            let mut gb = vec![0.0; k * n];
            crate::gemm::matmul(&at, k, m, g, n, &mut gb);
            out.push(gb);
        }
        out
    };
    Ok(make(vec![m, n], data, inputs, Box::new(backward)))
}

/// `a @ bᵀ` for 2D tensors: `a [m, k]` and `b [n, k]` give `[m, n]`. Avoids
/// materializing the transpose (and its backward node) in linear layers.
pub fn matmul_t(a: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    if a.rank() != 2 || b.rank() != 2 {
        return Err(format!(
            "matmul expects 2D tensors, got {} and {}",
            fmt_shape(&a.shape),
            fmt_shape(&b.shape)
        ));
    }
    let (m, k) = (a.shape[0], a.shape[1]);
    let (n, k2) = (b.shape[0], b.shape[1]);
    if k != k2 {
        return Err(format!(
            "matmul shape mismatch: {} and {} transposed",
            fmt_shape(&a.shape),
            fmt_shape(&b.shape)
        ));
    }
    if f32_mode() {
        return Ok(matmul_t_f32_tensors(a, b, m, k, n));
    }
    let av = a.values();
    let bv = b.values();
    let mut bt = vec![0.0; k * n];
    crate::gemm::transpose_into(&bv, n, k, &mut bt);
    let mut data = vec![0.0; m * n];
    crate::gemm::matmul(&av, m, k, &bt, n, &mut data);
    let a_req = a.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let av_for_b = if b_req { av } else { Vec::new() };
    let bv_for_a = if a_req { bv } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if a_req {
            // dA = G @ B  (m x k)
            let mut ga = vec![0.0; m * k];
            crate::gemm::matmul(g, m, n, &bv_for_a, k, &mut ga);
            out.push(ga);
        }
        if b_req {
            // dB = Gᵀ @ A  (n x k)
            let mut gt = vec![0.0; n * m];
            crate::gemm::transpose_into(g, m, n, &mut gt);
            let mut gb = vec![0.0; n * k];
            crate::gemm::matmul(&gt, n, m, &av_for_b, k, &mut gb);
            out.push(gb);
        }
        out
    };
    Ok(make(vec![m, n], data, inputs, Box::new(backward)))
}

/// Fused linear layer: `x @ wᵀ + b` for `x [m, k]`, `w [n, k]`, `b [n]`.
/// One graph node instead of matmul + broadcast-add, and one pass for the bias.
pub fn linear(x: &TensorRef, w: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    if x.rank() != 2 || w.rank() != 2 || b.rank() != 1 {
        return Err(format!(
            "linear expects x [batch, in], w [out, in] and b [out], got {}, {} and {}",
            fmt_shape(&x.shape),
            fmt_shape(&w.shape),
            fmt_shape(&b.shape)
        ));
    }
    let (m, k) = (x.shape[0], x.shape[1]);
    let (n, k2) = (w.shape[0], w.shape[1]);
    if k != k2 {
        return Err(format!(
            "linear shape mismatch: x {} and w {}",
            fmt_shape(&x.shape),
            fmt_shape(&w.shape)
        ));
    }
    if b.shape[0] != n {
        return Err(format!(
            "linear: bias {} does not match output width {n}",
            fmt_shape(&b.shape)
        ));
    }
    if f32_mode() {
        return Ok(linear_f32_tensors(x, w, b, m, k, n));
    }
    let xv = x.values();
    let wv = w.values();
    let bv = b.values();
    let mut wt = vec![0.0; k * n];
    crate::gemm::transpose_into(&wv, n, k, &mut wt);
    let mut data = vec![0.0; m * n];
    crate::gemm::matmul(&xv, m, k, &wt, n, &mut data);
    for row in data.chunks_mut(n) {
        for (d, &bias) in row.iter_mut().zip(&bv) {
            *d += bias;
        }
    }
    let x_req = x.requires_grad && grad_enabled();
    let w_req = w.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if x_req {
        inputs.push(Rc::clone(x));
    }
    if w_req {
        inputs.push(Rc::clone(w));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let xv_for_w = if w_req { xv } else { Vec::new() };
    let wv_for_x = if x_req { wv } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if x_req {
            // dX = G @ W  (m x k)
            let mut gx = vec![0.0; m * k];
            crate::gemm::matmul(g, m, n, &wv_for_x, k, &mut gx);
            out.push(gx);
        }
        if w_req {
            // dW = Gᵀ @ X  (n x k)
            let mut gt = vec![0.0; n * m];
            crate::gemm::transpose_into(g, m, n, &mut gt);
            let mut gw = vec![0.0; n * k];
            crate::gemm::matmul(&gt, n, m, &xv_for_w, k, &mut gw);
            out.push(gw);
        }
        if b_req {
            let mut gb = vec![0.0; n];
            for row in g.chunks(n) {
                for (acc, &v) in gb.iter_mut().zip(row) {
                    *acc += v;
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
    let y = if grad_enabled() { data.clone() } else { Vec::new() };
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
    let data = softmax_values(&av, cols, rows);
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
    // Same values as `softmax(logits)`, without building a throwaway graph node.
    let probs = softmax_values(&logits.values(), c, n);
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
    let inputs = if logits.requires_grad && grad_enabled() { vec![Rc::clone(logits)] } else { Vec::new() };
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
        // Reverse topological order: every consumer of this tensor has already run,
        // so its gradient is final and can be moved out.
        let Some(g) = grads.remove(&key) else { continue };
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

// ---------------------------------------------------------------- shapes and normalization

/// Memory layout is unchanged; only the shape changes.
pub fn reshape(a: &TensorRef, shape: Vec<usize>) -> Result<TensorRef, String> {
    let numel = a.numel();
    if shape_size(&shape) != numel {
        return Err(format!(
            "reshape: cannot reshape {} ({} values) into {}",
            fmt_shape(&a.shape),
            numel,
            fmt_shape(&shape)
        ));
    }
    // Flat order is unchanged, so the shape alone defines the view: share the buffer
    // (no copy) and keep a gradient node that passes the flat gradient through.
    let grad_on = a.requires_grad && grad_enabled();
    let node = if grad_on {
        Some(Rc::new(Node {
            inputs: vec![Rc::clone(a)],
            backward: Box::new(move |g: &[f64]| vec![g.to_vec()]),
        }))
    } else {
        None
    };
    Ok(Rc::new(Tensor {
        shape,
        data: Rc::clone(&a.data),
        requires_grad: grad_on,
        node,
    }))
}

/// Reorder the axes: `out.shape[i] == a.shape[order[i]]`.
pub fn permute(a: &TensorRef, order: &[usize]) -> Result<TensorRef, String> {
    let rank = a.rank();
    if order.len() != rank {
        return Err(format!(
            "permute: expected {rank} axes for {}, got {}",
            fmt_shape(&a.shape),
            order.len()
        ));
    }
    let mut seen = vec![false; rank];
    for &axis in order {
        if axis >= rank || seen[axis] {
            return Err(format!(
                "permute: {:?} is not a permutation of the {} axes of {}",
                order, rank, fmt_shape(&a.shape)
            ));
        }
        seen[axis] = true;
    }
    let out_shape: Vec<usize> = order.iter().map(|&axis| a.shape[axis]).collect();
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank).rev() {
        if i + 1 < rank {
            in_strides[i] = in_strides[i + 1] * a.shape[i + 1];
        }
    }
    let n = a.numel();
    let av = a.values();
    let mut data = vec![0.0; n];
    if n > 0 {
        for (linear, slot) in data.iter_mut().enumerate() {
            let mut rem = linear;
            let mut offset = 0;
            for i in (0..rank).rev() {
                let dim = out_shape[i];
                let coord = rem % dim;
                rem /= dim;
                offset += coord * in_strides[order[i]];
            }
            *slot = av[offset];
        }
    }
    let inputs = if a.requires_grad { vec![Rc::clone(a)] } else { Vec::new() };
    let order_b = order.to_vec();
    let out_shape_b = out_shape.clone();
    let backward = move |g: &[f64]| {
        let mut gin = vec![0.0; n];
        if n > 0 {
            for (linear, &value) in g.iter().enumerate() {
                let mut rem = linear;
                let mut offset = 0;
                for i in (0..rank).rev() {
                    let dim = out_shape_b[i];
                    let coord = rem % dim;
                    rem /= dim;
                    offset += coord * in_strides[order_b[i]];
                }
                gin[offset] = value;
            }
        }
        vec![gin]
    };
    Ok(make(out_shape, data, inputs, Box::new(backward)))
}

/// Swap the last two axes (2D transpose generalized to batched tensors).
pub fn swap_last(a: &TensorRef) -> Result<TensorRef, String> {
    let rank = a.rank();
    if rank < 2 {
        return Err(format!("swap_last expects a tensor of rank >= 2, got {}", fmt_shape(&a.shape)));
    }
    let mut order: Vec<usize> = (0..rank).collect();
    order.swap(rank - 2, rank - 1);
    permute(a, &order)
}

fn batched_matmul_f32_tensors(
    a: &TensorRef,
    b: &TensorRef,
    lead: Vec<usize>,
    m: usize,
    k: usize,
    n: usize,
) -> TensorRef {
    let batch = shape_size(&lead);
    let av = a.values_f32();
    let bv = b.values_f32();
    let mut data = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        let (ab, bb, cb) = (bi * m * k, bi * k * n, bi * m * n);
        crate::gemm::matmul_f32_serial(
            &av[ab..ab + m * k],
            m,
            k,
            &bv[bb..bb + k * n],
            n,
            &mut data[cb..cb + m * n],
        );
    }
    let a_req = a.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let av_b = if b_req { av } else { Vec::new() };
    let bv_b = if a_req { bv } else { Vec::new() };
    let backward = move |g64: &[f64]| {
        let g = f64_to_f32(g64);
        let mut out = Vec::new();
        if a_req {
            let mut bt = vec![0.0f32; n * k];
            let mut ga = vec![0.0f32; batch * m * k];
            for bi in 0..batch {
                let (gb, bb, ab) = (bi * m * n, bi * k * n, bi * m * k);
                transpose_f32_into(&bv_b[bb..bb + k * n], k, n, &mut bt);
                crate::gemm::matmul_f32_serial(
                    &g[gb..gb + m * n],
                    m,
                    n,
                    &bt,
                    k,
                    &mut ga[ab..ab + m * k],
                );
            }
            out.push(f32_to_f64(&ga));
        }
        if b_req {
            let mut at = vec![0.0f32; k * m];
            let mut gb = vec![0.0f32; batch * k * n];
            for bi in 0..batch {
                let (cg, ab, bb) = (bi * m * n, bi * m * k, bi * k * n);
                transpose_f32_into(&av_b[ab..ab + m * k], m, k, &mut at);
                crate::gemm::matmul_f32_serial(
                    &at,
                    k,
                    m,
                    &g[cg..cg + m * n],
                    n,
                    &mut gb[bb..bb + k * n],
                );
            }
            out.push(f32_to_f64(&gb));
        }
        out
    };
    let mut out_shape = lead;
    out_shape.push(m);
    out_shape.push(n);
    make_f32(out_shape, data, inputs, Box::new(backward))
}

/// Matrix multiply over the last two axes with shared leading batch dimensions:
/// `[..., M, K] @ [..., K, N] -> [..., M, N]`.
pub fn batched_matmul(a: &TensorRef, b: &TensorRef) -> Result<TensorRef, String> {
    if a.rank() < 3 || b.rank() < 3 || a.rank() != b.rank() {
        return Err(format!(
            "batched_matmul expects tensors of the same rank >= 3, got {} and {}",
            fmt_shape(&a.shape),
            fmt_shape(&b.shape)
        ));
    }
    let rank = a.rank();
    let lead = a.shape[..rank - 2].to_vec();
    if b.shape[..rank - 2] != lead[..] {
        return Err(format!(
            "batched_matmul: batch dimensions differ: {} and {}",
            fmt_shape(&a.shape),
            fmt_shape(&b.shape)
        ));
    }
    let (m, k) = (a.shape[rank - 2], a.shape[rank - 1]);
    let (k2, n) = (b.shape[rank - 2], b.shape[rank - 1]);
    if k != k2 {
        return Err(format!(
            "batched_matmul shape mismatch: {} and {}",
            fmt_shape(&a.shape),
            fmt_shape(&b.shape)
        ));
    }
    if f32_mode() {
        return Ok(batched_matmul_f32_tensors(a, b, lead, m, k, n));
    }
    let batch = shape_size(&lead);
    let av = a.values();
    let bv = b.values();
    let mut data = vec![0.0; batch * m * n];
    for bi in 0..batch {
        let (ab, bb, cb) = (bi * m * k, bi * k * n, bi * m * n);
        crate::gemm::matmul_serial(
            &av[ab..ab + m * k],
            m,
            k,
            &bv[bb..bb + k * n],
            n,
            &mut data[cb..cb + m * n],
        );
    }
    let a_req = a.requires_grad && grad_enabled();
    let b_req = b.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let av_b = if b_req { av } else { Vec::new() };
    let bv_b = if a_req { bv } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if a_req {
            // dA = G @ Bᵀ per batch element.
            let mut bt = vec![0.0; n * k];
            let mut ga = vec![0.0; batch * m * k];
            for bi in 0..batch {
                let (gb, bb, ab) = (bi * m * n, bi * k * n, bi * m * k);
                crate::gemm::transpose_into(&bv_b[bb..bb + k * n], k, n, &mut bt);
                crate::gemm::matmul_serial(
                    &g[gb..gb + m * n],
                    m,
                    n,
                    &bt,
                    k,
                    &mut ga[ab..ab + m * k],
                );
            }
            out.push(ga);
        }
        if b_req {
            // dB = Aᵀ @ G per batch element.
            let mut at = vec![0.0; k * m];
            let mut gb = vec![0.0; batch * k * n];
            for bi in 0..batch {
                let (cg, ab, bb) = (bi * m * n, bi * m * k, bi * k * n);
                crate::gemm::transpose_into(&av_b[ab..ab + m * k], m, k, &mut at);
                crate::gemm::matmul_serial(
                    &at,
                    k,
                    m,
                    &g[cg..cg + m * n],
                    n,
                    &mut gb[bb..bb + k * n],
                );
            }
            out.push(gb);
        }
        out
    };
    let mut out_shape = lead;
    out_shape.push(m);
    out_shape.push(n);
    Ok(make(out_shape, data, inputs, Box::new(backward)))
}

fn softmax_values(av: &[f64], cols: usize, rows: usize) -> Vec<f64> {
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
    data
}

/// Inverted dropout: zero each element with probability `rate` and scale the rest
/// by `1 / (1 - rate)`. Deterministic for a given `rng` state.
pub fn dropout(a: &TensorRef, rate: f64, rng: &mut Rng) -> Result<TensorRef, String> {
    if !(0.0..1.0).contains(&rate) {
        return Err(format!("dropout rate must be in [0, 1), got {rate}"));
    }
    let av = a.values();
    let keep_scale = 1.0 / (1.0 - rate);
    let mut scales = Vec::with_capacity(av.len());
    for _ in 0..av.len() {
        scales.push(if rng.next_f64() < rate { 0.0 } else { keep_scale });
    }
    let data: Vec<f64> = av.iter().zip(&scales).map(|(x, s)| x * s).collect();
    let inputs = if a.requires_grad { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        vec![g.iter().zip(&scales).map(|(gi, s)| gi * s).collect()]
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

/// Gaussian Error Linear Unit (tanh approximation), elementwise.
pub fn gelu(a: &TensorRef) -> Result<TensorRef, String> {
    const C: f64 = 0.797_884_560_802_865_4; // sqrt(2 / pi)
    let av = a.values();
    let data: Vec<f64> = av
        .iter()
        .map(|&x| 0.5 * x * (1.0 + (C * (x + 0.044_715 * x * x * x)).tanh()))
        .collect();
    let xv = if grad_enabled() { av } else { Vec::new() };
    let inputs = if a.requires_grad && grad_enabled() { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let ga: Vec<f64> = g
            .iter()
            .zip(&xv)
            .map(|(&gi, &x)| {
                let t = (C * (x + 0.044_715 * x * x * x)).tanh();
                let du = C * (1.0 + 3.0 * 0.044_715 * x * x);
                let dy = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du;
                gi * dy
            })
            .collect();
        vec![ga]
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

/// Layer normalization over the last axis: `gamma * (x - mean) / sqrt(var + eps) + beta`.
pub fn layer_norm(
    a: &TensorRef,
    gamma: &TensorRef,
    beta: &TensorRef,
    eps: f64,
) -> Result<TensorRef, String> {
    let Some(&cols) = a.shape.last() else {
        return Err("layer_norm expects a tensor with at least one dimension".to_owned());
    };
    if cols == 0 {
        return Err("layer_norm on an empty axis".to_owned());
    }
    if gamma.shape != vec![cols] || beta.shape != vec![cols] {
        return Err(format!(
            "layer_norm: gamma {} and beta {} must have shape [{cols}]",
            fmt_shape(&gamma.shape),
            fmt_shape(&beta.shape)
        ));
    }
    let av = a.values();
    let gv = gamma.values();
    let bv = beta.values();
    let rows = av.len() / cols;
    let mut data = vec![0.0; av.len()];
    let mut xhat = vec![0.0; av.len()];
    let mut invs = vec![1.0; rows];
    for r in 0..rows {
        let row = &av[r * cols..(r + 1) * cols];
        let mean = row.iter().sum::<f64>() / cols as f64;
        let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / cols as f64;
        let inv = 1.0 / (var + eps).sqrt();
        invs[r] = inv;
        for j in 0..cols {
            let h = (row[j] - mean) * inv;
            xhat[r * cols + j] = h;
            data[r * cols + j] = gv[j] * h + bv[j];
        }
    }
    let a_req = a.requires_grad && grad_enabled();
    let g_req = gamma.requires_grad && grad_enabled();
    let b_req = beta.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if g_req {
        inputs.push(Rc::clone(gamma));
    }
    if b_req {
        inputs.push(Rc::clone(beta));
    }
    let xhat_b = if a_req || g_req { xhat } else { Vec::new() };
    let gv_b = if a_req { gv } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if a_req {
            let mut ga = vec![0.0; av.len()];
            for r in 0..rows {
                let base = r * cols;
                let mut sum_dxhat = 0.0;
                let mut sum_dxhat_xhat = 0.0;
                for j in 0..cols {
                    let dxhat = g[base + j] * gv_b[j];
                    sum_dxhat += dxhat;
                    sum_dxhat_xhat += dxhat * xhat_b[base + j];
                }
                for j in 0..cols {
                    let dxhat = g[base + j] * gv_b[j];
                    ga[base + j] = (dxhat - (sum_dxhat + xhat_b[base + j] * sum_dxhat_xhat) / cols as f64)
                        * invs[r];
                }
            }
            out.push(ga);
        }
        if g_req {
            let mut gg = vec![0.0; cols];
            for r in 0..rows {
                for j in 0..cols {
                    gg[j] += g[r * cols + j] * xhat_b[r * cols + j];
                }
            }
            out.push(gg);
        }
        if b_req {
            let mut gb = vec![0.0; cols];
            for r in 0..rows {
                for j in 0..cols {
                    gb[j] += g[r * cols + j];
                }
            }
            out.push(gb);
        }
        out
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

/// Look up rows of `weight [vocab, dim]` by an integer-valued index tensor; the
/// output has the index shape followed by `dim`. Gradients scatter-add back to rows.
pub fn embedding(weight: &TensorRef, ids: &TensorRef) -> Result<TensorRef, String> {
    if weight.rank() != 2 {
        return Err(format!(
            "embedding: weights must be 2D [vocab, dim], got {}",
            fmt_shape(&weight.shape)
        ));
    }
    let (vocab, dim) = (weight.shape[0], weight.shape[1]);
    let iv = ids.values();
    let mut indices = Vec::with_capacity(iv.len());
    for (i, raw) in iv.iter().enumerate() {
        if raw.fract() != 0.0 || *raw < 0.0 || *raw >= vocab as f64 {
            return Err(format!(
                "embedding: index[{i}] = {raw} is not a token id in 0..{vocab}"
            ));
        }
        indices.push(*raw as usize);
    }
    let wv = weight.values();
    let mut data = Vec::with_capacity(indices.len() * dim);
    for &id in &indices {
        data.extend_from_slice(&wv[id * dim..(id + 1) * dim]);
    }
    let mut out_shape = ids.shape.clone();
    out_shape.push(dim);
    let inputs = if weight.requires_grad { vec![Rc::clone(weight)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut gw = vec![0.0; vocab * dim];
        for (i, &id) in indices.iter().enumerate() {
            for j in 0..dim {
                gw[id * dim + j] += g[i * dim + j];
            }
        }
        vec![gw]
    };
    Ok(make(out_shape, data, inputs, Box::new(backward)))
}

/// 2D convolution, NCHW layout, square or rectangular kernel, stride and zero padding.
/// `x [N, C, H, W]`, `w [O, C, KH, KW]`, `b [O]` -> `[N, O, OH, OW]`.
pub fn conv2d(
    x: &TensorRef,
    w: &TensorRef,
    b: &TensorRef,
    stride: usize,
    padding: usize,
) -> Result<TensorRef, String> {
    if x.rank() != 4 {
        return Err(format!(
            "conv2d: input must be 4D [batch, channels, height, width], got {}",
            fmt_shape(&x.shape)
        ));
    }
    if w.rank() != 4 {
        return Err(format!(
            "conv2d: weights must be 4D [out_channels, in_channels, kh, kw], got {}",
            fmt_shape(&w.shape)
        ));
    }
    if b.rank() != 1 {
        return Err(format!("conv2d: bias must be 1D [out_channels], got {}", fmt_shape(&b.shape)));
    }
    if stride == 0 {
        return Err("conv2d: stride must be at least 1".to_owned());
    }
    let (n, c, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (o, wc, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    if wc != c {
        return Err(format!(
            "conv2d: weights expect {wc} input channels but input has {c}"
        ));
    }
    if b.shape[0] != o {
        return Err(format!(
            "conv2d: bias has {} entries but weights have {o} output channels",
            b.shape[0]
        ));
    }
    if kh == 0 || kw == 0 {
        return Err("conv2d: kernel must not be empty".to_owned());
    }
    let padded_h = h + 2 * padding;
    let padded_w = wd + 2 * padding;
    if padded_h < kh || padded_w < kw {
        return Err(format!(
            "conv2d: kernel {kh}x{kw} is larger than the padded input {padded_h}x{padded_w}"
        ));
    }
    let oh = (padded_h - kh) / stride + 1;
    let ow = (padded_w - kw) / stride + 1;
    let xv = x.values();
    let wv = w.values();
    let bv = b.values();
    let mut data = vec![0.0; n * o * oh * ow];
    for ni in 0..n {
        for oi in 0..o {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = bv[oi];
                    for ci in 0..c {
                        for ky in 0..kh {
                            let iy = (oy * stride + ky) as isize - padding as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = (ox * stride + kx) as isize - padding as isize;
                                if ix < 0 || ix >= wd as isize {
                                    continue;
                                }
                                let xi = ((ni * c + ci) * h + iy as usize) * wd + ix as usize;
                                let wi = ((oi * c + ci) * kh + ky) * kw + kx;
                                sum += xv[xi] * wv[wi];
                            }
                        }
                    }
                    data[((ni * o + oi) * oh + oy) * ow + ox] = sum;
                }
            }
        }
    }
    let x_req = x.requires_grad;
    let w_req = w.requires_grad;
    let b_req = b.requires_grad;
    let mut inputs = Vec::new();
    if x_req {
        inputs.push(Rc::clone(x));
    }
    if w_req {
        inputs.push(Rc::clone(w));
    }
    if b_req {
        inputs.push(Rc::clone(b));
    }
    let backward = move |g: &[f64]| {
        let mut gx = if x_req { vec![0.0; xv.len()] } else { Vec::new() };
        let mut gw = if w_req { vec![0.0; wv.len()] } else { Vec::new() };
        let mut gb = if b_req { vec![0.0; o] } else { Vec::new() };
        for ni in 0..n {
            for oi in 0..o {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let gv = g[((ni * o + oi) * oh + oy) * ow + ox];
                        if gv == 0.0 {
                            continue;
                        }
                        if b_req {
                            gb[oi] += gv;
                        }
                        for ci in 0..c {
                            for ky in 0..kh {
                                let iy = (oy * stride + ky) as isize - padding as isize;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                for kx in 0..kw {
                                    let ix = (ox * stride + kx) as isize - padding as isize;
                                    if ix < 0 || ix >= wd as isize {
                                        continue;
                                    }
                                    let xi = ((ni * c + ci) * h + iy as usize) * wd + ix as usize;
                                    let wi = ((oi * c + ci) * kh + ky) * kw + kx;
                                    if w_req {
                                        gw[wi] += gv * xv[xi];
                                    }
                                    if x_req {
                                        gx[xi] += gv * wv[wi];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut out = Vec::new();
        if x_req {
            out.push(gx);
        }
        if w_req {
            out.push(gw);
        }
        if b_req {
            out.push(gb);
        }
        out
    };
    Ok(make(vec![n, o, oh, ow], data, inputs, Box::new(backward)))
}

/// Add learned position embeddings `weight [max_len, dim]` to `x [batch, seq, dim]`.
/// Gradients flow to both `x` and the (shared across batch) position table.
pub fn add_position(x: &TensorRef, weight: &TensorRef) -> Result<TensorRef, String> {
    if x.rank() != 3 {
        return Err(format!(
            "pos_embed expects input [batch, seq, dim], got {}",
            fmt_shape(&x.shape)
        ));
    }
    if weight.rank() != 2 {
        return Err(format!(
            "pos_embed weights must be 2D [max_len, dim], got {}",
            fmt_shape(&weight.shape)
        ));
    }
    let (b, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    let (max_len, wd) = (weight.shape[0], weight.shape[1]);
    if wd != d {
        return Err(format!(
            "pos_embed: input dim {d} does not match position table dim {wd}"
        ));
    }
    if t > max_len {
        return Err(format!(
            "pos_embed: sequence length {t} exceeds max_len {max_len}"
        ));
    }
    let xv = x.values();
    let wv = weight.values();
    let mut data = vec![0.0; b * t * d];
    for bi in 0..b {
        for ti in 0..t {
            for di in 0..d {
                let idx = (bi * t + ti) * d + di;
                data[idx] = xv[idx] + wv[ti * d + di];
            }
        }
    }
    let x_req = x.requires_grad;
    let w_req = weight.requires_grad;
    let mut inputs = Vec::new();
    if x_req {
        inputs.push(Rc::clone(x));
    }
    if w_req {
        inputs.push(Rc::clone(weight));
    }
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if x_req {
            out.push(g.to_vec());
        }
        if w_req {
            let mut gw = vec![0.0; max_len * d];
            for bi in 0..b {
                for ti in 0..t {
                    for di in 0..d {
                        gw[ti * d + di] += g[(bi * t + ti) * d + di];
                    }
                }
            }
            out.push(gw);
        }
        out
    };
    Ok(make(x.shape.clone(), data, inputs, Box::new(backward)))
}

// ---------------------------------------------------------------- ops for custom architectures

fn norm_axis(axis: i64, rank: usize, what: &str) -> Result<usize, String> {
    let a = if axis < 0 { axis + rank as i64 } else { axis };
    if a < 0 || a >= rank as i64 {
        return Err(format!("{what}: axis {axis} is out of range for a rank-{rank} tensor"));
    }
    Ok(a as usize)
}

/// Slice `a` along `axis` between character-style indices `start..end`
/// (negative indices count from the end; out-of-range bounds are clamped).
pub fn slice_axis(a: &TensorRef, axis: i64, start: i64, end: i64) -> Result<TensorRef, String> {
    let rank = a.rank();
    if rank == 0 {
        return Err("slice: cannot slice a scalar tensor".to_string());
    }
    let ax = norm_axis(axis, rank, "slice")?;
    let dim = a.shape[ax] as i64;
    let clamp = |v: i64| {
        let v = if v < 0 { v + dim } else { v };
        v.clamp(0, dim)
    };
    let s = clamp(start);
    let e = clamp(end).max(s);
    let (s, e) = (s as usize, e as usize);
    let len = e - s;
    let outer: usize = a.shape[..ax].iter().product();
    let inner: usize = a.shape[ax + 1..].iter().product();
    let mut out_shape = a.shape.clone();
    out_shape[ax] = len;
    let av = a.values();
    let mut data = vec![0.0; outer * len * inner];
    for o in 0..outer {
        let src_base = (o * a.shape[ax] + s) * inner;
        let dst_base = o * len * inner;
        data[dst_base..dst_base + len * inner].copy_from_slice(&av[src_base..src_base + len * inner]);
    }
    let inputs = if a.requires_grad && grad_enabled() { vec![Rc::clone(a)] } else { Vec::new() };
    let full_dim = a.shape[ax];
    let backward = move |g: &[f64]| {
        let mut ga = vec![0.0; outer * full_dim * inner];
        for o in 0..outer {
            let g_base = o * len * inner;
            let a_base = (o * full_dim + s) * inner;
            ga[a_base..a_base + len * inner].copy_from_slice(&g[g_base..g_base + len * inner]);
        }
        vec![ga]
    };
    Ok(make(out_shape, data, inputs, Box::new(backward)))
}

/// Concatenate tensors along `axis` (all other dimensions must match).
pub fn concat(parts: &[TensorRef], axis: i64) -> Result<TensorRef, String> {
    let Some(first) = parts.first() else {
        return Err("concat: needs at least one tensor".to_string());
    };
    let rank = first.rank();
    if rank == 0 {
        return Err("concat: cannot concatenate scalar tensors".to_string());
    }
    let ax = norm_axis(axis, rank, "concat")?;
    let mut out_shape = first.shape.clone();
    let mut total_axis = 0usize;
    for p in parts {
        if p.shape.len() != rank {
            return Err("concat: all tensors must have the same rank".to_string());
        }
        for d in 0..rank {
            if d != ax && p.shape[d] != first.shape[d] {
                return Err(format!(
                    "concat: shape mismatch at axis {d} ({} vs {})",
                    first.shape[d], p.shape[d]
                ));
            }
        }
        total_axis += p.shape[ax];
    }
    out_shape[ax] = total_axis;
    let outer: usize = first.shape[..ax].iter().product();
    let inner: usize = first.shape[ax + 1..].iter().product();
    let dims: Vec<usize> = parts.iter().map(|p| p.shape[ax]).collect();
    let vals: Vec<Vec<f64>> = parts.iter().map(|p| p.values()).collect();
    let mut data = vec![0.0; outer * total_axis * inner];
    for o in 0..outer {
        let mut col = 0usize;
        let dst_row = o * total_axis * inner;
        for (pi, _) in parts.iter().enumerate() {
            let d = dims[pi];
            let src_base = o * d * inner;
            let dst_base = dst_row + col * inner;
            data[dst_base..dst_base + d * inner].copy_from_slice(&vals[pi][src_base..src_base + d * inner]);
            col += d;
        }
    }
    let req: Vec<bool> = parts.iter().map(|p| p.requires_grad && grad_enabled()).collect();
    let mut inputs = Vec::new();
    for (p, r) in parts.iter().zip(&req) {
        if *r {
            inputs.push(Rc::clone(p));
        }
    }
    let dims_b = dims;
    let shapes: Vec<Vec<usize>> = parts.iter().map(|p| p.shape.clone()).collect();
    let backward = move |g: &[f64]| {
        let mut outs = Vec::new();
        for pi in 0..req.len() {
            if !req[pi] {
                continue;
            }
            let d = dims_b[pi];
            let total_elems: usize = shapes[pi].iter().product();
            let mut ga = vec![0.0; total_elems];
            let col: usize = dims_b[..pi].iter().sum();
            for o in 0..outer {
                let src_base = o * total_axis * inner + col * inner;
                let dst_base = o * d * inner;
                ga[dst_base..dst_base + d * inner].copy_from_slice(&g[src_base..src_base + d * inner]);
            }
            outs.push(ga);
        }
        outs
    };
    Ok(make(out_shape, data, inputs, Box::new(backward)))
}

/// Mean over one axis with `keepdims` semantics (the reduced axis stays as size 1,
/// so the result broadcasts against the input).
pub fn mean_axis(a: &TensorRef, axis: i64) -> Result<TensorRef, String> {
    let rank = a.rank();
    if rank == 0 {
        return Err("mean: a scalar tensor has no axis".to_string());
    }
    let ax = norm_axis(axis, rank, "mean")?;
    let n = a.shape[ax];
    if n == 0 {
        return Err("mean over an empty axis".to_string());
    }
    let outer: usize = a.shape[..ax].iter().product();
    let inner: usize = a.shape[ax + 1..].iter().product();
    let mut out_shape = a.shape.clone();
    out_shape[ax] = 1;
    let av = a.values();
    let mut data = vec![0.0; outer * inner];
    for o in 0..outer {
        for k in 0..n {
            let base = (o * n + k) * inner;
            for i in 0..inner {
                data[o * inner + i] += av[base + i];
            }
        }
    }
    for v in &mut data {
        *v /= n as f64;
    }
    let inputs = if a.requires_grad && grad_enabled() { vec![Rc::clone(a)] } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut ga = vec![0.0; outer * n * inner];
        let share = 1.0 / n as f64;
        for o in 0..outer {
            for k in 0..n {
                let base = (o * n + k) * inner;
                for i in 0..inner {
                    ga[base + i] = g[o * inner + i] * share;
                }
            }
        }
        vec![ga]
    };
    Ok(make(out_shape, data, inputs, Box::new(backward)))
}

fn unary_map(
    a: &TensorRef,
    f: impl Fn(f64) -> f64 + 'static,
    df: impl Fn(f64, f64) -> f64 + 'static,
) -> Result<TensorRef, String> {
    let av = a.values();
    let data: Vec<f64> = av.iter().map(|&x| f(x)).collect();
    let grad_on = a.requires_grad && grad_enabled();
    let inputs = if grad_on { vec![Rc::clone(a)] } else { Vec::new() };
    let y = if grad_on { data.clone() } else { Vec::new() };
    let backward = move |g: &[f64]| {
        vec![g
            .iter()
            .zip(&av)
            .zip(&y)
            .map(|((&gi, &x), &out)| gi * df(x, out))
            .collect()]
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

/// Elementwise logistic sigmoid.
pub fn sigmoid(a: &TensorRef) -> Result<TensorRef, String> {
    unary_map(
        a,
        |x| 1.0 / (1.0 + (-x).exp()),
        |_x, y| y * (1.0 - y),
    )
}

/// Elementwise square root (negative inputs are an error).
pub fn sqrt(a: &TensorRef) -> Result<TensorRef, String> {
    if a.values().iter().any(|&x| x < 0.0) {
        return Err("sqrt: negative value in tensor".to_string());
    }
    unary_map(a, |x| x.sqrt(), |_x, y| if y == 0.0 { 0.0 } else { 0.5 / y })
}

// ---------------------------------------------------------------- fused layers

/// Fused RMSNorm over the last axis: `y = x / sqrt(mean(x^2) + eps) * weight`,
/// with Vesper/MicroForge's analytical VJP (one graph node, no intermediate tensors).
pub fn rms_norm(a: &TensorRef, weight: &TensorRef, eps: f64) -> Result<TensorRef, String> {
    let Some(&cols) = a.shape.last() else {
        return Err("rms_norm expects a tensor with at least one dimension".to_owned());
    };
    if cols == 0 {
        return Err("rms_norm on an empty axis".to_owned());
    }
    if weight.shape != vec![cols] {
        return Err(format!(
            "rms_norm: weight {} must have shape [{cols}]",
            fmt_shape(&weight.shape)
        ));
    }
    let av = a.values();
    let wv = weight.values();
    let rows = av.len() / cols;
    let a_req = a.requires_grad && grad_enabled();
    let w_req = weight.requires_grad && grad_enabled();
    let need = a_req || w_req;
    let mut data = vec![0.0; av.len()];
    let mut xhat = if need { vec![0.0; av.len()] } else { Vec::new() };
    let mut invs = if need { vec![0.0; rows] } else { Vec::new() };
    for r in 0..rows {
        let base = r * cols;
        let row = &av[base..base + cols];
        let ms = row.iter().map(|x| x * x).sum::<f64>() / cols as f64;
        let inv = 1.0 / (ms + eps).sqrt();
        if need {
            invs[r] = inv;
        }
        for j in 0..cols {
            let h = row[j] * inv;
            if need {
                xhat[base + j] = h;
            }
            data[base + j] = h * wv[j];
        }
    }
    let mut inputs = Vec::new();
    if a_req {
        inputs.push(Rc::clone(a));
    }
    if w_req {
        inputs.push(Rc::clone(weight));
    }
    let wv_b = if a_req { wv } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if a_req {
            let mut ga = vec![0.0; av.len()];
            for r in 0..rows {
                let base = r * cols;
                let mut proj = 0.0;
                for j in 0..cols {
                    proj += g[base + j] * wv_b[j] * xhat[base + j];
                }
                proj /= cols as f64;
                let inv = invs[r];
                for j in 0..cols {
                    let u = g[base + j] * wv_b[j];
                    ga[base + j] = inv * (u - xhat[base + j] * proj);
                }
            }
            out.push(ga);
        }
        if w_req {
            let mut gw = vec![0.0; cols];
            for r in 0..rows {
                let base = r * cols;
                for j in 0..cols {
                    gw[j] += g[base + j] * xhat[base + j];
                }
            }
            out.push(gw);
        }
        out
    };
    Ok(make(a.shape.clone(), data, inputs, Box::new(backward)))
}

/// Fused RoPE on the last axis: halves `[x1, x2]` are rotated by `cos`/`sin`
/// (each broadcastable to `x[..., :D/2]`, e.g. shape `[1, 1, T, D/2]`):
/// `[x1*cos - x2*sin, x1*sin + x2*cos]`. `cos`/`sin` are constants.
pub fn apply_rope(x: &TensorRef, cos: &TensorRef, sin: &TensorRef) -> Result<TensorRef, String> {
    let Some(&d) = x.shape.last() else {
        return Err("rope expects a tensor with at least one dimension".to_owned());
    };
    if d == 0 || d % 2 != 0 {
        return Err(format!("rope: last dimension must be positive and even, got {d}"));
    }
    if cos.shape != sin.shape {
        return Err(format!(
            "rope: cos {} and sin {} must have the same shape",
            fmt_shape(&cos.shape),
            fmt_shape(&sin.shape)
        ));
    }
    if cos.requires_grad || sin.requires_grad {
        return Err("rope: cos/sin tables must be constants".to_owned());
    }
    let half = d / 2;
    let mut full_shape = x.shape[..x.rank() - 1].to_vec();
    full_shape.push(half);
    let full = shape_size(&full_shape);
    let checked = broadcast_shape(&cos.shape, &full_shape)?;
    if checked != full_shape {
        return Err(format!(
            "rope: cos {} does not broadcast to {}",
            fmt_shape(&cos.shape),
            fmt_shape(&full_shape)
        ));
    }
    let map_c = broadcast_map(&cos.shape, &full_shape);
    let cv = cos.values();
    let sv = sin.values();
    let xv = x.values();
    let x_req = x.requires_grad && grad_enabled();
    let rows = xv.len() / d;
    let _ = full;
    let mut data = vec![0.0; xv.len()];
    for r in 0..rows {
        let base = r * d;
        for k in 0..half {
            let co = offset_for(&full_shape, &map_c, r * half + k);
            let (c, sn) = (cv[co], sv[co]);
            let x1 = xv[base + k];
            let x2 = xv[base + half + k];
            data[base + k] = x1 * c - x2 * sn;
            data[base + half + k] = x1 * sn + x2 * c;
        }
    }
    let inputs = if x_req { vec![Rc::clone(x)] } else { Vec::new() };
    // The inverse rotation is the transposed rotation.
    let backward = move |g: &[f64]| {
        let mut gx = vec![0.0; g.len()];
        for r in 0..rows {
            let base = r * d;
            for k in 0..half {
                let co = offset_for(&full_shape, &map_c, r * half + k);
                let (c, sn) = (cv[co], sv[co]);
                let g1 = g[base + k];
                let g2 = g[base + half + k];
                gx[base + k] = g1 * c + g2 * sn;
                gx[base + half + k] = -g1 * sn + g2 * c;
            }
        }
        vec![gx]
    };
    Ok(make(x.shape.clone(), data, inputs, Box::new(backward)))
}

/// Fused SwiGLU MLP: `W_down(SiLU(x @ W_gateᵀ) * (x @ W_upᵀ))` for `x [..., D]`,
/// `w_gate`/`w_up` `[H, D]`, `w_down` `[D, H]`; output keeps the shape of `x`.
/// Forward and backward run as GEMMs with a single graph node.
pub fn swiglu(
    x: &TensorRef,
    w_gate: &TensorRef,
    w_up: &TensorRef,
    w_down: &TensorRef,
) -> Result<TensorRef, String> {
    if x.rank() < 2 {
        return Err(format!("swiglu: input must have rank >= 2, got {}", fmt_shape(&x.shape)));
    }
    if w_gate.rank() != 2 || w_up.rank() != 2 || w_down.rank() != 2 {
        return Err(format!(
            "swiglu: weights must be 2D, got {}, {}, {}",
            fmt_shape(&w_gate.shape),
            fmt_shape(&w_up.shape),
            fmt_shape(&w_down.shape)
        ));
    }
    let d = *x.shape.last().unwrap();
    let n: usize = x.shape[..x.rank() - 1].iter().product();
    let h = w_gate.shape[0];
    if h == 0 || w_gate.shape[1] != d {
        return Err(format!(
            "swiglu: w_gate {} does not match input width {d}",
            fmt_shape(&w_gate.shape)
        ));
    }
    if w_up.shape != w_gate.shape {
        return Err(format!(
            "swiglu: w_up {} must match w_gate {}",
            fmt_shape(&w_up.shape),
            fmt_shape(&w_gate.shape)
        ));
    }
    if w_down.shape != vec![d, h] {
        return Err(format!(
            "swiglu: w_down {} must have shape [{d}, {h}]",
            fmt_shape(&w_down.shape)
        ));
    }
    let xv = x.values();
    let wg = w_gate.values();
    let wu = w_up.values();
    let wdv = w_down.values();
    let mut gt = vec![0.0; d * h];
    crate::gemm::transpose_into(&wg, h, d, &mut gt);
    let mut ut = vec![0.0; d * h];
    crate::gemm::transpose_into(&wu, h, d, &mut ut);
    let mut wt = vec![0.0; h * d];
    crate::gemm::transpose_into(&wdv, d, h, &mut wt);
    let mut gate = vec![0.0; n * h];
    crate::gemm::matmul(&xv, n, d, &gt, h, &mut gate);
    let mut up = vec![0.0; n * h];
    crate::gemm::matmul(&xv, n, d, &ut, h, &mut up);
    let mut sil = vec![0.0; n * h];
    let mut hmat = vec![0.0; n * h];
    for i in 0..n * h {
        let sig = 1.0 / (1.0 + (-gate[i]).exp());
        sil[i] = gate[i] * sig;
        hmat[i] = sil[i] * up[i];
    }
    let mut data = vec![0.0; n * d];
    crate::gemm::matmul(&hmat, n, h, &wt, d, &mut data);
    let x_req = x.requires_grad && grad_enabled();
    let g_req = w_gate.requires_grad && grad_enabled();
    let u_req = w_up.requires_grad && grad_enabled();
    let d_req = w_down.requires_grad && grad_enabled();
    let mut inputs = Vec::new();
    if x_req {
        inputs.push(Rc::clone(x));
    }
    if g_req {
        inputs.push(Rc::clone(w_gate));
    }
    if u_req {
        inputs.push(Rc::clone(w_up));
    }
    if d_req {
        inputs.push(Rc::clone(w_down));
    }
    let any_act = x_req || g_req || u_req;
    let xv_b = if g_req || u_req { xv } else { Vec::new() };
    let wg_b = if x_req { wg } else { Vec::new() };
    let wu_b = if x_req { wu } else { Vec::new() };
    let wd_b = if any_act { wdv } else { Vec::new() };
    let hmat_b = if d_req { hmat } else { Vec::new() };
    let backward = move |g: &[f64]| {
        let mut out = Vec::new();
        if any_act {
            let mut dh = vec![0.0; n * h];
            crate::gemm::matmul(g, n, d, &wd_b, h, &mut dh);
            let mut da = vec![0.0; n * h];
            let mut du = vec![0.0; n * h];
            for i in 0..n * h {
                let sig = 1.0 / (1.0 + (-gate[i]).exp());
                let dsilu = sig * (1.0 + gate[i] * (1.0 - sig));
                da[i] = dh[i] * up[i] * dsilu;
                du[i] = dh[i] * sil[i];
            }
            if x_req {
                let mut gx = vec![0.0; n * d];
                let mut tmp = vec![0.0; n * d];
                crate::gemm::matmul(&da, n, h, &wg_b, d, &mut gx);
                crate::gemm::matmul(&du, n, h, &wu_b, d, &mut tmp);
                for (a, b) in gx.iter_mut().zip(&tmp) {
                    *a += *b;
                }
                out.push(gx);
            }
            if g_req {
                let mut at = vec![0.0; h * n];
                crate::gemm::transpose_into(&da, n, h, &mut at);
                let mut dwg = vec![0.0; h * d];
                crate::gemm::matmul(&at, h, n, &xv_b, d, &mut dwg);
                out.push(dwg);
            }
            if u_req {
                let mut ut = vec![0.0; h * n];
                crate::gemm::transpose_into(&du, n, h, &mut ut);
                let mut dwu = vec![0.0; h * d];
                crate::gemm::matmul(&ut, h, n, &xv_b, d, &mut dwu);
                out.push(dwu);
            }
        }
        if d_req {
            let mut gt = vec![0.0; d * n];
            crate::gemm::transpose_into(g, n, d, &mut gt);
            let mut dwd = vec![0.0; d * h];
            crate::gemm::matmul(&gt, d, n, &hmat_b, h, &mut dwd);
            out.push(dwd);
        }
        out
    };
    Ok(make(x.shape.clone(), data, inputs, Box::new(backward)))
}

// ---------------------------------------------------------------- in-place optimizer steps

/// `p -= lr * g` in place, keeping the parameter's storage type.
pub fn sgd_in_place(p: &TensorRef, g: &TensorRef, lr: f64) -> Result<(), String> {
    if p.shape != g.shape {
        return Err(format!(
            "sgd: gradient shape {} does not match parameter shape {}",
            fmt_shape(&g.shape),
            fmt_shape(&p.shape)
        ));
    }
    let p_is_f32 = matches!(&*p.data.borrow(), Storage::F32(_));
    let g_is_f32 = matches!(&*g.data.borrow(), Storage::F32(_));
    if !p_is_f32 && !g_is_f32 {
        let mut pd = p.data.borrow_mut();
        let gd = g.data.borrow();
        if let (Storage::F64(pv), Storage::F64(gv)) = (&mut *pd, &*gd) {
            for (pv, gv) in pv.iter_mut().zip(gv) {
                *pv -= lr * gv;
            }
            return Ok(());
        }
    }
    if p_is_f32 && g_is_f32 {
        let mut pd = p.data.borrow_mut();
        let gd = g.data.borrow();
        if let (Storage::F32(pv), Storage::F32(gv)) = (&mut *pd, &*gd) {
            let lrf = lr as f32;
            for (pv, gv) in pv.iter_mut().zip(gv) {
                *pv -= lrf * gv;
            }
            return Ok(());
        }
    }
    let gv = g.values();
    let pv = p.values();
    let new: Vec<f64> = pv.iter().zip(&gv).map(|(p, g)| p - lr * g).collect();
    p.set_values(new);
    Ok(())
}

/// In-place AdamW step (decoupled weight decay on all parameters, matching
/// `nn.step`): updates `p`, `m`, `v` without allocating new vectors.
#[allow(clippy::too_many_arguments)]
pub fn adamw_in_place(
    p: &TensorRef,
    g: &TensorRef,
    m: &TensorRef,
    v: &TensorRef,
    lr: f64,
    weight_decay: f64,
    beta1: f64,
    beta2: f64,
    step: i64,
    eps: f64,
) -> Result<(), String> {
    if p.shape != g.shape {
        return Err(format!(
            "adamw: gradient shape {} does not match parameter shape {}",
            fmt_shape(&g.shape),
            fmt_shape(&p.shape)
        ));
    }
    let bias1 = 1.0 - beta1.powi(step as i32);
    let bias2 = 1.0 - beta2.powi(step as i32);
    let kind_f32 = |t: &TensorRef| matches!(&*t.data.borrow(), Storage::F32(_));
    let (p32, g32, m32, v32) = (kind_f32(p), kind_f32(g), kind_f32(m), kind_f32(v));
    if !p32 && !g32 && !m32 && !v32 {
        let mut pd = p.data.borrow_mut();
        let gd = g.data.borrow();
        let mut md = m.data.borrow_mut();
        let mut vd = v.data.borrow_mut();
        if let (Storage::F64(pv), Storage::F64(gv), Storage::F64(mv), Storage::F64(vv)) =
            (&mut *pd, &*gd, &mut *md, &mut *vd)
        {
            for i in 0..pv.len() {
                let gi = gv[i];
                let mj = beta1 * mv[i] + (1.0 - beta1) * gi;
                let vj = beta2 * vv[i] + (1.0 - beta2) * gi * gi;
                let m_hat = mj / bias1;
                let v_hat = vj / bias2;
                let decayed = pv[i] * (1.0 - lr * weight_decay);
                pv[i] = decayed - lr * m_hat / (v_hat.sqrt() + eps);
                mv[i] = mj;
                vv[i] = vj;
            }
            return Ok(());
        }
    }
    if p32 && g32 && m32 && v32 {
        let mut pd = p.data.borrow_mut();
        let gd = g.data.borrow();
        let mut md = m.data.borrow_mut();
        let mut vd = v.data.borrow_mut();
        if let (Storage::F32(pv), Storage::F32(gv), Storage::F32(mv), Storage::F32(vv)) =
            (&mut *pd, &*gd, &mut *md, &mut *vd)
        {
            for i in 0..pv.len() {
                let gi = gv[i] as f64;
                let mj = beta1 * mv[i] as f64 + (1.0 - beta1) * gi;
                let vj = beta2 * vv[i] as f64 + (1.0 - beta2) * gi * gi;
                let m_hat = mj / bias1;
                let v_hat = vj / bias2;
                let decayed = pv[i] as f64 * (1.0 - lr * weight_decay);
                pv[i] = (decayed - lr * m_hat / (v_hat.sqrt() + eps)) as f32;
                mv[i] = mj as f32;
                vv[i] = vj as f32;
            }
            return Ok(());
        }
    }
    // Mixed storage fallback.
    let pv = p.values();
    let gv = g.values();
    let mv = m.values();
    let vv = v.values();
    let mut new_p = Vec::with_capacity(pv.len());
    let mut new_m = Vec::with_capacity(pv.len());
    let mut new_v = Vec::with_capacity(pv.len());
    for i in 0..pv.len() {
        let gi = gv[i];
        let mj = beta1 * mv[i] + (1.0 - beta1) * gi;
        let vj = beta2 * vv[i] + (1.0 - beta2) * gi * gi;
        let m_hat = mj / bias1;
        let v_hat = vj / bias2;
        let decayed = pv[i] * (1.0 - lr * weight_decay);
        new_p.push(decayed - lr * m_hat / (v_hat.sqrt() + eps));
        new_m.push(mj);
        new_v.push(vj);
    }
    p.set_values(new_p);
    m.set_values(new_m);
    v.set_values(new_v);
    Ok(())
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

    #[test]
    fn matmul_transposed_matches_matmul_and_passes_gradcheck() {
        let av = vec![0.5, -1.0, 0.25, 0.75, 0.1, -0.3];
        let bv = vec![0.2, 0.4, -0.6, 0.8, -0.1, 0.3, 0.5, -0.2, 0.1, 0.7, -0.4, 0.9];
        let a = param(vec![2, 3], av.clone()).unwrap();
        let b = param(vec![4, 3], bv.clone()).unwrap();
        let y = matmul_t(&a, &b).unwrap();
        assert_eq!(y.shape, vec![2, 4]);
        let direct = matmul(&a, &transpose(&b).unwrap()).unwrap();
        for (x, d) in y.values().iter().zip(direct.values()) {
            assert!((x - d).abs() < 1e-12);
        }
        assert!(matmul_t(&a, &constant(vec![5, 2], vec![0.0; 10]).unwrap()).is_err());
        let eps = 1e-6;
        let w = constant(vec![2, 4], vec![0.3, -0.2, 0.7, 0.1, 0.9, 0.4, -0.5, 0.6]).unwrap();
        let loss = mul(&y, &w).unwrap();
        let g = grad(&loss, &[a.clone(), b.clone()]).unwrap();
        let eval = |av2: &[f64], bv2: &[f64]| -> f64 {
            let a2 = constant(vec![2, 3], av2.to_vec()).unwrap();
            let b2 = constant(vec![4, 3], bv2.to_vec()).unwrap();
            let y2 = matmul_t(&a2, &b2).unwrap();
            mul(&y2, &w).unwrap().values().iter().sum()
        };
        for i in 0..av.len() {
            let mut plus = av.clone();
            plus[i] += eps;
            let mut minus = av.clone();
            minus[i] -= eps;
            let numeric = (eval(&plus, &bv) - eval(&minus, &bv)) / (2.0 * eps);
            assert!((numeric - g[0].values()[i]).abs() < 1e-5, "da[{i}]");
        }
        for i in 0..bv.len() {
            let mut plus = bv.clone();
            plus[i] += eps;
            let mut minus = bv.clone();
            minus[i] -= eps;
            let numeric = (eval(&av, &plus) - eval(&av, &minus)) / (2.0 * eps);
            assert!((numeric - g[1].values()[i]).abs() < 1e-5, "db[{i}]");
        }
    }

    #[test]
    fn fused_linear_matches_matmul_plus_bias_and_passes_gradcheck() {
        let xv = vec![0.5, -1.0, 0.25, 0.75];
        let wv = vec![0.2, 0.4, -0.6, 0.8, 0.1, -0.3];
        let bv = vec![0.05, -0.1, 0.2];
        let x = param(vec![2, 2], xv.clone()).unwrap();
        let w = param(vec![3, 2], wv.clone()).unwrap();
        let b = param(vec![3], bv.clone()).unwrap();
        let y = linear(&x, &w, &b).unwrap();
        assert_eq!(y.shape, vec![2, 3]);
        let reference = add(&matmul_t(&x, &w).unwrap(), &b).unwrap();
        for (a, r) in y.values().iter().zip(reference.values()) {
            assert!((a - r).abs() < 1e-12);
        }
        assert!(linear(&x, &constant(vec![3, 5], vec![0.0; 15]).unwrap(), &b).is_err());
        assert!(linear(&x, &w, &constant(vec![2], vec![0.0; 2]).unwrap()).is_err());
        assert!(linear(&x, &b, &b).is_err());

        let out_w = constant(vec![2, 3], vec![0.3, -0.2, 0.7, 0.1, 0.9, 0.4]).unwrap();
        let loss = mul(&y, &out_w).unwrap();
        let g = grad(&loss, &[x.clone(), w.clone(), b.clone()]).unwrap();
        let eval = |xv2: &[f64], wv2: &[f64], bv2: &[f64]| -> f64 {
            let x2 = constant(vec![2, 2], xv2.to_vec()).unwrap();
            let w2 = constant(vec![3, 2], wv2.to_vec()).unwrap();
            let b2 = constant(vec![3], bv2.to_vec()).unwrap();
            mul(&linear(&x2, &w2, &b2).unwrap(), &out_w).unwrap().values().iter().sum()
        };
        let eps = 1e-6;
        let check = |base: &[f64], actual: &[f64], what: &str, f: &dyn Fn(&[f64]) -> f64| {
            for i in 0..base.len() {
                let mut plus = base.to_vec();
                plus[i] += eps;
                let mut minus = base.to_vec();
                minus[i] -= eps;
                let numeric = (f(&plus) - f(&minus)) / (2.0 * eps);
                assert!((numeric - actual[i]).abs() < 1e-5, "{what}[{i}]: analytic {} vs numeric {numeric}", actual[i]);
            }
        };
        check(&xv, &g[0].values(), "dx", &|v| eval(v, &wv, &bv));
        check(&wv, &g[1].values(), "dw", &|v| eval(&xv, v, &bv));
        check(&bv, &g[2].values(), "db", &|v| eval(&xv, &wv, v));
    }

    #[test]
    fn without_grad_skips_the_graph_but_keeps_values() {
        let x = param(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let w = param(vec![2, 2], vec![0.5, -0.5, 0.25, 0.75]).unwrap();
        let y = without_grad(|| matmul_t(&x, &w).unwrap());
        assert!(!y.requires_grad);
        assert!(y.node.is_none());
        let normal = matmul(&x, &transpose(&w).unwrap()).unwrap();
        assert!(normal.requires_grad);
        for (a, b) in y.values().iter().zip(normal.values()) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(grad_enabled());
        let inner = without_grad(|| {
            assert!(!grad_enabled());
            relu(&x).unwrap()
        });
        assert!(!inner.requires_grad);
        assert!(grad_enabled());
        assert!(relu(&x).unwrap().requires_grad);
    }
}

#[cfg(test)]
mod layer_tests {
    use super::*;

    fn numeric_grad(values: &[f64], eps: f64, eval: impl Fn(&[f64]) -> f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(values.len());
        for i in 0..values.len() {
            let mut plus = values.to_vec();
            plus[i] += eps;
            let mut minus = values.to_vec();
            minus[i] -= eps;
            out.push((eval(&plus) - eval(&minus)) / (2.0 * eps));
        }
        out
    }

    fn assert_close(actual: &[f64], expected: &[f64], eps: f64, what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: length");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < eps, "{what}[{i}]: analytic {a} vs numeric {e}");
        }
    }

    fn sum(t: &TensorRef) -> f64 {
        t.values().iter().sum()
    }

    #[test]
    fn conv2d_forward_and_gradients_match_finite_differences() {
        let xv = vec![1.0, 0.5, -0.2, 0.3, 0.8, -0.4, 0.1, 0.6, -0.7];
        let wv = vec![0.5, -0.25, 0.75, 0.1];
        let bv = vec![0.2];
        let x = param(vec![1, 1, 3, 3], xv.clone()).unwrap();
        let w = param(vec![1, 1, 2, 2], wv.clone()).unwrap();
        let b = param(vec![1], bv.clone()).unwrap();
        let y = conv2d(&x, &w, &b, 1, 0).unwrap();
        assert_eq!(y.shape, vec![1, 1, 2, 2]);
        // top-left: 1*0.5 + 0.5*(-0.25) + 0.3*0.75 + 0.8*0.1 + 0.2
        assert!((y.values()[0] - 0.88).abs() < 1e-12, "{:?}", y.values());
        let g = grad(&y, &[x.clone(), w.clone(), b.clone()]).unwrap();
        let eps = 1e-6;
        let eval = |x2: &[f64], w2: &[f64], b2: &[f64]| -> f64 {
            sum(&conv2d(
                &constant(vec![1, 1, 3, 3], x2.to_vec()).unwrap(),
                &constant(vec![1, 1, 2, 2], w2.to_vec()).unwrap(),
                &constant(vec![1], b2.to_vec()).unwrap(),
                1,
                0,
            )
            .unwrap())
        };
        assert_close(&g[0].values(), &numeric_grad(&xv, eps, |v| eval(v, &wv, &bv)), 1e-5, "dx");
        assert_close(&g[1].values(), &numeric_grad(&wv, eps, |v| eval(&xv, v, &bv)), 1e-5, "dw");
        assert_close(&g[2].values(), &numeric_grad(&bv, eps, |v| eval(&xv, &wv, v)), 1e-5, "db");

        // Stride 2, padding 1: padded 5x5, kernel 2 -> 2x2 output.
        let y2 = conv2d(
            &constant(vec![1, 1, 3, 3], xv.clone()).unwrap(),
            &constant(vec![1, 1, 2, 2], wv.clone()).unwrap(),
            &constant(vec![1], bv.clone()).unwrap(),
            2,
            1,
        )
        .unwrap();
        assert_eq!(y2.shape, vec![1, 1, 2, 2]);
        // Top-left of padded view is padding on both axes: only x[0,0] * w[1,1] + b survives.
        assert!((y2.values()[0] - (1.0 * 0.1 + 0.2)).abs() < 1e-12, "{:?}", y2.values());

        // Shape errors are clear.
        let big_w = constant(vec![1, 1, 5, 5], vec![0.0; 25]).unwrap();
        assert!(conv2d(&x, &big_w, &b, 1, 0).unwrap_err().contains("larger"));
        let bad_w = constant(vec![1, 2, 2, 2], vec![0.0; 8]).unwrap();
        assert!(conv2d(&x, &bad_w, &b, 1, 0).unwrap_err().contains("input channels"));
    }

    #[test]
    fn layer_norm_and_embedding_gradients_match_finite_differences() {
        let eps = 1e-6;
        let xv = vec![0.2, -0.5, 1.0, 0.7, 0.1, -0.3];
        let gv = vec![1.0, 0.5, 1.5];
        let bv = vec![0.1, -0.2, 0.3];
        let x = param(vec![2, 3], xv.clone()).unwrap();
        let gamma = param(vec![3], gv.clone()).unwrap();
        let beta = param(vec![3], bv.clone()).unwrap();
        let y = layer_norm(&x, &gamma, &beta, 1e-5).unwrap();
        assert_eq!(y.shape, vec![2, 3]);
        // With beta 0 and gamma 1 each row has mean 0 and variance ~1.
        let plain = layer_norm(&x, &constant(vec![3], vec![1.0; 3]).unwrap(), &constant(vec![3], vec![0.0; 3]).unwrap(), 1e-5).unwrap();
        let pv = plain.values();
        for row in pv.chunks(3) {
            let mean = row.iter().sum::<f64>() / 3.0;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 3.0;
            assert!(mean.abs() < 1e-9 && (var - 1.0).abs() < 1e-3, "row {row:?}");
        }
        let g = grad(&y, &[x.clone(), gamma.clone(), beta.clone()]).unwrap();
        let eval = |x2: &[f64], g2: &[f64], b2: &[f64]| -> f64 {
            sum(&layer_norm(
                &constant(vec![2, 3], x2.to_vec()).unwrap(),
                &constant(vec![3], g2.to_vec()).unwrap(),
                &constant(vec![3], b2.to_vec()).unwrap(),
                1e-5,
            )
            .unwrap())
        };
        assert_close(&g[0].values(), &numeric_grad(&xv, eps, |v| eval(v, &gv, &bv)), 1e-5, "dx");
        assert_close(&g[1].values(), &numeric_grad(&gv, eps, |v| eval(&xv, v, &bv)), 1e-5, "dgamma");
        assert_close(&g[2].values(), &numeric_grad(&bv, eps, |v| eval(&xv, &gv, v)), 1e-5, "dbeta");

        // Embedding gathers rows and scatters gradients back.
        let wv = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let ids = constant(vec![3], vec![2.0, 0.0, 2.0]).unwrap();
        let w = param(vec![3, 2], wv.clone()).unwrap();
        let e = embedding(&w, &ids).unwrap();
        assert_eq!(e.shape, vec![3, 2]);
        assert_eq!(e.values(), vec![0.5, 0.6, 0.1, 0.2, 0.5, 0.6]);
        let ge = grad(&e, &[w.clone()]).unwrap();
        let ne = numeric_grad(&wv, eps, |v| {
            sum(&embedding(&constant(vec![3, 2], v.to_vec()).unwrap(), &ids).unwrap())
        });
        assert_close(&ge[0].values(), &ne, 1e-5, "dweight");
        assert_eq!(ge[0].values(), vec![1.0, 1.0, 0.0, 0.0, 2.0, 2.0]);
        assert!(embedding(&w, &constant(vec![1], vec![3.0]).unwrap()).is_err());
    }

    #[test]
    fn gelu_permute_batched_matmul_gradients_match_finite_differences() {
        let eps = 1e-6;
        // gelu
        let xv = vec![-1.0, 0.3, 1.2, -0.4];
        let x = param(vec![2, 2], xv.clone()).unwrap();
        let g = grad(&gelu(&x).unwrap(), &[x.clone()]).unwrap();
        let numeric = numeric_grad(&xv, eps, |v| sum(&gelu(&constant(vec![2, 2], v.to_vec()).unwrap()).unwrap()));
        assert_close(&g[0].values(), &numeric, 1e-5, "dgelu");
        assert!((gelu(&constant(vec![], vec![0.0]).unwrap()).unwrap().values()[0]).abs() < 1e-12);

        // batched_matmul [2,2,2] x [2,2,2]
        let av = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let bv = vec![0.2, -0.1, 0.4, 0.3, -0.5, 0.25, 0.15, -0.35];
        let a = param(vec![2, 2, 2], av.clone()).unwrap();
        let b = param(vec![2, 2, 2], bv.clone()).unwrap();
        let y = batched_matmul(&a, &b).unwrap();
        assert_eq!(y.shape, vec![2, 2, 2]);
        let g = grad(&y, &[a.clone(), b.clone()]).unwrap();
        let eval_a = |v: &[f64]| {
            sum(&batched_matmul(&constant(vec![2, 2, 2], v.to_vec()).unwrap(), &constant(vec![2, 2, 2], bv.clone()).unwrap()).unwrap())
        };
        let eval_b = |v: &[f64]| {
            sum(&batched_matmul(&constant(vec![2, 2, 2], av.clone()).unwrap(), &constant(vec![2, 2, 2], v.to_vec()).unwrap()).unwrap())
        };
        assert_close(&g[0].values(), &numeric_grad(&av, eps, eval_a), 1e-5, "da");
        assert_close(&g[1].values(), &numeric_grad(&bv, eps, eval_b), 1e-5, "db");
        assert!(batched_matmul(&a, &constant(vec![2, 3, 2], vec![0.0; 12]).unwrap()).is_err());

        // permute + reshape + swap_last
        let pv: Vec<f64> = (0..24).map(|i| i as f64 * 0.1 - 0.7).collect();
        let p = param(vec![2, 3, 4], pv.clone()).unwrap();
        let permuted = permute(&p, &[2, 0, 1]).unwrap();
        assert_eq!(permuted.shape, vec![4, 2, 3]);
        // out[z, x, y] = p[x, y, z]
        assert_eq!(permuted.values()[0], pv[0]);
        assert_eq!(permuted.values()[1], pv[4]);
        assert_eq!(permuted.values()[3], pv[12]);
        let y = reshape(&permuted, vec![4, 6]).unwrap();
        let g = grad(&y, &[p.clone()]).unwrap();
        let numeric_p = numeric_grad(&pv, eps, |v| {
            let p2 = constant(vec![2, 3, 4], v.to_vec()).unwrap();
            sum(&reshape(&permute(&p2, &[2, 0, 1]).unwrap(), vec![4, 6]).unwrap())
        });
        assert_close(&g[0].values(), &numeric_p, 1e-5, "dpermute");
        let swapped = swap_last(&p).unwrap();
        assert_eq!(swapped.shape, vec![2, 4, 3]);
        assert_eq!(swapped.values()[1], pv[4]); // swapped[b=0, j=1, i=0] = p[b=0, i=0, j=1]
        assert!(permute(&p, &[0, 0, 1]).is_err());
        assert!(reshape(&p, vec![5, 5]).is_err());
    }

    #[test]
    fn dropout_is_deterministic_scales_and_masks_gradients() {
        let xv = vec![1.0; 1000];
        let x = param(vec![1000], xv).unwrap();
        let y = dropout(&x, 0.5, &mut Rng::new(42)).unwrap();
        let yv = y.values();
        let dropped = yv.iter().filter(|v| **v == 0.0).count();
        assert!(dropped > 400 && dropped < 600, "dropped {dropped}");
        assert!(yv.iter().all(|v| *v == 0.0 || (*v - 2.0).abs() < 1e-12));
        assert_eq!(yv, dropout(&x, 0.5, &mut Rng::new(42)).unwrap().values());
        let g = grad(&y, &[x.clone()]).unwrap();
        assert_eq!(g[0].values(), yv, "gradient follows the same mask and scale");
        let y0 = dropout(&x, 0.0, &mut Rng::new(1)).unwrap();
        assert!(y0.values().iter().all(|v| (*v - 1.0).abs() < 1e-12));
        assert!(dropout(&x, 1.0, &mut Rng::new(1)).is_err());
        assert!(dropout(&x, -0.1, &mut Rng::new(1)).is_err());
    }
}

#[cfg(test)]
mod arch_ops_tests {
    use super::*;

    fn loss_of(t: &TensorRef) -> TensorRef {
        let s = slice_axis(t, 1, 1, 3).unwrap(); // [2, 2]
        let a = mul(&s, &s).unwrap();
        let cat = concat(&[a.clone(), a], -1).unwrap(); // [2, 4]
        let m = mean_axis(&cat, 1).unwrap(); // [2, 1]
        let g = sigmoid(&cat).unwrap();
        let shifted = add(&cat, &constant(vec![2, 4], vec![2.0; 8]).unwrap()).unwrap();
        let r = sqrt(&shifted).unwrap();
        let out = add(&mul(&g, &r).unwrap(), &m).unwrap();
        let w = constant(vec![2, 4], vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8]).unwrap();
        mul(&out, &w).unwrap()
    }

    #[test]
    fn custom_arch_ops_gradcheck() {
        let xv = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.1, 0.3, -0.2];
        let x = param(vec![2, 4], xv.clone()).unwrap();
        let loss = loss_of(&x);
        let grads = grad(&loss, &[x.clone()]).unwrap();
        let eps = 1e-6;
        for i in 0..xv.len() {
            let mut plus = xv.clone();
            plus[i] += eps;
            let mut minus = xv.clone();
            minus[i] -= eps;
            let ep = constant(vec![2, 4], plus).unwrap();
            let em = constant(vec![2, 4], minus).unwrap();
            let numeric = (loss_of(&ep).values().iter().sum::<f64>() - loss_of(&em).values().iter().sum::<f64>()) / (2.0 * eps);
            let analytic = grads[0].values()[i];
            assert!((numeric - analytic).abs() < 1e-5, "index {i}: analytic {analytic} vs numeric {numeric}");
        }
    }

    #[test]
    fn custom_arch_ops_shapes_and_errors() {
        let t = constant(vec![2, 3, 4], (0..24).map(|i| i as f64).collect()).unwrap();
        let s = slice_axis(&t, -1, 1, 3).unwrap();
        assert_eq!(s.shape, vec![2, 3, 2]);
        assert_eq!(s.values()[0], 1.0);
        let m = mean_axis(&t, 0).unwrap();
        assert_eq!(m.shape, vec![1, 3, 4]);
        assert!((m.values()[0] - 6.0).abs() < 1e-12);
        let c = concat(&[s.clone(), s], 2).unwrap();
        assert_eq!(c.shape, vec![2, 3, 4]);
        assert!(concat(&[t.clone(), constant(vec![2, 2, 4], vec![0.0; 16]).unwrap()], 2).is_err());
        assert!(sqrt(&constant(vec![1], vec![-1.0]).unwrap()).is_err());
        assert!(slice_axis(&t, 5, 0, 1).is_err());
    }
}

#[cfg(test)]
mod fused_layer_tests {
    use super::*;

    fn sum_mul(t: &TensorRef, w: &[f64]) -> TensorRef {
        let wt = constant(t.shape.clone(), w.to_vec()).unwrap();
        mul(t, &wt).unwrap()
    }

    #[test]
    fn fused_rms_norm_rope_swiglu_match_reference_graphs() {
        // ---- rms_norm ----
        let xv = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.1];
        let wv = vec![1.1, 0.9, 1.3];
        let x = param(vec![2, 3], xv.clone()).unwrap();
        let w = param(vec![3], wv.clone()).unwrap();
        let eps = 1e-5;
        let fused = rms_norm(&x, &w, eps).unwrap();
        let ms = mean_axis(&mul(&x, &x).unwrap(), -1).unwrap();
        let shifted = add(&ms, &scalar(eps)).unwrap();
        let denom = sqrt(&shifted).unwrap();
        let reference = mul(&div(&x, &denom).unwrap(), &w).unwrap();
        for (a, b) in fused.values().iter().zip(&reference.values()) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        let ow = vec![0.2, -0.3, 0.5, 0.7, -0.1, 0.4];
        let gf = grad(&sum_mul(&fused, &ow), &[x.clone(), w.clone()]).unwrap();
        let gr = grad(&sum_mul(&reference, &ow), &[x.clone(), w.clone()]).unwrap();
        for (f, r) in gf.iter().zip(&gr) {
            for (a, b) in f.values().iter().zip(&r.values()) {
                assert!((a - b).abs() < 1e-12, "rms_norm grad {a} vs {b}");
            }
        }

        // ---- rope (with broadcasting cos/sin [1, half]) ----
        let xv = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8];
        let cv = vec![0.8, 0.6];
        let sv = vec![0.6, 0.9];
        let x = param(vec![2, 4], xv.clone()).unwrap();
        let cos_t = constant(vec![1, 2], cv.clone()).unwrap();
        let sin_t = constant(vec![1, 2], sv.clone()).unwrap();
        let fused = apply_rope(&x, &cos_t, &sin_t).unwrap();
        let x1 = slice_axis(&x, 1, 0, 2).unwrap();
        let x2 = slice_axis(&x, 1, 2, 4).unwrap();
        let first = sub(&mul(&x1, &cos_t).unwrap(), &mul(&x2, &sin_t).unwrap()).unwrap();
        let second = add(&mul(&x1, &sin_t).unwrap(), &mul(&x2, &cos_t).unwrap()).unwrap();
        let reference = concat(&[first, second], 1).unwrap();
        for (a, b) in fused.values().iter().zip(&reference.values()) {
            assert!((a - b).abs() < 1e-12, "rope {a} vs {b}");
        }
        let ow = vec![0.2, -0.3, 0.5, 0.7, -0.1, 0.4, 0.6, -0.8];
        let gf = grad(&sum_mul(&fused, &ow), &[x.clone()]).unwrap();
        let gr = grad(&sum_mul(&reference, &ow), &[x.clone()]).unwrap();
        for (a, b) in gf[0].values().iter().zip(&gr[0].values()) {
            assert!((a - b).abs() < 1e-12, "rope grad {a} vs {b}");
        }

        // ---- swiglu ----
        let xv = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.1];
        let wg = vec![0.2, -0.4, 0.6, -0.1, 0.3, 0.5, -0.6, 0.2, 0.1, -0.3, 0.7, 0.4];
        let wu = vec![0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.3, -0.2, 0.5, -0.1, 0.2, 0.7];
        let wd = vec![0.3, -0.2, 0.5, 0.1, -0.4, 0.6, -0.7, 0.2, 0.8, -0.1, 0.4, 0.3];
        let x = param(vec![2, 3], xv.clone()).unwrap();
        let g = param(vec![4, 3], wg.clone()).unwrap();
        let u = param(vec![4, 3], wu.clone()).unwrap();
        let d = param(vec![3, 4], wd.clone()).unwrap();
        let fused = swiglu(&x, &g, &u, &d).unwrap();
        let gate = matmul_t(&x, &g).unwrap();
        let up = matmul_t(&x, &u).unwrap();
        let h = mul(&mul(&gate, &sigmoid(&gate).unwrap()).unwrap(), &up).unwrap();
        let reference = matmul_t(&h, &d).unwrap();
        for (a, b) in fused.values().iter().zip(&reference.values()) {
            assert!((a - b).abs() < 1e-12, "swiglu {a} vs {b}");
        }
        let ow = vec![0.2, -0.3, 0.5, 0.7, -0.1, 0.4];
        let params = [x.clone(), g.clone(), u.clone(), d.clone()];
        let gf = grad(&sum_mul(&fused, &ow), &params).unwrap();
        let gr = grad(&sum_mul(&reference, &ow), &params).unwrap();
        for (fi, ri) in gf.iter().zip(&gr) {
            for (a, b) in fi.values().iter().zip(&ri.values()) {
                assert!((a - b).abs() < 1e-12, "swiglu grad {a} vs {b}");
            }
        }
        // wrong shapes are rejected
        assert!(swiglu(&x, &g, &param(vec![2, 3], vec![0.0; 6]).unwrap(), &d).is_err());
    }

    #[test]
    fn inplace_optimizers_match_reference_updates() {
        let init_p = vec![0.5, -1.0, 0.25, 0.75];
        let gv = vec![0.1, -0.2, 0.3, 0.4];
        // SGD
        let p = param(vec![4], init_p.clone()).unwrap();
        let g = constant(vec![4], gv.clone()).unwrap();
        sgd_in_place(&p, &g, 0.1).unwrap();
        for (v, (p0, g0)) in p.values().iter().zip(init_p.iter().zip(&gv)) {
            assert!((v - (p0 - 0.1 * g0)).abs() < 1e-12);
        }
        // AdamW
        let p = param(vec![2, 2], init_p.clone()).unwrap();
        let g = constant(vec![2, 2], gv.clone()).unwrap();
        let m = param(vec![2, 2], vec![0.0; 4]).unwrap();
        let v = param(vec![2, 2], vec![0.0; 4]).unwrap();
        let (lr, wd, b1, b2, step, eps) = (0.01, 0.01, 0.9_f64, 0.999_f64, 1_i64, 1e-8_f64);
        adamw_in_place(&p, &g, &m, &v, lr, wd, b1, b2, step, eps).unwrap();
        let bias1 = 1.0 - b1.powi(step as i32);
        let bias2 = 1.0 - b2.powi(step as i32);
        for i in 0..4 {
            let gi = gv[i];
            let mj = b1 * 0.0 + (1.0 - b1) * gi;
            let vj = b2 * 0.0 + (1.0 - b2) * gi * gi;
            let expect_p = init_p[i] * (1.0 - lr * wd) - lr * (mj / bias1) / ((vj / bias2).sqrt() + eps);
            assert!((p.values()[i] - expect_p).abs() < 1e-12);
            assert!((m.values()[i] - mj).abs() < 1e-12);
            assert!((v.values()[i] - vj).abs() < 1e-12);
        }
        // f32 storage path
        set_f32_mode(true);
        let p32 = param(vec![4], init_p.clone()).unwrap();
        let g32 = constant(vec![4], gv.clone()).unwrap();
        sgd_in_place(&p32, &g32, 0.1).unwrap();
        set_f32_mode(false);
        for (v, (p0, g0)) in p32.values().iter().zip(init_p.iter().zip(&gv)) {
            assert!((v - (p0 - 0.1 * g0)).abs() < 1e-6);
        }
    }
}
