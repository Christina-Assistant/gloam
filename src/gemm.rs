//! Blocked matrix multiplication for the tensor core (`src/tensor.rs`).
//!
//! Row-major `C[m, n] = A[m, k] @ B[k, n]`. The default build stays
//! dependency-free: when the CPU has AVX2 + FMA (checked at run time) a 4x8
//! register-blocked kernel with cache blocking is used, and large products are
//! split across worker threads via `std::thread::scope`; otherwise a portable
//! scalar loop runs. Results do not depend on the number of threads (each output
//! row is computed independently).

/// Below this many multiply-adds a product stays on the calling thread: spawning
/// workers costs more than it saves for small layers.
const PARALLEL_MIN_OPS: usize = 64_000_000;
const MAX_THREADS: usize = 32;

/// Whether the AVX2+FMA kernel will be used on this CPU.
pub fn simd_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Optional `GLOAM_GEMM_THREADS` override (e.g. `1` for single-threaded runs).
fn thread_override() -> Option<usize> {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("GLOAM_GEMM_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    })
}

/// `out = a @ b` for `a [m, k]`, `b [k, n]`, `out [m, n]` (row-major). Large
/// products may use several threads; every output row is computed independently.
pub fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize, out: &mut [f64]) {
    let threads = if let Some(limit) = thread_override() {
        limit.clamp(1, MAX_THREADS)
    } else if m.saturating_mul(k).saturating_mul(n) >= PARALLEL_MIN_OPS && m >= 8 {
        let hw = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
        hw.min(MAX_THREADS).min(m / 4).max(1)
    } else {
        1
    };
    matmul_with_threads(a, m, k, b, n, out, threads.min(m.max(1)));
}

/// Like [`matmul`] but always on the calling thread (used per batch element).
pub fn matmul_serial(a: &[f64], m: usize, k: usize, b: &[f64], n: usize, out: &mut [f64]) {
    matmul_with_threads(a, m, k, b, n, out, 1);
}

fn matmul_with_threads(
    a: &[f64],
    m: usize,
    k: usize,
    b: &[f64],
    n: usize,
    out: &mut [f64],
    threads: usize,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if !simd_available() {
        scalar_gemm(a, m, k, b, n, out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let threads = threads.max(1);
        if threads == 1 {
            // SAFETY: `simd_available()` checked AVX2 + FMA at run time.
            unsafe { avx2_gemm(a, b, k, n, out) };
            return;
        }
        // Split rows in multiples of 4 so every chunk is a whole number of
        // 4-row kernels; the last chunk takes the remainder.
        let chunk_rows = m.div_ceil(threads).div_ceil(4) * 4;
        std::thread::scope(|scope| {
            let mut row0 = 0usize;
            for chunk in out.chunks_mut(chunk_rows * n) {
                let rows = chunk.len() / n;
                let a_rows = &a[row0 * k..(row0 + rows) * k];
                scope.spawn(move || unsafe { avx2_gemm(a_rows, b, k, n, chunk) });
                row0 += rows;
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = threads;
        scalar_gemm(a, m, k, b, n, out);
    }
}

/// `dst[cols, rows] = src[rows, cols]ᵀ`, cache-blocked.
pub fn transpose_into(src: &[f64], rows: usize, cols: usize, dst: &mut [f64]) {
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(dst.len(), rows * cols);
    const BLOCK: usize = 32;
    let mut ii = 0;
    while ii < rows {
        let i_end = (ii + BLOCK).min(rows);
        let mut jj = 0;
        while jj < cols {
            let j_end = (jj + BLOCK).min(cols);
            for i in ii..i_end {
                for j in jj..j_end {
                    // SAFETY: both indices are inside the slices (checked above).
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

fn scalar_gemm(a: &[f64], m: usize, k: usize, b: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let drow = &mut out[i * n..(i + 1) * n];
        for (p, &aip) in arow.iter().enumerate() {
            if aip != 0.0 {
                let brow = &b[p * n..(p + 1) * n];
                for (d, &bv) in drow.iter_mut().zip(brow) {
                    *d += aip * bv;
                }
            }
        }
    }
}

/// AVX2 + FMA GEMM over `out [mr, n]`; `a` holds exactly the `mr` matching rows.
/// Each 8-column panel of `b` is packed to a contiguous `[k, 8]` buffer first so
/// the micro-kernels stream sequentially instead of striding `n` per step.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_gemm(a: &[f64], b: &[f64], k: usize, n: usize, out: &mut [f64]) {
    let mr = out.len() / n;
    if mr == 0 || n == 0 {
        return;
    }
    const ROW_BLOCK: usize = 64;
    let mut packed = vec![0.0f64; k * 8];
    let n8_end = (n / 8) * 8;
    let mut j = 0;
    while j < n8_end {
        pack_b_panel(b, k, n, j, &mut packed);
        let mut ic = 0;
        while ic < mr {
            let i_end = (ic + ROW_BLOCK).min(mr);
            let mut i = ic;
            while i + 4 <= i_end {
                kernel_4x8(a, &packed, k, i, j, n, out);
                i += 4;
            }
            while i < i_end {
                kernel_1x8(a, &packed, k, i, j, n, out);
                i += 1;
            }
            ic = i_end;
        }
        j += 8;
    }
    if n8_end < n {
        for i in 0..mr {
            let arow = &a[i * k..(i + 1) * k];
            for j in n8_end..n {
                let mut sum = 0.0;
                for (p, &aip) in arow.iter().enumerate() {
                    sum += aip * *b.get_unchecked(p * n + j);
                }
                *out.get_unchecked_mut(i * n + j) = sum;
            }
        }
    }
}

/// Copy columns `j..j+8` of `b [k, n]` into `packed [k, 8]`.
fn pack_b_panel(b: &[f64], k: usize, n: usize, j: usize, packed: &mut [f64]) {
    debug_assert!(j + 8 <= n);
    for p in 0..k {
        packed[p * 8..p * 8 + 8].copy_from_slice(&b[p * n + j..p * n + j + 8]);
    }
}

/// 4 rows x 8 columns tile against a packed `[k, 8]` B panel.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_4x8(a: &[f64], packed: &[f64], k: usize, i: usize, j: usize, n: usize, out: &mut [f64]) {
    use std::arch::x86_64::*;
    let (mut r00, mut r01) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let (mut r10, mut r11) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let (mut r20, mut r21) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let (mut r30, mut r31) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let mut a0 = a.as_ptr().add(i * k);
    let mut a1 = a.as_ptr().add((i + 1) * k);
    let mut a2 = a.as_ptr().add((i + 2) * k);
    let mut a3 = a.as_ptr().add((i + 3) * k);
    let mut bp = packed.as_ptr();
    let mut p = 0;
    while p + 4 <= k {
        let mut step = 0;
        while step < 4 {
            let b0 = _mm256_loadu_pd(bp);
            let b1 = _mm256_loadu_pd(bp.add(4));
            let va0 = _mm256_set1_pd(*a0);
            let va1 = _mm256_set1_pd(*a1);
            let va2 = _mm256_set1_pd(*a2);
            let va3 = _mm256_set1_pd(*a3);
            r00 = _mm256_fmadd_pd(va0, b0, r00);
            r01 = _mm256_fmadd_pd(va0, b1, r01);
            r10 = _mm256_fmadd_pd(va1, b0, r10);
            r11 = _mm256_fmadd_pd(va1, b1, r11);
            r20 = _mm256_fmadd_pd(va2, b0, r20);
            r21 = _mm256_fmadd_pd(va2, b1, r21);
            r30 = _mm256_fmadd_pd(va3, b0, r30);
            r31 = _mm256_fmadd_pd(va3, b1, r31);
            a0 = a0.add(1);
            a1 = a1.add(1);
            a2 = a2.add(1);
            a3 = a3.add(1);
            bp = bp.add(8);
            step += 1;
        }
        p += 4;
    }
    while p < k {
        let b0 = _mm256_loadu_pd(bp);
        let b1 = _mm256_loadu_pd(bp.add(4));
        let va0 = _mm256_set1_pd(*a0);
        let va1 = _mm256_set1_pd(*a1);
        let va2 = _mm256_set1_pd(*a2);
        let va3 = _mm256_set1_pd(*a3);
        r00 = _mm256_fmadd_pd(va0, b0, r00);
        r01 = _mm256_fmadd_pd(va0, b1, r01);
        r10 = _mm256_fmadd_pd(va1, b0, r10);
        r11 = _mm256_fmadd_pd(va1, b1, r11);
        r20 = _mm256_fmadd_pd(va2, b0, r20);
        r21 = _mm256_fmadd_pd(va2, b1, r21);
        r30 = _mm256_fmadd_pd(va3, b0, r30);
        r31 = _mm256_fmadd_pd(va3, b1, r31);
        a0 = a0.add(1);
        a1 = a1.add(1);
        a2 = a2.add(1);
        a3 = a3.add(1);
        bp = bp.add(8);
        p += 1;
    }
    let op = out.as_mut_ptr();
    _mm256_storeu_pd(op.add(i * n + j), r00);
    _mm256_storeu_pd(op.add(i * n + j + 4), r01);
    _mm256_storeu_pd(op.add((i + 1) * n + j), r10);
    _mm256_storeu_pd(op.add((i + 1) * n + j + 4), r11);
    _mm256_storeu_pd(op.add((i + 2) * n + j), r20);
    _mm256_storeu_pd(op.add((i + 2) * n + j + 4), r21);
    _mm256_storeu_pd(op.add((i + 3) * n + j), r30);
    _mm256_storeu_pd(op.add((i + 3) * n + j + 4), r31);
}

/// 1 row x 8 columns for the leftover rows of a 4-row block.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_1x8(a: &[f64], packed: &[f64], k: usize, i: usize, j: usize, n: usize, out: &mut [f64]) {
    use std::arch::x86_64::*;
    let (mut r0, mut r1) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let a0 = a.as_ptr().add(i * k);
    let mut bp = packed.as_ptr();
    for p in 0..k {
        let b0 = _mm256_loadu_pd(bp);
        let b1 = _mm256_loadu_pd(bp.add(4));
        let va = _mm256_set1_pd(*a0.add(p));
        r0 = _mm256_fmadd_pd(va, b0, r0);
        r1 = _mm256_fmadd_pd(va, b1, r1);
        bp = bp.add(8);
    }
    let op = out.as_mut_ptr();
    _mm256_storeu_pd(op.add(i * n + j), r0);
    _mm256_storeu_pd(op.add(i * n + j + 4), r1);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                out[i * n + j] = sum;
            }
        }
        out
    }

    fn data(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn gemm_matches_naive_for_odd_and_even_shapes() {
        for &(m, k, n) in &[(1, 1, 1), (1, 5, 8), (3, 5, 7), (4, 4, 4), (7, 13, 9), (8, 16, 8), (13, 70, 26), (70, 65, 130)] {
            let a = data(m * k, 1 + m as u64);
            let b = data(k * n, 2 + n as u64);
            let expected = naive(&a, m, k, &b, n);
            let mut out = vec![0.0; m * n];
            matmul(&a, m, k, &b, n, &mut out);
            for (i, (x, e)) in out.iter().zip(&expected).enumerate() {
                assert!((x - e).abs() < 1e-9, "shape ({m},{k},{n}) at {i}: {x} vs {e}");
            }
        }
    }

    #[test]
    fn threaded_result_is_identical_to_serial() {
        let (m, k, n) = (64, 50, 40);
        let a = data(m * k, 7);
        let b = data(k * n, 9);
        let mut serial = vec![0.0; m * n];
        let mut threaded = vec![0.0; m * n];
        matmul_with_threads(&a, m, k, &b, n, &mut serial, 1);
        matmul_with_threads(&a, m, k, &b, n, &mut threaded, 4);
        assert_eq!(serial, threaded);
    }

    #[test]
    fn transpose_round_trips() {
        let (rows, cols) = (5, 7);
        let src = data(rows * cols, 3);
        let mut dst = vec![0.0; rows * cols];
        transpose_into(&src, rows, cols, &mut dst);
        let mut back = vec![0.0; rows * cols];
        transpose_into(&dst, cols, rows, &mut back);
        assert_eq!(src, back);
        for i in 0..rows {
            for j in 0..cols {
                assert_eq!(dst[j * rows + i], src[i * cols + j]);
            }
        }
    }

    #[test]
    fn f32_gemm_matches_naive_and_threads() {
        for &(m, k, n) in &[(1, 1, 1), (3, 5, 7), (4, 16, 16), (7, 13, 9), (13, 70, 34), (70, 65, 130)] {
            let a: Vec<f32> = data(m * k, 11 + m as u64).into_iter().map(|x| x as f32).collect();
            let b: Vec<f32> = data(k * n, 13 + n as u64).into_iter().map(|x| x as f32).collect();
            let expected = naive(&a.iter().map(|&x| x as f64).collect::<Vec<_>>(), m, k, &b.iter().map(|&x| x as f64).collect::<Vec<_>>(), n);
            let mut out = vec![0.0f32; m * n];
            matmul_f32(&a, m, k, &b, n, &mut out);
            for (i, (x, e)) in out.iter().zip(&expected).enumerate() {
                assert!((*x as f64 - e).abs() < 1e-3 * (1.0 + e.abs()), "shape ({m},{k},{n}) at {i}: {x} vs {e}");
            }
        }
        let (m, k, n) = (64, 50, 48);
        let a: Vec<f32> = data(m * k, 17).into_iter().map(|x| x as f32).collect();
        let b: Vec<f32> = data(k * n, 19).into_iter().map(|x| x as f32).collect();
        let mut serial = vec![0.0f32; m * n];
        let mut threaded = vec![0.0f32; m * n];
        matmul_f32_with_threads(&a, m, k, &b, n, &mut serial, 1);
        matmul_f32_with_threads(&a, m, k, &b, n, &mut threaded, 4);
        assert_eq!(serial, threaded);
    }
}

// ---------------------------------------------------------------- f32 kernels

/// `out = a @ b` in f32 for `a [m, k]`, `b [k, n]`, `out [m, n]` (row-major), using
/// the same AVX2+FMA / threading scheme as the f64 path (8 floats per vector, so
/// twice the throughput and half the memory traffic).
pub fn matmul_f32(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, out: &mut [f32]) {
    let threads = if m.saturating_mul(k).saturating_mul(n) >= PARALLEL_MIN_OPS && m >= 8 {
        let hw = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
        hw.min(MAX_THREADS).min(m / 4).max(1)
    } else {
        1
    };
    matmul_f32_with_threads(a, m, k, b, n, out, threads);
}

pub fn matmul_f32_serial(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, out: &mut [f32]) {
    matmul_f32_with_threads(a, m, k, b, n, out, 1);
}

fn matmul_f32_with_threads(
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
    out: &mut [f32],
    threads: usize,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if !simd_available() {
        scalar_gemm_f32(a, m, k, b, n, out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let threads = threads.max(1);
        if threads == 1 {
            // SAFETY: `simd_available()` checked AVX2 + FMA at run time.
            unsafe { avx2_gemm_f32(a, b, k, n, out) };
            return;
        }
        let chunk_rows = m.div_ceil(threads).div_ceil(4) * 4;
        std::thread::scope(|scope| {
            let mut row0 = 0usize;
            for chunk in out.chunks_mut(chunk_rows * n) {
                let rows = chunk.len() / n;
                let a_rows = &a[row0 * k..(row0 + rows) * k];
                scope.spawn(move || unsafe { avx2_gemm_f32(a_rows, b, k, n, chunk) });
                row0 += rows;
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = threads;
        scalar_gemm_f32(a, m, k, b, n, out);
    }
}

fn scalar_gemm_f32(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, out: &mut [f32]) {
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let drow = &mut out[i * n..(i + 1) * n];
        for (p, &aip) in arow.iter().enumerate() {
            if aip != 0.0 {
                let brow = &b[p * n..(p + 1) * n];
                for (d, &bv) in drow.iter_mut().zip(brow) {
                    *d += aip * bv;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_gemm_f32(a: &[f32], b: &[f32], k: usize, n: usize, out: &mut [f32]) {
    let mr = out.len() / n;
    if mr == 0 || n == 0 {
        return;
    }
    const ROW_BLOCK: usize = 64;
    let mut packed = vec![0.0f32; k * 16];
    let n16_end = (n / 16) * 16;
    let mut j = 0;
    while j < n16_end {
        pack_b_panel_f32(b, k, n, j, &mut packed);
        let mut ic = 0;
        while ic < mr {
            let i_end = (ic + ROW_BLOCK).min(mr);
            let mut i = ic;
            while i + 4 <= i_end {
                kernel_f32_4x16(a, &packed, k, i, j, n, out);
                i += 4;
            }
            while i < i_end {
                kernel_f32_1x16(a, &packed, k, i, j, n, out);
                i += 1;
            }
            ic = i_end;
        }
        j += 16;
    }
    if n16_end < n {
        for i in 0..mr {
            let arow = &a[i * k..(i + 1) * k];
            for j in n16_end..n {
                let mut sum = 0.0f32;
                for (p, &aip) in arow.iter().enumerate() {
                    sum += aip * *b.get_unchecked(p * n + j);
                }
                *out.get_unchecked_mut(i * n + j) = sum;
            }
        }
    }
}

fn pack_b_panel_f32(b: &[f32], k: usize, n: usize, j: usize, packed: &mut [f32]) {
    debug_assert!(j + 16 <= n);
    for p in 0..k {
        packed[p * 16..p * 16 + 16].copy_from_slice(&b[p * n + j..p * n + j + 16]);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_f32_4x16(a: &[f32], packed: &[f32], k: usize, i: usize, j: usize, n: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_ps();
    let (mut r00, mut r01) = (z, z);
    let (mut r10, mut r11) = (z, z);
    let (mut r20, mut r21) = (z, z);
    let (mut r30, mut r31) = (z, z);
    let mut a0 = a.as_ptr().add(i * k);
    let mut a1 = a.as_ptr().add((i + 1) * k);
    let mut a2 = a.as_ptr().add((i + 2) * k);
    let mut a3 = a.as_ptr().add((i + 3) * k);
    let mut bp = packed.as_ptr();
    let mut p = 0;
    while p + 4 <= k {
        let mut step = 0;
        while step < 4 {
            let b0 = _mm256_loadu_ps(bp);
            let b1 = _mm256_loadu_ps(bp.add(8));
            let va0 = _mm256_broadcast_ss(&*a0);
            let va1 = _mm256_broadcast_ss(&*a1);
            let va2 = _mm256_broadcast_ss(&*a2);
            let va3 = _mm256_broadcast_ss(&*a3);
            r00 = _mm256_fmadd_ps(va0, b0, r00);
            r01 = _mm256_fmadd_ps(va0, b1, r01);
            r10 = _mm256_fmadd_ps(va1, b0, r10);
            r11 = _mm256_fmadd_ps(va1, b1, r11);
            r20 = _mm256_fmadd_ps(va2, b0, r20);
            r21 = _mm256_fmadd_ps(va2, b1, r21);
            r30 = _mm256_fmadd_ps(va3, b0, r30);
            r31 = _mm256_fmadd_ps(va3, b1, r31);
            a0 = a0.add(1);
            a1 = a1.add(1);
            a2 = a2.add(1);
            a3 = a3.add(1);
            bp = bp.add(16);
            step += 1;
        }
        p += 4;
    }
    while p < k {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        let va0 = _mm256_broadcast_ss(&*a0);
        let va1 = _mm256_broadcast_ss(&*a1);
        let va2 = _mm256_broadcast_ss(&*a2);
        let va3 = _mm256_broadcast_ss(&*a3);
        r00 = _mm256_fmadd_ps(va0, b0, r00);
        r01 = _mm256_fmadd_ps(va0, b1, r01);
        r10 = _mm256_fmadd_ps(va1, b0, r10);
        r11 = _mm256_fmadd_ps(va1, b1, r11);
        r20 = _mm256_fmadd_ps(va2, b0, r20);
        r21 = _mm256_fmadd_ps(va2, b1, r21);
        r30 = _mm256_fmadd_ps(va3, b0, r30);
        r31 = _mm256_fmadd_ps(va3, b1, r31);
        a0 = a0.add(1);
        a1 = a1.add(1);
        a2 = a2.add(1);
        a3 = a3.add(1);
        bp = bp.add(16);
        p += 1;
    }
    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op.add(i * n + j), r00);
    _mm256_storeu_ps(op.add(i * n + j + 8), r01);
    _mm256_storeu_ps(op.add((i + 1) * n + j), r10);
    _mm256_storeu_ps(op.add((i + 1) * n + j + 8), r11);
    _mm256_storeu_ps(op.add((i + 2) * n + j), r20);
    _mm256_storeu_ps(op.add((i + 2) * n + j + 8), r21);
    _mm256_storeu_ps(op.add((i + 3) * n + j), r30);
    _mm256_storeu_ps(op.add((i + 3) * n + j + 8), r31);
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_f32_1x16(a: &[f32], packed: &[f32], k: usize, i: usize, j: usize, n: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (mut r0, mut r1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let a0 = a.as_ptr().add(i * k);
    let mut bp = packed.as_ptr();
    for p in 0..k {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        let va = _mm256_broadcast_ss(&*a0.add(p));
        r0 = _mm256_fmadd_ps(va, b0, r0);
        r1 = _mm256_fmadd_ps(va, b1, r1);
        bp = bp.add(16);
    }
    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op.add(i * n + j), r0);
    _mm256_storeu_ps(op.add(i * n + j + 8), r1);
}
