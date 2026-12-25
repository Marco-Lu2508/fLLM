//! Packed-panel GEMM kernels for the codec: weights are transposed once into
//! 16-output-channel panels (`[block][k][16]`), activations are gathered into
//! `[4][k]` panels, and the inner kernel broadcasts one activation scalar
//! against 16 packed weights (AVX2+FMA on x86_64, NEON on aarch64, scalar
//! elsewhere). Convolutions become GEMM over shifted activation rows; the
//! accumulation order differs from the reference only inside the k-sum
//! (float reassociation ~1e-6, well inside the 1e-3 acceptance bound).

/// Reusable scratch: the [T][C] accumulator and a gathered [4][K] panel.
/// Owned by the caller (stream state or a one-shot stack frame) so hot ops
/// allocate nothing per call.
#[derive(Default)]
pub struct Workspace {
    pub acc: Vec<f32>,
    pub panel: Vec<f32>,
}

impl Workspace {
    pub fn ensure_acc(&mut self, n: usize) {
        if self.acc.len() < n {
            self.acc.resize(n, 0.0);
        }
    }
    pub fn ensure_panel(&mut self, n: usize) {
        if self.panel.len() < n {
            self.panel.resize(n, 0.0);
        }
    }
}

/// Linear weight `w[out][in]` packed as panels `[oc_block][in][16]`
/// (out padded up to a multiple of 16 with zeros).
pub struct PackedLinear {
    pub out: usize,
    pub inp: usize,
    pub panels: Vec<f32>,
}

impl PackedLinear {
    pub fn pack(w: &[f32], out: usize, inp: usize) -> Self {
        let blocks = out.div_ceil(16);
        let mut panels = vec![0.0f32; blocks * inp * 16];
        for oc in 0..out {
            let b = oc / 16;
            let lane = oc % 16;
            for i in 0..inp {
                panels[(b * inp + i) * 16 + lane] = w[oc * inp + i];
            }
        }
        PackedLinear { out, inp, panels }
    }
}

/// Conv weight `w[oc][ic][k]` packed per tap as `[k][oc_block][ic][16]`.
pub struct PackedConv {
    pub cin: usize,
    pub cout: usize,
    pub kernel: usize,
    pub panels: Vec<f32>, // [k][block][ic][16]
}

impl PackedConv {
    pub fn pack(w: &[f32], cin: usize, cout: usize, kernel: usize) -> Self {
        let blocks = cout.div_ceil(16);
        let mut panels = vec![0.0f32; kernel * blocks * cin * 16];
        for oc in 0..cout {
            let b = oc / 16;
            let lane = oc % 16;
            for ic in 0..cin {
                for k in 0..kernel {
                    panels[(((k * blocks + b) * cin + ic) * 16) + lane] = w[(oc * cin + ic) * kernel + k];
                }
            }
        }
        PackedConv { cin, cout, kernel, panels }
    }

    /// Packs a ConvTranspose1d weight `[cin][cout][k]` into the same tap
    /// panels: panel(k, b)[ic][lane] = w[ic][b*16+lane][k].
    pub fn pack_transposed(w: &[f32], cin: usize, cout: usize, kernel: usize) -> Self {
        let blocks = cout.div_ceil(16);
        let mut panels = vec![0.0f32; kernel * blocks * cin * 16];
        for ic in 0..cin {
            for oc in 0..cout {
                let b = oc / 16;
                let lane = oc % 16;
                for k in 0..kernel {
                    panels[(((k * blocks + b) * cin + ic) * 16) + lane] = w[(ic * cout + oc) * kernel + k];
                }
            }
        }
        PackedConv { cin, cout, kernel, panels }
    }

    /// Panel slice for tap `k`, output block `b`: `[cin][16]`.
    pub fn tap_block(&self, k: usize, b: usize) -> &[f32] {
        let blocks = self.cout.div_ceil(16);
        let base = (k * blocks + b) * self.cin * 16;
        &self.panels[base..base + self.cin * 16]
    }
}

/// Runtime ISA selection (cached).
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub fn has_neon() -> bool {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| std::arch::is_aarch64_feature_detected!("neon"))
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    false
}

/// acc[4][16] += panel[4][k] (row t, input i) * w[i][16], scalar core.
///
/// # Safety
/// The caller must guarantee the buffers are large enough for 4 rows,
/// `4 * kdim` panel values and `kdim * 16` packed weights.
/// `acc` rows hold `ld` stride (the output channel count). `w` is `[k][16]`.
pub fn kernel_4x16_scalar(acc: &mut [f32], ld: usize, panel: &[f32], w: &[f32], kdim: usize) {
    for i in 0..kdim {
        let wrow = &w[i * 16..i * 16 + 16];
        for t in 0..4 {
            let a = panel[t * kdim + i];
            if a == 0.0 {
                continue;
            }
            let orow = &mut acc[t * ld..t * ld + 16];
            for lane in 0..16 {
                orow[lane] += a * wrow[lane];
            }
        }
    }
}

/// # Safety
/// See [`kernel_4x16_scalar`]; additionally requires AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn kernel_4x16_avx2(acc: *mut f32, ld: usize, panel: *const f32, w: *const f32, kdim: usize) {
    use std::arch::x86_64::*;
    let mut c: [[__m256; 2]; 4] = [[_mm256_setzero_ps(); 2]; 4];
    for t in 0..4 {
        c[t][0] = _mm256_loadu_ps(acc.add(t * ld));
        c[t][1] = _mm256_loadu_ps(acc.add(t * ld + 8));
    }
    for i in 0..kdim {
        let wv0 = _mm256_loadu_ps(w.add(i * 16));
        let wv1 = _mm256_loadu_ps(w.add(i * 16 + 8));
        for t in 0..4 {
            let a = _mm256_set1_ps(*panel.add(t * kdim + i));
            c[t][0] = _mm256_fmadd_ps(a, wv0, c[t][0]);
            c[t][1] = _mm256_fmadd_ps(a, wv1, c[t][1]);
        }
    }
    for t in 0..4 {
        _mm256_storeu_ps(acc.add(t * ld), c[t][0]);
        _mm256_storeu_ps(acc.add(t * ld + 8), c[t][1]);
    }
}

/// # Safety
/// See [`kernel_4x16_scalar`]; additionally requires NEON.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
pub unsafe fn kernel_4x16_neon(acc: *mut f32, ld: usize, panel: *const f32, w: *const f32, kdim: usize) {
    use std::arch::aarch64::*;
    let mut c: [[float32x4_t; 4]; 4] = [[vdupq_n_f32(0.0); 4]; 4];
    for t in 0..4 {
        for l in 0..4 {
            c[t][l] = vld1q_f32(acc.add(t * ld + l * 4));
        }
    }
    for i in 0..kdim {
        let mut wv = [vdupq_n_f32(0.0); 4];
        for l in 0..4 {
            wv[l] = vld1q_f32(w.add(i * 16 + l * 4));
        }
        for t in 0..4 {
            let a = vdupq_n_f32(*panel.add(t * kdim + i));
            for l in 0..4 {
                c[t][l] = vfmaq_f32(c[t][l], a, wv[l]);
            }
        }
    }
    for t in 0..4 {
        for l in 0..4 {
            vst1q_f32(acc.add(t * ld + l * 4), c[t][l]);
        }
    }
}

/// `acc[t][oc]` accumulation over one output block of 16 channels:
/// `acc4` is a [4][ld] window starting at row `t0`, column `oc0`.
pub fn kernel_4x16(acc: &mut [f32], ld: usize, panel: &[f32], w: &[f32], kdim: usize) {
    debug_assert!(panel.len() >= 4 * kdim && w.len() >= kdim * 16);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { kernel_4x16_avx2(acc.as_mut_ptr(), ld, panel.as_ptr(), w.as_ptr(), kdim) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if has_neon() {
        unsafe { kernel_4x16_neon(acc.as_mut_ptr(), ld, panel.as_ptr(), w.as_ptr(), kdim) };
        return;
    }
    kernel_4x16_scalar(acc, ld, panel, w, kdim);
}


/// 6-row variant: more rows per weight-panel load (better register use).
///
/// # Safety
/// Same contract as [`kernel_4x16_scalar`], with 6 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn kernel_6x16_avx2(acc: *mut f32, ld: usize, panel: *const f32, w: *const f32, kdim: usize) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees buffers (see kernel_4x16_scalar docs).
    unsafe {
        let mut c: [[__m256; 2]; 6] = [[_mm256_setzero_ps(); 2]; 6];
        for t in 0..6 {
            c[t][0] = _mm256_loadu_ps(acc.add(t * ld));
            c[t][1] = _mm256_loadu_ps(acc.add(t * ld + 8));
        }
        for i in 0..kdim {
            let wv0 = _mm256_loadu_ps(w.add(i * 16));
            let wv1 = _mm256_loadu_ps(w.add(i * 16 + 8));
            for t in 0..6 {
                let a = _mm256_set1_ps(*panel.add(t * kdim + i));
                c[t][0] = _mm256_fmadd_ps(a, wv0, c[t][0]);
                c[t][1] = _mm256_fmadd_ps(a, wv1, c[t][1]);
            }
        }
        for t in 0..6 {
            _mm256_storeu_ps(acc.add(t * ld), c[t][0]);
            _mm256_storeu_ps(acc.add(t * ld + 8), c[t][1]);
        }
    }
}

/// 6-row x 16-channel kernel (AVX2 when available, else scalar rows).
pub fn kernel_6x16(acc: &mut [f32], ld: usize, panel: &[f32], w: &[f32], kdim: usize) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: buffers sized by caller contract.
        unsafe { kernel_6x16_avx2(acc.as_mut_ptr(), ld, panel.as_ptr(), w.as_ptr(), kdim) };
        return;
    }
    kernel_rx16(acc, ld, 6, panel, w, kdim);
}

/// Remainder kernel for `rows < 4` (1..3 rows), same panel weight layout.
/// AVX2 path for 1-3 rows (was scalar; streaming shapes live here).
pub fn kernel_rx16(acc: &mut [f32], ld: usize, rows: usize, panel: &[f32], w: &[f32], kdim: usize) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && (1..=3).contains(&rows) {
        // SAFETY: caller guarantees buffers for `rows` rows (see kernel_4x16).
        unsafe { kernel_rx16_avx2(acc.as_mut_ptr(), ld, rows, panel.as_ptr(), w.as_ptr(), kdim) };
        return;
    }
    for i in 0..kdim {
        let wrow = &w[i * 16..i * 16 + 16];
        for t in 0..rows {
            let a = panel[t * kdim + i];
            if a == 0.0 {
                continue;
            }
            let orow = &mut acc[t * ld..t * ld + 16];
            for lane in 0..16 {
                orow[lane] += a * wrow[lane];
            }
        }
    }
}

/// # Safety
/// Requires AVX2+FMA. `acc` must hold `rows` (1..=3) rows at stride `ld`,
/// `panel` must hold `rows * kdim` values, `w` must hold `kdim * 16` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn kernel_rx16_avx2(acc: *mut f32, ld: usize, rows: usize, panel: *const f32, w: *const f32, kdim: usize) {
    use std::arch::x86_64::*;
    // SAFETY: rows <= 3, buffers sized by caller contract.
    unsafe {
        let mut c0 = _mm256_loadu_ps(acc);
        let mut c1 = _mm256_loadu_ps(acc.add(8));
        let mut d0 = _mm256_setzero_ps();
        let mut d1 = _mm256_setzero_ps();
        let mut e0 = _mm256_setzero_ps();
        let mut e1 = _mm256_setzero_ps();
        if rows >= 2 {
            d0 = _mm256_loadu_ps(acc.add(ld));
            d1 = _mm256_loadu_ps(acc.add(ld + 8));
        }
        if rows >= 3 {
            e0 = _mm256_loadu_ps(acc.add(2 * ld));
            e1 = _mm256_loadu_ps(acc.add(2 * ld + 8));
        }
        for i in 0..kdim {
            let wv0 = _mm256_loadu_ps(w.add(i * 16));
            let wv1 = _mm256_loadu_ps(w.add(i * 16 + 8));
            let a0 = _mm256_set1_ps(*panel.add(i));
            c0 = _mm256_fmadd_ps(a0, wv0, c0);
            c1 = _mm256_fmadd_ps(a0, wv1, c1);
            if rows >= 2 {
                let a1 = _mm256_set1_ps(*panel.add(kdim + i));
                d0 = _mm256_fmadd_ps(a1, wv0, d0);
                d1 = _mm256_fmadd_ps(a1, wv1, d1);
            }
            if rows >= 3 {
                let a2 = _mm256_set1_ps(*panel.add(2 * kdim + i));
                e0 = _mm256_fmadd_ps(a2, wv0, e0);
                e1 = _mm256_fmadd_ps(a2, wv1, e1);
            }
        }
        _mm256_storeu_ps(acc, c0);
        _mm256_storeu_ps(acc.add(8), c1);
        if rows >= 2 {
            _mm256_storeu_ps(acc.add(ld), d0);
            _mm256_storeu_ps(acc.add(ld + 8), d1);
        }
        if rows >= 3 {
            _mm256_storeu_ps(acc.add(2 * ld), e0);
            _mm256_storeu_ps(acc.add(2 * ld + 8), e1);
        }
    }
}

/// Bias add + tail handling done by callers; this is the plain linear kernel:
/// `y[t][o] = bias[o] + sum_i x[t][i] * W[o][i]`, x is [rows][inp], y [rows][out].
pub fn linear_packed(x: &[f32], rows: usize, w: &PackedLinear, bias: Option<&[f32]>, y: &mut [f32]) {
    let out = w.out;
    let inp = w.inp;
    let blocks = out.div_ceil(16);
    // bias fill
    if let Some(b) = bias {
        for t in 0..rows {
            y[t * out..t * out + out].copy_from_slice(&b[..out]);
        }
    } else {
        y[..rows * out].fill(0.0);
    }
    let mut t = 0;
    while t + 4 <= rows {
        for b in 0..blocks {
            let wpanel = &w.panels[b * inp * 16..(b + 1) * inp * 16];
            let oc0 = b * 16;
            let lanes = (out - oc0).min(16);
            if lanes == 16 {
                let end = ((t + 4) * out + oc0).min(y.len());
                let acc_slice = &mut y[t * out + oc0..end];
                // view first column offset: kernel wants rows at stride `out`
                kernel_4x16_strided(acc_slice, out, &x[t * inp..(t + 4) * inp], wpanel, inp);
            } else {
                // tail block: scalar over remaining lanes (rare, cout%16)
                for i in 0..inp {
                    for tt in 0..4 {
                        let a = x[(t + tt) * inp + i];
                        if a == 0.0 {
                            continue;
                        }
                        for lane in 0..lanes {
                            y[(t + tt) * out + oc0 + lane] += a * wpanel[i * 16 + lane];
                        }
                    }
                }
            }
        }
        t += 4;
    }
    while t < rows {
        // Remainder rows (1..3, the streaming shape): vector kernel.
        let rem = rows - t;
        for b in 0..blocks {
            let wpanel = &w.panels[b * inp * 16..(b + 1) * inp * 16];
            let oc0 = b * 16;
            let lanes = (out - oc0).min(16);
            if lanes == 16 {
                let end = ((t + rem) * out + oc0).min(y.len());
                kernel_rx16(&mut y[t * out + oc0..end], out, rem, &x[t * inp..(t + rem) * inp], wpanel, inp);
            } else {
                for r in 0..rem {
                    for i in 0..inp {
                        let a = x[(t + r) * inp + i];
                        if a == 0.0 {
                            continue;
                        }
                        for lane in 0..lanes {
                            y[(t + r) * out + oc0 + lane] += a * wpanel[i * 16 + lane];
                        }
                    }
                }
            }
        }
        t = rows;
    }
}

/// Kernel variant where acc rows start at a column offset within a slice:
/// acc is a window whose row stride is `ld`, starting at element 0.
fn kernel_4x16_strided(acc: &mut [f32], ld: usize, panel: &[f32], w: &[f32], kdim: usize) {
    kernel_4x16(acc, ld, panel, w, kdim);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_linear_matches_naive() {
        let (rows, inp, out) = (7usize, 5usize, 20usize);
        let x: Vec<f32> = (0..rows * inp).map(|i| (i as f32) * 0.1 - 0.3).collect();
        let w: Vec<f32> = (0..out * inp).map(|i| ((i * 7) % 13) as f32 * 0.05 - 0.2).collect();
        let bias: Vec<f32> = (0..out).map(|i| i as f32 * 0.01).collect();
        let packed = PackedLinear::pack(&w, out, inp);
        let mut y = vec![0.0f32; rows * out];
        linear_packed(&x, rows, &packed, Some(&bias), &mut y);
        for t in 0..rows {
            for o in 0..out {
                let mut acc = bias[o];
                for i in 0..inp {
                    acc += x[t * inp + i] * w[o * inp + i];
                }
                assert!((y[t * out + o] - acc).abs() < 1e-5, "y[{t},{o}]={} want {acc}", y[t * out + o]);
            }
        }
    }

    #[test]
    fn packed_conv_tap_layout() {
        // w[oc][ic][k], cin=2, cout=3, k=2
        let (cin, cout, kern) = (2usize, 3usize, 2usize);
        let w: Vec<f32> = (0..cout * cin * kern).map(|i| i as f32).collect();
        let p = PackedConv::pack(&w, cin, cout, kern);
        let tap = p.tap_block(1, 0); // k=1: [ic][16]
        assert_eq!(tap[2], w[(2 * cin) * kern + 1]);
        assert_eq!(tap[17], w[(cin + 1) * kern + 1]);
    }
}
