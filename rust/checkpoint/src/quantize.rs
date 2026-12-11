//! Row quantizers for the GGML block formats, following the reference algorithms of ggml
//! (`quantize_row_*_ref`) so that files produced here are interchangeable with llama.cpp's.
use half::f16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QType {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Mxfp4,
    Nvfp4,
}

impl QType {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "q4_0" => Self::Q4_0,
            "q4_1" => Self::Q4_1,
            "q5_0" => Self::Q5_0,
            "q5_1" => Self::Q5_1,
            "q8_0" => Self::Q8_0,
            "q2_k" | "q2k" => Self::Q2K,
            "q3_k" | "q3k" => Self::Q3K,
            "mxfp4" => Self::Mxfp4,
            "nvfp4" => Self::Nvfp4,
            "q4_k" => Self::Q4K,
            "q5_k" => Self::Q5K,
            "q6_k" => Self::Q6K,
            _ => return None,
        })
    }
    /// GGML type id as stored in GGUF tensor infos.
    pub fn ggml_id(self) -> u32 {
        match self {
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Mxfp4 => 39,
            Self::Nvfp4 => 40,
        }
    }
    pub fn block_elements(self) -> usize {
        match self {
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K => 256,
            Self::Nvfp4 => 64,
            Self::Mxfp4 => 32,
            _ => 32,
        }
    }
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Mxfp4 => 17,
            Self::Nvfp4 => 36,
        }
    }
    /// Bytes of a row with `elements` values.
    pub fn row_bytes(self, elements: usize) -> usize {
        elements / self.block_elements() * self.block_bytes()
    }
}

#[inline(always)]
fn nearest_int(x: f32) -> i32 {
    x.round_ties_even() as i32
}

#[inline(always)]
fn push_f16(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
}

#[inline(always)]
fn quantize_row_inner<const AVX2: bool>(kind: QType, x: &[f32], out: &mut Vec<u8>) {
    for block in x.chunks_exact(kind.block_elements()) {
        match kind {
            QType::Q4_0 => q4_0(block, out),
            QType::Q4_1 => q4_1(block, out),
            QType::Q5_0 => q5_0(block, out),
            QType::Q5_1 => q5_1(block, out),
            QType::Q8_0 => q8_0(block, out),
            QType::Q2K => q2_k::<AVX2>(block, out),
            QType::Q3K => q3_k::<AVX2>(block, out),
            QType::Q4K => q45_k::<AVX2>(block, out, false),
            QType::Q5K => q45_k::<AVX2>(block, out, true),
            QType::Q6K => q6_k::<AVX2>(block, out),
            QType::Mxfp4 => mxfp4(block, out),
            QType::Nvfp4 => nvfp4(block, out),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_avx2(kind: QType, x: &[f32], out: &mut Vec<u8>) {
    quantize_row_inner::<true>(kind, x, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_row_sse41(kind: QType, x: &[f32], out: &mut Vec<u8>) {
    quantize_row_inner::<false>(kind, x, out);
}

/// Quantize `x` (a multiple of the block size) and append the blocks to `out`.
pub fn quantize_row(kind: QType, x: &[f32], out: &mut Vec<u8>) {
    assert!(
        x.len().is_multiple_of(kind.block_elements()),
        "row length is not a multiple of the block size"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { quantize_row_avx2(kind, x, out) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { quantize_row_sse41(kind, x, out) };
            return;
        }
    }
    quantize_row_inner::<false>(kind, x, out);
}

#[inline(always)]
fn q8_0(x: &[f32], out: &mut Vec<u8>) {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    out.extend(x.iter().map(|v| (v * id).round() as i8 as u8));
}

/// Value with the largest magnitude, sign kept.
#[inline(always)]
fn signed_max(x: &[f32]) -> f32 {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    max
}

#[inline(always)]
fn q4_0(x: &[f32], out: &mut Vec<u8>) {
    let max = signed_max(x);
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    let q = |v: f32| ((v * id + 8.5) as i8).min(15) as u8;
    out.extend((0..16).map(|j| q(x[j]) | (q(x[j + 16]) << 4)));
}

#[inline(always)]
fn min_max(x: &[f32]) -> (f32, f32) {
    x.iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}

#[inline(always)]
fn q4_1(x: &[f32], out: &mut Vec<u8>) {
    let (min, max) = min_max(x);
    let d = (max - min) / 15.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    push_f16(out, min);
    let q = |v: f32| (((v - min) * id + 0.5) as i8).min(15) as u8;
    out.extend((0..16).map(|j| q(x[j]) | (q(x[j + 16]) << 4)));
}

#[inline(always)]
fn q5_0(x: &[f32], out: &mut Vec<u8>) {
    let max = signed_max(x);
    let d = max / -16.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    let q = |v: f32| ((v * id + 16.5) as i8).min(31) as u8;
    let mut qh = 0u32;
    let mut qs = [0u8; 16];
    for j in 0..16 {
        let (a, b) = (q(x[j]), q(x[j + 16]));
        qs[j] = (a & 0xF) | ((b & 0xF) << 4);
        qh |= u32::from((a & 0x10) >> 4) << j;
        qh |= u32::from((b & 0x10) >> 4) << (j + 16);
    }
    out.extend_from_slice(&qh.to_le_bytes());
    out.extend_from_slice(&qs);
}

#[inline(always)]
fn q5_1(x: &[f32], out: &mut Vec<u8>) {
    let (min, max) = min_max(x);
    let d = (max - min) / 31.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    push_f16(out, min);
    let q = |v: f32| ((v - min) * id + 0.5) as u8;
    let mut qh = 0u32;
    let mut qs = [0u8; 16];
    for j in 0..16 {
        let (a, b) = (q(x[j]), q(x[j + 16]));
        qs[j] = (a & 0xF) | ((b & 0xF) << 4);
        qh |= u32::from((a & 0x10) >> 4) << j;
        qh |= u32::from((b & 0x10) >> 4) << (j + 16);
    }
    out.extend_from_slice(&qh.to_le_bytes());
    out.extend_from_slice(&qs);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hmin256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_min_ps(lo, hi);
    let s2 = _mm_min_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_min_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hmax256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_max_ps(lo, hi);
    let s2 = _mm_max_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_max_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn make_qx_quants_16_avx2(nmax: i32, x: &[f32], l: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-15 {
        l.fill(0);
        return 0.0;
    }
    let xp = x.as_ptr();
    let x0 = _mm256_loadu_ps(xp);
    let x1 = _mm256_loadu_ps(xp.add(8));
    let w0 = _mm256_mul_ps(x0, x0);
    let w1 = _mm256_mul_ps(x1, x1);
    let wx0 = _mm256_mul_ps(w0, x0);
    let wx1 = _mm256_mul_ps(w1, x1);

    let nm = nmax as f32;
    let vmin_c = _mm256_set1_ps(-nm);
    let vmax_c = _mm256_set1_ps((nmax - 1) as f32);
    const RMODE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

    let mut iscale = -nm / max;
    let viscale = _mm256_set1_ps(iscale);
    let mut bq0 = _mm256_min_ps(
        _mm256_max_ps(_mm256_round_ps::<RMODE>(_mm256_mul_ps(viscale, x0)), vmin_c),
        vmax_c,
    );
    let mut bq1 = _mm256_min_ps(
        _mm256_max_ps(_mm256_round_ps::<RMODE>(_mm256_mul_ps(viscale, x1)), vmin_c),
        vmax_c,
    );
    let sumlx = hsum256_ps(_mm256_fmadd_ps(wx0, bq0, _mm256_mul_ps(wx1, bq1)));
    let suml2 = hsum256_ps(_mm256_fmadd_ps(
        w0,
        _mm256_mul_ps(bq0, bq0),
        _mm256_mul_ps(w1, _mm256_mul_ps(bq1, bq1)),
    ));
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;

    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nm + 0.1 * is as f32) / max;
        let vis = _mm256_set1_ps(iscale);
        let q0 = _mm256_min_ps(
            _mm256_max_ps(_mm256_round_ps::<RMODE>(_mm256_mul_ps(vis, x0)), vmin_c),
            vmax_c,
        );
        let q1 = _mm256_min_ps(
            _mm256_max_ps(_mm256_round_ps::<RMODE>(_mm256_mul_ps(vis, x1)), vmin_c),
            vmax_c,
        );
        let sumlx = hsum256_ps(_mm256_fmadd_ps(wx0, q0, _mm256_mul_ps(wx1, q1)));
        let suml2 = hsum256_ps(_mm256_fmadd_ps(
            w0,
            _mm256_mul_ps(q0, q0),
            _mm256_mul_ps(w1, _mm256_mul_ps(q1, q1)),
        ));
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            bq0 = q0;
            bq1 = q1;
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }

    let vnm = _mm256_set1_ps(nm);
    let i0 = _mm256_cvttps_epi32(_mm256_add_ps(bq0, vnm));
    let i1 = _mm256_cvttps_epi32(_mm256_add_ps(bq1, vnm));
    let p = _mm256_packus_epi32(i0, i1);
    let p = _mm256_permute4x64_epi64::<0xD8>(p);
    let lo = _mm256_castsi256_si128(p);
    let hi = _mm256_extracti128_si256::<1>(p);
    let packed = _mm_packus_epi16(lo, hi);
    _mm_storeu_si128(l.as_mut_ptr() as *mut __m128i, packed);
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn make_qkx2_quants_32_avx2(
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let xp = x.as_ptr();
    let wp = weights.as_ptr();
    let x0 = _mm256_loadu_ps(xp);
    let x1 = _mm256_loadu_ps(xp.add(8));
    let x2 = _mm256_loadu_ps(xp.add(16));
    let x3 = _mm256_loadu_ps(xp.add(24));
    let w0 = _mm256_loadu_ps(wp);
    let w1 = _mm256_loadu_ps(wp.add(8));
    let w2 = _mm256_loadu_ps(wp.add(16));
    let w3 = _mm256_loadu_ps(wp.add(24));

    let mut min = hmin256_ps(_mm256_min_ps(_mm256_min_ps(x0, x1), _mm256_min_ps(x2, x3)));
    let max = hmax256_ps(_mm256_max_ps(_mm256_max_ps(x0, x1), _mm256_max_ps(x2, x3)));
    let sum_w = hsum256_ps(_mm256_add_ps(_mm256_add_ps(w0, w1), _mm256_add_ps(w2, w3)));
    let sum_x = hsum256_ps(_mm256_fmadd_ps(
        w0,
        x0,
        _mm256_fmadd_ps(w1, x1, _mm256_fmadd_ps(w2, x2, _mm256_mul_ps(w3, x3))),
    ));
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l.fill(0);
        return (0.0, -min);
    }

    let span = max - min;
    let zero = _mm256_setzero_ps();
    let vnmax = _mm256_set1_ps(nmax as f32);
    const RMODE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

    let mut iscale = nmax as f32 / span;
    let mut scale = 1.0 / iscale;
    let mut vmin = _mm256_set1_ps(min);
    let viscale = _mm256_set1_ps(iscale);
    let vscale = _mm256_set1_ps(scale);

    let mut bq0 = _mm256_min_ps(
        _mm256_max_ps(
            _mm256_round_ps::<RMODE>(_mm256_mul_ps(viscale, _mm256_sub_ps(x0, vmin))),
            zero,
        ),
        vnmax,
    );
    let mut bq1 = _mm256_min_ps(
        _mm256_max_ps(
            _mm256_round_ps::<RMODE>(_mm256_mul_ps(viscale, _mm256_sub_ps(x1, vmin))),
            zero,
        ),
        vnmax,
    );
    let mut bq2 = _mm256_min_ps(
        _mm256_max_ps(
            _mm256_round_ps::<RMODE>(_mm256_mul_ps(viscale, _mm256_sub_ps(x2, vmin))),
            zero,
        ),
        vnmax,
    );
    let mut bq3 = _mm256_min_ps(
        _mm256_max_ps(
            _mm256_round_ps::<RMODE>(_mm256_mul_ps(viscale, _mm256_sub_ps(x3, vmin))),
            zero,
        ),
        vnmax,
    );

    let d0 = _mm256_sub_ps(_mm256_fmadd_ps(vscale, bq0, vmin), x0);
    let d1 = _mm256_sub_ps(_mm256_fmadd_ps(vscale, bq1, vmin), x1);
    let d2 = _mm256_sub_ps(_mm256_fmadd_ps(vscale, bq2, vmin), x2);
    let d3 = _mm256_sub_ps(_mm256_fmadd_ps(vscale, bq3, vmin), x3);
    let mut best_error = hsum256_ps(_mm256_fmadd_ps(
        w0,
        _mm256_mul_ps(d0, d0),
        _mm256_fmadd_ps(
            w1,
            _mm256_mul_ps(d1, d1),
            _mm256_fmadd_ps(w2, _mm256_mul_ps(d2, d2), _mm256_mul_ps(w3, _mm256_mul_ps(d3, d3))),
        ),
    ));

    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / span;
        let vis = _mm256_set1_ps(iscale);
        let q0 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<RMODE>(_mm256_mul_ps(vis, _mm256_sub_ps(x0, vmin))),
                zero,
            ),
            vnmax,
        );
        let q1 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<RMODE>(_mm256_mul_ps(vis, _mm256_sub_ps(x1, vmin))),
                zero,
            ),
            vnmax,
        );
        let q2 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<RMODE>(_mm256_mul_ps(vis, _mm256_sub_ps(x2, vmin))),
                zero,
            ),
            vnmax,
        );
        let q3 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<RMODE>(_mm256_mul_ps(vis, _mm256_sub_ps(x3, vmin))),
                zero,
            ),
            vnmax,
        );

        let wq0 = _mm256_mul_ps(w0, q0);
        let wq1 = _mm256_mul_ps(w1, q1);
        let wq2 = _mm256_mul_ps(w2, q2);
        let wq3 = _mm256_mul_ps(w3, q3);
        let sum_l = hsum256_ps(_mm256_add_ps(_mm256_add_ps(wq0, wq1), _mm256_add_ps(wq2, wq3)));
        let sum_l2 = hsum256_ps(_mm256_fmadd_ps(
            wq0,
            q0,
            _mm256_fmadd_ps(wq1, q1, _mm256_fmadd_ps(wq2, q2, _mm256_mul_ps(wq3, q3))),
        ));
        let sum_xl = hsum256_ps(_mm256_fmadd_ps(
            wq0,
            x0,
            _mm256_fmadd_ps(wq1, x1, _mm256_fmadd_ps(wq2, x2, _mm256_mul_ps(wq3, x3))),
        ));

        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let vs = _mm256_set1_ps(this_scale);
            let vm = _mm256_set1_ps(this_min);
            let ed0 = _mm256_sub_ps(_mm256_fmadd_ps(vs, q0, vm), x0);
            let ed1 = _mm256_sub_ps(_mm256_fmadd_ps(vs, q1, vm), x1);
            let ed2 = _mm256_sub_ps(_mm256_fmadd_ps(vs, q2, vm), x2);
            let ed3 = _mm256_sub_ps(_mm256_fmadd_ps(vs, q3, vm), x3);
            let cur_error = hsum256_ps(_mm256_fmadd_ps(
                w0,
                _mm256_mul_ps(ed0, ed0),
                _mm256_fmadd_ps(
                    w1,
                    _mm256_mul_ps(ed1, ed1),
                    _mm256_fmadd_ps(
                        w2,
                        _mm256_mul_ps(ed2, ed2),
                        _mm256_mul_ps(w3, _mm256_mul_ps(ed3, ed3)),
                    ),
                ),
            ));
            if cur_error < best_error {
                bq0 = q0;
                bq1 = q1;
                bq2 = q2;
                bq3 = q3;
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
                vmin = vm;
            }
        }
    }

    let i0 = _mm256_cvttps_epi32(bq0);
    let i1 = _mm256_cvttps_epi32(bq1);
    let i2 = _mm256_cvttps_epi32(bq2);
    let i3 = _mm256_cvttps_epi32(bq3);
    let p01 = _mm256_packus_epi32(i0, i1);
    let p23 = _mm256_packus_epi32(i2, i3);
    let p = _mm256_packus_epi16(p01, p23);
    let perm = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(l.as_mut_ptr() as *mut __m256i, perm);
    (scale, -min)
}

/// Symmetric search for the best scale (ggml `make_qx_quants`, RMSE type 1). Returns the scale and
/// fills `l` with values in `0..2*nmax`.
#[inline(always)]
fn make_qx_quants<const AVX2: bool>(nmax: i32, x: &[f32], l: &mut [u8]) -> f32 {
    if AVX2 && x.len() == 16 && l.len() == 16 {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { make_qx_quants_16_avx2(nmax, x, l) };
        }
    }
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-15 {
        l.fill(0);
        return 0.0;
    }
    let nm = nmax as f32;
    let clamp = |v: i32| v.clamp(-nmax, nmax - 1);
    let mut iscale = -nm / max;
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for (i, &v) in x.iter().enumerate() {
        let q = clamp(nearest_int(iscale * v));
        l[i] = (q + nmax) as u8;
        let w = v * v;
        sumlx += w * v * q as f32;
        suml2 += w * (q * q) as f32;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nm + 0.1 * is as f32) / max;
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        for &v in x {
            let q = clamp(nearest_int(iscale * v));
            let w = v * v;
            sumlx += w * v * q as f32;
            suml2 += w * (q * q) as f32;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for (i, &v) in x.iter().enumerate() {
                l[i] = (nmax + clamp(nearest_int(iscale * v))) as u8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// Affine search `x ~ scale * l + min` (ggml `make_qkx2_quants`, squared error). Returns
/// `(scale, -min)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn make_qkx2_quants<const AVX2: bool>(
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l: &mut [u8],
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
) -> (f32, f32) {
    if AVX2 && x.len() == 32 && weights.len() == 32 && l.len() == 32 {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { make_qkx2_quants_32_avx2(nmax, x, weights, l, rmin, rdelta, nstep) };
        }
    }
    let n = x.len();
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        min = min.min(x[i]);
        max = max.max(x[i]);
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l.fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0f32;
    for i in 0..n {
        let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = q as u8;
        let diff = scale * q as f32 + min - x[i];
        best_error += weights[i] * diff * diff;
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = q as u8;
            let (w, qf) = (weights[i], q as f32);
            sum_l += w * qf;
            sum_l2 += w * qf * qf;
            sum_xl += w * qf * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0.0f32;
            for i in 0..n {
                let diff = this_scale * laux[i] as f32 + this_min - x[i];
                cur_error += weights[i] * diff * diff;
            }
            if cur_error < best_error {
                l.copy_from_slice(laux);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

#[inline(always)]
fn q45_k<const AVX2: bool>(x: &[f32], out: &mut Vec<u8>, five: bool) {
    let nmax = if five { 31 } else { 15 };
    let (rmin, nstep) = if five { (-0.5, 15) } else { (-1.0, 20) };
    let mut l = [0u8; 256];
    let mut laux = [0u8; 32];
    let mut weights = [0.0f32; 32];
    let mut scales = [0.0f32; 8];
    let mut mins = [0.0f32; 8];
    for j in 0..8 {
        let part = &x[32 * j..32 * j + 32];
        let av = (part.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
        for (w, v) in weights.iter_mut().zip(part) {
            *w = av + v.abs();
        }
        let (s, m) = make_qkx2_quants::<AVX2>(
            nmax,
            part,
            &weights,
            &mut l[32 * j..32 * j + 32],
            &mut laux,
            rmin,
            0.1,
            nstep,
        );
        scales[j] = s;
        mins[j] = m;
    }
    let max_scale = scales.iter().copied().fold(0.0f32, f32::max);
    let max_min = mins.iter().copied().fold(0.0f32, f32::max);
    let inv_scale = if max_scale > 0.0 {
        63.0 / max_scale
    } else {
        0.0
    };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    let mut packed = [0u8; 12];
    for j in 0..8 {
        let ls = nearest_int(inv_scale * scales[j]).min(63) as u8;
        let lm = nearest_int(inv_min * mins[j]).min(63) as u8;
        if j < 4 {
            packed[j] = ls;
            packed[j + 4] = lm;
        } else {
            packed[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            packed[j - 4] |= (ls >> 4) << 6;
            packed[j] |= (lm >> 4) << 6;
        }
    }
    let d_h = f16::from_f32(max_scale / 63.0);
    let dmin_h = f16::from_f32(max_min / 63.0);
    out.extend_from_slice(&d_h.to_bits().to_le_bytes());
    out.extend_from_slice(&dmin_h.to_bits().to_le_bytes());
    out.extend_from_slice(&packed);
    let (d_all, dmin_all) = (d_h.to_f32(), dmin_h.to_f32());
    for j in 0..8 {
        let (sc, m) = scale_min_k4(j, &packed);
        let d = d_all * f32::from(sc);
        if d == 0.0 {
            continue;
        }
        let dm = dmin_all * f32::from(m);
        for ii in 0..32 {
            let q = nearest_int((x[32 * j + ii] + dm) / d).clamp(0, nmax);
            l[32 * j + ii] = q as u8;
        }
    }
    if five {
        let mut qh = [0u8; 32];
        let mut ql = Vec::with_capacity(128);
        let (mut m1, mut m2) = (1u8, 2u8);
        for n in (0..256).step_by(64) {
            for j in 0..32 {
                let mut l1 = l[n + j];
                if l1 > 15 {
                    l1 -= 16;
                    qh[j] |= m1;
                }
                let mut l2 = l[n + j + 32];
                if l2 > 15 {
                    l2 -= 16;
                    qh[j] |= m2;
                }
                ql.push(l1 | (l2 << 4));
            }
            m1 <<= 2;
            m2 <<= 2;
        }
        out.extend_from_slice(&qh);
        out.extend_from_slice(&ql);
    } else {
        for j in (0..256).step_by(64) {
            out.extend((0..32).map(|i| l[j + i] | (l[j + i + 32] << 4)));
        }
    }
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline(always)]
fn q6_k<const AVX2: bool>(x: &[f32], out: &mut Vec<u8>) {
    let mut l = [0u8; 256];
    let mut scales = [0.0f32; 16];
    let (mut max_scale, mut max_abs) = (0.0f32, 0.0f32);
    for ib in 0..16 {
        let s = make_qx_quants::<AVX2>(32, &x[16 * ib..16 * ib + 16], &mut l[16 * ib..16 * ib + 16]);
        scales[ib] = s;
        if s.abs() > max_abs {
            max_abs = s.abs();
            max_scale = s;
        }
    }
    if max_abs == 0.0 {
        out.extend_from_slice(&[0u8; 210]);
        return;
    }
    let iscale = -128.0 / max_scale;
    let d_h = f16::from_f32(1.0 / iscale);
    let mut sc = [0i8; 16];
    for ib in 0..16 {
        sc[ib] = nearest_int(iscale * scales[ib]).min(127) as i8;
    }
    let d_all = d_h.to_f32();
    for j in 0..16 {
        let d = d_all * f32::from(sc[j]);
        if d == 0.0 {
            continue;
        }
        for ii in 0..16 {
            let q = nearest_int(x[16 * j + ii] / d).clamp(-32, 31);
            l[16 * j + ii] = (q + 32) as u8;
        }
    }
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    for half in 0..2 {
        let j = half * 128;
        for i in 0..32 {
            let q1 = l[j + i];
            let q2 = l[j + i + 32];
            let q3 = l[j + i + 64];
            let q4 = l[j + i + 96];
            ql[half * 64 + i] = (q1 & 0xF) | ((q3 & 0xF) << 4);
            ql[half * 64 + i + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
            qh[half * 32 + i] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
        }
    }
    out.extend_from_slice(&ql);
    out.extend_from_slice(&qh);
    out.extend(sc.iter().map(|&s| s as u8));
    out.extend_from_slice(&d_h.to_bits().to_le_bytes());
}


#[inline(always)]
fn q2_k<const AVX2: bool>(x: &[f32], out: &mut Vec<u8>) {
    let mut l = [0u8; 256];
    let mut laux = [0u8; 16];
    let mut weights = [0.0f32; 16];
    let mut scales = [0.0f32; 16];
    let mut mins = [0.0f32; 16];
    for j in 0..16 {
        let part = &x[16 * j..16 * j + 16];
        let av = (part.iter().map(|v| v * v).sum::<f32>() / 16.0).sqrt();
        for (w, v) in weights.iter_mut().zip(part) {
            *w = av + v.abs();
        }
        let (s, m) = make_qkx2_quants::<AVX2>(
            3,
            part,
            &weights,
            &mut l[16 * j..16 * j + 16],
            &mut laux,
            -1.0,
            0.1,
            20,
        );
        scales[j] = s;
        mins[j] = m;
    }
    let max_scale = scales.iter().copied().fold(0.0f32, f32::max);
    let max_min = mins.iter().copied().fold(0.0f32, f32::max);
    let inv_scale = if max_scale > 0.0 {
        15.0 / max_scale
    } else {
        0.0
    };
    let inv_min = if max_min > 0.0 { 15.0 / max_min } else { 0.0 };
    let mut packed = [0u8; 16];
    for j in 0..16 {
        let ls = nearest_int(inv_scale * scales[j]).min(15) as u8;
        let lm = nearest_int(inv_min * mins[j]).min(15) as u8;
        packed[j] = (ls & 0xF) | ((lm & 0xF) << 4);
    }
    let d_h = f16::from_f32(max_scale / 15.0);
    let dmin_h = f16::from_f32(max_min / 15.0);
    let (d_all, dmin_all) = (d_h.to_f32(), dmin_h.to_f32());
    for j in 0..16 {
        let sc = packed[j] & 0xF;
        let m = (packed[j] >> 4) & 0xF;
        let d = d_all * f32::from(sc);
        let dm = dmin_all * f32::from(m);
        if d == 0.0 {
            for ii in 0..16 {
                l[16 * j + ii] = 0;
            }
            continue;
        }
        for ii in 0..16 {
            let q = nearest_int((x[16 * j + ii] + dm) / d).clamp(0, 3);
            l[16 * j + ii] = q as u8;
        }
    }
    out.extend_from_slice(&packed);
    let mut qs = [0u8; 64];
    for half in 0..2 {
        let group_base = half * 4;
        let out_base = half * 32;
        for g in 0..4 {
            let grp = group_base + g;
            let shift = 2 * g;
            for i in 0..32 {
                let q = l[grp * 32 + i] & 3;
                qs[out_base + i] |= q << shift;
            }
        }
    }
    out.extend_from_slice(&qs);
    out.extend_from_slice(&d_h.to_bits().to_le_bytes());
    out.extend_from_slice(&dmin_h.to_bits().to_le_bytes());
}

#[inline(always)]
fn q3_k<const AVX2: bool>(x: &[f32], out: &mut Vec<u8>) {
    let mut l = [0u8; 256];
    let mut scales = [0.0f32; 16];
    let (mut max_scale, mut max_abs) = (0.0f32, 0.0f32);
    for ib in 0..16 {
        let s = make_qx_quants::<AVX2>(4, &x[16 * ib..16 * ib + 16], &mut l[16 * ib..16 * ib + 16]);
        scales[ib] = s;
        if s.abs() > max_abs {
            max_abs = s.abs();
            max_scale = s;
        }
    }
    if max_abs == 0.0 {
        out.extend_from_slice(&[0u8; 110]);
        return;
    }
    let iscale = -32.0 / max_scale;
    let d_h = f16::from_f32(1.0 / iscale);
    let mut sc = [0i8; 16];
    for ib in 0..16 {
        sc[ib] = nearest_int(iscale * scales[ib]).clamp(-32, 31) as i8;
    }
    let d_all = d_h.to_f32();
    for j in 0..16 {
        let d = d_all * f32::from(sc[j]);
        if d == 0.0 {
            for ii in 0..16 {
                l[16 * j + ii] = 4;
            }
            continue;
        }
        for ii in 0..16 {
            let q = nearest_int(x[16 * j + ii] / d).clamp(-4, 3);
            l[16 * j + ii] = (q + 4) as u8;
        }
    }
    let mut hmask = [0u8; 32];
    let mut qs = [0u8; 64];
    for g in 0..8 {
        let half = g / 4;
        let shift = 2 * (g % 4);
        for i in 0..32 {
            let q = l[g * 32 + i];
            hmask[i] |= ((q >> 2) & 1) << g;
            qs[half * 32 + i] |= (q & 3) << shift;
        }
    }
    out.extend_from_slice(&hmask);
    out.extend_from_slice(&qs);
    let mut packed_scales = [0u8; 12];
    for i in 0..4 {
        let s0 = (sc[i] + 32) as u8;
        let s4 = (sc[i + 4] + 32) as u8;
        let s8 = (sc[i + 8] + 32) as u8;
        let s12 = (sc[i + 12] + 32) as u8;
        packed_scales[i] = (s0 & 15) | ((s8 & 15) << 4);
        packed_scales[4 + i] = (s4 & 15) | ((s12 & 15) << 4);
        packed_scales[8 + i] = ((s0 >> 4) & 3)
            | (((s4 >> 4) & 3) << 2)
            | (((s8 >> 4) & 3) << 4)
            | (((s12 >> 4) & 3) << 6);
    }
    out.extend_from_slice(&packed_scales);
    out.extend_from_slice(&d_h.to_bits().to_le_bytes());
}

#[cfg(test)]
const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn quantize_e2m1(v: f32, inv_scale: f32) -> u8 {
    let sign = if v.is_sign_negative() && v != 0.0 { 8u8 } else { 0u8 };
    let m = v.abs() * inv_scale;
    let mag = if m < 0.25 {
        0
    } else if m < 0.75 {
        1
    } else if m < 1.25 {
        2
    } else if m < 1.75 {
        3
    } else if m < 2.5 {
        4
    } else if m < 3.5 {
        5
    } else if m < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

fn e8m0_val(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(u32::from(e) << 23)
    }
}

fn mxfp4(x: &[f32], out: &mut Vec<u8>) {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if amax == 0.0 {
        out.extend_from_slice(&[0u8; 17]);
        return;
    }
    let target = amax / 6.0;
    let bits = target.to_bits();
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7FFFFF;
    let mut e = raw_exp;
    if mantissa != 0 {
        e += 1;
    }
    let e_clamped = e.clamp(1, 254) as u8;
    let scale = e8m0_val(e_clamped);
    let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    out.push(e_clamped);
    for j in 0..16 {
        let c0 = quantize_e2m1(x[j], inv_scale);
        let c1 = quantize_e2m1(x[j + 16], inv_scale);
        out.push((c0 & 0xF) | ((c1 & 0xF) << 4));
    }
}

fn e4m3_val(byte: u8) -> f32 {
    let exp = ((byte >> 3) & 0x0f) as i32;
    let mant = (byte & 7) as f32;
    if exp == 0 {
        mant * 2f32.powi(-9)
    } else {
        (1.0 + mant / 8.0) * 2f32.powi(exp - 7)
    }
}

fn quantize_ue4m3(amax: f32) -> (u8, f32) {
    if amax <= 0.0 {
        return (0, 0.0);
    }
    let target = amax / 6.0;
    let mut best_b = 126u8;
    let mut best_val = e4m3_val(126);
    for b in 0..=126 {
        let v = e4m3_val(b);
        if v >= target {
            best_b = b;
            best_val = v;
            break;
        }
    }
    (best_b, best_val)
}

fn nvfp4(x: &[f32], out: &mut Vec<u8>) {
    let mut scales = [0u8; 4];
    let mut scale_vals = [0.0f32; 4];
    for (g, (scale_slot, val_slot)) in scales.iter_mut().zip(&mut scale_vals).enumerate() {
        let sub = &x[16 * g..16 * g + 16];
        let amax = sub.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let (b, val) = quantize_ue4m3(amax);
        *scale_slot = b;
        *val_slot = val;
    }
    out.extend_from_slice(&scales);
    for (g, &scale_val) in scale_vals.iter().enumerate() {
        let base = 16 * g;
        let inv_scale = if scale_val > 0.0 {
            1.0 / scale_val
        } else {
            0.0
        };
        for j in 0..8 {
            let c0 = quantize_e2m1(x[base + j], inv_scale);
            let c1 = quantize_e2m1(x[base + j + 8], inv_scale);
            out.push((c0 & 0xF) | ((c1 & 0xF) << 4));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<f32> {
        // deterministic pseudo-normal values
        let mut state = 0x1234_5678u32;
        (0..n)
            .map(|_| {
                let mut s = 0.0;
                for _ in 0..4 {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    s += (state >> 8) as f32 / (1 << 24) as f32 - 0.5;
                }
                s * 0.5
            })
            .collect()
    }

    fn h(b: &[u8]) -> f32 {
        f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
    }

    fn dequant(kind: QType, bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        for b in bytes.chunks_exact(kind.block_bytes()) {
            match kind {
                QType::Q8_0 => out.extend(b[2..].iter().map(|&q| h(b) * f32::from(q as i8))),
                QType::Q4_0 => {
                    let d = h(b);
                    out.extend(b[2..18].iter().map(|q| d * (f32::from(q & 0xF) - 8.0)));
                    out.extend(b[2..18].iter().map(|q| d * (f32::from(q >> 4) - 8.0)));
                }
                QType::Q4_1 => {
                    let (d, m) = (h(b), h(&b[2..]));
                    out.extend(b[4..20].iter().map(|q| d * f32::from(q & 0xF) + m));
                    out.extend(b[4..20].iter().map(|q| d * f32::from(q >> 4) + m));
                }
                QType::Q5_0 | QType::Q5_1 => {
                    let one = kind == QType::Q5_1;
                    let head = if one { 4 } else { 2 };
                    let (d, m) = (h(b), if one { h(&b[2..]) } else { -16.0 * h(b) });
                    let qh = u32::from_le_bytes(b[head..head + 4].try_into().unwrap());
                    let qs = &b[head + 4..];
                    let mut lo = [0.0; 16];
                    let mut hi = [0.0; 16];
                    for j in 0..16 {
                        let a = (qs[j] & 0xF) | ((((qh >> j) & 1) as u8) << 4);
                        let c = (qs[j] >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4);
                        lo[j] = d * f32::from(a) + m;
                        hi[j] = d * f32::from(c) + m;
                    }
                    out.extend(lo);
                    out.extend(hi);
                }
                QType::Q4K | QType::Q5K => {
                    let (d, dmin) = (h(b), h(&b[2..]));
                    let sc: [u8; 12] = b[4..16].try_into().unwrap();
                    let five = kind == QType::Q5K;
                    let (qh, qs) = if five {
                        (&b[16..48], &b[48..])
                    } else {
                        (&b[0..0], &b[16..])
                    };
                    for g in 0..4 {
                        for half in 0..2 {
                            let (s, m) = scale_min_k4(2 * g + half, &sc);
                            for i in 0..32 {
                                let byte = qs[32 * g + i];
                                let mut q = if half == 0 { byte & 0xF } else { byte >> 4 };
                                if five && qh[i] & (1 << (2 * g + half)) != 0 {
                                    q += 16;
                                }
                                out.push(d * f32::from(s) * f32::from(q) - dmin * f32::from(m));
                            }
                        }
                    }
                }
                QType::Q2K => {
                    let d = h(&b[80..82]);
                    let dmin = h(&b[82..84]);
                    let qs = &b[16..80];
                    for g in 0..8 {
                        let half = g / 4;
                        let shift = 2 * (g % 4);
                        for sub in 0..2 {
                            let idx = 2 * g + sub;
                            let sc = f32::from(b[idx] & 0xF);
                            let m = f32::from((b[idx] >> 4) & 0xF);
                            for i in 0..16 {
                                let byte = qs[half * 32 + i];
                                let q = f32::from((byte >> shift) & 3);
                                if sub == 0 {
                                    out.push(d * sc * q - dmin * m);
                                }
                            }
                            for i in 0..16 {
                                let byte = qs[half * 32 + 16 + i];
                                let q = f32::from((byte >> shift) & 3);
                                if sub == 1 {
                                    out.push(d * sc * q - dmin * m);
                                }
                            }
                        }
                    }
                }
                QType::Q3K => {
                    let mut sc = [0i32; 16];
                    for i in 0..4 {
                        let (hi, lo, packed) = (b[96 + i], b[100 + i], b[104 + i]);
                        sc[i] = i32::from((hi & 15) | ((packed & 3) << 4)) - 32;
                        sc[i + 4] = i32::from((lo & 15) | (((packed >> 2) & 3) << 4)) - 32;
                        sc[i + 8] = i32::from((hi >> 4) | (((packed >> 4) & 3) << 4)) - 32;
                        sc[i + 12] = i32::from((lo >> 4) | (((packed >> 6) & 3) << 4)) - 32;
                    }
                    let d = h(&b[108..110]);
                    let hmask = &b[0..32];
                    let qs = &b[32..96];
                    for g in 0..8 {
                        let half = g / 4;
                        let shift = 2 * (g % 4);
                        for sub in 0..2 {
                            let scale = d * sc[2 * g + sub] as f32;
                            for i in 0..16 {
                                let idx = sub * 16 + i;
                                let high = (hmask[idx] >> g) & 1;
                                let low = (qs[half * 32 + idx] >> shift) & 3;
                                let q = low | (high << 2);
                                out.push(scale * (q as f32 - 4.0));
                            }
                        }
                    }
                }
                QType::Mxfp4 => {
                    let scale = e8m0_val(b[0]);
                    out.extend((0..16).map(|j| E2M1_TABLE[(b[1 + j] & 0xF) as usize] * scale));
                    out.extend((0..16).map(|j| E2M1_TABLE[(b[1 + j] >> 4) as usize] * scale));
                }
                QType::Nvfp4 => {
                    for g in 0..4 {
                        let scale = e4m3_val(b[g]);
                        for j in 0..8 {
                            let byte = b[4 + g * 8 + j];
                            out.push(E2M1_TABLE[(byte & 0xF) as usize] * scale);
                        }
                        for j in 0..8 {
                            let byte = b[4 + g * 8 + j];
                            out.push(E2M1_TABLE[(byte >> 4) as usize] * scale);
                        }
                    }
                }
                QType::Q6K => {
                    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
                    let d = h(&b[208..]);
                    let mut y = [0.0f32; 256];
                    for half in 0..2 {
                        for l in 0..32 {
                            let is = l / 16;
                            let h4 = qh[half * 32 + l];
                            let q = [
                                ((ql[half * 64 + l] & 0xF) | ((h4 & 3) << 4)) as i32 - 32,
                                ((ql[half * 64 + l + 32] & 0xF) | (((h4 >> 2) & 3) << 4)) as i32
                                    - 32,
                                ((ql[half * 64 + l] >> 4) | (((h4 >> 4) & 3) << 4)) as i32 - 32,
                                ((ql[half * 64 + l + 32] >> 4) | (((h4 >> 6) & 3) << 4)) as i32
                                    - 32,
                            ];
                            for (k, v) in q.iter().enumerate() {
                                let s = f32::from(sc[half * 8 + is + 2 * k] as i8);
                                y[half * 128 + l + 32 * k] = d * s * *v as f32;
                            }
                        }
                    }
                    out.extend(y);
                }
            }
        }
        out
    }

    #[test]
    fn round_trip_error_shrinks_with_more_bits() {
        let x = sample(1024);
        let rms = |kind| {
            let mut bytes = Vec::new();
            quantize_row(kind, &x, &mut bytes);
            assert_eq!(bytes.len(), kind.row_bytes(x.len()));
            let y = dequant(kind, &bytes);
            assert_eq!(y.len(), x.len());
            (x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / x.len() as f32).sqrt()
        };
        let signal = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let limits = [
            (QType::Q8_0, 0.006),
            (QType::Q6K, 0.02),
            (QType::Q5_1, 0.04),
            (QType::Q5_0, 0.04),
            (QType::Q5K, 0.04),
            (QType::Q4K, 0.09),
            (QType::Q4_1, 0.09),
            (QType::Q4_0, 0.11),
            (QType::Nvfp4, 0.20),
            (QType::Mxfp4, 0.20),
            (QType::Q3K, 0.25),
            (QType::Q2K, 0.35),
        ];
        for (kind, limit) in limits {
            let e = rms(kind) / signal;
            assert!(e < limit, "{kind:?}: relative error {e} above {limit}");
        }
    }

    #[test]
    fn zero_blocks_stay_zero() {
        for kind in [
            QType::Q8_0,
            QType::Q4_0,
            QType::Q5_1,
            QType::Q4K,
            QType::Q5K,
            QType::Q6K,
            QType::Q2K,
            QType::Q3K,
            QType::Mxfp4,
            QType::Nvfp4,
        ] {
            let mut bytes = Vec::new();
            quantize_row(kind, &vec![0.0; 256], &mut bytes);
            assert!(dequant(kind, &bytes).iter().all(|v| *v == 0.0), "{kind:?}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_kquants() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let x = sample(4096);
        let weights = [1.0f32; 32];
        let mut l_s = [0u8; 32];
        let mut l_a = [0u8; 32];
        let mut laux = [0u8; 32];
        let (ss, ms) = make_qkx2_quants::<false>(31, &x[..32], &weights, &mut l_s, &mut laux, -0.5, 0.1, 15);
        let (sa, ma) = make_qkx2_quants::<true>(31, &x[..32], &weights, &mut l_a, &mut laux, -0.5, 0.1, 15);
        assert!((ss - sa).abs() < 1e-5 && (ms - ma).abs() < 1e-5 && l_s == l_a, "subblock mismatch: s=({ss},{ms}) vs a=({sa},{ma}), l_s={l_s:?} l_a={l_a:?}");
        for kind in [
            QType::Q4K,
            QType::Q5K,
            QType::Q6K,
            QType::Q2K,
            QType::Q3K,
        ] {
            let mut scalar = Vec::new();
            let mut avx2 = Vec::new();
            quantize_row_inner::<false>(kind, &x, &mut scalar);
            unsafe { quantize_row_avx2(kind, &x, &mut avx2) };
            let ys = dequant(kind, &scalar);
            let ya = dequant(kind, &avx2);
            let es: f32 = x.iter().zip(&ys).map(|(a, b)| (a - b).powi(2)).sum();
            let ea: f32 = x.iter().zip(&ya).map(|(a, b)| (a - b).powi(2)).sum();
            assert!(
                ea <= es * 1.01 + 1e-6 && (es - ea).abs() <= es * 0.03 + 1e-6,
                "{kind:?}: scalar err {es} vs avx2 err {ea}"
            );
        }
    }
}
