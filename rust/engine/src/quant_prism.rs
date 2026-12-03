//! The Prism ML weight formats of the PrismML-Eng llama.cpp fork (Bonsai 2.5 ternary / 2-bit files), GGML type ids above the
//! upstream range:
//!
//! | id | name | values per block | bytes | block layout | value |
//! | --- | --- | --- | --- | --- | --- |
//! | 142 | PQ2_0 | 128 | 34 | `f16 d`, 32 bytes of 2-bit codes (element j: byte j/4, bits 2(j%4)) | `(q - 1) * d`, q in 0..=3 |
//! | 143 | PTQ1_0 | 128 | 28 | 24 bytes of five trits, 2 bytes of four trits, `f16 d` last | `(t - 1) * d`, t in 0..=2 |
//! | 144 | PQ1_0 | 64 | 10 | `f16 d`, 8 bytes of sign bits (element j: byte j/8, bit j%8) | `+d` or `-d` |
//!
//! The decoders follow `dequantize_row_pq2_0`, `dequantize_row_ptq1_0` and `dequantize_row_pq1_0` of the fork
//! (`ggml/src/ggml-quants.c`). PQ2_0 also has packed integer kernels (`x86`): the 2-bit codes against the Q8_K activation records
//! of `cpu_quantized` (one f32 scale per 256 values, eight-bit values in 32-value records), like the fork's
//! `ggml_vec_dot_pq2_0_q8_K`. Most Prism files also rotate the inputs of their projections (`prism.hadamard.*`, see `hadamard.rs`).

use half::f16;

pub const PQ2_0: u32 = 142;
pub const PTQ1_0: u32 = 143;
pub const PQ1_0: u32 = 144;

/// Whether `kind` is one of the Prism formats.
pub fn handles(kind: u32) -> bool {
    matches!(kind, PQ2_0 | PTQ1_0 | PQ1_0)
}

/// (values, bytes) of a block.
pub fn layout(kind: u32) -> Option<(usize, usize)> {
    match kind {
        PQ2_0 => Some((128, 34)),
        PTQ1_0 => Some((128, 28)),
        PQ1_0 => Some((64, 10)),
        _ => None,
    }
}

fn half(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// The trit of a PTQ1_0 byte at power `n` (the fork's base-3 digit extraction: `((u8)(b * 3^n) * 3) >> 8`).
fn trit(byte: u8, n: usize) -> f32 {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let q = byte.wrapping_mul(POW3[n]);
    ((u16::from(q) * 3) >> 8) as f32 - 1.0
}

/// One block into `out` (`layout(kind).0` values).
fn block(kind: u32, b: &[u8], out: &mut Vec<f32>) {
    match kind {
        PQ2_0 => {
            let d = half(b);
            let qs = &b[2..34];
            out.extend((0..128).map(|j| (((qs[j / 4] >> ((j % 4) * 2)) & 3) as f32 - 1.0) * d));
        }
        PTQ1_0 => {
            let (qs, qh, d) = (&b[..24], &b[24..26], half(&b[26..28]));
            // 24 bytes of five trits: the first 16 bytes give elements 0..80 (power-major), the next 8 bytes 80..120
            for (start, len) in [(0usize, 16usize), (16, 8)] {
                for n in 0..5 {
                    out.extend(qs[start..start + len].iter().map(|&q| trit(q, n) * d));
                }
            }
            // two bytes of four trits: elements 120..128
            for n in 0..4 {
                out.extend(qh.iter().map(|&q| trit(q, n) * d));
            }
        }
        PQ1_0 => {
            let d = half(b);
            out.extend((0..64).map(|j| if (b[2 + j / 8] >> (j % 8)) & 1 == 1 { d } else { -d }));
        }
        _ => unreachable!("not a Prism format"),
    }
}

/// `count` values of a Prism tensor.
pub fn dequantize(bytes: &[u8], kind: u32, count: usize) -> Result<Vec<f32>, String> {
    let (values, width) = layout(kind).ok_or_else(|| format!("GGML type {kind} is not a Prism format"))?;
    if !count.is_multiple_of(values) || (count / values).checked_mul(width) != Some(bytes.len()) {
        return Err("invalid Prism tensor size".into());
    }
    let mut out = Vec::with_capacity(count);
    for b in bytes.chunks_exact(width) {
        block(kind, b, &mut out);
    }
    Ok(out)
}

/// PQ2_0 projections on x86-64 (AVX2, and AVX-VNNI where present).
///
/// A block holds 128 weights in 32 code bytes. The block is unpacked with three shifts and four masks: vector `L` holds the code of
/// element `4j + L` in byte `j`. The activations of a token are transposed once per call into the same order (vector `L` of a
/// block: the activations of elements `4j + L`), so the unsigned codes (0..=3) meet signed activations in `maddubs` / `dpbusd`.
/// The `- 1` of the code is the activation sum of the block, which the Q8_K records carry (`X::sum`, already scaled). Up to four
/// rows and two tokens share the unpacked codes; every (row, token) sum is added in the same order whatever the batch, so a token
/// gets the bits it gets alone (the verification pass of speculative decoding needs that).
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use crate::cpu_quantized::X;
    use std::arch::x86_64::*;
    use std::cell::RefCell;

    const BLOCK_BYTES: usize = 34;

    /// The activations of one token in the order of the codes, with the per-block activation scale and the activation sum the
    /// `- 1` of the codes subtracts (`d_x * sum(q_x)` over the block's four records).
    #[derive(Default)]
    struct Ordered {
        values: Vec<__m256i>,
        blocks: Vec<(f32, f32)>,
    }

    thread_local! {
        /// One entry per token of the call, reused between calls on the same worker.
        static ORDERED: RefCell<Vec<Ordered>> = const { RefCell::new(Vec::new()) };
    }

    /// `valid` (1..) rows from `first` of the PQ2_0 weights `w` against all `batch` tokens of `x` (`nb` records per token).
    ///
    /// # Safety
    /// The CPU must support AVX2/FMA/F16C (and AVX-VNNI when `vnni`); `w` holds `first + valid` rows of `nb / 4` blocks; `x` holds
    /// `batch * nb` Q8_K records; `out` is the exclusive view of these output columns.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn panel(
        w: &[u8],
        first: usize,
        valid: usize,
        x: &[X],
        nb: usize,
        batch: usize,
        vnni: bool,
        out: &mut crate::cpu_schedule::Rows<'_>,
    ) {
        assert!(nb.is_multiple_of(4) && x.len() >= batch * nb);
        let row_bytes = nb / 4 * BLOCK_BYTES;
        assert!(w.len() >= (first + valid) * row_bytes);
        ORDERED.with(|ordered| {
            let mut ordered = ordered.borrow_mut();
            if ordered.len() < batch {
                ordered.resize_with(batch, Ordered::default);
            }
            for (token, o) in ordered.iter_mut().take(batch).enumerate() {
                // SAFETY: AVX2 confirmed by the caller.
                unsafe { order(&x[token * nb..(token + 1) * nb], o) };
            }
            // Pairs of tokens share the unpacked codes of a row; every (row, token) sum keeps the order of a single token.
            let mut token = 0;
            while token < batch {
                let pair = batch - token >= 2;
                let mut r = 0;
                while r < valid {
                    let n = (valid - r).min(4);
                    let row = |i: usize| &w[(first + r + i) * row_bytes..(first + r + i + 1) * row_bytes];
                    let mut ys = [[0.0f32; 4]; 2];
                    // SAFETY: as above; every row holds `nb / 4` blocks and every `Ordered` `nb` vectors and `nb / 4` block terms.
                    unsafe {
                        macro_rules! run {
                            ($r:literal, $t:literal) => {{
                                let rows: [&[u8]; $r] = std::array::from_fn(row);
                                let acts: [&Ordered; $t] = std::array::from_fn(|t| &ordered[token + t]);
                                let y = if vnni { rows_vnni::<$r, $t>(rows, acts) } else { rows_avx2::<$r, $t>(rows, acts) };
                                for (dst, src) in ys.iter_mut().zip(&y) {
                                    dst[..$r].copy_from_slice(src);
                                }
                            }};
                        }
                        match (n, pair) {
                            (4, true) => run!(4, 2),
                            (3, true) => run!(3, 2),
                            (2, true) => run!(2, 2),
                            (_, true) => run!(1, 2),
                            (4, false) => run!(4, 1),
                            (3, false) => run!(3, 1),
                            (2, false) => run!(2, 1),
                            (_, false) => run!(1, 1),
                        }
                    }
                    for (t, y) in ys.iter().take(if pair { 2 } else { 1 }).enumerate() {
                        out.row(token + t)[r..r + n].copy_from_slice(&y[..n]);
                    }
                    r += n;
                }
                token += if pair { 2 } else { 1 };
            }
        });
    }

    #[target_feature(enable = "avx2")]
    unsafe fn order(records: &[X], ordered: &mut Ordered) {
        // Within each 16-byte chunk of a block's 128 activations: the bytes of element 4b + L grouped by L.
        let shuffle = _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        );
        let permute = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        ordered.values.clear();
        ordered.blocks.clear();
        for block in records.as_chunks::<4>().0 {
            // SAFETY: `X` is 32-byte aligned and starts with its 32 values.
            let y: [__m256i; 4] = std::array::from_fn(|k| unsafe {
                _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(_mm256_load_si256(block[k].q.as_ptr().cast()), shuffle), permute)
            });
            // 64-bit lane L of y[k] holds elements 4j + L of chunks 2k and 2k + 1: a 4 x 4 transpose of 64-bit lanes gives
            // vector L = the activations of elements 4j + L, j = 0..32, which meet the codes `(byte j >> 2L) & 3`
            let t0 = _mm256_unpacklo_epi64(y[0], y[1]);
            let t1 = _mm256_unpackhi_epi64(y[0], y[1]);
            let t2 = _mm256_unpacklo_epi64(y[2], y[3]);
            let t3 = _mm256_unpackhi_epi64(y[2], y[3]);
            ordered.values.push(_mm256_permute2x128_si256::<0x20>(t0, t2));
            ordered.values.push(_mm256_permute2x128_si256::<0x20>(t1, t3));
            ordered.values.push(_mm256_permute2x128_si256::<0x31>(t0, t2));
            ordered.values.push(_mm256_permute2x128_si256::<0x31>(t1, t3));
            let offset = block.iter().map(|rec| rec.sum[0] + rec.sum[1]).sum::<f32>();
            ordered.blocks.push((block[0].d, offset));
        }
    }

    /// The codes of a block's 128 weights (32 bytes at `p`): vector L holds the code of element 4j + L in byte j.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn codes(p: *const u8) -> [__m256i; 4] {
        // SAFETY: the caller passes 32 readable bytes.
        let v = unsafe { _mm256_loadu_si256(p.cast()) };
        let mask = _mm256_set1_epi8(3);
        [
            _mm256_and_si256(v, mask),
            _mm256_and_si256(_mm256_srli_epi16::<2>(v), mask),
            _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask),
            _mm256_and_si256(_mm256_srli_epi16::<6>(v), mask),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// `R` rows against `T` tokens. A block's codes are unpacked once for all tokens; each of its four records is a separate product
    /// (no dependency chain through the integer accumulator). The terms of a (row, token) pair are added in the same order for any
    /// `R` and `T`.
    macro_rules! rows_dot {
        ($name:ident, $features:literal, $dot:ident) => {
            #[target_feature(enable = $features)]
            unsafe fn $name<const R: usize, const T: usize>(rows: [&[u8]; R], acts: [&Ordered; T]) -> [[f32; R]; T] {
                let blocks = acts[0].blocks.len();
                for r in 0..R {
                    assert!(rows[r].len() >= blocks * BLOCK_BYTES);
                }
                for a in acts {
                    assert!(a.blocks.len() == blocks && a.values.len() >= 4 * blocks);
                }
                let mut acc = [[_mm256_setzero_ps(); R]; T];
                let mut bias = [[0.0f32; R]; T];
                for b in 0..blocks {
                    for r in 0..R {
                        // SAFETY: the asserts above bound every block and activation read; the features of the helpers are enabled.
                        unsafe {
                            let block = rows[r].as_ptr().add(b * BLOCK_BYTES);
                            let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(std::ptr::read_unaligned(block.cast::<u16>())))));
                            let c = codes(block.add(2));
                            for t in 0..T {
                                let q = acts[t].values.as_ptr().add(4 * b);
                                let (dx, offset) = *acts[t].blocks.get_unchecked(b);
                                let sum = $dot(c, [*q, *q.add(1), *q.add(2), *q.add(3)]);
                                acc[t][r] = _mm256_fmadd_ps(_mm256_set1_ps(d * dx), _mm256_cvtepi32_ps(sum), acc[t][r]);
                                bias[t][r] += d * offset;
                            }
                        }
                    }
                }
                // SAFETY: as above.
                std::array::from_fn(|t| std::array::from_fn(|r| unsafe { hsum(acc[t][r]) } - bias[t][r]))
            }
        };
    }

    /// The integer dot of a block: four code vectors against the four matching activation vectors.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_avx2(c: [__m256i; 4], q: [__m256i; 4]) -> __m256i {
        let ones = _mm256_set1_epi16(1);
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(c[0], q[0]), ones);
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(c[1], q[1]), ones);
        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(c[2], q[2]), ones);
        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(c[3], q[3]), ones);
        _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3))
    }

    /// The same with AVX-VNNI: one dependent `dpbusd` chain per (row, token); the interleaved rows and tokens hide its latency.
    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dot_vnni(c: [__m256i; 4], q: [__m256i; 4]) -> __m256i {
        let s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), c[0], q[0]);
        let s = _mm256_dpbusd_avx_epi32(s, c[1], q[1]);
        let s = _mm256_dpbusd_avx_epi32(s, c[2], q[2]);
        _mm256_dpbusd_avx_epi32(s, c[3], q[3])
    }

    rows_dot!(rows_avx2, "avx2,fma,f16c", dot_avx2);
    rows_dot!(rows_vnni, "avx2,fma,f16c,avxvnni", dot_vnni);
}
#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bytes(v: f32) -> [u8; 2] {
        f16::from_f32(v).to_le_bytes()
    }

    #[test]
    fn pq2_0_codes_map_to_minus_one_to_plus_two() {
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&f16_bytes(0.5));
        // element 0: code 0, 1: code 1, 2: code 2, 3: code 3; element 4 (byte 1): code 3
        b[2] = 0b11_10_01_00;
        b[3] = 0b11;
        let v = dequantize(&b, PQ2_0, 128).unwrap();
        assert_eq!(&v[..5], &[-0.5, 0.0, 0.5, 1.0, 1.0]);
        assert!(v[5..].iter().all(|&x| x == -0.5));
    }

    #[test]
    fn ptq1_0_trits_follow_the_fork_order() {
        // encode trits t[j] in the fork's layout and check every element comes back
        let trits: Vec<u8> = (0..128).map(|j| ((j * 7 + 3) % 3) as u8).collect();
        let mut b = vec![0u8; 28];
        // the encoder of the fork: byte = ceil(sum(t * 3^(4-n)) * 256 / 243) for five trits (power-major within a stage)
        let pack5 = |values: [u8; 5]| -> u8 {
            let mut q = 0u16;
            for v in values {
                q = q * 3 + u16::from(v);
            }
            ((q * 256).div_ceil(243)) as u8
        };
        let pack4 = |values: [u8; 4]| -> u8 {
            let mut q = 0u16;
            for v in values {
                q = q * 3 + u16::from(v);
            }
            q *= 3; // four trits shifted to the most significant position
            ((q * 256).div_ceil(243)) as u8
        };
        for m in 0..16 {
            b[m] = pack5([0, 1, 2, 3, 4].map(|n| trits[n * 16 + m]));
        }
        for m in 0..8 {
            b[16 + m] = pack5([0, 1, 2, 3, 4].map(|n| trits[80 + n * 8 + m]));
        }
        for h in 0..2 {
            b[24 + h] = pack4([0, 1, 2, 3].map(|n| trits[120 + n * 2 + h]));
        }
        b[26..28].copy_from_slice(&f16_bytes(2.0));
        let v = dequantize(&b, PTQ1_0, 128).unwrap();
        for (j, (&t, &x)) in trits.iter().zip(&v).enumerate() {
            assert_eq!(x, (f32::from(t) - 1.0) * 2.0, "element {j}");
        }
    }

    #[test]
    fn pq1_0_bits_are_signs() {
        let mut b = vec![0u8; 10];
        b[..2].copy_from_slice(&f16_bytes(0.25));
        b[2] = 0b0000_0101;
        let v = dequantize(&b, PQ1_0, 64).unwrap();
        assert_eq!(&v[..3], &[0.25, -0.25, 0.25]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pq2_0_kernel_matches_the_dequantized_dot() {
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("f16c")) {
            return;
        }
        let cols = 512;
        let rows = 3;
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let mut w = Vec::new();
        for _ in 0..rows * cols / 128 {
            w.extend_from_slice(&f16_bytes((next() % 100) as f32 / 400.0 + 0.01));
            w.extend((0..32).map(|_| (next() & 255) as u8));
        }
        let x: Vec<f32> = (0..2 * cols).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let packed = crate::cpu_quantized::prepare(&x, cols, PQ2_0);
        let projections = [crate::cpu_quantized::Projection { weights: &w, rows, bias: None }];
        let out = crate::cpu_quantized::linear_mixed(&projections, &[PQ2_0], &x, cols).expect("PQ2_0 kernel");
        for t in 0..2 {
            // reference: the dequantized weights against the 8-bit activations the kernel sees
            for r in 0..rows {
                let row = dequantize(&w[r * cols / 128 * 34..(r + 1) * cols / 128 * 34], PQ2_0, cols).unwrap();
                let mut want = 0.0f64;
                for (j, &wv) in row.iter().enumerate() {
                    let rec = &packed[t * cols / 32 + j / 32];
                    want += f64::from(wv) * f64::from(rec.q[j % 32]) * f64::from(rec.d);
                }
                let got = out[0][t * rows + r];
                assert!((f64::from(got) - want).abs() < 1e-3 * want.abs().max(1.0), "token {t} row {r}: {got} vs {want}");
            }
        }
        // a token alone gets the bits it gets in the batch
        let alone = crate::cpu_quantized::linear_mixed(&projections, &[PQ2_0], &x[cols..], cols).unwrap();
        assert_eq!(alone[0], out[0][rows..]);
    }
}
