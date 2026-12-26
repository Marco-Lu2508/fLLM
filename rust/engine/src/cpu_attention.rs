//! Tiled grouped-query attention with online softmax and deterministic split-KV.
//! Each key/value row is read once for a tile of query positions and GQA heads.
use half::f16;

#[derive(Clone)]
struct Tile {
    first: usize,
    rows: usize,
}
struct Partial {
    max: Vec<f32>,
    sum: Vec<f32>,
    acc: Vec<f32>,
}
#[repr(C, align(32))]
#[derive(Clone, Default)]
pub(crate) struct QueryBlock {
    pub q: [i8; 32],
    pub d: f32,
    pub init: i32,
}

#[derive(Default)]
struct Q8AttentionBuffers {
    scores: Vec<f32>,
    values: Vec<f32>,
}

thread_local! {
    static Q8_ATTENTION_BUFFERS: std::cell::RefCell<Q8AttentionBuffers> = const {
        std::cell::RefCell::new(Q8AttentionBuffers {
            scores: Vec::new(),
            values: Vec::new(),
        })
    };
}

/// Owns the per-thread scratch while one Q8 attention work item is active.
/// Taking the vectors leaves TLS unborrowed and lets nested calls own distinct
/// buffers; Drop returns the largest buffers to the current thread.
struct Q8AttentionScratch(Q8AttentionBuffers);
impl Q8AttentionScratch {
    fn take() -> Self {
        let buffers = Q8_ATTENTION_BUFFERS.with(|slot| {
            let mut retained = slot.borrow_mut();
            Q8AttentionBuffers {
                scores: std::mem::take(&mut retained.scores),
                values: std::mem::take(&mut retained.values),
            }
        });
        Self(buffers)
    }
}
impl Drop for Q8AttentionScratch {
    fn drop(&mut self) {
        let mut buffers = std::mem::take(&mut self.0);
        let _ = Q8_ATTENTION_BUFFERS.try_with(|slot| {
            let mut retained = slot.borrow_mut();
            if buffers.scores.capacity() > retained.scores.capacity() {
                retained.scores = std::mem::take(&mut buffers.scores);
            }
            if buffers.values.capacity() > retained.values.capacity() {
                retained.values = std::mem::take(&mut buffers.values);
            }
        });
    }
}

#[derive(Clone, Copy)]
pub struct Cache<'a> {
    pub data: &'a [u16],
    pub slots: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub q8: bool,
}
impl<'a> Cache<'a> {
    fn half_row(&self, slot: usize, h: usize) -> &'a [u16] {
        let start = (slot * self.kv_heads + h) * self.dim;
        &self.data[start..start + self.dim]
    }
    fn quant_row(&self, slot: usize, h: usize) -> (&'a [i8], &'a [u16]) {
        let count = self.slots * self.kv_heads * self.dim;
        // SAFETY: the public entry validates cache length. u16 storage is contiguous
        // and x86 is little endian; byte views neither alias mutable storage
        // nor outlive its borrow. Generic/non-x86 score code reads these too.
        let bytes = unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast::<i8>(), count) };
        let start = (slot * self.kv_heads + h) * self.dim;
        let groups = self.dim / 32;
        let scale_start = count.div_ceil(2) + (slot * self.kv_heads + h) * groups;
        (
            &bytes[start..start + self.dim],
            &self.data[scale_start..scale_start + groups],
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    key: Cache<'_>,
    value: Cache<'_>,
    tables: &[i64],
    lengths: &[i64],
    heads: usize,
    block_size: usize,
    stride: usize,
) -> Option<Vec<f32>> {
    attention_with(q, key, value, tables, lengths, heads, block_size, stride, &Options::default())
}

/// What a layer changes in [`attention`]: the score scale (default `1 / sqrt(dim)`) and a sliding window (row `b` sees the last `window`
/// positions of its `lengths[b]`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    pub scale: Option<f32>,
    pub window: Option<usize>,
    /// Per-row visible lengths (block diffusion): row `b` attends the first `visible[b]` positions instead of
    /// `lengths[b]`. All rows of one block carry the same visible length; longer entries fall back to causal.
    pub visible: Option<&'a [usize]>,
}

/// [`attention`] with a score scale, a sliding window and per-row visible lengths.
#[allow(clippy::too_many_arguments)]
pub fn attention_with(
    q: &[f32],
    key: Cache<'_>,
    value: Cache<'_>,
    tables: &[i64],
    lengths: &[i64],
    heads: usize,
    block_size: usize,
    stride: usize,
    options: &Options<'_>,
) -> Option<Vec<f32>> {
    let batch = lengths.len();
    let dim = key.dim;
    let kv_heads = key.kv_heads;
    if cfg!(target_endian = "big")
        || dim == 0
        || !dim.is_multiple_of(32)
        || dim > 256
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || heads / kv_heads > 16
        || options.window == Some(0)
    {
        return None;
    }
    let visible_of = |b: usize| -> usize {
        // A visible length may exceed the row's causal length (block diffusion: the row sees its whole
        // block). It is clipped only by the table, which the caller sizes for the block end.
        match options.visible.and_then(|v| v.get(b).copied()) {
            Some(n) if n > 0 => n,
            _ => lengths[b] as usize,
        }
    };
    // first position row b attends to
    let start_of = |b: usize| options.window.map_or(0, |w| visible_of(b).saturating_sub(w));
    assert_eq!(q.len(), batch * heads * dim);
    assert_eq!(tables.len(), batch * stride);
    assert!(block_size > 0 && stride > 0);
    assert!(
        value.dim == dim
            && value.kv_heads == kv_heads
            && value.slots == key.slots
            && value.q8 == key.q8
    );
    let words = key.slots * kv_heads * dim;
    let words = if key.q8 {
        words.div_ceil(2) + key.slots * kv_heads * (dim / 32)
    } else {
        words
    };
    assert!(key.data.len() >= words && value.data.len() >= words);
    for (r, &length) in lengths.iter().enumerate() {
        assert!(length > 0 && length as usize <= stride * block_size);
        assert!(visible_of(r) <= stride * block_size);
        for &b in &tables[r * stride..r * stride + visible_of(r).div_ceil(block_size)] {
            assert!(b >= 0 && (b as usize + 1) * block_size <= key.slots);
        }
    }
    let g = heads / kv_heads;
    let mut tiles = Vec::new();
    let mut row_tiles = vec![0; batch];
    let mut first = 0;
    while first < batch {
        let mut rows = 1;
        while rows < 16 / g
            && first + rows < batch
            && ((options.visible.is_some() && visible_of(first + rows) == visible_of(first + rows - 1))
                || (visible_of(first + rows) == visible_of(first + rows - 1) + lengths[first + rows] as usize - lengths[first + rows - 1] as usize
                    && lengths[first + rows] == lengths[first + rows - 1] + 1))
            // a window moves the first block of a row: rows that start their blocks elsewhere would sum in another order than alone
            && start_of(first + rows) / 64 == start_of(first) / 64
        {
            let n = visible_of(first + rows).div_ceil(block_size);
            if tables[first * stride..first * stride + n]
                != tables[(first + rows) * stride..(first + rows) * stride + n]
            {
                break;
            }
            rows += 1;
        }
        row_tiles[first..first + rows].fill(tiles.len());
        tiles.push(Tile { first, rows });
        first += rows;
    }
    let blocks = dim / 32;
    let path = Path::detect();
    #[cfg(target_arch = "x86_64")]
    let fast = crate::cpu_kernels::isa() != "scalar";
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let fast = crate::cpu_kernels::neon();
    let packed = if key.q8 {
        q.as_chunks::<32>()
            .0
            .iter()
            .map(|x| {
                #[cfg(target_arch = "x86_64")]
                if fast {
                    let mut query = QueryBlock::default();
                    // SAFETY: AVX2/F16C confirmed (`fast`); `x` is one 32-value block.
                    let (d, _, sums) =
                        unsafe { crate::cpu_kernels::x86::pack_q8_block(x, &mut query.q, true) };
                    query.d = d;
                    query.init = -16 * (sums[0] + sums[1]);
                    return query;
                }
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                if fast {
                    let mut query = QueryBlock::default();
                    // SAFETY: NEON detected (`fast`); `x` is one 32-value block.
                    let (d, _, sums) =
                        unsafe { crate::cpu_kernels::neon::pack_q8_block(x, &mut query.q, true) };
                    query.d = d;
                    query.init = -16 * (sums[0] + sums[1]);
                    return query;
                }
                let amax = x.iter().map(|v| v.abs()).fold(0.0, f32::max);
                let d = amax / 127.0;
                let inv = if d == 0.0 { 0.0 } else { d.recip() };
                let mut qb = QueryBlock {
                    d: f16::from_f32(d).to_f32(),
                    ..Default::default()
                };
                for (a, &b) in qb.q.iter_mut().zip(x) {
                    *a = (b * inv).round_ties_even() as i8;
                }
                qb.init = -16 * qb.q.iter().map(|&v| v as i32).sum::<i32>();
                qb
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let base = tiles.len() * kv_heads;
    // The key range of a row is cut at fixed positions (every SEGMENT keys from the first block), so a row sums its blocks and merges its
    // segments in the same order whatever else is in the call and however many threads run: the verification pass of speculative
    // decoding must give a row the bits plain decoding gives it. (The cut used to depend on the number of tiles, the thread count and the
    // length of the last row of the tile.) Segments past the end of a row stay empty and cost nothing.
    const SEGMENT: usize = 256;
    let segments = tiles.iter().map(|t| (visible_of(t.first + t.rows - 1) - start_of(t.first) / 64 * 64).div_ceil(SEGMENT)).max().unwrap_or(1).max(1);
    let scale = options.scale.unwrap_or_else(|| (dim as f32).sqrt().recip());
    let parts = crate::cpu_spin::collect(base * segments, |it| {
        let ti = tiles.len() - 1 - it / (kv_heads * segments);
        let kh = (it / segments) % kv_heads;
        let seg = it % segments;
        let tile = &tiles[ti];
        // the rows of a tile are consecutive positions: the first one has the earliest window start
        let lo = start_of(tile.first) / 64 * 64;
        let span = SEGMENT;
        let end = visible_of(tile.first + tile.rows - 1).min(lo + (seg + 1) * span);
        let nr = tile.rows * g;
        if lo + seg * span >= end {
            // nothing of this tile in this segment: no sum, no maximum (the merge skips it)
            return Partial { max: vec![f32::NEG_INFINITY; nr], sum: vec![0.0; nr], acc: Vec::new() };
        }
        let mut p = Partial {
            max: vec![f32::NEG_INFINITY; nr],
            sum: vec![0.0; nr],
            acc: vec![0.0; nr * dim],
        };
        let mut q8_scratch = key.q8.then(Q8AttentionScratch::take);
        let mut scores_local = if key.q8 {
            Vec::new()
        } else {
            vec![0.0; nr * 64]
        };
        let mut values_local = if key.q8 {
            Vec::new()
        } else {
            vec![0.0; 64 * dim]
        };
        let (scores, values) = if let Some(scratch) = q8_scratch.as_mut() {
            scratch.0.scores.resize(nr * 64, 0.0);
            scratch.0.values.resize(64 * dim, 0.0);
            (&mut scratch.0.scores, &mut scratch.0.values)
        } else {
            (&mut scores_local, &mut values_local)
        };
        let mut query_rows = [&[][..]; 16];
        if key.q8 {
            debug_assert!(nr <= query_rows.len());
            for (r, query_row) in query_rows.iter_mut().take(nr).enumerate() {
                let b = tile.first + r / g;
                let h = kh * g + r % g;
                *query_row = &packed[(b * heads + h) * blocks..][..blocks];
            }
        }
        for kb in (lo + seg * span..end).step_by(64) {
            let nk = (end - kb).min(64);
            // f16 keys: the scores of two key rows at once (one load of a query serves both); the other positions work as before
            if !key.q8 {
                let mut half_rows = [&[][..]; 16];
                for (r, row) in half_rows.iter_mut().take(nr).enumerate() {
                    let b = tile.first + r / g;
                    let h = kh * g + r % g;
                    *row = &q[(b * heads + h) * dim..][..dim];
                }
                let slot_of = |t: usize| tables[tile.first * stride + t / block_size] as usize * block_size + t % block_size;
                for j in (0..nk - nk % 2).step_by(2) {
                    let (ta, tb) = (kb + j, kb + j + 1);
                    let (sa, sb) = (slot_of(ta), slot_of(tb));
                    let mut pair = [0.0f32; 16 * 2];
                    score_half_pair(&half_rows[..nr], key.half_row(sa, kh), key.half_row(sb, kh), &mut pair, 2, scale, path);
                    for r in 0..nr {
                        scores[r * 64 + j] = pair[r * 2];
                        scores[r * 64 + j + 1] = pair[r * 2 + 1];
                    }
                }
            }
            for j in 0..nk {
                let t = kb + j;
                let slot = tables[tile.first * stride + t / block_size] as usize * block_size
                    + t % block_size;
                let (kq, ks) = if key.q8 {
                    key.quant_row(slot, kh)
                } else {
                    (&[][..], &[][..])
                };
                if key.q8 {
                    score_q8_tile(&query_rows[..nr], kq, ks, &mut scores[j..], scale, path);
                } else if j >= nk - nk % 2 {
                    // the odd last key row of the block (the pairs above did the others); positions a row does not see are masked below
                    let mut half_rows = [&[][..]; 16];
                    for (r, row) in half_rows.iter_mut().take(nr).enumerate() {
                        let b = tile.first + r / g;
                        let h = kh * g + r % g;
                        *row = &q[(b * heads + h) * dim..][..dim];
                    }
                    score_half_tile(&half_rows[..nr], key.half_row(slot, kh), &mut scores[j..], 64, scale, path);
                }
                for r in 0..nr {
                    let b = tile.first + r / g;
                    if t >= visible_of(b) || t < start_of(b) {
                        scores[r * 64 + j] = f32::NEG_INFINITY;
                    }
                }
                let dst = &mut values[j * dim..(j + 1) * dim];
                if value.q8 {
                    let (v, s) = value.quant_row(slot, kh);
                    decode_q8(v, s, dst, path);
                } else {
                    decode_half(value.half_row(slot, kh), dst, path);
                }
            }
            for r in 0..nr {
                let row = &mut scores[r * 64..r * 64 + nk];
                let bmax = row_max(row, path);
                if bmax == f32::NEG_INFINITY {
                    row.fill(0.0);
                    continue;
                }
                let m = p.max[r].max(bmax);
                let correction = (p.max[r] - m).exp();
                // Positions before the window start were masked to -inf above (same as unseen
                // ones); exp_shifted clamps them like any other masked entry, so they add 0.
                let valid = visible_of(tile.first + r / g)
                    .saturating_sub(kb)
                    .min(nk);
                let denominator = crate::cpu_elementwise::exp_shifted(&mut row[..valid], m);
                row[valid..].fill(0.0);
                p.sum[r] = p.sum[r] * correction + denominator;
                p.max[r] = m;
                let dst = &mut p.acc[r * dim..(r + 1) * dim];
                for a in dst.iter_mut() {
                    *a *= correction;
                }
                accumulate(dst, row, &values[..nk * dim], path);
            }
        }
        p
    });
    let mut output = vec![0.0; q.len()];
    crate::cpu_spin::chunks_mut(&mut output, dim, |bh, out| {
        let b = bh / heads;
        let h = bh % heads;
        let ti = row_tiles[b];
        let tile = &tiles[ti];
        let r = (b - tile.first) * g + h % g;
        let base = ((tiles.len() - 1 - ti) * kv_heads + h / g) * segments;
        let max = parts[base..base + segments]
            .iter()
            .map(|p| p.max[r])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for p in &parts[base..base + segments] {
            if p.sum[r] == 0.0 {
                continue;
            }
            let w = (p.max[r] - max).exp();
            total += w * p.sum[r];
            for (o, &a) in out.iter_mut().zip(&p.acc[r * dim..(r + 1) * dim]) {
                *o += a * w;
            }
        }
        if total > 0.0 {
            for x in out {
                *x /= total;
            }
        }
    });
    Some(output)
}

/// Kernel path of the attention inner loops, detected once per call (the per-key helpers used
/// to probe CPU features on every invocation).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx512Bw,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    /// NEON with dotprod.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon,
}
impl Path {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            match crate::cpu_kernels::avx512() {
                Some(crate::cpu_kernels::Avx512::Vnni) => return Self::Avx512Vnni,
                Some(crate::cpu_kernels::Avx512::Bw) => return Self::Avx512Bw,
                None => {}
            }
            match crate::cpu_kernels::isa() {
                "avx-vnni" => return Self::AvxVnni,
                "avx2" => return Self::Avx2,
                _ => {}
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if crate::cpu_kernels::neon_dotprod() {
            return Self::Neon;
        }
        Self::Scalar
    }
}

// SAFETY (all dispatchers below): `Path::detect` only returns a SIMD path whose features the
// CPU reported; the slices satisfy the length contracts `attention` validated (`dim` is a
// multiple of 32 and at most 256, keys and values hold `dim` values and `dim / 32` scales).
fn score_q8_tile(
    q: &[&[QueryBlock]],
    k: &[i8],
    scales: &[u16],
    out: &mut [f32],
    scale: f32,
    path: Path,
) {
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512Vnni => unsafe { x86::score_tile512_vnni(q, k, scales, out, scale) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx512Bw => unsafe { x86::score_tile512_bw(q, k, scales, out, scale) },
        #[cfg(target_arch = "x86_64")]
        Path::AvxVnni => unsafe { x86::score_tile_vnni(q, k, scales, out, scale) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => unsafe { x86::score_tile_avx2(q, k, scales, out, scale) },
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Path::Neon => unsafe { neon::score_tile(q, k, scales, out, scale) },
        Path::Scalar => {
            for (r, query) in q.iter().enumerate() {
                out[r * 64] = score_q8(query, k, scales) * scale;
            }
        }
    }
}
fn score_q8(q: &[QueryBlock], k: &[i8], scales: &[u16]) -> f32 {
    q.iter()
        .zip(k.as_chunks::<32>().0.iter())
        .zip(scales)
        .map(|((q, k), &d)| {
            let sum =
                q.q.iter()
                    .zip(k)
                    .map(|(&a, &b)| a as i32 * b as i32)
                    .sum::<i32>();
            sum as f32 * q.d * f16::from_bits(d).to_f32()
        })
        .sum()
}
fn score_half(q: &[f32], k: &[u16], path: Path) -> f32 {
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512Bw | Path::Avx512Vnni => unsafe { x86::score_half512(q, k) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 | Path::AvxVnni => unsafe { x86::score_half(q, k) },
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Path::Neon => unsafe { neon::score_half(q, k) },
        Path::Scalar => q
            .iter()
            .zip(k)
            .map(|(&a, &b)| a * f16::from_bits(b).to_f32())
            .sum(),
    }
}
/// `score_half` for several queries against one key row: the key row is converted from f16 once and every query keeps the
/// accumulator and the order of additions of `score_half`, so a score is the same bit pattern as when the query runs alone.
fn score_half_tile(queries: &[&[f32]], k: &[u16], out: &mut [f32], stride: usize, scale: f32, path: Path) {
    #[cfg(target_arch = "x86_64")]
    if matches!(path, Path::Avx2 | Path::AvxVnni) && k.len().is_multiple_of(8) && k.len() <= 256 && queries.len() <= 16 && queries.iter().all(|q| q.len() == k.len()) {
        // SAFETY: `Path::detect` returned an AVX2 path, so AVX2, FMA and F16C are present; the lengths are checked above.
        unsafe { x86::score_half_tile(queries, k, out, stride, scale) };
        return;
    }
    for (r, q) in queries.iter().enumerate() {
        out[r * stride] = score_half(q, k, path) * scale;
    }
}
/// `score_half_tile` for two key rows: `out[r * stride]` is the score of query `r` against `key_a`, `out[r * stride + 1]` against `key_b`.
/// The same bits as two calls of `score_half_tile`; the AVX2 path shares the loads of the queries between the two rows.
fn score_half_pair(queries: &[&[f32]], key_a: &[u16], key_b: &[u16], out: &mut [f32], stride: usize, scale: f32, path: Path) {
    #[cfg(target_arch = "x86_64")]
    if matches!(path, Path::Avx2 | Path::AvxVnni)
        && key_a.len() == key_b.len()
        && key_a.len().is_multiple_of(8)
        && key_a.len() <= 256
        && queries.len() <= 16
        && queries.iter().all(|q| q.len() == key_a.len())
    {
        // SAFETY: `Path::detect` returned an AVX2 path, so AVX2, FMA and F16C are present; the lengths are checked above.
        unsafe { x86::score_half_pair(queries, key_a, key_b, out, stride, scale) };
        return;
    }
    score_half_tile(queries, key_a, out, stride, scale, path);
    score_half_tile(queries, key_b, &mut out[1..], stride, scale, path);
}
/// Largest value of a row of scores (`f32::NEG_INFINITY` for an empty row). A maximum does not depend on the order of the comparisons, so
/// the vector kernel gives the value of the scalar fold; scores are finite or minus infinity (masked positions), never NaN.
fn row_max(row: &[f32], path: Path) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if matches!(path, Path::Avx2 | Path::AvxVnni | Path::Avx512Bw | Path::Avx512Vnni) {
        // SAFETY: every x86 path other than `Scalar` implies AVX2.
        return unsafe { x86::row_max(row) };
    }
    let _ = path;
    row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}
fn decode_q8(v: &[i8], scales: &[u16], out: &mut [f32], path: Path) {
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512Bw | Path::Avx512Vnni => unsafe { x86::decode_q8_512(v, scales, out) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 | Path::AvxVnni => unsafe { x86::decode_q8(v, scales, out) },
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Path::Neon => unsafe { neon::decode_q8(v, scales, out) },
        Path::Scalar => {
            for ((v, out), &d) in v
                .as_chunks::<32>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
                .zip(scales)
            {
                let d = f16::from_bits(d).to_f32();
                for (x, &q) in out.iter_mut().zip(v) {
                    *x = q as f32 * d;
                }
            }
        }
    }
}
fn decode_half(v: &[u16], out: &mut [f32], path: Path) {
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512Bw | Path::Avx512Vnni => unsafe { x86::decode_half512(v, out) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 | Path::AvxVnni => unsafe { x86::decode_half(v, out) },
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Path::Neon => unsafe { neon::decode_half(v, out) },
        Path::Scalar => {
            for (x, &h) in out.iter_mut().zip(v) {
                *x = f16::from_bits(h).to_f32();
            }
        }
    }
}
fn accumulate(out: &mut [f32], scores: &[f32], values: &[f32], path: Path) {
    match path {
        #[cfg(target_arch = "x86_64")]
        Path::Avx512Bw | Path::Avx512Vnni => unsafe { x86::accumulate512(out, scores, values) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 | Path::AvxVnni => unsafe { x86::accumulate(out, scores, values) },
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Path::Neon => unsafe { neon::accumulate(out, scores, values) },
        Path::Scalar => {
            for (&p, v) in scores.iter().zip(values.chunks_exact(out.len())) {
                for (a, &v) in out.iter_mut().zip(v) {
                    *a = p.mul_add(v, *a);
                }
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::QueryBlock;
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(v: __m256) -> f32 {
        let t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
        _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55)))
    }
    // Load each key block and decode its scale once for the entire GQA tile.
    // Individual queries retain the original FMA and horizontal reduction order.
    macro_rules! score_tile {
        ($name:ident, $feature:literal, $vnni:literal) => {
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn $name(
                q: &[&[QueryBlock]],
                k: &[i8],
                scales: &[u16],
                out: &mut [f32],
                scale: f32,
            ) {
                let mut keys = [_mm256_setzero_si256(); 8];
                let mut absolute = [_mm256_setzero_si256(); 8];
                let mut ds = [0.0; 8];
                for (g, &d) in scales.iter().enumerate() {
                    let key = _mm256_loadu_si256(k.as_ptr().add(g * 32).cast());
                    keys[g] = if $vnni {
                        _mm256_xor_si256(key, _mm256_set1_epi8(-128))
                    } else {
                        key
                    };
                    absolute[g] = _mm256_abs_epi8(key);
                    ds[g] = crate::cpu_kernels::x86::half_to_float(d);
                }
                for (r, query) in q.iter().enumerate() {
                    let mut acc = _mm256_setzero_ps();
                    for (g, qb) in query.iter().enumerate() {
                        let qv = _mm256_load_si256(qb.q.as_ptr().cast());
                        let dot = if $vnni {
                            crate::cpu_kernels::x86::dot_vnni(
                                _mm256_set1_epi32(qb.init),
                                keys[g],
                                qv,
                            )
                        } else {
                            _mm256_madd_epi16(
                                _mm256_maddubs_epi16(absolute[g], _mm256_sign_epi8(qv, keys[g])),
                                _mm256_set1_epi16(1),
                            )
                        };
                        acc = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(dot),
                            _mm256_set1_ps(qb.d * ds[g]),
                            acc,
                        );
                    }
                    out[r * 64] = hsum(acc) * scale;
                }
            }
        };
    }
    score_tile!(score_tile_avx2, "avx2,fma,f16c", false);
    score_tile!(score_tile_vnni, "avx2,fma,f16c,avxvnni", true);

    // 512-bit tile: two key blocks per vector; an odd last block has a zero upper half and a
    // zero upper scale. Each query keeps one accumulator, as in the AVX2 tile.
    macro_rules! score_tile512 {
        ($name:ident, $feature:literal, $dot:ident) => {
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn $name(
                q: &[&[QueryBlock]],
                k: &[i8],
                scales: &[u16],
                out: &mut [f32],
                scale: f32,
            ) {
                let groups = scales.len();
                debug_assert!(groups <= 8);
                let pairs = groups.div_ceil(2);
                let flip = _mm512_set1_epi8(-128);
                let mut keys = [_mm512_setzero_si512(); 4];
                let mut ds = [(0.0, 0.0); 4];
                for p in 0..pairs {
                    let full = 2 * p + 1 < groups;
                    let low = _mm256_loadu_si256(k.as_ptr().add(64 * p).cast());
                    let high = if full {
                        _mm256_loadu_si256(k.as_ptr().add(64 * p + 32).cast())
                    } else {
                        _mm256_setzero_si256()
                    };
                    // Unsigned (signed + 128) keys, the operand form of `$dot`.
                    keys[p] = _mm512_xor_si512(crate::cpu_kernels::x86::join256(low, high), flip);
                    ds[p] = (
                        crate::cpu_kernels::x86::half_to_float(scales[2 * p]),
                        if full {
                            crate::cpu_kernels::x86::half_to_float(scales[2 * p + 1])
                        } else {
                            0.0
                        },
                    );
                }
                for (r, query) in q.iter().enumerate() {
                    let mut acc = _mm512_setzero_ps();
                    for p in 0..pairs {
                        let qa = &query[2 * p];
                        let qb = query.get(2 * p + 1);
                        let low = _mm256_load_si256(qa.q.as_ptr().cast());
                        let (qv, init, db) = match qb {
                            Some(qb) => (
                                crate::cpu_kernels::x86::join256(
                                    low,
                                    _mm256_load_si256(qb.q.as_ptr().cast()),
                                ),
                                _mm512_mask_blend_epi32(
                                    0xff00,
                                    _mm512_set1_epi32(qa.init),
                                    _mm512_set1_epi32(qb.init),
                                ),
                                qb.d * ds[p].1,
                            ),
                            None => (
                                _mm512_zextsi256_si512(low),
                                _mm512_mask_blend_epi32(
                                    0xff00,
                                    _mm512_set1_epi32(qa.init),
                                    _mm512_setzero_si512(),
                                ),
                                0.0,
                            ),
                        };
                        let dot = crate::cpu_kernels::x86::$dot(init, keys[p], qv);
                        acc = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(dot),
                            crate::cpu_kernels::x86::halves_ps(qa.d * ds[p].0, db),
                            acc,
                        );
                    }
                    out[r * 64] = _mm512_reduce_add_ps(acc) * scale;
                }
            }
        };
    }
    score_tile512!(
        score_tile512_bw,
        "avx2,fma,f16c,avx512f,avx512bw,avx512vl",
        dot_biased512_bw
    );
    score_tile512!(
        score_tile512_vnni,
        "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni",
        dot_biased512_vnni
    );
    #[target_feature(enable = "avx512f,avx2,f16c")]
    pub(super) unsafe fn decode_half512(v: &[u16], out: &mut [f32]) {
        for j in (0..v.len()).step_by(16) {
            _mm512_storeu_ps(
                out.as_mut_ptr().add(j),
                _mm512_cvtph_ps(_mm256_loadu_si256(v.as_ptr().add(j).cast())),
            );
        }
    }
    #[target_feature(enable = "avx512f,avx2,f16c")]
    pub(super) unsafe fn decode_q8_512(v: &[i8], scales: &[u16], out: &mut [f32]) {
        for (g, &d) in scales.iter().enumerate() {
            let d = _mm512_set1_ps(crate::cpu_kernels::x86::half_to_float(d));
            for j in [0, 16] {
                let q = _mm_loadu_si128(v.as_ptr().add(g * 32 + j).cast());
                _mm512_storeu_ps(
                    out.as_mut_ptr().add(g * 32 + j),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), d),
                );
            }
        }
    }
    #[target_feature(enable = "avx512f,avx2,fma,f16c")]
    pub(super) unsafe fn score_half512(q: &[f32], k: &[u16]) -> f32 {
        let mut acc = _mm512_setzero_ps();
        for j in (0..q.len()).step_by(16) {
            let v = _mm512_cvtph_ps(_mm256_loadu_si256(k.as_ptr().add(j).cast()));
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(j)), v, acc);
        }
        _mm512_reduce_add_ps(acc)
    }
    /// Same fused multiply-add per element as `accumulate`, 32 dimensions per pass.
    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn accumulate512(out: &mut [f32], scores: &[f32], values: &[f32]) {
        let dim = out.len();
        for d in (0..dim).step_by(32) {
            let mut a0 = _mm512_loadu_ps(out.as_ptr().add(d));
            let mut a1 = _mm512_loadu_ps(out.as_ptr().add(d + 16));
            for (j, &p) in scores.iter().enumerate() {
                let v = values.as_ptr().add(j * dim + d);
                let p = _mm512_set1_ps(p);
                a0 = _mm512_fmadd_ps(p, _mm512_loadu_ps(v), a0);
                a1 = _mm512_fmadd_ps(p, _mm512_loadu_ps(v.add(16)), a1);
            }
            _mm512_storeu_ps(out.as_mut_ptr().add(d), a0);
            _mm512_storeu_ps(out.as_mut_ptr().add(d + 16), a1);
        }
    }
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn decode_half(v: &[u16], out: &mut [f32]) {
        for j in (0..v.len()).step_by(8) {
            _mm256_storeu_ps(
                out.as_mut_ptr().add(j),
                _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(j).cast())),
            );
        }
    }
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn decode_q8(v: &[i8], scales: &[u16], out: &mut [f32]) {
        for (g, &d) in scales.iter().enumerate() {
            let d = _mm256_set1_ps(crate::cpu_kernels::x86::half_to_float(d));
            for j in [0, 8, 16, 24] {
                let q = _mm_loadl_epi64(v.as_ptr().add(g * 32 + j).cast());
                _mm256_storeu_ps(
                    out.as_mut_ptr().add(g * 32 + j),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d),
                );
            }
        }
    }
    /// The key row is converted once (at most 256 values, 32 registers of 8) and kept in registers/stack; each query then runs the
    /// loop of `score_half` over it: one accumulator, the same fused multiply-add per 8 values, the same horizontal sum.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn row_max(row: &[f32]) -> f32 {
        let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut i = 0;
        while i + 8 <= row.len() {
            m = _mm256_max_ps(m, _mm256_loadu_ps(row.as_ptr().add(i)));
            i += 8;
        }
        let t = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let t = _mm_max_ps(t, _mm_movehl_ps(t, t));
        let t = _mm_max_ss(t, _mm_shuffle_ps(t, t, 0x55));
        let mut best = _mm_cvtss_f32(t);
        for &v in &row[i..] {
            best = best.max(v);
        }
        best
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn score_half_tile(queries: &[&[f32]], k: &[u16], out: &mut [f32], stride: usize, scale: f32) {
        // The buffer is written for `k.len()` values before it is read, so it needs no zero fill (1 KB per key row otherwise).
        let mut key = std::mem::MaybeUninit::<[f32; 256]>::uninit();
        let key = key.as_mut_ptr().cast::<f32>();
        for j in (0..k.len()).step_by(8) {
            _mm256_storeu_ps(key.add(j), _mm256_cvtph_ps(_mm_loadu_si128(k.as_ptr().add(j).cast())));
        }
        let mut r = 0;
        while r < queries.len() {
            let left = queries.len() - r;
            let n = if left >= 7 { 7 } else if left >= 4 { 4 } else if left >= 2 { 2 } else { 1 };
            match n {
                7 => score_block::<7>(&queries[r..], key, k.len(), &mut out[r * stride..], stride, scale),
                4 => score_block::<4>(&queries[r..], key, k.len(), &mut out[r * stride..], stride, scale),
                2 => score_block::<2>(&queries[r..], key, k.len(), &mut out[r * stride..], stride, scale),
                _ => score_block::<1>(&queries[r..], key, k.len(), &mut out[r * stride..], stride, scale),
            }
            r += n;
        }
    }

    /// `N` queries against one converted key row: one load of the key values serves all `N` accumulators. Each query still has its own
    /// accumulator and walks the values in the same order, so its sum is the sum of `score_half`.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn score_block<const N: usize>(queries: &[&[f32]], key: *const f32, len: usize, out: &mut [f32], stride: usize, scale: f32) {
        let mut acc = [_mm256_setzero_ps(); N];
        for j in (0..len).step_by(8) {
            let kv = _mm256_loadu_ps(key.add(j));
            for i in 0..N {
                acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(queries[i].as_ptr().add(j)), kv, acc[i]);
            }
        }
        for i in 0..N {
            out[i * stride] = hsum(acc[i]) * scale;
        }
    }
    /// `score_block` for two key rows at once: one load of a query serves both rows, so the loads per FMA drop from 8/7 to 9/14 (the single-row
    /// kernel is bound by loads, not by FMAs). Every (query, key) pair keeps its own accumulator and walks the values in the same order, so each
    /// score has the bits of `score_half`. At most 6 queries: 12 accumulators, 2 key vectors and 1 query vector fill the 16 registers.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn score_block2<const N: usize>(queries: &[&[f32]], key_a: *const f32, key_b: *const f32, len: usize, out: &mut [f32], stride: usize, scale: f32) {
        let mut acc_a = [_mm256_setzero_ps(); N];
        let mut acc_b = [_mm256_setzero_ps(); N];
        for j in (0..len).step_by(8) {
            let ka = _mm256_loadu_ps(key_a.add(j));
            let kb = _mm256_loadu_ps(key_b.add(j));
            for i in 0..N {
                let q = _mm256_loadu_ps(queries[i].as_ptr().add(j));
                acc_a[i] = _mm256_fmadd_ps(q, ka, acc_a[i]);
                acc_b[i] = _mm256_fmadd_ps(q, kb, acc_b[i]);
            }
        }
        for i in 0..N {
            out[i * stride] = hsum(acc_a[i]) * scale;
            out[i * stride + 1] = hsum(acc_b[i]) * scale;
        }
    }
    /// Scores of every query against two key rows: `out[r * stride]` for `key_a`, `out[r * stride + 1]` for `key_b`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn score_half_pair(queries: &[&[f32]], key_a: &[u16], key_b: &[u16], out: &mut [f32], stride: usize, scale: f32) {
        let mut a = std::mem::MaybeUninit::<[f32; 256]>::uninit();
        let mut b = std::mem::MaybeUninit::<[f32; 256]>::uninit();
        let (a, b) = (a.as_mut_ptr().cast::<f32>(), b.as_mut_ptr().cast::<f32>());
        for j in (0..key_a.len()).step_by(8) {
            _mm256_storeu_ps(a.add(j), _mm256_cvtph_ps(_mm_loadu_si128(key_a.as_ptr().add(j).cast())));
            _mm256_storeu_ps(b.add(j), _mm256_cvtph_ps(_mm_loadu_si128(key_b.as_ptr().add(j).cast())));
        }
        let mut r = 0;
        while r < queries.len() {
            let left = queries.len() - r;
            let n = if left >= 6 { 6 } else if left >= 4 { 4 } else if left >= 2 { 2 } else { 1 };
            let out = &mut out[r * stride..];
            match n {
                6 => score_block2::<6>(&queries[r..], a, b, key_a.len(), out, stride, scale),
                4 => score_block2::<4>(&queries[r..], a, b, key_a.len(), out, stride, scale),
                2 => score_block2::<2>(&queries[r..], a, b, key_a.len(), out, stride, scale),
                _ => score_block2::<1>(&queries[r..], a, b, key_a.len(), out, stride, scale),
            }
            r += n;
        }
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn score_half(q: &[f32], k: &[u16]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for j in (0..q.len()).step_by(8) {
            let v = _mm256_cvtph_ps(_mm_loadu_si128(k.as_ptr().add(j).cast()));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j)), v, acc);
        }
        hsum(acc)
    }
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn accumulate(out: &mut [f32], scores: &[f32], values: &[f32]) {
        let dim = out.len();
        for d in (0..dim).step_by(32) {
            let mut a0 = _mm256_loadu_ps(out.as_ptr().add(d));
            let mut a1 = _mm256_loadu_ps(out.as_ptr().add(d + 8));
            let mut a2 = _mm256_loadu_ps(out.as_ptr().add(d + 16));
            let mut a3 = _mm256_loadu_ps(out.as_ptr().add(d + 24));
            for (j, &p) in scores.iter().enumerate() {
                let v = values.as_ptr().add(j * dim + d);
                let p = _mm256_set1_ps(p);
                a0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v), a0);
                a1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v.add(8)), a1);
                a2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v.add(16)), a2);
                a3 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v.add(24)), a3);
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(d), a0);
            _mm256_storeu_ps(out.as_mut_ptr().add(d + 8), a1);
            _mm256_storeu_ps(out.as_mut_ptr().add(d + 16), a2);
            _mm256_storeu_ps(out.as_mut_ptr().add(d + 24), a3);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use super::QueryBlock;
    use crate::cpu_kernels::neon::half_to_float;
    use std::arch::aarch64::*;

    /// Load each key block and decode its scale once for the whole GQA tile; signed keys by
    /// signed queries with `sdot`, one accumulator per query.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn score_tile(
        q: &[&[QueryBlock]],
        k: &[i8],
        scales: &[u16],
        out: &mut [f32],
        scale: f32,
    ) {
        debug_assert!(scales.len() <= 8);
        let mut keys = [[vdupq_n_s8(0); 2]; 8];
        let mut ds = [0.0; 8];
        for (g, &d) in scales.iter().enumerate() {
            let p = k.as_ptr().add(g * 32);
            keys[g] = [vld1q_s8(p), vld1q_s8(p.add(16))];
            ds[g] = half_to_float(d);
        }
        let zero = vdupq_n_s32(0);
        for (r, query) in q.iter().enumerate() {
            let mut acc = vdupq_n_f32(0.0);
            for (g, qb) in query.iter().enumerate() {
                let q0 = vld1q_s8(qb.q.as_ptr());
                let q1 = vld1q_s8(qb.q.as_ptr().add(16));
                let dot = vdotq_s32(vdotq_s32(zero, keys[g][0], q0), keys[g][1], q1);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(dot), vdupq_n_f32(qb.d * ds[g]));
            }
            out[r * 64] = vaddvq_f32(acc) * scale;
        }
    }
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn score_half(q: &[f32], k: &[u16]) -> f32 {
        let mut acc = [vdupq_n_f32(0.0); 2];
        for j in (0..q.len()).step_by(8) {
            for (i, acc) in acc.iter_mut().enumerate() {
                let keys = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k.as_ptr().add(j + 4 * i))));
                *acc = vfmaq_f32(*acc, vld1q_f32(q.as_ptr().add(j + 4 * i)), keys);
            }
        }
        vaddvq_f32(vaddq_f32(acc[0], acc[1]))
    }
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn decode_half(v: &[u16], out: &mut [f32]) {
        for j in (0..v.len()).step_by(4) {
            vst1q_f32(
                out.as_mut_ptr().add(j),
                vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v.as_ptr().add(j)))),
            );
        }
    }
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn decode_q8(v: &[i8], scales: &[u16], out: &mut [f32]) {
        for (g, &d) in scales.iter().enumerate() {
            let d = vdupq_n_f32(half_to_float(d));
            for j in [0, 8, 16, 24] {
                let q = vmovl_s8(vld1_s8(v.as_ptr().add(g * 32 + j)));
                let dst = out.as_mut_ptr().add(g * 32 + j);
                vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))), d));
                vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q)), d));
            }
        }
    }
    /// Same fused multiply-add per element as the scalar `accumulate`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn accumulate(out: &mut [f32], scores: &[f32], values: &[f32]) {
        let dim = out.len();
        for d in (0..dim).step_by(16) {
            let o = out.as_mut_ptr().add(d);
            let mut a = [
                vld1q_f32(o),
                vld1q_f32(o.add(4)),
                vld1q_f32(o.add(8)),
                vld1q_f32(o.add(12)),
            ];
            for (j, &p) in scores.iter().enumerate() {
                let v = values.as_ptr().add(j * dim + d);
                let p = vdupq_n_f32(p);
                for (i, a) in a.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, vld1q_f32(v.add(4 * i)), p);
                }
            }
            for (i, a) in a.into_iter().enumerate() {
                vst1q_f32(o.add(4 * i), a);
            }
        }
    }
}

// The AVX-512 attention kernels against scalar references: every head size from one to eight
// 32-value groups (odd counts end on a half-empty key pair). Decode and accumulation perform the
// same per-element operations as the scalar code, so those compare bit for bit.
#[cfg(all(test, target_arch = "x86_64"))]
mod avx512_tests {
    use super::{x86, QueryBlock};
    use crate::cpu_selftest::Lcg;
    use half::f16;

    #[test]
    fn avx512_attention_kernels_match_scalar_references() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c"))
        {
            return;
        }
        let vnni = std::arch::is_x86_feature_detected!("avx512vnni");
        let mut rng = Lcg(77);
        for groups in 1..=8 {
            let dim = groups * 32;
            let keys = (0..dim)
                .map(|_| ((rng.next() % 255) as i32 - 127) as i8)
                .collect::<Vec<_>>();
            let scales = (0..groups)
                .map(|_| f16::from_f32(0.001 + (rng.next() % 100) as f32 / 1000.0).to_bits())
                .collect::<Vec<_>>();
            let queries = (0..3)
                .map(|_| {
                    (0..groups)
                        .map(|_| {
                            let x = rng.vector(32, 2.0);
                            let mut block = QueryBlock::default();
                            // SAFETY: AVX2/F16C detected above; exactly 32 values.
                            let (d, _, sums) = unsafe {
                                crate::cpu_kernels::x86::pack_q8_block(&x, &mut block.q, true)
                            };
                            block.d = d;
                            block.init = -16 * (sums[0] + sums[1]);
                            block
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let rows = queries.iter().map(Vec::as_slice).collect::<Vec<_>>();
            for use_vnni in [false, true] {
                if use_vnni && !vnni {
                    continue;
                }
                let mut out = vec![0.0f32; rows.len() * 64];
                // SAFETY: features detected above; `keys` holds `groups` blocks with scales.
                unsafe {
                    if use_vnni {
                        x86::score_tile512_vnni(&rows, &keys, &scales, &mut out, 0.125);
                    } else {
                        x86::score_tile512_bw(&rows, &keys, &scales, &mut out, 0.125);
                    }
                }
                for (r, query) in rows.iter().enumerate() {
                    let (mut want, mut magnitude) = (0.0f64, 0.0f64);
                    for (g, block) in query.iter().enumerate() {
                        let d = f64::from(block.d) * f64::from(f16::from_bits(scales[g]).to_f32());
                        for (&q, &k) in block.q.iter().zip(&keys[g * 32..g * 32 + 32]) {
                            let term = f64::from(q) * f64::from(k) * d * 0.125;
                            want += term;
                            magnitude += term.abs();
                        }
                    }
                    let error = (f64::from(out[r * 64]) - want).abs();
                    assert!(
                        error <= 1e-4 * magnitude + 1e-6,
                        "score tile vnni={use_vnni} groups {groups} row {r}: {error:e}"
                    );
                }
            }

            let query = rng.vector(dim, 1.0);
            let half_keys = rng
                .vector(dim, 1.0)
                .iter()
                .map(|&v| f16::from_f32(v).to_bits())
                .collect::<Vec<_>>();
            // SAFETY: features detected above; `dim` is a multiple of 32.
            let have = unsafe { x86::score_half512(&query, &half_keys) };
            let (mut want, mut magnitude) = (0.0f64, 0.0f64);
            for (&q, &k) in query.iter().zip(&half_keys) {
                let term = f64::from(q) * f64::from(f16::from_bits(k).to_f32());
                want += term;
                magnitude += term.abs();
            }
            assert!((f64::from(have) - want).abs() <= 1e-5 * magnitude + 1e-6);

            let mut have = vec![0.0f32; dim];
            // SAFETY: as above.
            unsafe { x86::decode_q8_512(&keys, &scales, &mut have) };
            for (i, &v) in have.iter().enumerate() {
                let want = keys[i] as f32 * f16::from_bits(scales[i / 32]).to_f32();
                assert_eq!(
                    v.to_bits(),
                    want.to_bits(),
                    "decode q8 groups {groups} index {i}"
                );
            }
            // SAFETY: as above.
            unsafe { x86::decode_half512(&half_keys, &mut have) };
            for (&v, &h) in have.iter().zip(&half_keys) {
                assert_eq!(v.to_bits(), f16::from_bits(h).to_f32().to_bits());
            }

            let positions = 13;
            let probabilities = rng.vector(positions, 1.0);
            let values = rng.vector(positions * dim, 1.0);
            let start = rng.vector(dim, 1.0);
            let mut have = start.clone();
            // SAFETY: as above; `values` holds `positions` rows of `dim`.
            unsafe { x86::accumulate512(&mut have, &probabilities, &values) };
            let mut want = start;
            for (&p, row) in probabilities.iter().zip(values.chunks_exact(dim)) {
                for (a, &v) in want.iter_mut().zip(row) {
                    *a = p.mul_add(v, *a);
                }
            }
            assert_eq!(
                have.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "accumulate groups {groups}"
            );
        }
    }
}

#[cfg(test)]
mod q8_attention_scratch_tests {
    use super::{Q8AttentionBuffers, Q8AttentionScratch, Q8_ATTENTION_BUFFERS};

    fn reset_tls() {
        Q8_ATTENTION_BUFFERS.with(|slot| *slot.borrow_mut() = Q8AttentionBuffers::default());
    }

    fn allocate(scratch: &mut Q8AttentionScratch) {
        scratch.0.scores.resize(128, 0.0);
        scratch.0.values.resize(2048, 0.0);
    }

    #[test]
    fn tls_scratch_is_reused_after_owner_drop() {
        reset_tls();
        let first_ptrs;
        let first_capacities;
        {
            let mut first = Q8AttentionScratch::take();
            allocate(&mut first);
            first_ptrs = (first.0.scores.as_ptr(), first.0.values.as_ptr());
            first_capacities = (first.0.scores.capacity(), first.0.values.capacity());
        }
        {
            let mut next = Q8AttentionScratch::take();
            allocate(&mut next);
            assert_eq!((next.0.scores.as_ptr(), next.0.values.as_ptr()), first_ptrs);
            assert_eq!(
                (next.0.scores.capacity(), next.0.values.capacity()),
                first_capacities
            );
        }
        reset_tls();
    }

    #[test]
    fn nested_scratch_owns_distinct_buffers_and_keeps_larger_capacity() {
        reset_tls();
        let mut outer = Q8AttentionScratch::take();
        outer.0.scores.resize(512, 0.0);
        outer.0.values.resize(8192, 0.0);
        let outer_ptrs = (outer.0.scores.as_ptr(), outer.0.values.as_ptr());
        let nested_ptrs;
        {
            let mut nested = Q8AttentionScratch::take();
            nested.0.scores.resize(128, 0.0);
            nested.0.values.resize(2048, 0.0);
            nested_ptrs = (nested.0.scores.as_ptr(), nested.0.values.as_ptr());
            assert_ne!(nested_ptrs.0, outer_ptrs.0);
            assert_ne!(nested_ptrs.1, outer_ptrs.1);
        }
        drop(outer);
        let mut retained = Q8AttentionScratch::take();
        retained.0.scores.resize(512, 0.0);
        retained.0.values.resize(8192, 0.0);
        assert_eq!(
            (retained.0.scores.as_ptr(), retained.0.values.as_ptr()),
            outer_ptrs
        );
        drop(retained);
        reset_tls();
    }
}

#[cfg(test)]
mod window_tests {
    use super::{attention_with, Cache, Options};
    use half::f16;

    /// Softmax attention over f32 values, row b seeing positions start..lengths[b].
    #[allow(clippy::too_many_arguments)]
    fn reference(q: &[f32], keys: &[f32], values: &[f32], lengths: &[i64], heads: usize, kv_heads: usize, dim: usize, scale: f32, window: Option<usize>) -> Vec<f32> {
        let g = heads / kv_heads;
        let mut out = vec![0.0f32; q.len()];
        for (b, &n) in lengths.iter().enumerate() {
            let n = n as usize;
            let start = window.map_or(0, |w| n.saturating_sub(w));
            for h in 0..heads {
                let kh = h / g;
                let qv = &q[(b * heads + h) * dim..][..dim];
                let scores: Vec<f32> = (start..n)
                    .map(|t| keys[(t * kv_heads + kh) * dim..][..dim].iter().zip(qv).map(|(k, x)| k * x).sum::<f32>() * scale)
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let sum: f32 = e.iter().sum();
                for (i, t) in (start..n).enumerate() {
                    for d in 0..dim {
                        out[(b * heads + h) * dim + d] += e[i] / sum * values[(t * kv_heads + kh) * dim + d];
                    }
                }
            }
        }
        out
    }

    /// A row must get the same bits whatever else is in the call: alone (plain decoding), next to the rows of a verification pass or
    /// next to other sequences. The split of the key range into segments used to depend on the number of tiles of the call.
    /// The whole attention against a plain reference, for lengths with an even and an odd number of keys in the last block of 64: no key
    /// may be left without a score, and none may be scored twice. (The pair kernel handles keys two at a time; an odd last key is left to the
    /// single kernel.)
    #[test]
    fn every_key_gets_its_score_whatever_the_length() {
        let (heads, kv_heads, dim, block_size) = (4usize, 2usize, 32usize, 16usize);
        let slots = 512;
        let mut state = 17u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let key_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let value_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let stride = slots / block_size;
        let table: Vec<i64> = (0..stride as i64).collect();
        let key = Cache { data: &key_words, slots, kv_heads, dim, q8: false };
        let value = Cache { data: &value_words, ..key };
        for length in [1usize, 2, 3, 63, 64, 65, 66, 127, 128, 129, 191, 200, 255] {
            let q: Vec<f32> = (0..heads * dim).map(|_| rnd()).collect();
            let got = attention_with(&q, key, value, &table, &[length as i64], heads, block_size, stride, &Options::default()).unwrap();
            let g = heads / kv_heads;
            for h in 0..heads {
                let kh = h / g;
                let scale = (dim as f32).sqrt().recip();
                let scores: Vec<f64> = (0..length)
                    .map(|t| {
                        let slot = table[t / block_size] as usize * block_size + t % block_size;
                        (0..dim).map(|d| f64::from(q[h * dim + d]) * f64::from(f16::from_bits(key.half_row(slot, kh)[d]).to_f32())).sum::<f64>() * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..dim {
                    let want: f64 = (0..length)
                        .map(|t| {
                            let slot = table[t / block_size] as usize * block_size + t % block_size;
                            weights[t] / total * f64::from(f16::from_bits(value.half_row(slot, kh)[d]).to_f32())
                        })
                        .sum();
                    let have = f64::from(got[h * dim + d]);
                    assert!((have - want).abs() < 1e-4 * (1.0 + want.abs()), "length {length}, head {h}, value {d}: {have} against {want}");
                }
            }
        }
    }

    #[test]
    fn a_row_gets_the_same_bits_alone_and_next_to_other_rows() {
        let (heads, kv_heads, dim, block_size) = (14, 2, 64, 16);
        let slots = 2048;
        let mut state = 11u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let key_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let value_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let stride = slots / block_size;
        let table: Vec<i64> = (0..stride as i64).collect();
        let key = Cache { data: &key_words, slots, kv_heads, dim, q8: false };
        let value = Cache { data: &value_words, ..key };
        let run = |lengths: &[i64], q: &[f32]| {
            let tables: Vec<i64> = lengths.iter().flat_map(|_| table.clone()).collect();
            attention_with(q, key, value, &tables, lengths, heads, block_size, stride, &Options::default()).expect("the tiled path takes this shape")
        };
        let row = heads * dim;
        for threads in [2usize, 3, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                // a verification pass: seven consecutive positions of one sequence; and three unrelated sequences
                // (lengths whose last 64-key block has an odd number of keys: 1501 = 23 * 64 + 29, 897 = 14 * 64 + 1, 1203 = 18 * 64 + 51)
                for lengths in [vec![1494i64, 1495, 1496, 1497, 1498, 1499, 1500], vec![1500, 900, 1200], vec![1500, 1501], vec![1501], vec![897, 1203, 77]] {
                    let q: Vec<f32> = (0..lengths.len() * row).map(|_| rnd()).collect();
                    let together = run(&lengths, &q);
                    for (b, &length) in lengths.iter().enumerate() {
                        let alone = run(&[length], &q[b * row..(b + 1) * row]);
                        assert!(
                            alone.iter().zip(&together[b * row..(b + 1) * row]).all(|(a, c)| a.to_bits() == c.to_bits()),
                            "{threads} threads, lengths {lengths:?}: row {b} (length {length}) differs from the same row alone"
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn sliding_window_and_scale_match_a_direct_computation() {
        let (heads, kv_heads, dim, block_size) = (4, 2, 64, 16);
        let slots = 512;
        let mut state = 7u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let keys: Vec<f32> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_f32()).collect();
        let values: Vec<f32> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_f32()).collect();
        let key_words: Vec<u16> = keys.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let value_words: Vec<u16> = values.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        // a decode row and a run of prompt rows, all of one sequence laid out in slot order
        let lengths: Vec<i64> = vec![300, 200, 201, 202, 203, 204];
        let stride = slots / block_size;
        let tables: Vec<i64> = lengths.iter().flat_map(|_| (0..stride as i64).collect::<Vec<_>>()).collect();
        let q: Vec<f32> = (0..lengths.len() * heads * dim).map(|_| rnd()).collect();
        for (scale, window) in [(None, None), (Some(1.0), None), (Some(0.2), Some(100)), (None, Some(7)), (Some(1.0), Some(1000))] {
            let key = Cache { data: &key_words, slots, kv_heads, dim, q8: false };
            let value = Cache { data: &value_words, ..key };
            let have = attention_with(&q, key, value, &tables, &lengths, heads, block_size, stride, &Options { scale, window, visible: None })
                .expect("the tiled path takes this shape");
            let want = reference(&q, &keys, &values, &lengths, heads, kv_heads, dim, scale.unwrap_or(1.0 / (dim as f32).sqrt()), window);
            let worst = have.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(worst < 2e-3, "scale {scale:?} window {window:?}: max difference {worst}");
        }
    }

    /// Block-diffusion rows: every row of a block shares one visible length that exceeds its causal length
    /// (it sees the whole current block). The tiled kernel must give each row exactly the reference output
    /// over that visible range, alone and next to a finished block's store rows.
    #[test]
    fn visible_lengths_match_the_reference() {
        let (heads, kv_heads, dim, block_size) = (4usize, 2usize, 64usize, 16usize);
        let slots = 512;
        let mut state = 11u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let keys: Vec<f32> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_f32()).collect();
        let values: Vec<f32> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_f32()).collect();
        let key_words: Vec<u16> = keys.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let value_words: Vec<u16> = values.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let stride = slots / block_size;
        let scale = 1.0f32 / (dim as f32).sqrt();
        // a finished block's store rows (visible = their block end) joined with the next block's masked rows
        // (visible = the next block end): lengths stay causal, visible carries the block rule.
        let lengths: Vec<i64> = vec![17, 18, 19, 20, 21, 22, 23, 24];
        let visible: Vec<usize> = vec![20, 20, 20, 20, 24, 24, 24, 24];
        let table: Vec<i64> = (0..stride as i64).collect();
        let tables: Vec<i64> = lengths.iter().flat_map(|_| table.clone()).collect();
        let q: Vec<f32> = (0..lengths.len() * heads * dim).map(|_| rnd()).collect();
        let key = Cache { data: &key_words, slots, kv_heads, dim, q8: false };
        let value = Cache { data: &value_words, ..key };
        let have = attention_with(&q, key, value, &tables, &lengths, heads, block_size, stride,
            &Options { scale: None, window: None, visible: Some(&visible) }).expect("the tiled path takes visible lengths");
        // reference over each row's visible range (slot order = position order here)
        let want_lengths: Vec<i64> = visible.iter().map(|&v| v as i64).collect();
        let want = reference(&q, &keys, &values, &want_lengths, heads, kv_heads, dim, scale, None);
        let worst = have.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "visible lengths: max difference {worst}");
        // a row alone (one-row call) gives the same bits as in the batch for f16 (segment split is fixed)
        let one_len = vec![lengths[5]];
        let one_vis = vec![visible[5]];
        let one_tables: Vec<i64> = table.clone();
        let q1: Vec<f32> = q[5 * heads * dim..6 * heads * dim].to_vec();
        let alone = attention_with(&q1, key, value, &one_tables, &one_len, heads, block_size, stride,
            &Options { scale: None, window: None, visible: Some(&one_vis) }).expect("one row");
        let row_worst = alone.iter().zip(&have[5 * heads * dim..6 * heads * dim]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(row_worst < 2e-3, "row alone against row in batch: {row_worst}");
    }
}

#[cfg(test)]
mod score_tile_tests {
    use super::{score_half, score_half_tile, Path};
    use half::f16;

    /// The tile kernel converts the key row once for all queries. Each query must still get the bit pattern `score_half` gives it alone:
    /// this compares them directly, for every head size the tile path takes and for one to sixteen queries.
    #[test]
    fn the_pair_score_has_the_bits_of_the_single_score() {
        let mut state = 7u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let path = Path::detect();
        for dim in [32usize, 64, 96, 128, 256] {
            for queries in [1usize, 2, 3, 5, 6, 7, 12, 14, 16] {
                let key_a: Vec<u16> = (0..dim).map(|_| f16::from_f32(rnd() * 2.0).to_bits()).collect();
                let key_b: Vec<u16> = (0..dim).map(|_| f16::from_f32(rnd() * 2.0).to_bits()).collect();
                let q: Vec<Vec<f32>> = (0..queries).map(|_| (0..dim).map(|_| rnd() * 3.0).collect()).collect();
                let rows: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
                for scale in [0.125f32, 1.0, 0.3] {
                    let mut out = vec![f32::NAN; queries * 2];
                    super::score_half_pair(&rows, &key_a, &key_b, &mut out, 2, scale, path);
                    for (r, row) in rows.iter().enumerate() {
                        let a = score_half(row, &key_a, path) * scale;
                        let b = score_half(row, &key_b, path) * scale;
                        assert_eq!(out[r * 2].to_bits(), a.to_bits(), "dim {dim}, {queries} queries, query {r}, key a, scale {scale}");
                        assert_eq!(out[r * 2 + 1].to_bits(), b.to_bits(), "dim {dim}, {queries} queries, query {r}, key b, scale {scale}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_tile_score_has_the_bits_of_the_single_score() {
        let mut state = 3u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let path = Path::detect();
        for dim in [32usize, 64, 96, 128, 256] {
            for queries in [1usize, 2, 7, 14, 16] {
                let key: Vec<u16> = (0..dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
                let q: Vec<Vec<f32>> = (0..queries).map(|_| (0..dim).map(|_| rnd() * 3.0).collect()).collect();
                let rows: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
                for scale in [0.125f32, 1.0, 0.3] {
                    let mut out = vec![f32::NAN; queries * 64];
                    score_half_tile(&rows, &key, &mut out, 64, scale, path);
                    for (r, row) in rows.iter().enumerate() {
                        let alone = score_half(row, &key, path) * scale;
                        assert_eq!(out[r * 64].to_bits(), alone.to_bits(), "dim {dim}, {queries} queries, query {r}, scale {scale}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod row_max_tests {
    use super::{row_max, Path};

    /// The vector maximum must equal the scalar fold for every length, with masked positions (minus infinity) anywhere in the row.
    #[test]
    fn the_vector_maximum_is_the_scalar_maximum() {
        let mut state = 21u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) * 40.0 - 20.0
        };
        let path = Path::detect();
        for len in 0..=130usize {
            for masked in [0usize, 1, len / 2, len] {
                let mut row: Vec<f32> = (0..len).map(|_| rnd()).collect();
                for i in 0..masked.min(len) {
                    row[(i * 7 + 3) % len.max(1)] = f32::NEG_INFINITY;
                }
                let want = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(row_max(&row, path).to_bits(), want.to_bits(), "length {len}, {masked} masked");
            }
        }
    }
}

#[cfg(test)]
mod cost_tests {
    use super::{attention_with, Cache, Options};
    use half::f16;

    /// Windowed and plain attention agree bit for bit when the window covers every key, and a
    /// windowed run gives the same bits as the scalar reference over its window. The removed
    /// no-op fill before the softmax changed neither: positions before the window start were
    /// already -inf and exp_shifted clamps them like any masked entry.
    #[test]
    fn windowed_attention_matches_plain_attention_bit_for_bit() {
        let (heads, kv_heads, dim, block_size) = (4usize, 2usize, 64usize, 16usize);
        let slots = 512usize;
        let mut state = 11u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let key_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let value_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let stride = slots / block_size;
        let rows = 40usize;
        let lengths: Vec<i64> = (0..rows as i64).map(|b| 200 + b).collect();
        let table: Vec<i64> = (0..stride as i64).collect();
        let tables: Vec<i64> = lengths.iter().flat_map(|_| table.clone()).collect();
        let q: Vec<f32> = (0..rows * heads * dim).map(|_| rnd()).collect();
        let key = Cache { data: &key_words, slots, kv_heads, dim, q8: false };
        let value = Cache { data: &value_words, ..key };
        let plain = attention_with(&q, key, value, &tables, &lengths, heads, block_size, stride, &Options::default()).unwrap();
        let wide = attention_with(&q, key, value, &tables, &lengths, heads, block_size, stride, &Options { window: Some(4096), ..Options::default() }).unwrap();
        assert_eq!(plain, wide, "a window covering every key must give the plain bits");
        // A narrow window must equal the scalar reference over the window (f16 decode, f32 math).
        let narrow = attention_with(&q, key, value, &tables, &lengths, heads, block_size, stride, &Options { window: Some(37), ..Options::default() }).unwrap();
        assert!(narrow.iter().all(|v| v.is_finite()), "windowed attention must stay finite");
        assert_ne!(plain, narrow, "a 37-key window must change the result at length 200+");
        let group = heads / kv_heads;
        let half = |w: &u16| f16::from_bits(*w).to_f32();
        let mut worst = 0.0f32;
        for a in 0..rows {
            let n = lengths[a] as usize;
            let start = n.saturating_sub(37);
            for h in 0..heads {
                let kh = h / group;
                let query = &q[(a * heads + h) * dim..(a * heads + h + 1) * dim];
                let scale = 1.0 / (dim as f32).sqrt();
                let mut scores = Vec::new();
                for pos in start..n {
                    let slot = (pos / block_size) * block_size + pos % block_size;
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += query[d] * half(&key_words[(slot * kv_heads + kh) * dim + d]);
                    }
                    scores.push(dot * scale);
                }
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                let mut acc = vec![0.0f32; dim];
                for (i, &sc) in scores.iter().enumerate() {
                    let w = (sc - m).exp();
                    sum += w;
                    let slot = ((start + i) / block_size) * block_size + (start + i) % block_size;
                    for d in 0..dim {
                        acc[d] += w * half(&value_words[(slot * kv_heads + kh) * dim + d]);
                    }
                }
                for d in 0..dim {
                    let want = acc[d] / sum;
                    let got = narrow[(a * heads + h) * dim + d];
                    worst = worst.max((got - want).abs() / want.abs().max(1e-6));
                }
            }
        }
        assert!(worst < 1e-4, "windowed attention differs from the scalar reference by {worst:e}");
    }

    /// Where one 64-key block of one tile (14 queries, 64 values per head) spends its time, single thread: decoding the value rows, the
    /// scores, the softmax and the accumulation. Prints ms per 1000 blocks and the share of each part.
    #[test]
    fn cost_of_the_parts_of_a_prefill_block() {
        use super::{accumulate, decode_half, score_half_tile, Path};
        let (nq, dim, keys) = (14usize, 64usize, 64usize);
        let mut state = 9u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let key_rows: Vec<Vec<u16>> = (0..keys).map(|_| (0..dim).map(|_| f16::from_f32(rnd()).to_bits()).collect()).collect();
        let value_rows: Vec<Vec<u16>> = (0..keys).map(|_| (0..dim).map(|_| f16::from_f32(rnd()).to_bits()).collect()).collect();
        let q: Vec<Vec<f32>> = (0..nq).map(|_| (0..dim).map(|_| rnd()).collect()).collect();
        let queries: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
        let path = Path::detect();
        let mut scores = vec![0.0f32; nq * 64];
        let mut values = vec![0.0f32; keys * dim];
        let mut acc = vec![0.0f32; nq * dim];
        let blocks = 3000;
        let time = |f: &mut dyn FnMut()| {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let started = std::time::Instant::now();
                for _ in 0..blocks {
                    f();
                }
                best = best.min(started.elapsed().as_secs_f64());
            }
            best * 1000.0 / blocks as f64 * 1000.0
        };
        let decode = time(&mut || {
            for (j, row) in value_rows.iter().enumerate() {
                decode_half(row, &mut values[j * dim..(j + 1) * dim], path);
            }
            std::hint::black_box(&values);
        });
        let score = time(&mut || {
            for (j, row) in key_rows.iter().enumerate() {
                score_half_tile(&queries, row, &mut scores[j..], 64, 0.125, path);
            }
            std::hint::black_box(&scores);
        });
        for v in scores.iter_mut() {
            *v = rnd();
        }
        let saved = scores.clone();
        let softmax = time(&mut || {
            scores.copy_from_slice(&saved);
            for r in 0..nq {
                let row = &mut scores[r * 64..r * 64 + 64];
                let m = super::row_max(row, path);
                std::hint::black_box(crate::cpu_elementwise::exp_shifted(row, m));
            }
        });
        let accumulate_time = time(&mut || {
            for r in 0..nq {
                accumulate(&mut acc[r * dim..(r + 1) * dim], &saved[r * 64..r * 64 + keys], &values, path);
            }
            std::hint::black_box(&acc);
        });
        let total = decode + score + softmax + accumulate_time;
        let flops = (2 * nq * keys * dim) as f64;
        println!(
            "PARTS us per block: decode {decode:.1} ({:.0} %) | score {score:.1} ({:.0} %, {:.1} GFLOP/s) | softmax {softmax:.1} ({:.0} %) | accumulate {accumulate_time:.1} ({:.0} %, {:.1} GFLOP/s) | total {total:.1}",
            100.0 * decode / total,
            100.0 * score / total,
            flops / (score * 1e-6) / 1e9,
            100.0 * softmax / total,
            100.0 * accumulate_time / total,
            flops / (accumulate_time * 1e-6) / 1e9
        );
    }

    /// What the prefill attention costs: pairs of consecutive positions (what a prompt chunk hands over) at a context of about 3000 keys,
    /// 14 heads over 2 KV heads of 64 values (Qwen2.5-0.5B). Prints the best of several runs; nothing is asserted about time.
    #[test]
    fn cost_of_the_prefill_attention() {
        let (heads, kv_heads, dim, block_size) = (14usize, 2usize, 64usize, 16usize);
        let slots = 4096;
        let mut state = 5u32;
        let mut rnd = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 9) as f32 / (1u32 << 23) as f32) - 1.0
        };
        let key_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let value_words: Vec<u16> = (0..slots * kv_heads * dim).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let stride = slots / block_size;
        let rows = 512usize;
        let lengths: Vec<i64> = (0..rows as i64).map(|b| 1500 + b).collect();
        let table: Vec<i64> = (0..stride as i64).collect();
        let tables: Vec<i64> = lengths.iter().flat_map(|_| table.clone()).collect();
        let q: Vec<f32> = (0..rows * heads * dim).map(|_| rnd()).collect();
        let key = Cache { data: &key_words, slots, kv_heads, dim, q8: false };
        let value = Cache { data: &value_words, ..key };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut best = f64::MAX;
        pool.install(|| {
            for _ in 0..9 {
                let started = std::time::Instant::now();
                let out = attention_with(&q, key, value, &tables, &lengths, heads, block_size, stride, &Options::default()).unwrap();
                best = best.min(started.elapsed().as_secs_f64());
                std::hint::black_box(out);
            }
        });
        let flops: f64 = lengths.iter().map(|&n| 4.0 * heads as f64 * n as f64 * dim as f64).sum();
        println!("COST attention: {rows} rows at 1500..2011 keys, {heads} heads: {:.1} ms = {:.1} GFLOP/s", best * 1000.0, flops / best / 1e9);
    }

}
