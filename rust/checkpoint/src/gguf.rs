use crate::{packed_quant::PackedData, safetensors::Payload};
use std::io::{self, Write};
use std::sync::Arc;

#[derive(Clone)]
pub enum Meta {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    Strs(Vec<String>),
    U32s(Vec<u32>),
    F32s(Vec<f32>),
    Bools(Vec<bool>),
}
pub struct OutTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub source_dtype: String,
    pub dtype: String,
    pub data: Payload,
    pub packed: Option<Arc<PackedData>>,
    pub data_len: u64,
    pub source_for_output: Option<Vec<usize>>,
    /// Constant added to every element while converting (Gemma stores `1 + weight` for its norms).
    pub add: f32,
    /// Tensor data built in memory (little-endian, already in `dtype`); `data` is ignored.
    pub owned: Option<Vec<u8>>,
    /// Further source tensors appended after `data` (stacked experts); same dtype and layout.
    pub parts: Vec<Payload>,
}
fn put_str(w: &mut impl Write, s: &str) -> io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}
fn write_meta(w: &mut impl Write, key: &str, v: &Meta) -> io::Result<()> {
    put_str(w, key)?;
    match v {
        Meta::U32(x) => {
            w.write_all(&4u32.to_le_bytes())?;
            w.write_all(&x.to_le_bytes())?;
        }
        Meta::F32(x) => {
            w.write_all(&6u32.to_le_bytes())?;
            w.write_all(&x.to_le_bytes())?;
        }
        Meta::Bool(x) => {
            w.write_all(&7u32.to_le_bytes())?;
            w.write_all(&[*x as u8])?;
        }
        Meta::Str(x) => {
            w.write_all(&8u32.to_le_bytes())?;
            put_str(w, x)?;
        }
        Meta::Strs(xs) => {
            w.write_all(&9u32.to_le_bytes())?;
            w.write_all(&8u32.to_le_bytes())?;
            w.write_all(&(xs.len() as u64).to_le_bytes())?;
            for x in xs {
                put_str(w, x)?;
            }
        }
        Meta::U32s(xs) => {
            w.write_all(&9u32.to_le_bytes())?;
            w.write_all(&4u32.to_le_bytes())?;
            w.write_all(&(xs.len() as u64).to_le_bytes())?;
            for x in xs {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        Meta::F32s(xs) => {
            w.write_all(&9u32.to_le_bytes())?;
            w.write_all(&6u32.to_le_bytes())?;
            w.write_all(&(xs.len() as u64).to_le_bytes())?;
            for x in xs {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        Meta::Bools(xs) => {
            w.write_all(&9u32.to_le_bytes())?;
            w.write_all(&7u32.to_le_bytes())?;
            w.write_all(&(xs.len() as u64).to_le_bytes())?;
            for x in xs {
                w.write_all(&[*x as u8])?;
            }
        }
    }
    Ok(())
}
pub fn write_to(
    mut w: impl Write,
    metadata: &[(String, Meta)],
    tensors: &[OutTensor],
) -> io::Result<u64> {
    let mut header = Vec::new();
    header.write_all(b"GGUF")?;
    header.write_all(&3u32.to_le_bytes())?;
    header.write_all(&(tensors.len() as u64).to_le_bytes())?;
    header.write_all(&(metadata.len() as u64).to_le_bytes())?;
    for (k, v) in metadata {
        write_meta(&mut header, k, v)?;
    }
    let mut rel = 0u64;
    for t in tensors {
        put_str(&mut header, &t.name)?;
        header.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for d in &t.dims {
            header.write_all(&d.to_le_bytes())?;
        }
        let ty = match t.dtype.as_str() {
            "F32" => 0u32,
            "F16" => 1,
            "BF16" => 30,
            "MXFP4" => 39,
            "NVFP4" => 40,
            "Q8_0" => 8,
            other if fllm_gguf_probe::bnb::type_id_by_name(other).is_some() => fllm_gguf_probe::bnb::type_id_by_name(other).unwrap_or(0),
            "Q4Z32" => 0x8000_0010,
            "Q4Z64" => 0x8000_0011,
            "Q4Z128" => 0x8000_0012,
            "Q4ZP32" => 0x8000_0014,
            "Q4ZP64" => 0x8000_0015,
            "Q4ZP128" => 0x8000_0016,
            "Q8Z32" => 0x8000_0018,
            "Q8Z64" => 0x8000_0019,
            "Q8Z128" => 0x8000_001A,
            name if name.starts_with("MLXA") => crate::dequant_bits::mlx_dtype_id(name).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "unsupported MLX tensor dtype"))?,
            "FP8M" | "F8M" => 0x8000_0020,
            "EXL2" => 0x8000_0030,
            "EXL3" => 0x8000_0031,
            other => match crate::packed_quant::fp8b_dtype_id(other) {
                Some(id) => id,
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "unsupported GGUF tensor dtype",
                    ))
                }
            },
        };
        header.write_all(&ty.to_le_bytes())?;
        header.write_all(&rel.to_le_bytes())?;
        rel = rel.checked_add(t.data_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "GGUF tensor offset overflow")
        })?;
        rel = rel.checked_add(31).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "GGUF tensor alignment overflow",
            )
        })? & !31;
    }
    while header.len() % 32 != 0 {
        header.push(0);
    }
    w.write_all(&header)?;
    let mut written = header.len() as u64;
    for t in tensors {
        let pad = (32 - (written % 32)) % 32;
        if pad > 0 {
            w.write_all(&vec![0; pad as usize])?;
            written += pad;
        }
        let emitted = write_tensor(&mut w, t)?;
        if emitted != t.data_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tensor {} wrote {emitted} bytes but expected {}",
                    t.name, t.data_len
                ),
            ));
        }
        written = written.checked_add(emitted).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "GGUF file length overflow")
        })?;
    }
    Ok(written)
}
pub(crate) fn type_width(t: &str) -> io::Result<usize> {
    match t {
        "F32" => Ok(4),
        "F16" | "BF16" => Ok(2),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported source tensor dtype",
        )),
    }
}
pub(crate) fn write_tensor(w: &mut impl Write, t: &OutTensor) -> io::Result<u64> {
    if let Some(packed) = &t.packed {
        return write_packed(w, t, packed);
    }
    if let Some(bytes) = &t.owned {
        w.write_all(bytes)?;
        return Ok(bytes.len() as u64);
    }
    let mut total = write_bytes(w, t, t.data.as_slice(), t.source_for_output.as_deref())?;
    for part in &t.parts {
        total += write_bytes(w, t, part.as_slice(), None)?;
    }
    Ok(total)
}
fn write_bytes(
    w: &mut impl Write,
    t: &OutTensor,
    src: &[u8],
    order: Option<&[usize]>,
) -> io::Result<u64> {
    let sw = type_width(&t.source_dtype)?;
    if !src.len().is_multiple_of(sw) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "source tensor has incomplete scalar",
        ));
    }
    let convert = t.source_dtype != t.dtype || t.add != 0.0;
    if let Some(order) = order {
        let rows = order.len();
        if rows == 0 || !src.len().is_multiple_of(rows) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid tensor row permutation",
            ));
        }
        let row_src = src.len() / rows;
        if !row_src.is_multiple_of(sw) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "permuted tensor row has incomplete scalar",
            ));
        }
        let out_row = row_src * type_width(&t.dtype)? / sw;
        let mut batch = Vec::with_capacity(64 * 1024 + out_row);
        for &source_row in order {
            let start = source_row
                .checked_mul(row_src)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "row offset overflow"))?;
            let end = start
                .checked_add(row_src)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "row range overflow"))?;
            let row = src.get(start..end).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "row source index outside tensor",
                )
            })?;
            if !convert {
                batch.extend_from_slice(row);
            } else {
                for scalar in row.chunks_exact(sw) {
                    let v = to_f32(&t.source_dtype, scalar)? + t.add;
                    append_converted(&mut batch, &t.dtype, v)?;
                }
            }
            if batch.len() >= 64 * 1024 {
                w.write_all(&batch)?;
                batch.clear();
            }
        }
        if !batch.is_empty() {
            w.write_all(&batch)?;
        }
        return Ok((rows * out_row) as u64);
    }
    if !convert {
        w.write_all(src)?;
        return Ok(src.len() as u64);
    }
    let outw = type_width(&t.dtype)?;
    let elems = src.len() / sw;
    let mut output = Vec::with_capacity(16 * 1024 * outw);
    for chunk in src.chunks((16 * 1024 * sw).max(sw)) {
        output.clear();
        for scalar in chunk.chunks_exact(sw) {
            let v = to_f32(&t.source_dtype, scalar)? + t.add;
            append_converted(&mut output, &t.dtype, v)?;
        }
        w.write_all(&output)?;
    }
    Ok((elems * outw) as u64)
}
fn write_packed_fp8m(w: &mut impl Write, t: &OutTensor, p: &PackedData) -> io::Result<u64> {
    let (weight, scales, rows, cols) = p.fp8m_info().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "tensor cannot be stored as FP8M")
    })?;
    let bytes = weight.as_slice();
    if bytes.len() != rows * cols || scales.len() != rows {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "FP8M dimensions mismatch"));
    }
    if let Some(order) = &t.source_for_output {
        if order.len() != rows {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid packed row permutation"));
        }
        for &src in order {
            let row = &bytes[src * cols..(src + 1) * cols];
            w.write_all(row)?;
        }
        for &src in order {
            w.write_all(&scales[src].to_le_bytes())?;
        }
    } else {
        w.write_all(bytes)?;
        for &s in scales {
            w.write_all(&s.to_le_bytes())?;
        }
    }
    let total = bytes.len() + scales.len() * 2;
    if total as u64 != t.data_len {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "FP8M length mismatch"));
    }
    Ok(total as u64)
}

/// Block-wise FP8 (`FP8B`): the E4M3 codes of every matrix, then the f32 tile scales, then the trailer (layout: `fllm_gguf_probe::Fp8bLayout`).
/// A row permutation is applied to the code rows and, tile row by tile row, to the scales (`fp8b_tile_row_map`).
fn write_packed_fp8b(w: &mut impl Write, t: &OutTensor, p: &PackedData) -> io::Result<u64> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let id = crate::packed_quant::fp8b_dtype_id(&t.dtype).ok_or_else(|| bad("unknown FP8B dtype"))?;
    let layout = fllm_gguf_probe::Fp8bLayout::from_dims(id, &t.dims).ok_or_else(|| bad("invalid FP8B dimensions"))?;
    if layout.total_len() as u64 != t.data_len {
        return Err(bad("FP8B length mismatch"));
    }
    let blocks: Vec<&crate::symint::Fp8Block> = match p {
        PackedData::Fp8Block(b) => vec![b],
        PackedData::Concat { parts, .. } => parts
            .iter()
            .map(|part| part.fp8_block().ok_or_else(|| bad("non-FP8B part in stacked FP8B tensor")))
            .collect::<io::Result<_>>()?,
        _ => return Err(bad("tensor cannot be stored as FP8B")),
    };
    if blocks.len() != layout.slabs
        || blocks.iter().any(|b| {
            (b.rows(), b.cols(), b.block_rows(), b.block_cols()) != (layout.rows, layout.cols, layout.block_rows, layout.block_cols)
        })
    {
        return Err(bad("FP8B matrices do not match the tensor dimensions"));
    }
    let tile_map = match t.source_for_output.as_deref() {
        Some(order) if layout.slabs == 1 => Some(
            crate::packed_quant::fp8b_tile_row_map(order, layout.rows, layout.block_rows)
                .ok_or_else(|| bad("row permutation of an FP8B tensor cuts through tile rows"))?,
        ),
        Some(_) => return Err(bad("row permutation of stacked FP8B tensors")),
        None => None,
    };
    for b in &blocks {
        match t.source_for_output.as_deref() {
            Some(order) => {
                for &src in order {
                    w.write_all(&b.weight_bytes()[src * layout.cols..(src + 1) * layout.cols])?;
                }
            }
            None => w.write_all(b.weight_bytes())?,
        }
    }
    let tile_cols = layout.tile_cols();
    let mut scales = Vec::with_capacity(layout.tiles_per_slab() * 4);
    for b in &blocks {
        scales.clear();
        match &tile_map {
            Some(map) => {
                for &src in map {
                    for &s in &b.scales()[src * tile_cols..(src + 1) * tile_cols] {
                        scales.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
            None => {
                for &s in b.scales() {
                    scales.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        w.write_all(&scales)?;
    }
    w.write_all(&layout.trailer())?;
    Ok(layout.total_len() as u64)
}

fn write_packed(w: &mut impl Write, t: &OutTensor, p: &PackedData) -> io::Result<u64> {
    if t.dtype == "FP8M" || t.dtype == "F8M" {
        return write_packed_fp8m(w, t, p);
    }
    if crate::packed_quant::fp8b_dtype_id(&t.dtype).is_some() {
        return write_packed_fp8b(w, t, p);
    }
    if t.dtype == "EXL2" || t.dtype == "EXL3" {
        let wrong = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        let written = p.write_exl_blob(w, t.source_for_output.as_deref()).map_err(wrong)?;
        if written != t.data_len {
            return Err(wrong(format!("{} output length mismatch: wrote {written}, expected {}", t.dtype, t.data_len)));
        }
        return Ok(written);
    }
    if t.dtype == "NVFP4" {
        return write_packed_rows(w, t, |row, buf| p.encode_nvfp4_row(row, buf));
    }
    if t.dtype == "MXFP4" {
        return write_packed_rows(w, t, |row, buf| {
            p.mxfp4()
                .ok_or_else(|| "tensor cannot be stored as MXFP4".to_owned())?
                .encode_gguf_row(row, buf)
        });
    }
    if let Some(type_id) = fllm_gguf_probe::bnb::type_id_by_name(&t.dtype) {
        return write_packed_rows(w, t, |row, buf| p.encode_bnb_row(type_id, row, buf));
    }
    if t.dtype.starts_with("MLXA") {
        return write_packed_rows(w, t, |row, buf| {
            p.mlx()
                .ok_or_else(|| "tensor cannot be stored as MLXA".to_owned())?
                .encode_gguf_row(row, buf)
        });
    }
    if t.dtype == "Q8_0" {
        return write_packed_rows(w, t, |row, buf| {
            p.sym_int()
                .ok_or_else(|| "tensor cannot be stored as Q8_0".to_owned())?
                .encode_q8_0_row(row, buf)
        });
    }
    if t.dtype.starts_with("Q8ZP") {
        return write_packed_q8zp(w, t, p);
    }
    if t.dtype.starts_with("Q8Z") {
        return write_packed_rows(w, t, |row, buf| {
            p.gptq_q8z()
                .ok_or_else(|| "tensor cannot be stored as Q8Z".to_owned())?
                .encode_q8z_row(row, buf)
        });
    }
    if t.dtype.starts_with("Q4ZP") {
        return write_packed_q4zp(w, t, p);
    }
    if t.dtype.starts_with("Q4Z") {
        return write_packed_q4z(w, t, p);
    }
    let count = p.element_count();
    let width = type_width(&t.dtype)?;
    let expected = (count as u64).checked_mul(width as u64).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "packed output byte size overflow",
        )
    })?;
    if expected != t.data_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "packed tensor output length mismatch",
        ));
    }
    let out_row = if let Some(order) = &t.source_for_output {
        let n = order.len();
        if n == 0 || !count.is_multiple_of(n) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid packed row permutation",
            ));
        }
        count / n
    } else {
        0
    };
    if let Some(order) = &t.source_for_output {
        let mut values = vec![0f32; out_row];
        let mut bytes = Vec::with_capacity(out_row * width);
        for &row in order {
            let start = row.checked_mul(out_row).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "packed row offset overflow")
            })?;
            p.decode_f32_chunk(start, &mut values)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            bytes.clear();
            for &v in &values {
                append_converted(&mut bytes, &t.dtype, v)?;
            }
            w.write_all(&bytes)?;
        }
    } else {
        let chunk = 16 * 1024;
        let mut values = vec![0f32; chunk.min(count.max(1))];
        let mut bytes = Vec::with_capacity(values.len() * width);
        for start in (0..count).step_by(chunk) {
            let n = chunk.min(count - start);
            let values = &mut values[..n];
            p.decode_f32_chunk(start, values)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            bytes.clear();
            for &v in values.iter() {
                append_converted(&mut bytes, &t.dtype, v)?;
            }
            w.write_all(&bytes)?;
        }
    }
    Ok(expected)
}
/// Row-wise encoders (`NVFP4`, `Q8_0`): `encode(source_row, buf)` appends one output row, rows are reordered like the dense path.
fn write_packed_rows(
    w: &mut impl Write,
    t: &OutTensor,
    encode: impl Fn(usize, &mut Vec<u8>) -> Result<(), String>,
) -> io::Result<u64> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    // (stacked experts have a third dimension: all rows of all experts are written one after the other)
    let rows = t.dims.get(1..).filter(|d| !d.is_empty()).ok_or_else(|| bad(format!("{} tensor needs two dimensions", t.dtype)))?.iter().product::<u64>() as usize;
    let mut buf = Vec::new();
    let mut total = 0u64;
    for i in 0..rows {
        let src = match &t.source_for_output {
            Some(order) => *order.get(i).ok_or_else(|| bad("invalid packed row permutation".into()))?,
            None => i,
        };
        buf.clear();
        encode(src, &mut buf).map_err(bad)?;
        w.write_all(&buf)?;
        total += buf.len() as u64;
    }
    if total != t.data_len {
        return Err(bad(format!("{} output length mismatch: wrote {total}, expected {}", t.dtype, t.data_len)));
    }
    Ok(total)
}

/// 4-bit GPTQ weights with act-order as native `Q4ZP` rows followed by column permutation indices.
fn write_packed_q4zp(w: &mut impl Write, t: &OutTensor, p: &PackedData) -> io::Result<u64> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let group = p.q4zp_group().ok_or_else(|| bad("tensor cannot be stored as Q4ZP".into()))?;
    let perm = p.q4zp_perm().ok_or_else(|| bad("missing permutation table for Q4ZP".into()))?;
    let rows = *t.dims.get(1).ok_or_else(|| bad("Q4ZP tensor needs two dimensions".into()))? as usize;
    let row_bytes = p.element_count() / rows / group * (group / 2 + 3);
    let perm_bytes = perm.len() * 4;
    if (row_bytes * rows + perm_bytes) as u64 != t.data_len {
        return Err(bad("Q4ZP output length mismatch".into()));
    }
    let mut buf = Vec::with_capacity(row_bytes);
    for i in 0..rows {
        let src = match &t.source_for_output {
            Some(order) => *order.get(i).ok_or_else(|| bad("invalid packed row permutation".into()))?,
            None => i,
        };
        buf.clear();
        p.encode_q4zp_row(src, &perm, &mut buf).map_err(bad)?;
        w.write_all(&buf)?;
    }
    for &idx in &perm {
        w.write_all(&idx.to_le_bytes())?;
    }
    Ok(t.data_len)
}

/// 8-bit GPTQ weights with act-order as native `Q8ZP` rows followed by column permutation indices.
fn write_packed_q8zp(w: &mut impl Write, t: &OutTensor, p: &PackedData) -> io::Result<u64> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let group = p.gptq_q8zp_group().ok_or_else(|| bad("tensor cannot be stored as Q8ZP".into()))?;
    let perm = p.gptq_q8zp_perm().ok_or_else(|| bad("missing permutation table for Q8ZP".into()))?;
    let gptq = p.gptq_q8z().ok_or_else(|| bad("tensor cannot be stored as Q8ZP".into()))?;
    let rows = *t.dims.get(1).ok_or_else(|| bad("Q8ZP tensor needs two dimensions".into()))? as usize;
    let row_bytes = p.element_count() / rows / group * (group + 3);
    let perm_bytes = perm.len() * 4;
    if (row_bytes * rows + perm_bytes) as u64 != t.data_len {
        return Err(bad("Q8ZP output length mismatch".into()));
    }
    let mut buf = Vec::with_capacity(row_bytes);
    for i in 0..rows {
        let src = match &t.source_for_output {
            Some(order) => *order.get(i).ok_or_else(|| bad("invalid packed row permutation".into()))?,
            None => i,
        };
        buf.clear();
        gptq.encode_q8zp_row(src, &perm, &mut buf).map_err(bad)?;
        w.write_all(&buf)?;
    }
    for &idx in &perm {
        w.write_all(&idx.to_le_bytes())?;
    }
    Ok(t.data_len)
}

/// 4-bit AWQ / GPTQ weights as native `Q4Z` rows, one output row after the other (rows reordered like the dense path).
fn write_packed_q4z(w: &mut impl Write, t: &OutTensor, p: &PackedData) -> io::Result<u64> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let group = p.q4z_group().ok_or_else(|| bad("tensor cannot be stored as Q4Z".into()))?;
    let rows = t.dims.get(1..).filter(|d| !d.is_empty()).ok_or_else(|| bad("Q4Z tensor needs two dimensions".into()))?.iter().product::<u64>() as usize;
    let row_bytes = p.element_count() / rows / group * (group / 2 + 3);
    if (row_bytes * rows) as u64 != t.data_len {
        return Err(bad("Q4Z output length mismatch".into()));
    }
    let mut buf = Vec::with_capacity(row_bytes);
    for i in 0..rows {
        let src = match &t.source_for_output {
            Some(order) => *order.get(i).ok_or_else(|| bad("invalid packed row permutation".into()))?,
            None => i,
        };
        buf.clear();
        p.encode_q4z_row(src, &mut buf).map_err(bad)?;
        w.write_all(&buf)?;
    }
    Ok(t.data_len)
}
pub(crate) fn to_f32(dtype: &str, scalar: &[u8]) -> io::Result<f32> {
    Ok(match dtype {
        "F32" => f32::from_le_bytes(scalar.try_into().unwrap()),
        "F16" => half::f16::from_bits(u16::from_le_bytes(scalar.try_into().unwrap())).to_f32(),
        "BF16" => f32::from_bits((u16::from_le_bytes(scalar.try_into().unwrap()) as u32) << 16),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported source dtype",
            ))
        }
    })
}
pub(crate) fn append_converted(out: &mut Vec<u8>, dtype: &str, v: f32) -> io::Result<()> {
    match dtype {
        "F32" => out.extend_from_slice(&v.to_le_bytes()),
        "F16" => out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes()),
        "BF16" => {
            // round to nearest even
            let bits = v.to_bits();
            let rounded = if v.is_nan() {
                bits | 0x0040_0000
            } else {
                bits.wrapping_add(0x7fff + ((bits >> 16) & 1))
            };
            out.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported conversion output dtype",
            ))
        }
    }
    Ok(())
}

#[cfg(test)]
mod fp8b_tests {
    use super::*;
    use crate::symint::Fp8Block;

    fn payload(data: Vec<u8>) -> Payload {
        let len = data.len();
        Payload::Owned(Arc::new(data), 0..len)
    }

    fn f32s(bytes: &[u8]) -> Vec<f32> {
        bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }

    /// A 4 x 3 matrix with 2 x 2 tiles (grid 2 x 2, scales 1 2 / 3 4) written with the row order `order`.
    fn written(order: Option<Vec<usize>>) -> Result<(Vec<u8>, Vec<u8>), io::Error> {
        let codes: Vec<u8> = (0..12).map(|i| 0x30 + i as u8).collect();
        let block = Fp8Block::new(payload(codes.clone()), vec![1.0, 2.0, 3.0, 4.0], 4, 3, 2, 2).unwrap();
        let id = fllm_gguf_probe::fp8b_type_id(2, 2).unwrap();
        let layout = fllm_gguf_probe::Fp8bLayout::new(id, 3, 4, 1).unwrap();
        let t = OutTensor {
            name: "w.weight".into(),
            dims: vec![3, 4],
            source_dtype: "F32".into(),
            dtype: crate::packed_quant::fp8b_dtype_name(id),
            data: payload(Vec::new()),
            packed: Some(Arc::new(PackedData::Fp8Block(block))),
            data_len: layout.total_len() as u64,
            source_for_output: order,
            add: 0.0,
            owned: None,
            parts: Vec::new(),
        };
        let mut out = Vec::new();
        let n = write_tensor(&mut out, &t)?;
        assert_eq!(n as usize, layout.total_len());
        Ok((codes, out))
    }

    #[test]
    fn the_writer_stores_codes_f32_scales_and_the_trailer() {
        let (codes, out) = written(None).unwrap();
        assert_eq!(&out[..12], &codes[..]);
        assert_eq!(f32s(&out[12..28]), [1.0, 2.0, 3.0, 4.0]);
        let id = fllm_gguf_probe::fp8b_type_id(2, 2).unwrap();
        assert_eq!(&out[28..], &fllm_gguf_probe::Fp8bLayout::new(id, 3, 4, 1).unwrap().trailer());
    }

    #[test]
    fn a_row_permutation_of_whole_tile_rows_permutes_the_scale_rows() {
        let (codes, out) = written(Some(vec![2, 3, 0, 1])).unwrap();
        assert_eq!(&out[..12], &[&codes[6..], &codes[..6]].concat()[..]);
        assert_eq!(f32s(&out[12..28]), [3.0, 4.0, 1.0, 2.0]);
    }

    #[test]
    fn a_row_permutation_inside_the_tile_rows_keeps_the_scales_in_place() {
        let (codes, out) = written(Some(vec![1, 0, 3, 2])).unwrap();
        assert_eq!(&out[..3], &codes[3..6]);
        assert_eq!(&out[3..6], &codes[..3]);
        assert_eq!(f32s(&out[12..28]), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn a_row_permutation_that_cuts_tile_rows_is_refused() {
        assert!(written(Some(vec![1, 2, 0, 3])).is_err());
        assert!(crate::packed_quant::fp8b_tile_row_map(&[1, 2, 0, 3], 4, 2).is_none());
        assert_eq!(crate::packed_quant::fp8b_tile_row_map(&[2, 3, 0, 1], 4, 2), Some(vec![1, 0]));
        // a partial last tile row cannot swap places with a full one
        assert!(crate::packed_quant::fp8b_tile_row_map(&[2, 0, 1], 3, 2).is_none());
        assert_eq!(crate::packed_quant::fp8b_tile_row_map(&[1, 0, 2], 3, 2), Some(vec![0, 1]));
    }

    #[test]
    fn stacked_experts_are_written_matrix_after_matrix_with_their_own_scales() {
        let id = fllm_gguf_probe::fp8b_type_id(2, 2).unwrap();
        let layout = fllm_gguf_probe::Fp8bLayout::new(id, 3, 4, 3).unwrap();
        let mut parts = Vec::new();
        let mut want_codes = Vec::new();
        for e in 0..3u8 {
            let codes: Vec<u8> = (0..12).map(|i| e * 20 + i as u8).collect();
            want_codes.extend_from_slice(&codes);
            let scales = (0..4).map(|i| f32::from(e) * 10.0 + i as f32).collect();
            parts.push(PackedData::Fp8Block(Fp8Block::new(payload(codes), scales, 4, 3, 2, 2).unwrap()));
        }
        let t = OutTensor {
            name: "w_exps.weight".into(),
            dims: vec![3, 4, 3],
            source_dtype: "F32".into(),
            dtype: crate::packed_quant::fp8b_dtype_name(id),
            data: payload(Vec::new()),
            packed: Some(Arc::new(PackedData::Concat { parts, elements: 36, part_rows: 4 })),
            data_len: layout.total_len() as u64,
            source_for_output: None,
            add: 0.0,
            owned: None,
            parts: Vec::new(),
        };
        let mut out = Vec::new();
        assert_eq!(write_tensor(&mut out, &t).unwrap() as usize, layout.total_len());
        assert_eq!(&out[..36], &want_codes[..]);
        assert_eq!(f32s(&out[36..84]), [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0]);
        assert_eq!(fllm_gguf_probe::Fp8bLayout::parse(id, &out).unwrap(), layout);
    }
}
