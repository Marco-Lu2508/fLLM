//! Minimal safetensors reader for the codec weights: reads the header, seeks
//! to each tensor, and converts F32/BF16/F16 to Vec<f32>. No mmap dependency is
//! needed at this size (the full 12 Hz tokenizer file is 0.68 GB); the file is
//! read once at load.

use crate::{err, Result};
use std::collections::HashMap;
use std::io::Read;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: (usize, usize),
}

pub struct Safetensors {
    data: Vec<u8>,
    header: HashMap<String, TensorInfo>,
    header_len: usize,
}

fn dtype_bytes(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "F32" => 4,
        "F64" => 8,
        "BF16" | "F16" => 2,
        "I64" => 8,
        "I32" => 4,
        "I16" => 2,
        "I8" | "U8" => 1,
        "BOOL" => 1,
        _ => return err(format!("unsupported safetensors dtype {dtype:?}")),
    })
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let out: u32 = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: normalize.
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

impl Safetensors {
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        if data.len() < 8 {
            return err("safetensors file is too short");
        }
        let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > data.len() {
            return err("safetensors header runs past the end of the file");
        }
        let header_json = serde_json::from_slice::<serde_json::Value>(&data[8..8 + header_len])
            .map_err(|e| crate::Error(format!("invalid safetensors header: {e}")))?;
        let obj = header_json
            .as_object()
            .ok_or_else(|| crate::Error("safetensors header is not a JSON object".into()))?;
        let mut header = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v.get("dtype").and_then(|d| d.as_str()).unwrap_or("").to_string();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|s| s.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            let offsets = v.get("data_offsets").and_then(|s| s.as_array()).cloned().unwrap_or_default();
            let begin = offsets.first().and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let end = offsets.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            header.insert(name.clone(), TensorInfo { dtype, shape, offset: (begin, end) });
        }
        let _ = dtype_bytes("F32")?;
        Ok(Safetensors { data, header, header_len })
    }

    pub fn from_file(path: &str) -> Result<Self> {
        let mut f = std::fs::File::open(path).map_err(|e| crate::Error(format!("cannot open {path}: {e}")))?;
        let mut data = Vec::new();
        f.read_to_end(&mut data).map_err(|e| crate::Error(format!("cannot read {path}: {e}")))?;
        Self::from_bytes(data)
    }

    pub fn keys(&self) -> Vec<String> {
        let mut k: Vec<String> = self.header.keys().cloned().collect();
        k.sort();
        k
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.header.get(name)
    }

    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = match self.header.get(name) {
            Some(i) => i.clone(),
            None => return err(format!("tensor {name:?} not found in safetensors file")),
        };
        let n: usize = info.shape.iter().product::<usize>().max(1);
        if info.shape.is_empty() {
            // Scalar tensor (shape []): treat as one element below via product guard.
        }
        let start = 8 + self.header_len + info.offset.0;
        let end = 8 + self.header_len + info.offset.1;
        if end > self.data.len() {
            return err(format!("tensor {name:?} runs past the end of the safetensors file"));
        }
        let bytes = &self.data[start..end];
        let vals: Vec<f32> = match info.dtype.as_str() {
            "F32" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "BF16" => bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            "F16" => bytes
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            other => return err(format!("tensor {name:?} has dtype {other:?}, expected F32/BF16/F16")),
        };
        if vals.len() != n && !info.shape.is_empty() {
            return err(format!("tensor {name:?} has {} values, shape implies {n}", vals.len()));
        }
        Ok(vals)
    }

    /// Writes a safetensors file from named F32 tensors (used by tests to build
    /// a small random model; the production weights come from the Hub file).
    pub fn write_f32_file(path: &str, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        for (name, shape, data) in tensors {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let len = bytes.len();
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len]}),
            );
            offset += len;
            chunks.push(bytes);
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
            .map_err(|e| crate::Error(format!("cannot serialize safetensors header: {e}")))?;
        let mut f = std::fs::File::create(path).map_err(|e| crate::Error(format!("cannot create {path}: {e}")))?;
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| crate::Error(format!("cannot write {path}: {e}")))?;
        f.write_all(&header_bytes).map_err(|e| crate::Error(format!("cannot write {path}: {e}")))?;
        for c in &chunks {
            f.write_all(c).map_err(|e| crate::Error(format!("cannot write {path}: {e}")))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_and_read_round_trip() {
        let dir = std::env::temp_dir().join(format!("fllm-audio-safetensors-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.safetensors");
        let tensors = vec![
            ("a.weight".to_string(), vec![2, 3], vec![1.0, -2.5, 3.25, 0.0, 1e-6, 42.0]),
            ("b.bias".to_string(), vec![2], vec![0.5, -0.5]),
        ];
        Safetensors::write_f32_file(path.to_str().unwrap(), &tensors).unwrap();
        let st = Safetensors::from_file(path.to_str().unwrap()).unwrap();
        assert_eq!(st.get_f32("a.weight").unwrap(), tensors[0].2);
        assert_eq!(st.get_f32("b.bias").unwrap(), tensors[1].2);
        assert!(st.get_f32("missing").is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bf16_f16_conversion() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-9);
    }
}
