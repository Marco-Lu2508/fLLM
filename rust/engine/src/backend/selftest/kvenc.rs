//! Encoder-agreement checks for the host-resident KV write-back
//! (`--kv-resident`): the device encoder writes the encoded rows and the
//! host copy receives those bytes, so host and device must encode to the
//! same bytes in every bit for every KV format (F16 rounding and
//! subnormals, INT8 scale and rounding of halves). The CPU backend is the
//! reference encoder; the device under test must match it exactly.
//! Random values plus extremes: zeros, signed zeros, subnormals, the
//! smallest normal, large magnitudes, exact .5 ties at the quantizer
//! scale, and infinities.
use super::*;
use crate::kv_format::{pack_kind, unpack_kind, KvFormat};

fn extreme_values(n: usize, rng: &mut Lcg) -> Vec<f32> {
    let mut v = rng.vector(n, 3.0);
    let extremes = [
        0.0f32, -0.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1e-42, -1e-42, 1e-38, 65504.0, -65504.0, 1e30, -1e30, 1.0, -1.0, 0.5, -0.5,
    ];
    for (i, &x) in extremes.iter().enumerate() {
        if i < n {
            v[i] = x;
        }
    }
    // Exact ties: values at (k + 0.5) * (amax/127) quantize on the rounding boundary.
    for i in (15..n).step_by(7) {
        v[i] = 0.375;
    }
    for i in (16..n).step_by(11) {
        v[i] = -0.375;
    }
    // A large outlier like real key channels, forcing small scales elsewhere.
    if n > 40 {
        v[40] = 500.0;
        v[41] = -500.0;
    }
    v
}

impl Tester<'_> {
    /// Exact byte comparison of `kv_cache_write` output between the device
    /// and the CPU reference encoder, per format in `kind`.
    fn kvenc_case(&mut self, kind: i32, dim: usize, block_size: usize, rows: usize) -> Result<Outcome, BackendError> {
        let (layers, layer, kv_heads) = (2usize, 1usize, 2usize);
        let pool_blocks = 9usize;
        let slots_total = pool_blocks * block_size;
        let (kf, vf) = unpack_kind(kind).unwrap_or((KvFormat::F16, KvFormat::F16));
        if kf.check_dim(dim).is_err() || vf.check_dim(dim).is_err() {
            return Err(BackendError::UnsupportedOperation("dim".into()));
        }
        let kv = kv_heads * dim;
        let mut slots: Vec<usize> = Vec::new();
        let mut s = 0usize;
        while slots.len() < rows {
            s = (s * 31 + 7) % slots_total;
            if !slots.contains(&s) {
                slots.push(s);
            }
        }
        let k = extreme_values(rows * kv, &mut Lcg(self.rng.0));
        let v = extreme_values(rows * kv, &mut Lcg(self.rng.0.wrapping_add(1)));
        let words = [kf.layer_words(slots_total, kv_heads, dim), vf.layer_words(slots_total, kv_heads, dim)];
        let op = |backend: &dyn Backend, stream: &mut dyn Stream, _ms: &mut f64| -> Result<Vec<f32>, BackendError> {
            let cache = backend.allocate_kv_cache(layers, pool_blocks, block_size, kv_heads, dim, dim, kind)?;
            let kb = put(backend, stream, &k)?;
            let vb = put(backend, stream, &v)?;
            stream.kv_cache_write(&cache, layer, &slots, &kb, &vb)?;
            let mut out = Vec::new();
            for (pool, w) in [(&cache.key_pool, words[0]), (&cache.value_pool, words[1])] {
                let mut bytes = vec![0u8; layers * w * 2];
                stream.download(&mut bytes, pool)?;
                out.extend(bytes.as_chunks::<2>().0.iter().map(|c| f32::from(u16::from_le_bytes(*c))));
            }
            Ok(out)
        };
        let (device, cpu, ms) = self.both(&op)?;
        // Exact: every encoded word must be identical.
        let mut first_diff = usize::MAX;
        for (i, (a, b)) in device.iter().zip(cpu.iter()).enumerate() {
            if a != b {
                first_diff = i;
                break;
            }
        }
        let err = if first_diff == usize::MAX { 0.0 } else { 1.0 };
        let mut outcome = Outcome { device: err, cpu: 0.0, tol: 0.0, cpu_tol: 0.0, ms };
        if first_diff != usize::MAX {
            outcome.device = f64::INFINITY;
            outcome.tol = 0.0;
            eprintln!(
                "kvenc mismatch at word {first_diff}: device {:04x} cpu {:04x}",
                device[first_diff].to_bits() as u16,
                cpu[first_diff].to_bits() as u16
            );
        }
        Ok(outcome)
    }

    pub(super) fn run_kvenc(&mut self) {
        use crate::kv_format::KvFormat as F;
        let formats = [
            F::F16, F::Bf16, F::F32, F::Q8_0, F::Int8, F::Fp8E5m2, F::Fp8E4m3, F::Q5_0, F::Q5_1, F::Q4_0, F::Q4_1, F::Iq4Nl, F::Nvfp4,
        ];
        for fmt in formats {
            let kind = pack_kind(fmt, fmt);
            for (dim, block_size) in [(64, 16), (128, 16)] {
                if fmt.check_dim(dim).is_err() {
                    continue;
                }
                for rows in [1usize, 5] {
                    let r = self.kvenc_case(kind, dim, block_size, rows);
                    self.record(
                        &format!("kv_encode {}", fmt.name()),
                        &format!("{rows} rows 2x{dim} block {block_size} exact bytes"),
                        r,
                    );
                }
            }
        }
        // Mixed key/value formats (the resident path encodes each side independently).
        for (kf, vf) in [(F::F16, F::Q8_0), (F::Q8_0, F::F16), (F::Q8_0, F::Int8)] {
            let kind = pack_kind(kf, vf);
            let r = self.kvenc_case(kind, 64, 16, 5);
            self.record(
                &format!("kv_encode {}/{}", kf.name(), vf.name()),
                "5 rows 2x64 block 16 exact bytes",
                r,
            );
        }
    }
}
