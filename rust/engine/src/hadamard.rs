//! Input rotations of Prism ML GGUF files (`prism.hadamard.*`, PrismML-Eng llama.cpp fork; Bonsai 2.5).
//!
//! The listed projections store `W' = W D H` instead of `W`: `D` is a diagonal of signs for the input width and `H` the
//! normalized Sylvester-Walsh-Hadamard matrix of a block of 1024 inputs (`H[r][c] = (-1)^popcount(r & c) / 32`, symmetric and its
//! own inverse), applied to every consecutive block of the input. A projection therefore reads `H D x` instead of `x`:
//!
//! 1. (`ssm_out` of the gated DeltaNet layers, when `gdn_v_grouped` is set) the value heads are reordered from the tiled order of
//!    the GGUF layout, head `r * nk + k`, to the grouped order of the checkpoint, head `k * rep + r`;
//! 2. the input is multiplied by the sign vector of its width (`sign_values`, one full-width vector per entry of `sign_widths`);
//! 3. every block of 1024 values goes through the fast Walsh-Hadamard transform, scaled by `1 / sqrt(1024)`.
//!
//! The token embedding (`inverse_weight_names`) stores the rotated rows `z = H D e`; a looked-up row is turned back with
//! `e = D (H z)` (the transform first, then the signs). Version 2 files tie the output head to the token embedding, whose input
//! then takes the forward rotation. The math follows `build_hadamard_input` and `build_embd_rows` of the fork.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The rotation one projection applies to its input rows.
#[derive(Debug)]
pub struct InputTransform {
    block: usize,
    signs: Arc<Vec<f32>>,
    /// `(head width, key heads, value heads per key head)`: tiled to grouped value-head order before the rotation
    perm: Option<(usize, usize, usize)>,
}

impl InputTransform {
    /// Input width the transform is for.
    pub fn width(&self) -> usize {
        self.signs.len()
    }

    /// Whether `other` computes the same rotation (sibling projections then share one rotated input).
    pub fn same(&self, other: &Self) -> bool {
        self.block == other.block && Arc::ptr_eq(&self.signs, &other.signs) && self.perm == other.perm
    }

    /// The rotated copy of `input` (`input.len() / cols` rows of `cols` values).
    pub fn apply(&self, input: &[f32], cols: usize) -> Result<Vec<f32>, String> {
        if cols != self.width() || !input.len().is_multiple_of(cols) {
            return Err(format!("Hadamard input of {} values does not match the width {}", input.len(), self.width()));
        }
        let mut out = vec![0.0f32; input.len()];
        let rotate = |(src, dst): (&[f32], &mut [f32])| self.apply_row(src, dst);
        if input.len() / cols >= 16 {
            use rayon::prelude::*;
            input.par_chunks_exact(cols).zip(out.par_chunks_exact_mut(cols)).for_each(rotate);
        } else {
            input.chunks_exact(cols).zip(out.chunks_exact_mut(cols)).for_each(rotate);
        }
        Ok(out)
    }

    fn apply_row(&self, src: &[f32], dst: &mut [f32]) {
        match self.perm {
            Some((hd, nk, rep)) => {
                for r in 0..rep {
                    for k in 0..nk {
                        let from = (r * nk + k) * hd;
                        let to = (k * rep + r) * hd;
                        dst[to..to + hd].copy_from_slice(&src[from..from + hd]);
                    }
                }
            }
            None => dst.copy_from_slice(src),
        }
        for (d, s) in dst.iter_mut().zip(self.signs.iter()) {
            *d *= s;
        }
        for chunk in dst.chunks_exact_mut(self.block) {
            fwht(chunk);
        }
    }
}

/// The inverse rotation of looked-up embedding rows: `e = D (H z)`.
#[derive(Debug)]
pub struct InverseTransform {
    block: usize,
    signs: Arc<Vec<f32>>,
}

impl InverseTransform {
    pub fn apply_row(&self, row: &mut [f32]) -> Result<(), String> {
        if row.len() != self.signs.len() {
            return Err(format!("Hadamard embedding row of {} values does not match the width {}", row.len(), self.signs.len()));
        }
        for chunk in row.chunks_exact_mut(self.block) {
            fwht(chunk);
        }
        for (v, s) in row.iter_mut().zip(self.signs.iter()) {
            *v *= s;
        }
        Ok(())
    }
}

/// In-place normalized fast Walsh-Hadamard transform of `x` (a power of two long), natural (Sylvester) order.
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let scale = (n as f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= scale;
    }
    let mut len = 1;
    while len < n {
        for base in (0..n).step_by(2 * len) {
            let (lo, hi) = x[base..base + 2 * len].split_at_mut(len);
            for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
                let (a, b) = (*u, *v);
                *u = a + b;
                *v = a - b;
            }
        }
        len *= 2;
    }
}

/// The `prism.hadamard.*` description of a file.
#[derive(Debug)]
pub struct PrismHadamard {
    block: usize,
    signs: HashMap<usize, Arc<Vec<f32>>>,
    weights: HashSet<String>,
    inverse: HashSet<String>,
    gdn_perm: Option<(usize, usize, usize)>,
    /// one shared transform per (width, GDN reorder), so that siblings can be grouped
    transforms: HashMap<(usize, bool), Arc<InputTransform>>,
}

impl PrismHadamard {
    /// `None` for files without `prism.hadamard.version`; an error for a description this engine does not implement.
    pub fn from_metadata(meta: &Map<String, Value>) -> Result<Option<Self>, String> {
        let get = |k: &str| meta.get(&format!("prism.hadamard.{k}"));
        let Some(version) = get("version").and_then(Value::as_u64) else {
            return Ok(None);
        };
        if !matches!(version, 1 | 2) {
            return Err(format!("prism.hadamard.version {version} is not supported (1 and 2 are)"));
        }
        let text = |k: &str| get(k).and_then(Value::as_str).unwrap_or("");
        if text("transform") != "normalized-sylvester-walsh-hadamard" || text("axis") != "input-last-dimension" {
            return Err(format!(
                "prism.hadamard transform '{}' along '{}' is not supported",
                text("transform"),
                text("axis")
            ));
        }
        let block = get("block_size").and_then(Value::as_u64).unwrap_or(0) as usize;
        if block < 2 || !block.is_power_of_two() {
            return Err(format!("prism.hadamard.block_size {block} is not a power of two"));
        }
        let names = |k: &str| -> HashSet<String> {
            get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect()).unwrap_or_default()
        };
        let mut weights = names("weight_names");
        let inverse = names("inverse_weight_names");
        if inverse.iter().any(|n| n != "token_embd.weight") {
            return Err("prism.hadamard.inverse_weight_names may only name token_embd.weight".into());
        }
        let tied = get("tied_output").and_then(Value::as_bool).unwrap_or(false);
        if version == 2 && !tied {
            return Err("prism.hadamard version 2 requires tied_output".into());
        }
        if version == 2 {
            // the tied head reads the forward rotation of its input
            weights.insert("token_embd.weight".into());
        }
        let widths: Vec<usize> =
            get("sign_widths").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|w| w as usize).collect()).unwrap_or_default();
        let explicit = match text("sign_mode") {
            "explicit" => true,
            "identity" => false,
            other => return Err(format!("prism.hadamard.sign_mode '{other}' is not supported")),
        };
        let values: Vec<f32> = if explicit {
            get("sign_values").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).map(|v| v as f32).collect()).unwrap_or_default()
        } else {
            Vec::new()
        };
        if explicit && values.len() != widths.iter().sum::<usize>() {
            return Err(format!("prism.hadamard.sign_values has {} entries for widths {widths:?}", values.len()));
        }
        if explicit && values.iter().any(|&v| v != 1.0 && v != -1.0) {
            return Err("prism.hadamard.sign_values must be +1 or -1".into());
        }
        let mut signs = HashMap::new();
        let mut at = 0;
        for &w in &widths {
            if w == 0 || !w.is_multiple_of(block) {
                return Err(format!("prism.hadamard sign width {w} is not a multiple of the block size {block}"));
            }
            let vector = if explicit { values[at..at + w].to_vec() } else { vec![1.0; w] };
            at += w;
            signs.insert(w, Arc::new(vector));
        }
        let gdn_perm = if get("gdn_v_grouped").and_then(Value::as_bool).unwrap_or(false) {
            let arch = meta.get("general.architecture").and_then(Value::as_str).unwrap_or("");
            let int = |k: &str| meta.get(&format!("{arch}.{k}")).and_then(Value::as_u64).map(|v| v as usize);
            let (Some(rank), Some(groups), Some(inner)) = (int("ssm.time_step_rank"), int("ssm.group_count"), int("ssm.inner_size")) else {
                return Err("prism.hadamard.gdn_v_grouped needs ssm.time_step_rank, ssm.group_count and ssm.inner_size".into());
            };
            if rank == 0 || groups == 0 || !rank.is_multiple_of(groups) || !inner.is_multiple_of(rank) {
                return Err(format!("prism.hadamard.gdn_v_grouped: {rank} value heads in {groups} groups, width {inner}"));
            }
            let rep = rank / groups;
            (rep > 1).then_some((inner / rank, groups, rep))
        } else {
            None
        };
        let mut transforms = HashMap::new();
        for (&w, s) in &signs {
            for reorder in [false, true] {
                let perm = if reorder { gdn_perm.filter(|(hd, nk, rep)| hd * nk * rep == w) } else { None };
                if reorder && perm.is_none() {
                    continue;
                }
                transforms.insert((w, reorder), Arc::new(InputTransform { block, signs: s.clone(), perm }));
            }
        }
        Ok(Some(Self { block, signs, weights, inverse, gdn_perm, transforms }))
    }

    /// The rotation of the projection stored as `tensor` (the full name, `blk.0.attn_qkv.weight`) with `cols` inputs.
    pub fn transform(&self, tensor: &str, cols: usize) -> Result<Option<Arc<InputTransform>>, String> {
        if !self.weights.contains(tensor) {
            return Ok(None);
        }
        let reorder = self.gdn_perm.is_some() && tensor.ends_with(".ssm_out.weight");
        self.transforms
            .get(&(cols, reorder))
            .cloned()
            .map(Some)
            .ok_or_else(|| format!("prism.hadamard: no sign vector of width {cols} for {tensor}"))
    }

    /// The inverse rotation of the embedding table `tensor` with rows of `cols` values.
    pub fn inverse(&self, tensor: &str, cols: usize) -> Result<Option<Arc<InverseTransform>>, String> {
        if !self.inverse.contains(tensor) {
            return Ok(None);
        }
        let signs = self.signs.get(&cols).ok_or_else(|| format!("prism.hadamard: no sign vector of width {cols} for {tensor}"))?;
        Ok(Some(Arc::new(InverseTransform { block: self.block, signs: signs.clone() })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn hadamard_entry(r: usize, c: usize, n: usize) -> f32 {
        let sign = if (r & c).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
        sign / (n as f32).sqrt()
    }

    #[test]
    fn fwht_is_the_normalized_sylvester_matrix_and_its_own_inverse() {
        let n = 16;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = x.clone();
        fwht(&mut y);
        for (r, &got) in y.iter().enumerate() {
            let want: f32 = (0..n).map(|c| hadamard_entry(r, c, n) * x[c]).sum();
            assert!((got - want).abs() < 1e-5, "row {r}: {got} vs {want}");
        }
        fwht(&mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    fn meta(gdn: bool) -> Map<String, Value> {
        let Value::Object(m) = json!({
            "general.architecture": "qwen35",
            "qwen35.ssm.time_step_rank": 4,
            "qwen35.ssm.group_count": 2,
            "qwen35.ssm.inner_size": 16,
            "prism.hadamard.version": 1,
            "prism.hadamard.block_size": 8,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension",
            "prism.hadamard.sign_mode": "explicit",
            "prism.hadamard.sign_widths": [8, 16],
            "prism.hadamard.sign_values": [1, -1, 1, 1, -1, -1, 1, -1,  1, 1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, 1, 1, -1, -1],
            "prism.hadamard.weight_names": ["blk.0.ssm_out.weight", "blk.0.ffn_up.weight", "output.weight"],
            "prism.hadamard.inverse_weight_names": ["token_embd.weight"],
            "prism.hadamard.gdn_v_grouped": gdn,
        }) else {
            unreachable!()
        };
        m
    }

    #[test]
    fn a_rotated_projection_gives_the_plain_result() {
        let p = PrismHadamard::from_metadata(&meta(false)).unwrap().unwrap();
        let t = p.transform("blk.0.ffn_up.weight", 16).unwrap().expect("listed");
        assert!(p.transform("blk.0.attn_q.weight", 16).unwrap().is_none());
        // W' = W (H D)^-1 = W D H: a stored row is w' = H (D w) (H is symmetric). Then W' (H D x) = W x for any W and x.
        let x: Vec<f32> = (0..16).map(|i| i as f32 - 7.5).collect();
        let w: Vec<f32> = (0..16).map(|i| ((i * 5) % 7) as f32 - 3.0).collect();
        let mut w_rot: Vec<f32> = w.iter().zip(p.signs[&16].iter()).map(|(v, s)| v * s).collect();
        for chunk in w_rot.as_chunks_mut::<8>().0 {
            fwht(chunk);
        }
        let xr = t.apply(&x, 16).unwrap();
        let plain: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let rotated: f32 = w_rot.iter().zip(&xr).map(|(a, b)| a * b).sum();
        assert!((plain - rotated).abs() < 1e-3, "{plain} vs {rotated}");
        // the embedding inverse undoes the forward rotation of a row: z = H D e  ->  D (H z) = e
        let inv = p.inverse("token_embd.weight", 16).unwrap().unwrap();
        let mut z = t.apply(&x, 16).unwrap();
        inv.apply_row(&mut z).unwrap();
        for (a, b) in x.iter().zip(&z) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn deltanet_outputs_are_regrouped_before_the_rotation() {
        let p = PrismHadamard::from_metadata(&meta(true)).unwrap().unwrap();
        let t = p.transform("blk.0.ssm_out.weight", 16).unwrap().unwrap();
        // 4 value heads of width 4 in 2 groups: tiled head r*2+k -> grouped head k*2+r
        assert_eq!(t.perm, Some((4, 2, 2)));
        let plain = p.transform("blk.0.ffn_up.weight", 16).unwrap().unwrap();
        assert!(!t.same(&plain));
        let x: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let mut regrouped = vec![0.0; 16];
        for (head, src) in [0usize, 2, 1, 3].iter().enumerate() {
            regrouped[head * 4..head * 4 + 4].copy_from_slice(&x[src * 4..src * 4 + 4]);
        }
        assert_eq!(t.apply(&x, 16).unwrap(), plain.apply(&regrouped, 16).unwrap());
    }
}
