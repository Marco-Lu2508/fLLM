// Copyright 2024-2025 The HuggingFace Team. All rights reserved.
// Ported to pure Rust for fLLM from huggingface/diffusers
// `src/diffusers/schedulers/scheduling_unipc_multistep.py` (Apache-2.0).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

//! Pure-Rust `UniPCMultistepScheduler` supporting Wan flow-matching schedules
//! (`use_flow_sigmas = true`, `flow_shift`, `prediction_type = "flow_prediction"`,
//! `solver_order = 1..=3`, `solver_type = "bh1" | "bh2"`, `lower_order_final = true`).

use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct UniPcConfig {
    pub num_train_timesteps: usize,
    pub flow_shift: f64,
    pub use_flow_sigmas: bool,
    pub prediction_type: String,
    pub predict_x0: bool,
    pub solver_order: usize,
    pub solver_type: String,
    pub lower_order_final: bool,
    pub final_sigmas_type: String,
}

impl Default for UniPcConfig {
    fn default() -> Self {
        Self {
            num_train_timesteps: 1000,
            flow_shift: 3.0,
            use_flow_sigmas: true,
            prediction_type: "flow_prediction".to_owned(),
            predict_x0: true,
            solver_order: 2,
            solver_type: "bh2".to_owned(),
            lower_order_final: true,
            final_sigmas_type: "zero".to_owned(),
        }
    }
}

impl UniPcConfig {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let def = Self::default();
        let use_flow_sigmas = v
            .get("use_flow_sigmas")
            .and_then(Value::as_bool)
            .unwrap_or(def.use_flow_sigmas);
        if !use_flow_sigmas {
            return Err("UniPCMultistepScheduler: only use_flow_sigmas=true is supported for Wan".into());
        }
        let prediction_type = v
            .get("prediction_type")
            .and_then(Value::as_str)
            .unwrap_or(&def.prediction_type)
            .to_owned();
        if prediction_type != "flow_prediction" {
            return Err(format!(
                "UniPCMultistepScheduler: unsupported prediction_type '{prediction_type}' (expected 'flow_prediction')"
            ));
        }
        let solver_type = v
            .get("solver_type")
            .and_then(Value::as_str)
            .unwrap_or(&def.solver_type)
            .to_owned();
        if solver_type != "bh1" && solver_type != "bh2" {
            return Err(format!(
                "UniPCMultistepScheduler: unsupported solver_type '{solver_type}' (expected 'bh1' or 'bh2')"
            ));
        }
        let solver_order = v
            .get("solver_order")
            .and_then(Value::as_u64)
            .unwrap_or(def.solver_order as u64) as usize;
        if !(1..=3).contains(&solver_order) {
            return Err(format!(
                "UniPCMultistepScheduler: solver_order={solver_order} unsupported (expected 1..=3)"
            ));
        }
        let final_sigmas_type = v
            .get("final_sigmas_type")
            .and_then(Value::as_str)
            .unwrap_or(&def.final_sigmas_type)
            .to_owned();
        if final_sigmas_type != "zero" && final_sigmas_type != "sigma_min" {
            return Err(format!(
                "UniPCMultistepScheduler: unsupported final_sigmas_type '{final_sigmas_type}'"
            ));
        }
        Ok(Self {
            num_train_timesteps: v
                .get("num_train_timesteps")
                .and_then(Value::as_u64)
                .unwrap_or(def.num_train_timesteps as u64) as usize,
            flow_shift: v
                .get("flow_shift")
                .and_then(Value::as_f64)
                .unwrap_or(def.flow_shift),
            use_flow_sigmas,
            prediction_type,
            predict_x0: v
                .get("predict_x0")
                .and_then(Value::as_bool)
                .unwrap_or(def.predict_x0),
            solver_order,
            solver_type,
            lower_order_final: v
                .get("lower_order_final")
                .and_then(Value::as_bool)
                .unwrap_or(def.lower_order_final),
            final_sigmas_type,
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let v = crate::image_gen::loader::read_json(&dir.join("scheduler_config.json"))?;
        Self::from_json(&v)
    }
}

/// Solves a small dense linear system `A x = b` (n <= 3) via Gaussian elimination with partial pivoting.
fn solve_small(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, String> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut max_v = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > max_v {
                max_v = row[i].abs();
                piv = r;
            }
        }
        if max_v == 0.0 {
            return Err("UniPC: singular Vandermonde matrix".into());
        }
        a.swap(i, piv);
        b.swap(i, piv);
        let d = a[i][i];
        for r in (i + 1)..n {
            let f = a[r][i] / d;
            for c in i..n {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Ok(x)
}

pub struct UniPcScheduler {
    pub config: UniPcConfig,
    /// `[steps + 1]` float32 flow sigmas ending with `0.0` (or `sigma_min`).
    pub sigmas: Vec<f32>,
    /// `[steps]` integer timesteps matching `diffusers` `(sigmas * num_train_timesteps).astype(int64)`.
    pub timesteps: Vec<i64>,
    model_outputs: Vec<Option<Vec<f32>>>,
    last_sample: Option<Vec<f32>>,
    step_index: usize,
    lower_order_nums: usize,
    this_order: usize,
}

impl UniPcScheduler {
    pub fn new(config: UniPcConfig) -> Self {
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            model_outputs: Vec::new(),
            last_sample: None,
            step_index: 0,
            lower_order_nums: 0,
            this_order: 1,
        }
    }

    pub fn set_timesteps(&mut self, num_inference_steps: usize) -> Result<(), String> {
        if num_inference_steps == 0 {
            return Err("UniPCMultistepScheduler: steps must be >= 1".into());
        }
        let n_train = self.config.num_train_timesteps as f64;
        let shift = self.config.flow_shift;
        let start = 1.0f64;
        let end = 1.0f64 / n_train;
        let mut sigmas_f64 = Vec::with_capacity(num_inference_steps);
        for i in 0..num_inference_steps {
            let t = (i as f64) / (num_inference_steps as f64);
            let s = start + (end - start) * t;
            sigmas_f64.push(shift * s / (1.0 + (shift - 1.0) * s));
        }
        let eps = 1e-6f64;
        if (sigmas_f64[0] - 1.0).abs() < eps {
            sigmas_f64[0] -= eps;
        }
        self.timesteps = sigmas_f64.iter().map(|&s| (s * n_train) as i64).collect();
        let sigma_last = if self.config.final_sigmas_type == "sigma_min" {
            *sigmas_f64.last().unwrap()
        } else {
            0.0
        };
        sigmas_f64.push(sigma_last);
        self.sigmas = sigmas_f64.into_iter().map(|s| s as f32).collect();
        self.model_outputs = vec![None; self.config.solver_order];
        self.last_sample = None;
        self.step_index = 0;
        self.lower_order_nums = 0;
        self.this_order = 1;
        Ok(())
    }

    fn sigma_to_alpha_sigma(&self, sigma: f64) -> (f64, f64) {
        (1.0 - sigma, sigma)
    }

    fn convert_model_output(&self, model_output: &[f32], sample: &[f32]) -> Vec<f32> {
        let sigma = f64::from(self.sigmas[self.step_index]);
        if self.config.predict_x0 {
            let s = sigma as f32;
            sample
                .iter()
                .zip(model_output)
                .map(|(&x, &m)| x - s * m)
                .collect()
        } else {
            model_output.to_vec()
        }
    }

    #[allow(clippy::type_complexity)]
    fn compute_bh_coeffs(&self, h: f64, rks: &[f64], order: usize) -> Result<(f64, f64, Vec<f64>, Vec<Vec<f64>>), String> {
        let hh = if self.config.predict_x0 { -h } else { h };
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let mut factorial_i = 1.0f64;
        let b_h = if self.config.solver_type == "bh1" {
            hh
        } else {
            h_phi_1
        };
        let mut r = vec![vec![0.0f64; order]; order];
        let mut b = vec![0.0f64; order];
        for i in 1..=order {
            for (j, &rk) in rks.iter().enumerate() {
                r[i - 1][j] = rk.powi((i - 1) as i32);
            }
            b[i - 1] = h_phi_k * factorial_i / b_h;
            factorial_i *= (i + 1) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i;
        }
        Ok((h_phi_1, b_h, b, r))
    }

    fn uni_c_update(
        &self,
        model_t: &[f32],
        last_sample: &[f32],
        order: usize,
    ) -> Result<Vec<f32>, String> {
        let m0 = self.model_outputs.last().and_then(|o| o.as_deref()).ok_or("UniPC: missing m0 in corrector")?;
        let sigma_t_raw = f64::from(self.sigmas[self.step_index]);
        let sigma_s0_raw = f64::from(self.sigmas[self.step_index - 1]);
        let (alpha_t, sigma_t) = self.sigma_to_alpha_sigma(sigma_t_raw);
        let (alpha_s0, sigma_s0) = self.sigma_to_alpha_sigma(sigma_s0_raw);
        let lambda_t = alpha_t.ln() - sigma_t.ln();
        let lambda_s0 = alpha_s0.ln() - sigma_s0.ln();
        let h = lambda_t - lambda_s0;

        let mut rks = Vec::with_capacity(order);
        let mut d1s: Vec<Vec<f32>> = Vec::with_capacity(order.saturating_sub(1));
        for i in 1..order {
            let si = self.step_index - (i + 1);
            let mi = self.model_outputs[self.model_outputs.len() - (i + 1)]
                .as_deref()
                .ok_or("UniPC: missing history output in corrector")?;
            let (alpha_si, sigma_si) = self.sigma_to_alpha_sigma(f64::from(self.sigmas[si]));
            let lambda_si = alpha_si.ln() - sigma_si.ln();
            let rk = (lambda_si - lambda_s0) / h;
            rks.push(rk);
            let inv_rk = (1.0 / rk) as f32;
            d1s.push(mi.iter().zip(m0).map(|(&a, &b)| (a - b) * inv_rk).collect());
        }
        rks.push(1.0);
        let (h_phi_1, b_h, b, r) = self.compute_bh_coeffs(h, &rks, order)?;
        let rhos_c = if order == 1 {
            vec![0.5f64]
        } else {
            solve_small(r, b)?
        };
        let mut out = vec![0.0f32; last_sample.len()];
        let (c_x, c_m0, c_res) = if self.config.predict_x0 {
            ((sigma_t / sigma_s0) as f32, -(alpha_t * h_phi_1) as f32, -(alpha_t * b_h) as f32)
        } else {
            ((alpha_t / alpha_s0) as f32, -(sigma_t * h_phi_1) as f32, -(sigma_t * b_h) as f32)
        };
        let rho_last = rhos_c[order - 1] as f32;
        for idx in 0..out.len() {
            let x_t_ = c_x * last_sample[idx] + c_m0 * m0[idx];
            let mut corr = (model_t[idx] - m0[idx]) * rho_last;
            for (k, d1) in d1s.iter().enumerate() {
                corr += (rhos_c[k] as f32) * d1[idx];
            }
            out[idx] = x_t_ + c_res * corr;
        }
        Ok(out)
    }

    fn uni_p_update(&self, sample: &[f32], order: usize) -> Result<Vec<f32>, String> {
        let m0 = self.model_outputs.last().and_then(|o| o.as_deref()).ok_or("UniPC: missing m0 in predictor")?;
        let sigma_t_raw = f64::from(self.sigmas[self.step_index + 1]);
        let sigma_s0_raw = f64::from(self.sigmas[self.step_index]);
        let (alpha_t, sigma_t) = self.sigma_to_alpha_sigma(sigma_t_raw);
        let (alpha_s0, sigma_s0) = self.sigma_to_alpha_sigma(sigma_s0_raw);
        let lambda_t = alpha_t.ln() - sigma_t.ln();
        let lambda_s0 = alpha_s0.ln() - sigma_s0.ln();
        let h = lambda_t - lambda_s0;

        let mut rks = Vec::with_capacity(order);
        let mut d1s: Vec<Vec<f32>> = Vec::with_capacity(order.saturating_sub(1));
        for i in 1..order {
            let si = self.step_index - i;
            let mi = self.model_outputs[self.model_outputs.len() - (i + 1)]
                .as_deref()
                .ok_or("UniPC: missing history output in predictor")?;
            let (alpha_si, sigma_si) = self.sigma_to_alpha_sigma(f64::from(self.sigmas[si]));
            let lambda_si = alpha_si.ln() - sigma_si.ln();
            let rk = (lambda_si - lambda_s0) / h;
            rks.push(rk);
            let inv_rk = (1.0 / rk) as f32;
            d1s.push(mi.iter().zip(m0).map(|(&a, &b)| (a - b) * inv_rk).collect());
        }
        rks.push(1.0);
        let (h_phi_1, b_h, b, r) = self.compute_bh_coeffs(h, &rks, order)?;
        let rhos_p = if !d1s.is_empty() {
            if order == 2 {
                vec![0.5f64]
            } else {
                let sub_n = order - 1;
                let sub_r: Vec<Vec<f64>> = r.into_iter().take(sub_n).map(|row| row[..sub_n].to_vec()).collect();
                solve_small(sub_r, b[..sub_n].to_vec())?
            }
        } else {
            Vec::new()
        };
        let mut out = vec![0.0f32; sample.len()];
        let (c_x, c_m0, c_res) = if self.config.predict_x0 {
            ((sigma_t / sigma_s0) as f32, -(alpha_t * h_phi_1) as f32, -(alpha_t * b_h) as f32)
        } else {
            ((alpha_t / alpha_s0) as f32, -(sigma_t * h_phi_1) as f32, -(sigma_t * b_h) as f32)
        };
        for idx in 0..out.len() {
            let x_t_ = c_x * sample[idx] + c_m0 * m0[idx];
            let mut pred = 0.0f32;
            for (k, d1) in d1s.iter().enumerate() {
                pred += (rhos_p[k] as f32) * d1[idx];
            }
            out[idx] = x_t_ + c_res * pred;
        }
        Ok(out)
    }

    pub fn step(&mut self, model_output: &[f32], sample: &[f32]) -> Result<Vec<f32>, String> {
        if self.timesteps.is_empty() {
            return Err("UniPCMultistepScheduler: call set_timesteps before step".into());
        }
        if self.step_index >= self.timesteps.len() {
            return Err("UniPCMultistepScheduler: step called past end of schedule".into());
        }
        if model_output.len() != sample.len() {
            return Err(format!(
                "UniPCMultistepScheduler: model_output len {} != sample len {}",
                model_output.len(),
                sample.len()
            ));
        }

        let model_out_conv = self.convert_model_output(model_output, sample);
        let corrected_sample = if self.step_index > 0 {
            if let Some(last) = &self.last_sample {
                self.uni_c_update(&model_out_conv, last, self.this_order)?
            } else {
                sample.to_vec()
            }
        } else {
            sample.to_vec()
        };

        let n = self.model_outputs.len();
        for i in 0..n.saturating_sub(1) {
            self.model_outputs[i] = self.model_outputs[i + 1].take();
        }
        if n > 0 {
            self.model_outputs[n - 1] = Some(model_out_conv);
        }

        let order_cap = if self.config.lower_order_final {
            self.config.solver_order.min(self.timesteps.len() - self.step_index)
        } else {
            self.config.solver_order
        };
        self.this_order = order_cap.min(self.lower_order_nums + 1);
        if self.this_order == 0 {
            return Err("UniPCMultistepScheduler: invalid solver order 0".into());
        }

        let prev_sample = self.uni_p_update(&corrected_sample, self.this_order)?;
        self.last_sample = Some(corrected_sample);
        if self.lower_order_nums < self.config.solver_order {
            self.lower_order_nums += 1;
        }
        self.step_index += 1;
        Ok(prev_sample)
    }
}
