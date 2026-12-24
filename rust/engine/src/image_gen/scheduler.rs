//! Flow-Matching Euler discrete scheduler ported from Hugging Face `diffusers`
//! (`FlowMatchEulerDiscreteScheduler`, Apache-2.0).

use std::path::Path;

use serde_json::Value;

use super::loader::read_json;

/// Configuration loaded verbatim from `scheduler/scheduler_config.json`.
#[derive(Debug, Clone)]
pub struct FlowMatchEulerConfig {
    pub num_train_timesteps: f32,
    pub shift: f32,
    pub use_dynamic_shifting: bool,
    pub base_shift: f32,
    pub max_shift: f32,
    pub base_image_seq_len: f32,
    pub max_image_seq_len: f32,
    pub time_shift_type: String,
    pub shift_terminal: Option<f32>,
    pub invert_sigmas: bool,
}

impl FlowMatchEulerConfig {
    pub fn load(path: &Path) -> Result<Self, String> {
        let v = read_json(path)?;
        Ok(Self::from_json(&v))
    }

    pub fn from_json(v: &Value) -> Self {
        Self {
            num_train_timesteps: v.get("num_train_timesteps").and_then(Value::as_f64).unwrap_or(1000.0) as f32,
            shift: v.get("shift").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            use_dynamic_shifting: v.get("use_dynamic_shifting").and_then(Value::as_bool).unwrap_or(false),
            base_shift: v.get("base_shift").and_then(Value::as_f64).unwrap_or(0.5) as f32,
            max_shift: v.get("max_shift").and_then(Value::as_f64).unwrap_or(1.15) as f32,
            base_image_seq_len: v.get("base_image_seq_len").and_then(Value::as_f64).unwrap_or(256.0) as f32,
            max_image_seq_len: v.get("max_image_seq_len").and_then(Value::as_f64).unwrap_or(4096.0) as f32,
            time_shift_type: v
                .get("time_shift_type")
                .and_then(Value::as_str)
                .unwrap_or("exponential")
                .to_owned(),
            shift_terminal: v.get("shift_terminal").and_then(Value::as_f64).map(|x| x as f32),
            invert_sigmas: v.get("invert_sigmas").and_then(Value::as_bool).unwrap_or(false),
        }
    }

    pub fn default_for_z_image() -> Self {
        Self {
            num_train_timesteps: 1000.0,
            shift: 3.0,
            use_dynamic_shifting: false,
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 256.0,
            max_image_seq_len: 4096.0,
            time_shift_type: "exponential".to_owned(),
            shift_terminal: None,
            invert_sigmas: false,
        }
    }

    pub fn default_for_flux_schnell() -> Self {
        Self {
            num_train_timesteps: 1000.0,
            shift: 1.0,
            use_dynamic_shifting: false,
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 256.0,
            max_image_seq_len: 4096.0,
            time_shift_type: "exponential".to_owned(),
            shift_terminal: None,
            invert_sigmas: false,
        }
    }

    pub fn default_for_flux_dev() -> Self {
        Self {
            num_train_timesteps: 1000.0,
            shift: 3.0,
            use_dynamic_shifting: true,
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 256.0,
            max_image_seq_len: 4096.0,
            time_shift_type: "exponential".to_owned(),
            shift_terminal: None,
            invert_sigmas: false,
        }
    }

    pub fn default_for_flux2_klein() -> Self {
        Self {
            num_train_timesteps: 1000.0,
            shift: 3.0,
            use_dynamic_shifting: true,
            base_shift: 0.5,
            max_shift: 1.15,
            base_image_seq_len: 256.0,
            max_image_seq_len: 4096.0,
            time_shift_type: "exponential".to_owned(),
            shift_terminal: None,
            invert_sigmas: false,
        }
    }
}

/// Resolution-dependent shift `mu` from `diffusers.pipelines.z_image.pipeline_z_image.calculate_shift`.
pub fn calculate_shift(
    image_seq_len: usize,
    base_seq_len: f32,
    max_seq_len: f32,
    base_shift: f32,
    max_shift: f32,
) -> f32 {
    let m = (max_shift - base_shift) / (max_seq_len - base_seq_len);
    let b = base_shift - m * base_seq_len;
    (image_seq_len as f32) * m + b
}

/// Empirical shift `mu` from `diffusers.pipelines.flux2.pipeline_flux2_klein.compute_empirical_mu`.
pub fn compute_empirical_mu(image_seq_len: usize, num_steps: usize) -> f32 {
    let (a1, b1) = (8.738_095_24e-5_f64, 1.898_333_33_f64);
    let (a2, b2) = (0.000_169_27_f64, 0.456_666_66_f64);
    let seq = image_seq_len as f64;
    if image_seq_len > 4300 {
        return (a2 * seq + b2) as f32;
    }
    let m_200 = a2 * seq + b2;
    let m_10 = a1 * seq + b1;
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    (a * (num_steps as f64) + b) as f32
}

/// `get_default_z_image_sigmas(num_inference_steps)` from `diffusers`.
pub fn default_z_image_sigmas(num_inference_steps: usize) -> Vec<f32> {
    if num_inference_steps == 0 {
        return Vec::new();
    }
    if num_inference_steps == 1 {
        return vec![1.0];
    }
    let start = 1.0f32;
    let end = 1.0f32 / (num_inference_steps as f32);
    let step = (end - start) / ((num_inference_steps - 1) as f32);
    (0..num_inference_steps)
        .map(|i| {
            if i + 1 == num_inference_steps {
                end
            } else {
                start + step * (i as f32)
            }
        })
        .collect()
}

/// Discrete Euler scheduler state for flow matching.
#[derive(Debug, Clone)]
pub struct FlowMatchEulerScheduler {
    pub config: FlowMatchEulerConfig,
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl FlowMatchEulerScheduler {
    pub fn new(config: FlowMatchEulerConfig) -> Self {
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
        }
    }

    pub fn set_timesteps(&mut self, custom_sigmas: &[f32], mu: Option<f32>) -> Result<(), String> {
        if custom_sigmas.is_empty() {
            return Err("scheduler requires at least 1 sigma".to_owned());
        }
        let mut sigmas: Vec<f32> = if self.config.use_dynamic_shifting {
            let mu = mu.ok_or("`mu` is required when use_dynamic_shifting=true")?;
            custom_sigmas
                .iter()
                .map(|&s| match self.config.time_shift_type.as_str() {
                    "linear" => mu / (mu + (1.0 / s - 1.0)),
                    _ => {
                        let e = mu.exp();
                        e / (e + (1.0 / s - 1.0))
                    }
                })
                .collect()
        } else {
            let sh = self.config.shift;
            custom_sigmas
                .iter()
                .map(|&s| sh * s / (1.0 + (sh - 1.0) * s))
                .collect()
        };

        if let Some(terminal) = self.config.shift_terminal {
            let last = *sigmas.last().unwrap();
            let one_minus_last = 1.0 - last;
            let scale_factor = one_minus_last / (1.0 - terminal);
            for s in &mut sigmas {
                let one_minus_z = 1.0 - *s;
                *s = 1.0 - (one_minus_z / scale_factor);
            }
        }

        let timesteps: Vec<f32> = if self.config.invert_sigmas {
            sigmas = sigmas.into_iter().map(|s| 1.0 - s).collect();
            let ts = sigmas
                .iter()
                .map(|&s| s * self.config.num_train_timesteps)
                .collect();
            sigmas.push(1.0);
            ts
        } else {
            let ts = sigmas
                .iter()
                .map(|&s| s * self.config.num_train_timesteps)
                .collect();
            sigmas.push(0.0);
            ts
        };

        self.sigmas = sigmas;
        self.timesteps = timesteps;
        Ok(())
    }

    /// Computes one Euler step: `x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * model_output`.
    pub fn step(&self, model_output: &[f32], step_index: usize, sample: &[f32]) -> Result<Vec<f32>, String> {
        if step_index + 1 >= self.sigmas.len() {
            return Err(format!("scheduler step_index {step_index} out of bounds"));
        }
        if model_output.len() != sample.len() {
            return Err(format!(
                "scheduler step length mismatch: model_output={} sample={}",
                model_output.len(),
                sample.len()
            ));
        }
        let dt = self.sigmas[step_index + 1] - self.sigmas[step_index];
        Ok(sample
            .iter()
            .zip(model_output.iter())
            .map(|(&s, &m)| s + dt * m)
            .collect())
    }
}

/// Configuration for `EulerDiscreteScheduler` and `DDIMScheduler` (SDXL).
#[derive(Debug, Clone)]
pub struct SdxlSchedulerConfig {
    pub num_train_timesteps: usize,
    pub beta_start: f32,
    pub beta_end: f32,
    pub beta_schedule: String,
    pub prediction_type: String,
    pub timestep_spacing: String,
    pub steps_offset: usize,
    pub use_karras_sigmas: bool,
    pub set_alpha_to_one: bool,
}

impl SdxlSchedulerConfig {
    pub fn from_json(v: &Value) -> Self {
        Self {
            num_train_timesteps: v.get("num_train_timesteps").and_then(Value::as_u64).unwrap_or(1000) as usize,
            beta_start: v.get("beta_start").and_then(Value::as_f64).unwrap_or(0.00085) as f32,
            beta_end: v.get("beta_end").and_then(Value::as_f64).unwrap_or(0.012) as f32,
            beta_schedule: v.get("beta_schedule").and_then(Value::as_str).unwrap_or("scaled_linear").to_owned(),
            prediction_type: v.get("prediction_type").and_then(Value::as_str).unwrap_or("epsilon").to_owned(),
            timestep_spacing: v.get("timestep_spacing").and_then(Value::as_str).unwrap_or("leading").to_owned(),
            steps_offset: v.get("steps_offset").and_then(Value::as_u64).unwrap_or(1) as usize,
            use_karras_sigmas: v.get("use_karras_sigmas").and_then(Value::as_bool).unwrap_or(false),
            set_alpha_to_one: v.get("set_alpha_to_one").and_then(Value::as_bool).unwrap_or(false),
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        Ok(Self::from_json(&read_json(path)?))
    }

    pub fn default_for_sdxl() -> Self {
        Self {
            num_train_timesteps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
            beta_schedule: "scaled_linear".to_owned(),
            prediction_type: "epsilon".to_owned(),
            timestep_spacing: "leading".to_owned(),
            steps_offset: 1,
            use_karras_sigmas: false,
            set_alpha_to_one: false,
        }
    }

    fn alphas_cumprod(&self) -> Vec<f64> {
        let n = self.num_train_timesteps;
        let betas: Vec<f64> = if self.beta_schedule == "linear" {
            (0..n)
                .map(|i| {
                    let t = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
                    self.beta_start as f64 + t * (self.beta_end as f64 - self.beta_start as f64)
                })
                .collect()
        } else {
            let s0 = (self.beta_start as f64).sqrt();
            let s1 = (self.beta_end as f64).sqrt();
            (0..n)
                .map(|i| {
                    let t = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
                    let v = s0 + t * (s1 - s0);
                    v * v
                })
                .collect()
        };
        let mut prod = 1.0f64;
        betas
            .into_iter()
            .map(|b| {
                prod *= 1.0 - b;
                prod
            })
            .collect()
    }

    fn spacing_timesteps(&self, steps: usize) -> Vec<f32> {
        let n = self.num_train_timesteps;
        match self.timestep_spacing.as_str() {
            "linspace" => (0..steps)
                .map(|i| {
                    let rev = steps - 1 - i;
                    let t = if steps > 1 { rev as f64 / (steps - 1) as f64 } else { 0.0 };
                    (t * ((n - 1) as f64)) as f32
                })
                .collect(),
            "trailing" => {
                let ratio = (n as f64) / (steps as f64);
                (1..=steps)
                    .rev()
                    .map(|k| ((k as f64) * ratio).round().max(1.0) as f32 - 1.0)
                    .collect()
            }
            _ => {
                // "leading"
                let ratio = n / steps;
                (0..steps)
                    .rev()
                    .map(|i| (i * ratio + self.steps_offset) as f32)
                    .collect()
            }
        }
    }
}

fn interp_f64(x: f64, xs: &[f64]) -> f64 {
    let clamped = x.clamp(0.0, (xs.len().saturating_sub(1)) as f64);
    let lo = clamped.floor() as usize;
    let hi = (lo + 1).min(xs.len().saturating_sub(1));
    let frac = clamped - lo as f64;
    xs[lo] * (1.0 - frac) + xs[hi] * frac
}

/// Port of `diffusers.EulerDiscreteScheduler` (Apache-2.0) for SDXL.
#[derive(Debug, Clone)]
pub struct EulerDiscreteScheduler {
    pub config: SdxlSchedulerConfig,
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    pub init_noise_sigma: f32,
}

impl EulerDiscreteScheduler {
    pub fn new(config: SdxlSchedulerConfig) -> Self {
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            init_noise_sigma: 1.0,
        }
    }

    pub fn set_timesteps(&mut self, num_inference_steps: usize) -> Result<(), String> {
        if num_inference_steps == 0 {
            return Err("EulerDiscreteScheduler requires at least 1 step".to_owned());
        }
        let acp = self.config.alphas_cumprod();
        let all_sigmas: Vec<f64> = acp.iter().map(|&a| ((1.0 - a) / a).sqrt()).collect();
        let timesteps = self.config.spacing_timesteps(num_inference_steps);
        let mut sigmas: Vec<f32> = timesteps
            .iter()
            .map(|&t| interp_f64(t as f64, &all_sigmas) as f32)
            .collect();
        sigmas.push(0.0);
        let max_sigma = sigmas.iter().copied().fold(0.0f32, f32::max);
        self.init_noise_sigma = if self.config.timestep_spacing == "linspace"
            || self.config.timestep_spacing == "trailing"
        {
            max_sigma
        } else {
            (max_sigma * max_sigma + 1.0).sqrt()
        };
        self.sigmas = sigmas;
        self.timesteps = timesteps;
        Ok(())
    }

    pub fn scale_model_input(&self, sample: &[f32], step_index: usize) -> Vec<f32> {
        let s = self.sigmas[step_index];
        let denom = (s * s + 1.0).sqrt();
        sample.iter().map(|&v| v / denom).collect()
    }

    pub fn step(&self, model_output: &[f32], step_index: usize, sample: &[f32]) -> Result<Vec<f32>, String> {
        if step_index + 1 >= self.sigmas.len() {
            return Err(format!("EulerDiscreteScheduler step_index {step_index} out of bounds"));
        }
        let sigma = self.sigmas[step_index];
        let sigma_next = self.sigmas[step_index + 1];
        let dt = sigma_next - sigma;
        let is_v = self.config.prediction_type == "v_prediction";
        Ok(sample
            .iter()
            .zip(model_output.iter())
            .map(|(&x, &m)| {
                let pred_x0 = if is_v {
                    m * (-sigma / (sigma * sigma + 1.0).sqrt()) + (x / (sigma * sigma + 1.0))
                } else {
                    x - sigma * m
                };
                let deriv = (x - pred_x0) / sigma;
                x + deriv * dt
            })
            .collect())
    }
}

/// Port of `diffusers.DDIMScheduler` (Apache-2.0) for SDXL (`eta = 0.0` deterministic).
#[derive(Debug, Clone)]
pub struct DdimScheduler {
    pub config: SdxlSchedulerConfig,
    alphas_cumprod: Vec<f64>,
    final_alpha_cumprod: f64,
    pub timesteps: Vec<i64>,
}

impl DdimScheduler {
    pub fn new(config: SdxlSchedulerConfig) -> Self {
        let alphas_cumprod = config.alphas_cumprod();
        let final_alpha_cumprod = if config.set_alpha_to_one { 1.0 } else { alphas_cumprod[0] };
        Self {
            config,
            alphas_cumprod,
            final_alpha_cumprod,
            timesteps: Vec::new(),
        }
    }

    pub fn set_timesteps(&mut self, num_inference_steps: usize) -> Result<(), String> {
        if num_inference_steps == 0 {
            return Err("DdimScheduler requires at least 1 step".to_owned());
        }
        self.timesteps = self
            .config
            .spacing_timesteps(num_inference_steps)
            .into_iter()
            .map(|t| t as i64)
            .collect();
        Ok(())
    }

    pub fn step(&self, model_output: &[f32], step_index: usize, sample: &[f32]) -> Result<Vec<f32>, String> {
        let n = self.config.num_train_timesteps as i64;
        let t = self.timesteps[step_index];
        let step_ratio = n / (self.timesteps.len() as i64).max(1);
        let prev_t = t - step_ratio;
        let alpha_t = self.alphas_cumprod[t.clamp(0, n - 1) as usize];
        let alpha_prev = if prev_t >= 0 {
            self.alphas_cumprod[prev_t.clamp(0, n - 1) as usize]
        } else {
            self.final_alpha_cumprod
        };
        let beta_t = 1.0 - alpha_t;
        let beta_prev = 1.0 - alpha_prev;
        let is_v = self.config.prediction_type == "v_prediction";
        let sqrt_at = alpha_t.sqrt();
        let sqrt_bt = beta_t.sqrt();
        let sqrt_ap = alpha_prev.sqrt();
        let sqrt_bp = beta_prev.sqrt();
        Ok(sample
            .iter()
            .zip(model_output.iter())
            .map(|(&x, &m)| {
                let (pred_x0, pred_eps) = if is_v {
                    (sqrt_at * x as f64 - sqrt_bt * m as f64, sqrt_at * m as f64 + sqrt_bt * x as f64)
                } else {
                    ((x as f64 - sqrt_bt * m as f64) / sqrt_at, m as f64)
                };
                (sqrt_ap * pred_x0 + sqrt_bp * pred_eps) as f32
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_image_turbo_shift_3_schedule_matches_formula() {
        let cfg = FlowMatchEulerConfig::from_json(&serde_json::json!({
            "num_train_timesteps": 1000,
            "use_dynamic_shifting": false,
            "shift": 3.0
        }));
        let mut sched = FlowMatchEulerScheduler::new(cfg);
        let raw = default_z_image_sigmas(4);
        sched.set_timesteps(&raw, None).unwrap();
        assert_eq!(sched.sigmas.len(), 5);
        assert!((sched.sigmas[0] - 1.0).abs() < 1e-6);
        assert!((sched.sigmas[4] - 0.0).abs() < 1e-6);
        // s=0.25 with shift=3.0 => 3*0.25 / (1 + 2*0.25) = 0.75 / 1.5 = 0.5
        assert!((sched.sigmas[3] - 0.5).abs() < 1e-6);
        assert!((sched.timesteps[3] - 500.0).abs() < 1e-4);
    }
}
