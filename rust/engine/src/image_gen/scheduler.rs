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
