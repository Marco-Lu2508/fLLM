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

/// The noise schedule of a Stable Diffusion model with `EulerDiscreteScheduler` or `DDIMScheduler` of diffusers.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteSchedule {
    pub ddim: bool,
    pub num_train_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub scaled_linear: bool,
    pub v_prediction: bool,
    pub timestep_spacing: String,
    pub steps_offset: usize,
    pub karras: bool,
    pub zero_snr: bool,
    pub set_alpha_to_one: bool,
}

/// One denoising step: the model gets `input * x` at time `t`, and its prediction `m` gives the next latents `keep * x + add * m`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscreteStep {
    pub t: f32,
    pub input: f32,
    pub keep: f32,
    pub add: f32,
}

impl DiscreteSchedule {
    /// The schedule every SDXL checkpoint without a configuration of its own was trained for.
    pub fn sdxl() -> Self {
        Self {
            ddim: false,
            num_train_timesteps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
            scaled_linear: true,
            v_prediction: false,
            timestep_spacing: "leading".to_owned(),
            steps_offset: 1,
            karras: false,
            zero_snr: false,
            set_alpha_to_one: false,
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_json(&read_json(path)?)
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let class = v["_class_name"].as_str().unwrap_or("EulerDiscreteScheduler");
        let ddim = class == "DDIMScheduler";
        if !ddim && class != "EulerDiscreteScheduler" {
            // (another solver of the same equation; the noise schedule is what belongs to the model)
            tracing::info!("the scheduler {class} is not built in, Euler takes its noise schedule");
        }
        let float = |k: &str, default: f64| v[k].as_f64().unwrap_or(default);
        let flag = |k: &str, default: bool| v[k].as_bool().unwrap_or(default);
        let scaled_linear = match v["beta_schedule"].as_str().unwrap_or("linear") {
            "scaled_linear" => true,
            "linear" => false,
            other => return Err(format!("scheduler_config.json: beta_schedule '{other}' is not supported")),
        };
        let v_prediction = match v["prediction_type"].as_str().unwrap_or("epsilon") {
            "epsilon" => false,
            "v_prediction" => true,
            other => return Err(format!("scheduler_config.json: prediction_type '{other}' is not supported")),
        };
        let timestep_spacing = v["timestep_spacing"].as_str().unwrap_or(if ddim { "leading" } else { "linspace" }).to_owned();
        if !["leading", "trailing", "linspace"].contains(&timestep_spacing.as_str()) {
            return Err(format!("scheduler_config.json: timestep_spacing '{timestep_spacing}' is not supported"));
        }
        Ok(Self {
            ddim,
            num_train_timesteps: v["num_train_timesteps"].as_u64().unwrap_or(1000).max(2) as usize,
            beta_start: float("beta_start", 0.0001),
            beta_end: float("beta_end", 0.02),
            scaled_linear,
            v_prediction,
            timestep_spacing,
            steps_offset: v["steps_offset"].as_u64().unwrap_or(0) as usize,
            karras: !ddim && flag("use_karras_sigmas", false),
            zero_snr: flag("rescale_betas_zero_snr", false),
            set_alpha_to_one: flag("set_alpha_to_one", true),
        })
    }

    /// Share of the picture that is left at every training step.
    fn alphas_cumprod(&self) -> Vec<f64> {
        let n = self.num_train_timesteps;
        let root = |x: f64| if self.scaled_linear { x.sqrt() } else { x };
        let (from, to) = (root(self.beta_start), root(self.beta_end));
        let mut left = 1.0;
        let mut all: Vec<f64> = (0..n)
            .map(|i| {
                let b = from + (to - from) * i as f64 / (n - 1) as f64;
                left *= 1.0 - if self.scaled_linear { b * b } else { b };
                left
            })
            .collect();
        if self.zero_snr {
            let (first, last) = (all[0].sqrt(), all[n - 1].sqrt());
            all.iter_mut().for_each(|a| *a = ((a.sqrt() - last) * first / (first - last)).powi(2));
            if !self.ddim {
                all[n - 1] = 0.5f64.powi(24);
            }
        }
        all
    }

    fn timesteps(&self, steps: usize) -> Vec<f64> {
        let n = self.num_train_timesteps;
        match self.timestep_spacing.as_str() {
            "linspace" => (0..steps).rev().map(|i| i as f64 * (n - 1) as f64 / (steps.max(2) - 1) as f64).collect(),
            "trailing" => (0..steps).map(|i| (n as f64 - i as f64 * n as f64 / steps as f64).round_ties_even() - 1.0).collect(),
            _ => (0..steps).rev().map(|i| (i * (n / steps) + self.steps_offset) as f64).collect(),
        }
    }

    /// The steps, and the factor for the starting noise.
    pub fn plan(&self, steps: usize) -> Result<(f32, Vec<DiscreteStep>), String> {
        let n = self.num_train_timesteps;
        if steps == 0 || steps > n {
            return Err(format!("steps must be 1 to {n}, got {steps}"));
        }
        let alphas = self.alphas_cumprod();
        let times = self.timesteps(steps);
        if self.ddim {
            let end = if self.set_alpha_to_one { 1.0 } else { alphas[0] };
            let plan = times.iter().map(|&t| {
                let now = alphas[(t as usize).min(n - 1)];
                let next = (t as usize).checked_sub(n / steps).map_or(end, |p| alphas[p.min(n - 1)]);
                let (a, b, a2, b2) = (now.sqrt(), (1.0 - now).sqrt(), next.sqrt(), (1.0 - next).sqrt());
                let (keep, add) = if self.v_prediction { (a2 * a + b2 * b, b2 * a - a2 * b) } else { (a2 / a, b2 - a2 * b / a) };
                DiscreteStep { t: t as f32, input: 1.0, keep: keep as f32, add: add as f32 }
            });
            return Ok((1.0, plan.collect()));
        }
        let all: Vec<f64> = alphas.iter().map(|a| ((1.0 - a) / a).sqrt()).collect();
        let mut sigmas: Vec<f64> = times.iter().map(|&t| interpolate(&all, t)).collect();
        let mut times = times;
        if self.karras {
            let (high, low) = (sigmas[0].powf(1.0 / 7.0), sigmas[steps - 1].powf(1.0 / 7.0));
            sigmas = (0..steps).map(|i| (high + (low - high) * i as f64 / (steps.max(2) - 1) as f64).powi(7)).collect();
            times = sigmas.iter().map(|&s| time_of(&all, s)).collect();
        }
        let max = sigmas.iter().copied().fold(0.0, f64::max);
        let start = if self.timestep_spacing == "leading" { (max * max + 1.0).sqrt() } else { max };
        sigmas.push(0.0);
        let plan = times.iter().zip(sigmas.windows(2)).map(|(&t, s)| {
            let (s, dt) = (s[0], s[1] - s[0]);
            let input = 1.0 / (s * s + 1.0).sqrt();
            let (keep, add) = if self.v_prediction { (1.0 + dt * s * input * input, dt * input) } else { (1.0, dt) };
            DiscreteStep { t: t as f32, input: input as f32, keep: keep as f32, add: add as f32 }
        });
        Ok((start as f32, plan.collect()))
    }
}

/// `values` at the fractional index `at`.
fn interpolate(values: &[f64], at: f64) -> f64 {
    let at = at.clamp(0.0, (values.len() - 1) as f64);
    let low = at as usize;
    let part = at - low as f64;
    values[low] * (1.0 - part) + values[(low + 1).min(values.len() - 1)] * part
}

/// The fractional index at which the rising `sigmas` reach `sigma`, on a logarithmic scale.
fn time_of(sigmas: &[f64], sigma: f64) -> f64 {
    let low = sigmas.partition_point(|&s| s <= sigma).saturating_sub(1).min(sigmas.len() - 2);
    let (a, b) = (sigmas[low].ln(), sigmas[low + 1].ln());
    low as f64 + ((a - sigma.max(1e-10).ln()) / (a - b)).clamp(0.0, 1.0)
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
