//! First Block Cache: skips most of a denoising step when the first transformer block predicts that little changed.
//!
//! Every step runs the first block for real. Its residual (output - input) is compared with the residual of the last fully
//! computed step; while the relative L1 distance stays at or below the threshold, the other blocks are skipped and their summed
//! residual of that step is added instead. Same rule as `FirstBlockCacheConfig` of diffusers, so a threshold means the same.
//! The result is an approximation: the cache is off unless a request asks for it.

use crate::backend::DeviceBuffer;

use super::ops::BackendSession;
use super::ImageRequest;

/// Scratch slots of one cache: input or residual of the first block, residual of the last computed step, residual of the other blocks.
/// Guided generation runs two branches with different texts, each needs slots of its own.
pub(super) const Z_IMAGE_SLOTS: [[&str; 3]; 2] =
    [["tr_sc_cur", "tr_sc_prev", "tr_sc_tail"], ["tr_sc_neg_cur", "tr_sc_neg_prev", "tr_sc_neg_tail"]];
pub(super) const FLUX_SLOTS: [&str; 3] = ["fl_sc_cur", "fl_sc_prev", "fl_sc_tail"];
pub(super) const FLUX2_SLOTS: [&str; 3] = ["fl2_sc_cur", "fl2_sc_prev", "fl2_sc_tail"];
pub(crate) const WAN_SLOTS: [[&str; 3]; 2] =
    [["wan_sc_cur", "wan_sc_prev", "wan_sc_tail"], ["wan_sc_neg_cur", "wan_sc_neg_prev", "wan_sc_neg_tail"]];

/// Largest hidden size of the supported transformers, for [`reserve_bytes`].
const MAX_DIM: u64 = 4096;

pub(crate) struct StepCache {
    threshold: f32,
    slots: [&'static str; 3],
    /// The slots hold the residuals of a computed step.
    primed: bool,
    host: [Vec<f32>; 3],
    reused: u32,
}

/// Checks a requested threshold: relative L1 distance, larger is faster and less exact.
pub fn check_threshold(threshold: Option<f32>) -> Result<(), String> {
    match threshold {
        Some(t) if !(t.is_finite() && t > 0.0 && t <= 1.0) => {
            Err(format!("step_cache must be a number above 0 and at most 1, got {t}"))
        }
        _ => Ok(()),
    }
}

/// Upper bound of the device memory that the caches of a request take, 0 without `step_cache`.
pub(super) fn reserve_bytes(req: &ImageRequest) -> u64 {
    if req.step_cache.is_none() {
        return 0;
    }
    let tokens = u64::from(req.width.div_ceil(16)) * u64::from(req.height.div_ceil(16)) + req.max_sequence_length as u64 + 64;
    let branches = if req.cfg_scale > 0.0 { 2 } else { 1 };
    3 * 4 * tokens * MAX_DIM * branches
}

pub(crate) fn relative_l1(a: &[f32], b: &[f32]) -> f32 {
    let (diff, base) = a
        .iter()
        .zip(b)
        .fold((0.0f64, 0.0f64), |(d, m), (&x, &y)| (d + f64::from((x - y).abs()), m + f64::from(y.abs())));
    (diff / base) as f32
}

impl StepCache {
    pub(crate) fn new(threshold: Option<f32>, slots: [&'static str; 3]) -> Option<Self> {
        threshold.map(|threshold| Self {
            threshold,
            slots,
            primed: false,
            host: Default::default(),
            reused: 0,
        })
    }

    /// Steps answered from the cache so far.
    pub(crate) fn reused(&self) -> u32 {
        self.reused
    }

    /// A NaN distance (0/0 for a first block without any effect, or broken activations) computes the step.
    fn accept(&mut self, distance: f32) -> bool {
        let reuse = distance <= self.threshold;
        self.reused += u32::from(reuse);
        reuse
    }

    /// Keeps the input of the first block, `elems` values of `x`.
    pub(crate) fn before_first_block(&mut self, s: &mut BackendSession<'_>, x: &DeviceBuffer, elems: usize) -> Result<(), String> {
        let mut cur = s.scratch_buf(self.slots[0], elems)?;
        let r = s.copy_f32_range(&mut cur, 0, x, 0, elems);
        s.return_scratch(self.slots[0], cur);
        r
    }

    /// Decides after the first block (`x`, `elems` values) whether the other blocks can be skipped.
    /// The first `tail_elems` values of `x` are the ones that [`Self::finish`] sees after the last block.
    pub(crate) fn after_first_block(
        &mut self,
        s: &mut BackendSession<'_>,
        x: &DeviceBuffer,
        elems: usize,
        tail_elems: usize,
    ) -> Result<bool, String> {
        let [cur_slot, prev_slot, tail_slot] = self.slots;
        // residuals are kept negated (input - output): the distance is the same and `residual_add` needs no second buffer
        let mut cur = s.scratch_buf(cur_slot, elems)?;
        let r = s.residual_add_dev(&mut cur, x, elems, -1.0);
        let distance = match r {
            Ok(()) if self.primed => match s.scratch_buf(prev_slot, elems) {
                Ok(prev) => {
                    let d = s.relative_l1_dev(&cur, &prev, elems);
                    s.return_scratch(prev_slot, prev);
                    d
                }
                Err(e) => Err(e),
            },
            Ok(()) => Ok(f32::INFINITY),
            Err(e) => Err(e),
        };
        s.return_scratch(cur_slot, cur);
        if self.accept(distance?) {
            return Ok(true);
        }
        self.slots.swap(0, 1);
        let mut tail = s.scratch_buf(tail_slot, tail_elems)?;
        let r = s.copy_f32_range(&mut tail, 0, x, 0, tail_elems);
        s.return_scratch(tail_slot, tail);
        r.map(|()| false)
    }

    /// `out` holds the first `tail_elems` values after the last block, or after the first one for a skipped step: keeps the residual
    /// of the skipped part, or adds it.
    pub(crate) fn finish(&mut self, s: &mut BackendSession<'_>, out: &mut DeviceBuffer, tail_elems: usize, reuse: bool) -> Result<(), String> {
        let mut tail = s.scratch_buf(self.slots[2], tail_elems)?;
        let r = if reuse {
            s.residual_add_dev(out, &tail, tail_elems, -1.0)
        } else {
            s.residual_add_dev(&mut tail, out, tail_elems, -1.0)
        };
        s.return_scratch(self.slots[2], tail);
        self.primed |= r.is_ok();
        r
    }

    /// [`Self::before_first_block`] for the path without a backend.
    #[allow(dead_code)]
    pub(crate) fn before_first_block_cpu(&mut self, x: &[f32]) {
        self.host[0].clear();
        self.host[0].extend_from_slice(x);
    }

    /// [`Self::after_first_block`] for the path without a backend.
    #[allow(dead_code)]
    pub(crate) fn after_first_block_cpu(&mut self, x: &[f32], tail_elems: usize) -> bool {
        for (c, &v) in self.host[0].iter_mut().zip(x) {
            *c -= v;
        }
        let distance = if self.primed { relative_l1(&self.host[0], &self.host[1]) } else { f32::INFINITY };
        if self.accept(distance) {
            return true;
        }
        self.host.swap(0, 1);
        self.host[2].clear();
        self.host[2].extend_from_slice(&x[..tail_elems]);
        false
    }

    /// [`Self::finish`] for the path without a backend.
    #[allow(dead_code)]
    pub(crate) fn finish_cpu(&mut self, out: &mut [f32], reuse: bool) {
        for (o, t) in out.iter_mut().zip(self.host[2].iter_mut()) {
            if reuse {
                *o -= *t;
            } else {
                *t -= *o;
            }
        }
        self.primed = true;
    }
}
