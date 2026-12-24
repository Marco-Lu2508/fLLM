//! The decoder of the Wan VAE on a device, one video frame at a time.
//!
//! Every convolution over time is causal: a frame needs itself and the two before it. So the frames can go through the whole decoder one after the other, and
//! each convolution only keeps a window of three frames, `[3, channels, height, width]`. The three frames of a window are the input channels of one 2D
//! convolution ([`Conv3d::weight`] lies in this order), which takes the fast path of every backend. An upsampler that doubles the frames gives them as the
//! two halves of its output channels, so they need no copy either.

use super::*;
use crate::backend::DeviceBuffer;

/// Overlap of two tiles in latents.
pub(super) const TILE_OVERLAP: usize = 8;

impl WanVae {
    /// Decodes on the device: in one piece when the memory that is free now is enough, otherwise in the largest tiles that fit. Devices that do not tell
    /// their free memory take the tiles of the configuration if `use_tiling` asks for them.
    pub fn decode_dev(
        &self,
        session: &mut BackendSession<'_>,
        z_norm: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        use_tiling: bool,
    ) -> Result<Vec<f32>, String> {
        let smallest = self.smallest_tile();
        let (mut th, mut tw) = match session.free_bytes_for_large_buffers() {
            Some(free) => self.tile_for(free, h_lat, w_lat),
            None if use_tiling => (smallest.0.min(h_lat), smallest.1.min(w_lat)),
            None => (h_lat, w_lat),
        };
        loop {
            let run = self.decode_tiled(z_norm, t_lat, h_lat, w_lat, (th, tw), |tile, h, w| self.decode_piece(session, tile, t_lat, h, w));
            match run {
                Err(e) if crate::image_gen::is_oom_error(&e) && (th > smallest.0 || tw > smallest.1) => {
                    (th, tw) = halve((th, tw), smallest);
                }
                done => return done,
            }
        }
    }

    fn smallest_tile(&self) -> (usize, usize) {
        let sf = self.config.scale_factor_spatial;
        (self.config.tile_sample_min_height / sf, self.config.tile_sample_min_width / sf)
    }

    /// The largest tile (in latents) whose decoding needs no more than `free` bytes.
    pub(super) fn tile_for(&self, free: u64, h_lat: usize, w_lat: usize) -> (usize, usize) {
        let smallest = self.smallest_tile();
        let mut tile = (h_lat, w_lat);
        while self.decode_bytes(tile.0, tile.1) > free && (tile.0 > smallest.0 || tile.1 > smallest.1) {
            tile = halve(tile, smallest);
        }
        tile
    }

    /// Device memory for decoding `h_lat x w_lat` latents of any number of frames, with the weights.
    pub fn decode_bytes(&self, h_lat: usize, w_lat: usize) -> u64 {
        let mut hw = (h_lat * w_lat) as u64;
        let window = |conv: &Conv3d, hw: u64| if conv.kt > 1 { (conv.kt * conv.c_in) as u64 * hw } else { 0 };
        let block = |b: &ResBlock3d, hw: u64| window(&b.conv1, hw) + window(&b.conv2, hw);
        let mut windows = window(&self.conv_in, hw) + block(&self.mid_res0, hw) + block(&self.mid_res1, hw);
        // (frames in flight: input, output and the values between them; the products convert one window to 16 bit)
        let mut widest = 0u64;
        for up in &self.up_blocks {
            for b in &up.resnets {
                windows += block(b, hw);
                widest = widest.max(b.conv1.c_in as u64 * hw);
            }
            if let Some(u) = &up.upsampler {
                windows += u.time_conv.as_ref().map_or(0, |c| window(c, hw));
                hw *= 4;
                widest = widest.max(u.resample_conv.c_in as u64 * hw);
            }
        }
        windows += window(&self.conv_out, hw);
        (windows + 6 * widest) * 4 + self.estimate_weight_bytes()
    }

    fn decode_piece(&self, s: &mut BackendSession<'_>, z_norm: &[f32], t: usize, h: usize, w: usize) -> Result<Vec<f32>, String> {
        let z = self.config.denormalize_latents(z_norm, t, h, w);
        let mut d = FrameDecoder { vae: self, s, windows: HashMap::new(), spare: Vec::new(), frames: Vec::new() };
        let run = (0..t).try_for_each(|i| d.latent_frame(&z, t, i, h, w));
        let FrameDecoder { s, windows, spare, frames, .. } = d;
        // (after an error buffers can be in neither list; the pipeline reclaims them)
        windows.into_values().chain(spare).for_each(|b| s.free_buf(b));
        run?;

        let c = self.conv_out.c_out;
        let patch = self.config.patch_size.unwrap_or(1).max(1);
        let scale = self.up_blocks.iter().filter(|b| b.upsampler.is_some()).fold(1, |f, _| f * 2);
        let (ho, wo) = (h * scale, w * scale);
        let channels = c / (patch * patch);
        let hw = ho * wo * patch * patch;
        let mut video = vec![0.0f32; channels * frames.len() * hw];
        for (i, frame) in frames.iter().enumerate() {
            let rgb = if patch > 1 { unpatchify(frame, c, 1, ho, wo, patch) } else { frame.clone() };
            for ch in 0..channels {
                let to = &mut video[(ch * frames.len() + i) * hw..][..hw];
                to.iter_mut().zip(&rgb[ch * hw..]).for_each(|(o, v)| *o = v.clamp(-1.0, 1.0));
            }
        }
        Ok(video)
    }
}

/// Splits the longer side of a tile, no further than `smallest`.
fn halve((h, w): (usize, usize), smallest: (usize, usize)) -> (usize, usize) {
    let half = |n: usize, least: usize| if n > least { ((n + TILE_OVERLAP).div_ceil(2)).min(n - 1).max(least) } else { n };
    if w > smallest.1 && (w >= h || h <= smallest.0) {
        (h, half(w, smallest.1))
    } else {
        (half(h, smallest.0), w)
    }
}

struct FrameDecoder<'v, 's, 'b> {
    vae: &'v WanVae,
    s: &'s mut BackendSession<'b>,
    /// The last frames that went into each convolution over time.
    windows: HashMap<String, DeviceBuffer>,
    /// Buffers of finished steps: every frame needs the same sizes, so only the first one allocates.
    spare: Vec<DeviceBuffer>,
    /// Finished frames `[channels, height, width]`
    frames: Vec<Vec<f32>>,
}

impl FrameDecoder<'_, '_, '_> {
    fn take(&mut self, elems: usize) -> Result<DeviceBuffer, String> {
        let fits = |b: &DeviceBuffer| b.size == elems * 4;
        match self.spare.iter().position(fits) {
            Some(i) => Ok(self.spare.swap_remove(i)),
            None => self.s.alloc_buf(elems),
        }
    }

    fn give(&mut self, buf: DeviceBuffer) {
        self.spare.push(buf);
    }

    /// `out = conv(window)`, where `put` writes the new frame into the window. The window moves on by one frame afterwards.
    fn causal(
        &mut self,
        name: &str,
        conv: &Conv3d,
        (h, w): (usize, usize),
        put: impl FnOnce(&mut BackendSession<'_>, &mut DeviceBuffer) -> Result<(), String>,
    ) -> Result<DeviceBuffer, String> {
        let frame = conv.c_in * h * w;
        let window = match self.windows.remove(name) {
            Some(b) => b,
            None => {
                let mut b = self.s.alloc_buf(conv.kt * frame)?;
                self.s.zero_dev(&mut b)?;
                b
            }
        };
        let at = |i: usize| window.slice(i * frame * 4, frame * 4).map_err(|e| e.to_string());
        put(self.s, &mut at(conv.kt - 1)?)?;
        let mut out = self.take(conv.c_out * h * w)?;
        self.conv2d(name, &conv.weight, &conv.bias, &window, conv.kt * conv.c_in, (h, w), conv.c_out, conv.kh, conv.pad_h, &mut out)?;
        for i in 1..conv.kt {
            self.s.copy_f32_range(&mut at(i - 1)?, 0, &at(i)?, 0, frame)?;
        }
        self.windows.insert(name.to_owned(), window);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        &mut self,
        name: &str,
        weight: &[f32],
        bias: &[f32],
        x: &DeviceBuffer,
        c_in: usize,
        (h, w): (usize, usize),
        c_out: usize,
        k: usize,
        pad: usize,
        out: &mut DeviceBuffer,
    ) -> Result<(), String> {
        self.s.conv2d_nchw_dev(&format!("wan_vae.{name}.w"), weight, &format!("wan_vae.{name}.b"), bias, x, c_in, h, w, c_out, k, k, pad, out)
    }

    fn norm_silu_conv(&mut self, name: &str, gamma: &[f32], conv: &Conv3d, x: &DeviceBuffer, (h, w): (usize, usize)) -> Result<DeviceBuffer, String> {
        let key = format!("wan_vae.{name}.g");
        self.causal(name, conv, (h, w), |s, frame| {
            s.wan_rms_norm_channel_dev(&key, gamma, x, conv.c_in, h * w, WAN_RMS_EPS, frame)?;
            let normed = frame.clone();
            s.silu_dev(&normed, conv.c_in * h * w, frame)
        })
    }

    /// Takes `x` and gives the result.
    fn resblock(&mut self, name: &str, b: &ResBlock3d, x: DeviceBuffer, hw: (usize, usize)) -> Result<DeviceBuffer, String> {
        let h1 = self.norm_silu_conv(&format!("{name}.1"), &b.norm1_gamma, &b.conv1, &x, hw)?;
        let mut out = self.norm_silu_conv(&format!("{name}.2"), &b.norm2_gamma, &b.conv2, &h1, hw)?;
        self.give(h1);
        let elems = b.conv2.c_out * hw.0 * hw.1;
        match &b.shortcut {
            Some(sc) => {
                let mut y = self.take(elems)?;
                self.conv2d(&format!("{name}.s"), &sc.weight, &sc.bias, &x, sc.c_in, hw, sc.c_out, sc.kh, sc.pad_h, &mut y)?;
                self.s.residual_add_dev(&mut out, &y, elems, 1.0)?;
                self.give(y);
            }
            None => self.s.residual_add_dev(&mut out, &x, elems, 1.0)?,
        }
        self.give(x);
        Ok(out)
    }

    /// One head over all pixels of a frame.
    fn attention(&mut self, a: &AttnBlock2d, x: DeviceBuffer, (h, w): (usize, usize)) -> Result<DeviceBuffer, String> {
        let (c, hw) = (a.to_qkv.c_in, h * w);
        let elems = c * hw;
        let mut normed = self.take(elems)?;
        self.s.wan_rms_norm_channel_dev("wan_vae.attn.g", &a.norm_gamma, &x, c, hw, WAN_RMS_EPS, &mut normed)?;
        let mut qkv = self.take(3 * elems)?;
        self.conv2d("attn.qkv", &a.to_qkv.weight, &a.to_qkv.bias, &normed, c, (h, w), 3 * c, 1, 0, &mut qkv)?;
        let rows = self.take(3 * elems)?;
        let part = |b: &DeviceBuffer, i: usize| b.slice(i * elems * 4, elems * 4).map_err(|e| e.to_string());
        for i in 0..3 {
            self.s.transpose_2d_dev(&part(&qkv, i)?, c, hw, &mut part(&rows, i)?)?;
        }
        let mut attended = part(&qkv, 0)?;
        self.s.attn_bidirectional_dev(&part(&rows, 0)?, &part(&rows, 1)?, &part(&rows, 2)?, hw, 1, 1, c, &mut attended)?;
        self.s.transpose_2d_dev(&attended, hw, c, &mut normed)?;
        let mut out = self.take(elems)?;
        self.conv2d("attn.proj", &a.proj.weight, &a.proj.bias, &normed, c, (h, w), c, 1, 0, &mut out)?;
        self.s.residual_add_dev(&mut out, &x, elems, 1.0)?;
        [normed, qkv, rows, x].into_iter().for_each(|b| self.give(b));
        Ok(out)
    }

    fn latent_frame(&mut self, z: &[f32], t: usize, i: usize, h: usize, w: usize) -> Result<(), String> {
        let vae = self.vae;
        let (hw, pq) = (h * w, &vae.post_quant_conv);
        let frame: Vec<f32> = (0..pq.c_in).flat_map(|c| &z[(c * t + i) * hw..][..hw]).copied().collect();
        let mut x = self.take(frame.len())?;
        self.s.upload_f32(&mut x, &frame)?;
        let mut y = self.take(pq.c_out * hw)?;
        self.conv2d("pqc", &pq.weight, &pq.bias, &x, pq.c_in, (h, w), pq.c_out, pq.kh, pq.pad_h, &mut y)?;
        self.give(x);
        let elems = vae.conv_in.c_in * hw;
        let x = self.causal("cin", &vae.conv_in, (h, w), |s, frame| s.copy_f32_range(frame, 0, &y, 0, elems))?;
        self.give(y);
        let x = self.resblock("mr0", &vae.mid_res0, x, (h, w))?;
        let x = self.attention(&vae.mid_attn, x, (h, w))?;
        let x = self.resblock("mr1", &vae.mid_res1, x, (h, w))?;
        self.up_block(0, x, (h, w), i == 0)
    }

    /// One frame through the blocks from `level` on. Upsamplers over time make two frames of it, which go on one after the other; of the first latent frame
    /// they make only one.
    fn up_block(&mut self, level: usize, mut x: DeviceBuffer, (h, w): (usize, usize), first: bool) -> Result<(), String> {
        let vae = self.vae;
        let Some(block) = vae.up_blocks.get(level) else {
            let out = self.norm_silu_conv("cout", &vae.norm_out_gamma, &vae.conv_out, &x, (h, w))?;
            self.give(x);
            let frame = self.s.download_f32(&out, vae.conv_out.c_out * h * w)?;
            self.give(out);
            self.frames.push(frame);
            return Ok(());
        };
        let shortcut = match block.dup_up {
            Some((in_c, ..)) => Some(self.s.download_f32(&x, in_c * h * w)?),
            None => None,
        };
        for (i, b) in block.resnets.iter().enumerate() {
            x = self.resblock(&format!("u{level}.{i}"), b, x, (h, w))?;
        }
        let Some(up) = &block.upsampler else {
            return self.up_block(level + 1, x, (h, w), first);
        };
        let conv = &up.resample_conv;
        let elems = conv.c_in * h * w;
        let doubled = match up.time_conv.as_ref().filter(|_| !first) {
            Some(tc) => {
                let both = self.causal(&format!("u{level}.t"), tc, (h, w), |s, frame| s.copy_f32_range(frame, 0, &x, 0, elems))?;
                self.give(x);
                x = both;
                2
            }
            None => 1,
        };
        for i in 0..doubled {
            let mut large = self.take(4 * elems)?;
            let part = x.slice(i * elems * 4, elems * 4).map_err(|e| e.to_string())?;
            self.s.upsample_nearest_2x_dev(&part, conv.c_in, h, w, &mut large)?;
            let mut out = self.take(4 * conv.c_out * h * w)?;
            self.conv2d(&format!("u{level}.r"), &conv.weight, &conv.bias, &large, conv.c_in, (2 * h, 2 * w), conv.c_out, conv.kh, conv.pad, &mut out)?;
            self.give(large);
            if let (Some((in_c, out_c, ft, fs)), Some(host)) = (block.dup_up, &shortcut) {
                let all = dup_up_3d(host, in_c, out_c, 1, h, w, ft, fs, first);
                let frames = all.len() / (out_c * h * w * fs * fs);
                let frame: Vec<f32> = (0..out_c).flat_map(|c| &all[(c * frames + i) * h * w * fs * fs..][..h * w * fs * fs]).copied().collect();
                let mut add = self.take(frame.len())?;
                self.s.upload_f32(&mut add, &frame)?;
                self.s.residual_add_dev(&mut out, &add, frame.len(), 1.0)?;
                self.give(add);
            }
            self.up_block(level + 1, out, (2 * h, 2 * w), first)?;
        }
        self.give(x);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::image_gen::ops::{DeviceState, DeviceTracker};
    use std::sync::{Arc, Mutex};

    #[test]
    fn tiles_shrink_to_the_smallest_one_and_no_further() {
        for start in [(60, 104), (104, 60), (33, 32), (32, 200), (20, 20)] {
            let mut tile = start;
            let mut steps = 0;
            while tile.0 > 32 || tile.1 > 32 {
                let next = halve(tile, (32, 32));
                assert!(next.0 * next.1 < tile.0 * tile.1 && next.0 >= tile.0.min(32) && next.1 >= tile.1.min(32), "{tile:?} -> {next:?}");
                tile = next;
                steps += 1;
            }
            assert!(steps < 12, "{start:?}");
        }
    }

    /// The longest video needs the memory of the shortest one, and nothing stays behind.
    #[test]
    fn device_memory_does_not_grow_with_the_number_of_frames() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/wan21_tiny");
        let vae = WanVae::load_decoder(&dir).unwrap();
        let mut state = DeviceState::open(Arc::new(CpuBackend::new()), "cpu").unwrap();
        let tracker = Mutex::new(DeviceTracker::new("cpu"));
        let mut s = BackendSession::new(&mut state, &tracker);
        let doubled = vae.up_blocks.iter().filter(|b| b.upsampler.as_ref().is_some_and(|u| u.time_conv.is_some())).fold(1, |n, _| n * 2);
        let mut held = Vec::new();
        for t in [2usize, 6] {
            let z = vec![0.1f32; vae.config.z_dim * t * 16];
            let mut d = FrameDecoder { vae: &vae, s: &mut s, windows: HashMap::new(), spare: Vec::new(), frames: Vec::new() };
            (0..t).for_each(|i| d.latent_frame(&z, t, i, 4, 4).unwrap());
            let FrameDecoder { windows, spare, frames, .. } = d;
            assert_eq!(frames.len(), 1 + (t - 1) * doubled);
            held.push(windows.values().chain(&spare).map(|b| b.size).sum::<usize>());
            windows.into_values().chain(spare).for_each(|b| s.free_buf(b));
        }
        assert_eq!(held[0], held[1]);
        assert!(held[0] as u64 <= vae.decode_bytes(4, 4), "{} > {}", held[0], vae.decode_bytes(4, 4));
    }
}
