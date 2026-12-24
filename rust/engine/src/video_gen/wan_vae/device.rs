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
    /// their free memory take the tiles of the configuration if `use_tiling` asks for them. Also tells whether there were tiles.
    pub fn decode_dev(
        &self,
        session: &mut BackendSession<'_>,
        z_norm: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        use_tiling: bool,
    ) -> Result<(Vec<f32>, bool), String> {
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
                done => return done.map(|video| (video, (th, tw) != (h_lat, w_lat))),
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
            Some((in_c, ..)) => {
                let n = in_c * h * w;
                let mut sc_buf = self.take(n)?;
                self.s.copy_f32_range(&mut sc_buf, 0, &x, 0, n)?;
                Some(sc_buf)
            }
            None => None,
        };
        for (i, b) in block.resnets.iter().enumerate() {
            x = self.resblock(&format!("u{level}.{i}"), b, x, (h, w))?;
        }
        let Some(up) = &block.upsampler else {
            if let Some(sc_buf) = shortcut {
                self.give(sc_buf);
            }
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
            if let (Some((in_c, out_c, ft, fs)), Some(sc_buf)) = (block.dup_up, shortcut.as_ref()) {
                let df = if first { ft - 1 } else { i };
                let out_n = out_c * (h * fs) * (w * fs);
                let mut add = self.take(out_n)?;
                self.s.wan_dup_up_3d_dev(sc_buf, in_c, out_c, h, w, ft, fs, df, &mut add)?;
                self.s.residual_add_dev(&mut out, &add, out_n, 1.0)?;
                self.give(add);
            }
            self.up_block(level + 1, out, (2 * h, 2 * w), first)?;
        }
        if let Some(sc_buf) = shortcut {
            self.give(sc_buf);
        }
        self.give(x);
        Ok(())
    }
}

impl WanVaeEncoder {
    /// Encodes `[3, T, H, W]` image/video tensor in `[-1, 1]` entirely on the device, returning
    /// `(mean, normalized_mean)` matching `AutoencoderKLWan.encode(x).latent_dist.mean`.
    /// Single-frame I2V (`num_frames == 1`) performs exactly 1 host->device upload and 1 device->host download.
    pub fn encode_dev(
        &self,
        session: &mut BackendSession<'_>,
        x_in: &[f32],
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if num_frames == 0 {
            return Err("WanVaeEncoder::encode_dev: num_frames must be >= 1".to_owned());
        }
        let (x, in_c, h0, w0) = match self.config.patch_size {
            Some(p) if p > 1 => (patchify(x_in, 3, num_frames, height, width, p), 3 * p * p, height / p, width / p),
            _ => (x_in.to_vec(), 3, height, width),
        };
        let hw0 = h0 * w0;
        let thw0 = num_frames * hw0;

        let mut e = FrameEncoder {
            enc: self,
            s: session,
            windows: HashMap::new(),
            spare: Vec::new(),
            last_frames: HashMap::new(),
        };
        let run = (|| -> Result<(Vec<f32>, usize, usize, usize), String> {
            // Upload the entire input tensor ONCE and slice chunk/frame views on the device.
            let x_all = e.s.upload_new(&x)?;
            let iters = 1 + (num_frames.saturating_sub(1)) / 4;
            let mut lat_chunks: Vec<(DeviceBuffer, usize, usize, usize)> = Vec::with_capacity(iters);

            for i in 0..iters {
                let (t_start, t_len) = if i == 0 {
                    (0, 1)
                } else {
                    let s = 1 + 4 * (i - 1);
                    (s, (1 + 4 * i).min(num_frames) - s)
                };
                // Gather chunk frames [in_c, t_len, hw0] directly on device from x_all.
                let chunk_buf = if num_frames == 1 {
                    let mut b = e.take(in_c * hw0)?;
                    e.s.copy_f32_range(&mut b, 0, &x_all, 0, in_c * hw0)?;
                    b
                } else {
                    let mut b = e.take(in_c * t_len * hw0)?;
                    for ch in 0..in_c {
                        let dst_off = ch * t_len * hw0;
                        let src_off = ch * thw0 + t_start * hw0;
                        e.s.copy_f32_range(&mut b, dst_off, &x_all, src_off, t_len * hw0)?;
                    }
                    b
                };

                let (out_chunk, ct, ch_h, ch_w) = e.encode_chunk(chunk_buf, in_c, t_len, h0, w0, i == 0)?;
                lat_chunks.push((out_chunk, ct, ch_h, ch_w));
            }
            e.s.free_buf(x_all);

            let total_t: usize = lat_chunks.iter().map(|(_, t, _, _)| *t).sum();
            let (_, _, h_lat, w_lat) = lat_chunks[0];
            let hw_lat = h_lat * w_lat;
            let out_c = e.enc.conv_out.c_out;
            let z_dim = e.enc.config.z_dim;

            // Run quant_conv (1x1x1 conv3d) on device per latent frame and pack mean [z_dim, total_t, hw_lat].
            let mut mean_all = e.take(z_dim * total_t * hw_lat)?;
            let mut t_cur = 0usize;
            for (chunk, ct, _, _) in lat_chunks {
                for tt in 0..ct {
                    let mut f_in = e.take(out_c * hw_lat)?;
                    for c in 0..out_c {
                        e.s.copy_f32_range(&mut f_in, c * hw_lat, &chunk, (c * ct + tt) * hw_lat, hw_lat)?;
                    }
                    let mut q_out = e.take(e.enc.quant_conv.c_out * hw_lat)?;
                    e.conv2d(
                        "qc",
                        &e.enc.quant_conv.weight,
                        &e.enc.quant_conv.bias,
                        &f_in,
                        e.enc.quant_conv.c_in,
                        (h_lat, w_lat),
                        e.enc.quant_conv.c_out,
                        e.enc.quant_conv.kh,
                        e.enc.quant_conv.pad_h,
                        &mut q_out,
                    )?;
                    e.give(f_in);
                    for c in 0..z_dim {
                        e.s.copy_f32_range(&mut mean_all, (c * total_t + t_cur + tt) * hw_lat, &q_out, c * hw_lat, hw_lat)?;
                    }
                    e.give(q_out);
                }
                e.give(chunk);
                t_cur += ct;
            }
            let mean = e.s.download_f32(&mean_all, z_dim * total_t * hw_lat)?;
            e.give(mean_all);
            Ok((mean, total_t, h_lat, w_lat))
        })();

        let FrameEncoder { s, windows, spare, last_frames, .. } = e;
        windows.into_values().chain(spare).chain(last_frames.into_values()).for_each(|b| s.free_buf(b));
        let (mean, total_t, h_lat, w_lat) = run?;
        let norm = self.config.normalize_latents(&mean, total_t, h_lat, w_lat);
        Ok((mean, norm))
    }
}

struct FrameEncoder<'e, 's, 'b> {
    enc: &'e WanVaeEncoder,
    s: &'s mut BackendSession<'b>,
    windows: HashMap<String, DeviceBuffer>,
    spare: Vec<DeviceBuffer>,
    last_frames: HashMap<String, DeviceBuffer>,
}

impl FrameEncoder<'_, '_, '_> {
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
        self.s.conv2d_nchw_dev(&format!("wan_vae_enc.{name}.w"), weight, &format!("wan_vae_enc.{name}.b"), bias, x, c_in, h, w, c_out, k, k, pad, out)
    }

    /// Runs a causal 3D conv over a `[c_in, t, h, w]` device buffer frame by frame, preserving
    /// its rolling `[kt * c_in, h, w]` window in `self.windows`.
    fn causal_seq(
        &mut self,
        name: &str,
        conv: &Conv3d,
        x: &DeviceBuffer,
        t: usize,
        (h, w): (usize, usize),
        norm_gamma: Option<&[f32]>,
    ) -> Result<DeviceBuffer, String> {
        let hw = h * w;
        let frame_in = conv.c_in * hw;
        let frame_out = conv.c_out * hw;
        let window = match self.windows.remove(name) {
            Some(b) => b,
            None => {
                let mut b = self.s.alloc_buf(conv.kt * frame_in)?;
                self.s.zero_dev(&mut b)?;
                b
            }
        };
        let mut out = self.take(t * frame_out)?;
        let g_key = format!("wan_vae_enc.{name}.g");
        let at_win = |i: usize| window.slice(i * frame_in * 4, frame_in * 4).map_err(|e| e.to_string());
        for tt in 0..t {
            // Gather input frame `tt` from `[c_in, t, hw]` into the newest slot of `window`.
            let mut cur_slot = at_win(conv.kt - 1)?;
            if t == 1 {
                self.s.copy_f32_range(&mut cur_slot, 0, x, 0, frame_in)?;
            } else {
                for c in 0..conv.c_in {
                    self.s.copy_f32_range(&mut cur_slot, c * hw, x, (c * t + tt) * hw, hw)?;
                }
            }
            if let Some(gamma) = norm_gamma {
                let src = cur_slot.clone();
                self.s.wan_rms_norm_channel_dev(&g_key, gamma, &src, conv.c_in, hw, WAN_RMS_EPS, &mut cur_slot)?;
                let normed = cur_slot.clone();
                self.s.silu_dev(&normed, frame_in, &mut cur_slot)?;
            }
            let mut f_out = self.take(frame_out)?;
            self.conv2d(name, &conv.weight, &conv.bias, &window, conv.kt * conv.c_in, (h, w), conv.c_out, conv.kh, conv.pad_h, &mut f_out)?;
            if t == 1 {
                self.s.copy_f32_range(&mut out, 0, &f_out, 0, frame_out)?;
            } else {
                for c in 0..conv.c_out {
                    self.s.copy_f32_range(&mut out, (c * t + tt) * hw, &f_out, c * hw, hw)?;
                }
            }
            self.give(f_out);
            for i in 1..conv.kt {
                self.s.copy_f32_range(&mut at_win(i - 1)?, 0, &at_win(i)?, 0, frame_in)?;
            }
        }
        self.windows.insert(name.to_owned(), window);
        Ok(out)
    }

    fn resblock(&mut self, name: &str, b: &ResBlock3d, x: DeviceBuffer, t: usize, hw: (usize, usize)) -> Result<DeviceBuffer, String> {
        let h1 = self.causal_seq(&format!("{name}.1"), &b.conv1, &x, t, hw, Some(&b.norm1_gamma))?;
        let mut out = self.causal_seq(&format!("{name}.2"), &b.conv2, &h1, t, hw, Some(&b.norm2_gamma))?;
        self.give(h1);
        let area = hw.0 * hw.1;
        let out_elems = b.conv2.c_out * t * area;
        match &b.shortcut {
            Some(sc) => {
                let sc_out = self.causal_seq(&format!("{name}.s"), sc, &x, t, hw, None)?;
                self.s.residual_add_dev(&mut out, &sc_out, out_elems, 1.0)?;
                self.give(sc_out);
            }
            None => self.s.residual_add_dev(&mut out, &x, out_elems, 1.0)?,
        }
        self.give(x);
        Ok(out)
    }

    fn attention(&mut self, a: &AttnBlock2d, x: DeviceBuffer, t: usize, (h, w): (usize, usize)) -> Result<DeviceBuffer, String> {
        let (c, hw) = (a.to_qkv.c_in, h * w);
        let elems = c * hw;
        let mut out_all = self.take(t * elems)?;
        let mut frame = self.take(elems)?;
        let mut normed = self.take(elems)?;
        let mut qkv = self.take(3 * elems)?;
        let rows = self.take(3 * elems)?;
        let mut proj = self.take(elems)?;
        let part = |b: &DeviceBuffer, i: usize| b.slice(i * elems * 4, elems * 4).map_err(|e| e.to_string());
        for tt in 0..t {
            if t == 1 {
                self.s.copy_f32_range(&mut frame, 0, &x, 0, elems)?;
            } else {
                for ch in 0..c {
                    self.s.copy_f32_range(&mut frame, ch * hw, &x, (ch * t + tt) * hw, hw)?;
                }
            }
            self.s.wan_rms_norm_channel_dev("wan_vae_enc.attn.g", &a.norm_gamma, &frame, c, hw, WAN_RMS_EPS, &mut normed)?;
            self.conv2d("attn.qkv", &a.to_qkv.weight, &a.to_qkv.bias, &normed, c, (h, w), 3 * c, 1, 0, &mut qkv)?;
            for i in 0..3 {
                self.s.transpose_2d_dev(&part(&qkv, i)?, c, hw, &mut part(&rows, i)?)?;
            }
            let mut attended = part(&qkv, 0)?;
            self.s.attn_bidirectional_dev(&part(&rows, 0)?, &part(&rows, 1)?, &part(&rows, 2)?, hw, 1, 1, c, &mut attended)?;
            self.s.transpose_2d_dev(&attended, hw, c, &mut normed)?;
            self.conv2d("attn.proj", &a.proj.weight, &a.proj.bias, &normed, c, (h, w), c, 1, 0, &mut proj)?;
            self.s.residual_add_dev(&mut proj, &frame, elems, 1.0)?;
            if t == 1 {
                self.s.copy_f32_range(&mut out_all, 0, &proj, 0, elems)?;
            } else {
                for ch in 0..c {
                    self.s.copy_f32_range(&mut out_all, (ch * t + tt) * hw, &proj, ch * hw, hw)?;
                }
            }
        }
        [frame, normed, qkv, rows, proj, x].into_iter().for_each(|b| self.give(b));
        Ok(out_all)
    }

    #[allow(clippy::too_many_arguments)]
    fn downsampler(
        &mut self,
        name: &str,
        ds: &Downsampler,
        x: DeviceBuffer,
        c_in: usize,
        t: &mut usize,
        h: &mut usize,
        w: &mut usize,
    ) -> Result<(DeviceBuffer, usize), String> {
        let cur_t = *t;
        let hw = *h * *w;
        let nh = (*h + 1 - 3) / 2 + 1;
        let nw = (*w + 1 - 3) / 2 + 1;
        let nhw = nh * nw;
        let c_out = ds.resample_conv.c_out;
        let wk = format!("wan_vae_enc.{name}.r.w");
        let bk = format!("wan_vae_enc.{name}.r.b");

        let mut spatial_out = self.take(c_out * cur_t * nhw)?;
        let mut f_in = self.take(c_in * hw)?;
        let mut f_out = self.take(c_out * nhw)?;
        for tt in 0..cur_t {
            if cur_t == 1 {
                self.s.copy_f32_range(&mut f_in, 0, &x, 0, c_in * hw)?;
            } else {
                for ch in 0..c_in {
                    self.s.copy_f32_range(&mut f_in, ch * hw, &x, (ch * cur_t + tt) * hw, hw)?;
                }
            }
            self.s.wan_conv2d_s2_pad0101_dev(
                &wk,
                &ds.resample_conv.weight,
                &bk,
                &ds.resample_conv.bias,
                &f_in,
                c_in,
                *h,
                *w,
                c_out,
                &mut f_out,
            )?;
            if cur_t == 1 {
                self.s.copy_f32_range(&mut spatial_out, 0, &f_out, 0, c_out * nhw)?;
            } else {
                for ch in 0..c_out {
                    self.s.copy_f32_range(&mut spatial_out, (ch * cur_t + tt) * nhw, &f_out, ch * nhw, nhw)?;
                }
            }
        }
        self.give(f_in);
        self.give(f_out);
        self.give(x);
        *h = nh;
        *w = nw;

        let Some(ref tc) = ds.time_conv else {
            return Ok((spatial_out, c_out));
        };
        let slot_key = format!("{name}.tc");
        let Some(prev) = self.last_frames.remove(&slot_key) else {
            // Chunk 0: store last frame (cur_t == 1 for Wan) and pass through unchanged.
            let mut last = self.take(c_out * nhw)?;
            for ch in 0..c_out {
                self.s.copy_f32_range(&mut last, ch * nhw, &spatial_out, (ch * cur_t + cur_t - 1) * nhw, nhw)?;
            }
            self.last_frames.insert(slot_key, last);
            return Ok((spatial_out, c_out));
        };

        // Subsequent chunk: build cat([prev, spatial_out]) windows on device and run stride-2 temporal conv.
        let cat_t = 1 + cur_t;
        let t_out = (cat_t - tc.kt) / 2 + 1;
        let mut tout = self.take(tc.c_out * t_out * nhw)?;
        let mut win = self.take(tc.kt * tc.c_in * nhw)?;
        let mut fo = self.take(tc.c_out * nhw)?;
        let tc_name = format!("{name}.t");
        for ot in 0..t_out {
            for dt in 0..tc.kt {
                let src_t = ot * 2 + dt;
                if src_t == 0 {
                    self.s.copy_f32_range(&mut win, dt * tc.c_in * nhw, &prev, 0, tc.c_in * nhw)?;
                } else {
                    let s_idx = src_t - 1;
                    for ch in 0..tc.c_in {
                        self.s.copy_f32_range(
                            &mut win,
                            (dt * tc.c_in + ch) * nhw,
                            &spatial_out,
                            (ch * cur_t + s_idx) * nhw,
                            nhw,
                        )?;
                    }
                }
            }
            self.conv2d(&tc_name, &tc.weight, &tc.bias, &win, tc.kt * tc.c_in, (nh, nw), tc.c_out, tc.kh, tc.pad_h, &mut fo)?;
            for ch in 0..tc.c_out {
                self.s.copy_f32_range(&mut tout, (ch * t_out + ot) * nhw, &fo, ch * nhw, nhw)?;
            }
        }
        // Save last frame of current chunk back into slot.
        let mut last = prev;
        for ch in 0..c_out {
            self.s.copy_f32_range(&mut last, ch * nhw, &spatial_out, (ch * cur_t + cur_t - 1) * nhw, nhw)?;
        }
        self.last_frames.insert(slot_key, last);
        self.give(win);
        self.give(fo);
        self.give(spatial_out);
        *t = t_out;
        Ok((tout, c_out))
    }

    fn encode_chunk(
        &mut self,
        x_in: DeviceBuffer,
        _in_c: usize,
        mut t: usize,
        mut h: usize,
        mut w: usize,
        _first: bool,
    ) -> Result<(DeviceBuffer, usize, usize, usize), String> {
        let enc = self.enc;
        let mut cur = self.causal_seq("cin", &enc.conv_in, &x_in, t, (h, w), None)?;
        self.give(x_in);
        let mut c = enc.conv_in.c_out;

        for (bi, db) in enc.down_blocks.iter().enumerate() {
            match db {
                DownBlock::Residual { resnets, downsampler, avg_down } => {
                    let (ti, hi, wi) = (t, h, w);
                    let xc_elems = avg_down.0 * ti * hi * wi;
                    let mut xc = self.take(xc_elems)?;
                    self.s.copy_f32_range(&mut xc, 0, &cur, 0, xc_elems)?;
                    for (ri, rb) in resnets.iter().enumerate() {
                        cur = self.resblock(&format!("d{bi}.{ri}"), rb, cur, t, (h, w))?;
                        c = rb.conv2.c_out;
                    }
                    if let Some(ds) = downsampler {
                        let (next, nc) = self.downsampler(&format!("d{bi}"), ds, cur, c, &mut t, &mut h, &mut w)?;
                        cur = next;
                        c = nc;
                    }
                    let sc_elems = avg_down.1 * t * h * w;
                    let mut sc = self.take(sc_elems)?;
                    self.s.wan_avg_down_3d_dev(&xc, avg_down.0, avg_down.1, ti, hi, wi, avg_down.2, avg_down.3, &mut sc)?;
                    self.give(xc);
                    self.s.residual_add_dev(&mut cur, &sc, sc_elems, 1.0)?;
                    self.give(sc);
                }
                DownBlock::PlainRes(rb) => {
                    cur = self.resblock(&format!("d{bi}"), rb, cur, t, (h, w))?;
                    c = rb.conv2.c_out;
                }
                DownBlock::PlainDown(ds) => {
                    let (next, nc) = self.downsampler(&format!("d{bi}"), ds, cur, c, &mut t, &mut h, &mut w)?;
                    cur = next;
                    c = nc;
                }
            }
        }

        cur = self.resblock("mr0", &enc.mid_res0, cur, t, (h, w))?;
        cur = self.attention(&enc.mid_attn, cur, t, (h, w))?;
        cur = self.resblock("mr1", &enc.mid_res1, cur, t, (h, w))?;
        let out = self.causal_seq("cout", &enc.conv_out, &cur, t, (h, w), Some(&enc.norm_out_gamma))?;
        self.give(cur);
        Ok((out, t, h, w))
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
