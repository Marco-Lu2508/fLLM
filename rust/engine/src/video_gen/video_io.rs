//! Pure-Rust video container & animation encoders (no ffmpeg dependency).
//!
//! Writes:
//! - **MJPEG in RIFF AVI** (`.avi`, `video/x-msvideo`): baseline JPEG frames inside standard `hdrl`/`movi`/`idx1`
//!   chunks playable by VLC, mpv, ffmpeg, and OpenCV.
//! - **Animated PNG (APNG)** (`.png`, `image/png`): lossless 24-bit RGB animation playable natively in all modern
//!   browsers (`<img>`), constructed by muxing `image::codecs::png::PngEncoder` `IDAT` payloads with `acTL`/`fcTL`/`fdAT`.
//!
//! Also provides `decode_input_image_rgb` for Wan2.2 TI2V image-to-video conditioning.

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{ColorType, ImageEncoder, ImageReader};
use std::io::Cursor;

/// IEEE 802.3 CRC-32 (matching the PNG/APNG specification).
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for part in parts {
        for &b in *part {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let c = crc32(&[chunk_type, data]);
    out.extend_from_slice(&c.to_be_bytes());
}

fn extract_idat_payload(png_bytes: &[u8]) -> Result<Vec<u8>, String> {
    if png_bytes.len() < 8 || &png_bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("internal PNG encoder produced invalid header".into());
    }
    let mut off = 8usize;
    let mut idat = Vec::new();
    while off + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[off..off + 4].try_into().unwrap()) as usize;
        let kind = &png_bytes[off + 4..off + 8];
        let data_start = off + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or("corrupt PNG chunk length")?;
        if data_end + 4 > png_bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        if kind == b"IDAT" {
            idat.extend_from_slice(&png_bytes[data_start..data_end]);
        } else if kind == b"IEND" {
            break;
        }
        off = data_end + 4;
    }
    if idat.is_empty() {
        return Err("encoded PNG frame contained no IDAT chunk".into());
    }
    Ok(idat)
}

fn encode_frame_png(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    PngEncoder::new(&mut buf)
        .write_image(rgb, width, height, ColorType::Rgb8.into())
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    Ok(buf)
}

fn encode_frame_jpeg(rgb: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    JpegEncoder::new_with_quality(&mut buf, quality)
        .encode(rgb, width, height, ColorType::Rgb8.into())
        .map_err(|e| format!("JPEG encode failed: {e}"))?;
    Ok(buf)
}

/// Encodes RGB8 video frames (`frames[i].len() == width * height * 3`) as a lossless APNG
/// (`image/png`, infinite loop, exact frame rate `fps`).
pub fn encode_apng(frames: &[Vec<u8>], width: u32, height: u32, fps: u32) -> Result<Vec<u8>, String> {
    if frames.is_empty() {
        return Err("cannot encode APNG with 0 frames".into());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("frame dimensions overflow")?;
    for (i, f) in frames.iter().enumerate() {
        if f.len() != expected {
            return Err(format!("frame {i} has {} bytes, expected {expected}", f.len()));
        }
    }
    let delay_den = fps.max(1).min(u16::MAX as u32) as u16;
    let delay_num: u16 = 1;

    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    push_png_chunk(&mut out, b"IHDR", &ihdr);

    if frames.len() > 1 {
        let mut actl = [0u8; 8];
        actl[0..4].copy_from_slice(&(frames.len() as u32).to_be_bytes());
        actl[4..8].copy_from_slice(&0u32.to_be_bytes()); // loop forever
        push_png_chunk(&mut out, b"acTL", &actl);
    }

    let mut seq: u32 = 0;
    for (idx, frame) in frames.iter().enumerate() {
        let png = encode_frame_png(frame, width, height)?;
        let idat = extract_idat_payload(&png)?;
        if frames.len() > 1 {
            let mut fctl = [0u8; 26];
            fctl[0..4].copy_from_slice(&seq.to_be_bytes());
            seq += 1;
            fctl[4..8].copy_from_slice(&width.to_be_bytes());
            fctl[8..12].copy_from_slice(&height.to_be_bytes());
            // x_offset = 0, y_offset = 0
            fctl[20..22].copy_from_slice(&delay_num.to_be_bytes());
            fctl[22..24].copy_from_slice(&delay_den.to_be_bytes());
            fctl[24] = 0; // APNG_DISPOSE_OP_NONE
            fctl[25] = 0; // APNG_BLEND_OP_SOURCE
            push_png_chunk(&mut out, b"fcTL", &fctl);
        }
        if idx == 0 {
            push_png_chunk(&mut out, b"IDAT", &idat);
        } else {
            let mut fdat = Vec::with_capacity(4 + idat.len());
            fdat.extend_from_slice(&seq.to_be_bytes());
            seq += 1;
            fdat.extend_from_slice(&idat);
            push_png_chunk(&mut out, b"fdAT", &fdat);
        }
    }
    push_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Encodes RGB8 video frames (`frames[i].len() == width * height * 3`) as Motion JPEG in a
/// standard RIFF AVI container (`video/x-msvideo`) with an `idx1` index table.
pub fn encode_mjpeg_avi(
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
    fps: u32,
    jpeg_quality: u8,
) -> Result<Vec<u8>, String> {
    if frames.is_empty() {
        return Err("cannot encode AVI with 0 frames".into());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("frame dimensions overflow")?;
    let fps = fps.max(1);
    let q = jpeg_quality.clamp(10, 100);
    let mut jpegs = Vec::with_capacity(frames.len());
    let mut max_frame_size = 0u32;
    for (i, f) in frames.iter().enumerate() {
        if f.len() != expected {
            return Err(format!("frame {i} has {} bytes, expected {expected}", f.len()));
        }
        let j = encode_frame_jpeg(f, width, height, q)?;
        max_frame_size = max_frame_size.max(j.len() as u32);
        jpegs.push(j);
    }

    let num_frames = jpegs.len() as u32;
    let usec_per_frame = 1_000_000u32 / fps;

    // MainAVIHeader (avih): 56 bytes
    let mut avih = [0u8; 56];
    avih[0..4].copy_from_slice(&usec_per_frame.to_le_bytes()); // dwMicroSecPerFrame
    avih[4..8].copy_from_slice(&(max_frame_size.saturating_mul(fps)).to_le_bytes()); // dwMaxBytesPerSec
    avih[12..16].copy_from_slice(&0x10u32.to_le_bytes()); // AVIF_HASINDEX
    avih[16..20].copy_from_slice(&num_frames.to_le_bytes()); // dwTotalFrames
    avih[24..28].copy_from_slice(&1u32.to_le_bytes()); // dwStreams
    avih[28..32].copy_from_slice(&max_frame_size.to_le_bytes()); // dwSuggestedBufferSize
    avih[32..36].copy_from_slice(&width.to_le_bytes());
    avih[36..40].copy_from_slice(&height.to_le_bytes());

    // AVIStreamHeader (strh): 56 bytes
    let mut strh = [0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"MJPG");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes()); // dwScale
    strh[24..28].copy_from_slice(&fps.to_le_bytes()); // dwRate
    strh[32..36].copy_from_slice(&num_frames.to_le_bytes()); // dwLength
    strh[36..40].copy_from_slice(&max_frame_size.to_le_bytes()); // dwSuggestedBufferSize
    strh[40..44].copy_from_slice(&(-1i32).to_le_bytes()); // dwQuality (default)
    strh[52..54].copy_from_slice(&(width as u16).to_le_bytes());
    strh[54..56].copy_from_slice(&(height as u16).to_le_bytes());

    // BITMAPINFOHEADER (strf): 40 bytes
    let mut strf = [0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&width.to_le_bytes());
    strf[8..12].copy_from_slice(&height.to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes()); // biPlanes
    strf[14..16].copy_from_slice(&24u16.to_le_bytes()); // biBitCount
    strf[16..20].copy_from_slice(b"MJPG");
    strf[20..24].copy_from_slice(&(width.saturating_mul(height).saturating_mul(3)).to_le_bytes());

    let push_chunk = |dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        dst.extend_from_slice(tag);
        dst.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        dst.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            dst.push(0);
        }
    };

    let mut strl = Vec::new();
    strl.extend_from_slice(b"strl");
    push_chunk(&mut strl, b"strh", &strh);
    push_chunk(&mut strl, b"strf", &strf);

    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    push_chunk(&mut hdrl, b"avih", &avih);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(strl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&strl);

    let mut movi = Vec::new();
    movi.extend_from_slice(b"movi");
    let mut idx1 = Vec::with_capacity(jpegs.len() * 16);
    for j in &jpegs {
        let offset = movi.len() as u32; // offset relative to start of 'movi'
        push_chunk(&mut movi, b"00dc", j);
        idx1.extend_from_slice(b"00dc");
        idx1.extend_from_slice(&0x10u32.to_le_bytes()); // AVIIF_KEYFRAME
        idx1.extend_from_slice(&offset.to_le_bytes());
        idx1.extend_from_slice(&(j.len() as u32).to_le_bytes());
    }

    let mut avi_body = Vec::new();
    avi_body.extend_from_slice(b"AVI ");
    avi_body.extend_from_slice(b"LIST");
    avi_body.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
    avi_body.extend_from_slice(&hdrl);
    avi_body.extend_from_slice(b"LIST");
    avi_body.extend_from_slice(&(movi.len() as u32).to_le_bytes());
    avi_body.extend_from_slice(&movi);
    push_chunk(&mut avi_body, b"idx1", &idx1);

    let mut out = Vec::with_capacity(8 + avi_body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(avi_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&avi_body);
    Ok(out)
}

/// Converts a normalized video tensor `[3, T, H, W]` in `[-1, 1]` to `T` RGB8 frames.
pub fn tensor_to_rgb_frames(data: &[f32], t_frames: usize, height: usize, width: usize) -> Result<Vec<Vec<u8>>, String> {
    let hw = height.checked_mul(width).ok_or("frame size overflow")?;
    let plane = t_frames.checked_mul(hw).ok_or("video plane overflow")?;
    let expected = plane.checked_mul(3).ok_or("video size overflow")?;
    if data.len() != expected {
        return Err(format!("video tensor has {} elements, expected {expected} (3x{t_frames}x{height}x{width})", data.len()));
    }
    let mut frames = Vec::with_capacity(t_frames);
    for t in 0..t_frames {
        let mut rgb = vec![0u8; hw * 3];
        let r_base = t * hw;
        let g_base = plane + t * hw;
        let b_base = 2 * plane + t * hw;
        for i in 0..hw {
            let r = ((data[r_base + i].clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8;
            let g = ((data[g_base + i].clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8;
            let b = ((data[b_base + i].clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8;
            rgb[i * 3] = r;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = b;
        }
        frames.push(rgb);
    }
    Ok(frames)
}

/// Decodes an input image (raw bytes or data-URI base64) and resizes it to `(width, height)`,
/// returning `[3, 1, H, W]` normalized to `[-1, 1]` for Wan2.2 TI2V image-to-video conditioning.
pub fn decode_image_to_chw_f32(raw_bytes: &[u8], width: u32, height: u32) -> Result<Vec<f32>, String> {
    let reader = ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot detect input image format: {e}"))?;
    let img = reader
        .decode()
        .map_err(|e| format!("cannot decode input image: {e}"))?;
    let resized = img
        .resize_exact(width, height, image::imageops::FilterType::CatmullRom)
        .to_rgb8();
    let hw = (width as usize) * (height as usize);
    let mut out = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        let p = resized.as_raw();
        out[i] = (f32::from(p[i * 3]) / 255.0) * 2.0 - 1.0;
        out[hw + i] = (f32::from(p[i * 3 + 1]) / 255.0) * 2.0 - 1.0;
        out[2 * hw + i] = (f32::from(p[i * 3 + 2]) / 255.0) * 2.0 - 1.0;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frames() -> Vec<Vec<u8>> {
        let (w, h) = (16usize, 12usize);
        (0..4usize)
            .map(|t| {
                let mut rgb = vec![0u8; w * h * 3];
                for y in 0..h {
                    for x in 0..w {
                        let i = (y * w + x) * 3;
                        rgb[i] = ((x * 16 + t * 40) % 256) as u8;
                        rgb[i + 1] = ((y * 20) % 256) as u8;
                        rgb[i + 2] = ((t * 60) % 256) as u8;
                    }
                }
                rgb
            })
            .collect()
    }

    #[test]
    fn mjpeg_avi_and_apng_encode_valid_headers_and_frames() {
        let frames = sample_frames();
        let avi = encode_mjpeg_avi(&frames, 16, 12, 16, 90).unwrap();
        assert_eq!(&avi[0..4], b"RIFF");
        assert_eq!(&avi[8..12], b"AVI ");
        assert!(avi.windows(4).any(|w| w == b"MJPG"));
        assert!(avi.windows(4).any(|w| w == b"00dc"));
        assert!(avi.windows(4).any(|w| w == b"idx1"));

        let apng = encode_apng(&frames, 16, 12, 16).unwrap();
        assert_eq!(&apng[0..8], b"\x89PNG\r\n\x1a\n");
        assert!(apng.windows(4).any(|w| w == b"acTL"));
        assert!(apng.windows(4).any(|w| w == b"fcTL"));
        assert!(apng.windows(4).any(|w| w == b"fdAT"));
        assert_eq!(&apng[apng.len() - 8..apng.len() - 4], b"IEND");
        // Verify first frame decodes cleanly via the `image` crate.
        let decoded = ImageReader::new(Cursor::new(&apng))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!((decoded.width(), decoded.height()), (16, 12));
    }

    #[test]
    fn tensor_to_rgb_and_decode_roundtrip() {
        let (t, h, w) = (2usize, 8usize, 8usize);
        let mut data = vec![0.0f32; 3 * t * h * w];
        for i in 0..h * w {
            data[i] = 1.0; // R = 255
            data[t * h * w + i] = -1.0; // G = 0
            data[2 * t * h * w + i] = 0.0; // B = 128
        }
        let frames = tensor_to_rgb_frames(&data, t, h, w).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(&frames[0][0..3], &[255, 0, 128]);
        let png = encode_frame_png(&frames[0], w as u32, h as u32).unwrap();
        let chw = decode_image_to_chw_f32(&png, w as u32, h as u32).unwrap();
        assert!((chw[0] - 1.0).abs() < 1e-2);
        assert!((chw[h * w] - (-1.0)).abs() < 1e-2);
    }
}
