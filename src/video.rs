//! Byte-exact Mobiclip GBA v1 native BGR555 video decoding.
//!
//! Pixels are `u16` BGR555 (`0b0BBBBBGGGGGRRRRR`). I-frames store a
//! quarter-resolution 4x4 BTC grid per 16x16 macroblock and reconstruct
//! the full frame with two 4x bilinear passes. P-frames use a
//! hierarchical binary-tree partition over 8x8 macroblocks with three
//! sub-streams (MSB-first control bits, BGR555 pixels, motion-vector
//! bytes). Type 2 frames are P-frames followed by an 8x8-boundary
//! deblocking pass that writes the average only into the pixel on the
//! right of a vertical boundary and below a horizontal boundary.

use crate::error::{Error, Result};

/// Exact ARM BGR555 50/50 average used by upsampling and deblocking.
///
/// The masked channel bits (`0x0420`) are taken from the first operand.
#[inline]
#[must_use]
pub const fn bgr555_avg(a: u16, b: u16) -> u16 {
    let a = a as u32;
    let b = b as u32;
    ((((a & 0x7BDF) + (b & 0x7BDF)) >> 1) | (a & 0x0420)) as u16
}

/// BGR555 average taking the `0x0420` bits from the second operand.
///
/// The ARM code uses this form for the last interpolation step of each
/// 4x group and for deblocking, where the average overwrites the second
/// pixel of the pair.
#[inline]
const fn bgr555_avg_second(a: u16, b: u16) -> u16 {
    let a = a as u32;
    let b = b as u32;
    ((((a & 0x7BDF) + (b & 0x7BDF)) >> 1) | (b & 0x0420)) as u16
}

/// Packed two-pixel BGR555 average, first-operand `0x0420` bits.
///
/// The ARM vertical interpolation and horizontal deblocking operate on
/// whole `u32` words holding two pixels, so the shift bleeds one bit
/// from the odd pixel into bit 15 of the even pixel. Reproducing the
/// packed arithmetic is required for byte-exact output.
#[inline]
const fn bgr555_avg_packed(a: u32, b: u32) -> u32 {
    ((a & 0x7BDF_7BDF).wrapping_add(b & 0x7BDF_7BDF) >> 1) | (a & 0x0420_0420)
}

/// Packed two-pixel BGR555 average, second-operand `0x0420` bits.
#[inline]
const fn bgr555_avg_packed_second(a: u32, b: u32) -> u32 {
    ((a & 0x7BDF_7BDF).wrapping_add(b & 0x7BDF_7BDF) >> 1) | (b & 0x0420_0420)
}

/// `(x + 1) / 3` endpoint interpolation lookup used for BTC palettes.
#[inline]
#[must_use]
pub const fn div3_lut(x: u32) -> u16 {
    ((x + 1) / 3) as u16
}

fn palette(c0: u16, c1: u16) -> [u16; 4] {
    let ch = |c: u16, shift: u32| -> u32 { ((c >> shift) & 31) as u32 };
    let mix = |shift: u32, first: u16, second: u16| -> u16 {
        let a = ch(first, shift);
        let b = ch(second, shift);
        // ARM order: LUT[c_second + 2 * c_first].
        div3_lut(b + 2 * a)
    };
    let c2 = (mix(10, c0, c1) << 10) | (mix(5, c0, c1) << 5) | mix(0, c0, c1);
    let c3 = (mix(10, c1, c0) << 10) | (mix(5, c1, c0) << 5) | mix(0, c1, c0);
    [c0, c1, c2, c3]
}

/// Decode a Type 0 I-frame into `fb` (`width * height` BGR555 pixels).
///
/// The compressed size must be `(width / 16) * (height / 16) * 8` bytes;
/// width and height must be multiples of 16.
pub fn decode_iframe(frame: &[u8], fb: &mut [u16], width: u32, height: u32) -> Result<()> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || !w.is_multiple_of(16) || !h.is_multiple_of(16) {
        return Err(Error::InvalidDimensions { width, height });
    }
    if fb.len() < w * h {
        return Err(Error::UnexpectedEof);
    }
    let expected = (w / 16) * (h / 16) * 8;
    if frame.len() < expected {
        return Err(Error::UnexpectedEof);
    }
    fb[..w * h].fill(0);

    // Stage 1: sparse 4x4 BTC grid per 16x16 macroblock.
    let mut pos = 0usize;
    for by in (0..h).step_by(16) {
        for bx in (0..w).step_by(16) {
            let c0 = u16::from_le_bytes([frame[pos], frame[pos + 1]]);
            let c1 = u16::from_le_bytes([frame[pos + 2], frame[pos + 3]]);
            let bits = u32::from_le_bytes([
                frame[pos + 4],
                frame[pos + 5],
                frame[pos + 6],
                frame[pos + 7],
            ]);
            pos += 8;
            let pal = palette(c0, c1);
            for sy in 0..4usize {
                let row = (by + sy * 4) * w + bx;
                for sx in 0..4usize {
                    let idx = ((bits >> (2 * (sy * 4 + sx))) & 3) as usize;
                    fb[row + sx * 4] = pal[idx];
                }
            }
        }
    }

    // Stage 2: horizontal 4x interpolation on sparse rows.
    for y in (0..h).step_by(4) {
        let row = y * w;
        let mut x = 0usize;
        while x + 4 < w {
            let p0 = fb[row + x];
            let p4 = fb[row + x + 4];
            let p2 = bgr555_avg(p0, p4);
            fb[row + x + 2] = p2;
            fb[row + x + 1] = bgr555_avg(p0, p2);
            fb[row + x + 3] = bgr555_avg_second(p2, p4);
            x += 4;
        }
        let last = fb[row + w - 4];
        fb[row + w - 3] = last;
        fb[row + w - 2] = last;
        fb[row + w - 1] = last;
    }

    // Stage 3: vertical 4x interpolation, packed two pixels at a time
    // exactly like the ARM `u32` code (see `bgr555_avg_packed`).
    for x in (0..w).step_by(2) {
        let mut y = 0usize;
        while y + 4 < h {
            let pack = |fb: &[u16], yy: usize| -> u32 {
                (fb[yy * w + x] as u32) | ((fb[yy * w + x + 1] as u32) << 16)
            };
            let p0 = pack(fb, y);
            let p4 = pack(fb, y + 4);
            let p2 = bgr555_avg_packed(p0, p4);
            let y1 = bgr555_avg_packed(p0, p2);
            let y3 = bgr555_avg_packed_second(p2, p4);
            for (yy, val) in [(y + 2, p2), (y + 1, y1), (y + 3, y3)] {
                fb[yy * w + x] = val as u16;
                fb[yy * w + x + 1] = (val >> 16) as u16;
            }
            y += 4;
        }
        let last0 = fb[(h - 4) * w + x];
        let last1 = fb[(h - 4) * w + x + 1];
        for dy in 1..4usize {
            fb[(h - 4 + dy) * w + x] = last0;
            fb[(h - 4 + dy) * w + x + 1] = last1;
        }
    }
    Ok(())
}

/// MSB-first control bit reader over little-endian `u32` words.
///
/// Each word is consumed from its most significant bit, matching the
/// ARM `adds r6, r6, r6` shift-out loop with word refill.
#[derive(Debug, Clone, Copy)]
struct BitReader<'a> {
    data: &'a [u8],
    word: u32,
    remaining: u32,
    byte_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            word: 0,
            remaining: 0,
            byte_pos: 0,
        }
    }

    fn bit(&mut self) -> Result<u32> {
        if self.remaining == 0 {
            let b = self
                .data
                .get(self.byte_pos..self.byte_pos + 4)
                .ok_or(Error::CorruptedData("control bitstream"))?;
            self.word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            self.byte_pos += 4;
            self.remaining = 32;
        }
        let bit = self.word >> 31;
        self.word <<= 1;
        self.remaining -= 1;
        Ok(bit)
    }
}

/// State of the three P-frame sub-streams while decoding blocks.
struct PState<'a> {
    bits: BitReader<'a>,
    pixels: &'a [u8],
    pixel_pos: usize,
    mvs: &'a [u8],
    mv_pos: usize,
    prev: &'a [u16],
    dst: &'a mut [u16],
    width: usize,
    height: usize,
}

impl PState<'_> {
    fn pixel(&mut self) -> Result<u16> {
        let b = self
            .pixels
            .get(self.pixel_pos..self.pixel_pos + 2)
            .ok_or(Error::CorruptedData("pixel stream"))?;
        self.pixel_pos += 2;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn motion(&mut self) -> Result<(i32, i32)> {
        let m = *self
            .mvs
            .get(self.mv_pos)
            .ok_or(Error::CorruptedData("motion vector stream"))?;
        self.mv_pos += 1;
        Ok(((m & 0x0F) as i32 - 8, (m >> 4) as i32 - 8))
    }

    fn src_pixel(&self, x: i32, y: i32) -> u16 {
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.prev[cy * self.width + cx]
    }

    fn copy_block(&mut self, x: usize, y: usize, w: usize, h: usize, dx: i32, dy: i32) {
        let sx = x as i32 + dx;
        let sy = y as i32 + dy;
        // Fast path: the whole source rectangle is inside the frame, so
        // each row is one contiguous slice copy.
        if sx >= 0 && sy >= 0 && sx + w as i32 <= self.width as i32 && sy + h as i32 <= self.height as i32 {
            let (sx, sy) = (sx as usize, sy as usize);
            for row in 0..h {
                let src = (sy + row) * self.width + sx;
                let dst = (y + row) * self.width + x;
                self.dst[dst..dst + w].copy_from_slice(&self.prev[src..src + w]);
            }
            return;
        }
        for row in 0..h {
            for col in 0..w {
                let v = self.src_pixel(x as i32 + col as i32 + dx, y as i32 + row as i32 + dy);
                self.dst[(y + row) * self.width + (x + col)] = v;
            }
        }
    }

    fn decode_block(&mut self, x: usize, y: usize, w: usize, h: usize) -> Result<()> {
        let leaf = w * h == 2;
        if self.bits.bit()? == 0 {
            if self.bits.bit()? == 0 {
                self.copy_block(x, y, w, h, 0, 0);
            } else {
                let (dx, dy) = self.motion()?;
                self.copy_block(x, y, w, h, dx, dy);
            }
            return Ok(());
        }
        if leaf {
            if self.bits.bit()? == 0 {
                // 10: motion copy plus constant residual.
                let (dx, dy) = self.motion()?;
                let delta = self.pixel()?;
                self.add_block((x, y, w, h), dx, dy, delta);
            } else if self.bits.bit()? == 0 {
                // 110: solid fill.
                let color = self.pixel()?;
                self.fill_block(x, y, w, h, color);
            } else {
                // 111: two literal pixels in raster order.
                let a = self.pixel()?;
                let b = self.pixel()?;
                if w == 2 {
                    self.dst[y * self.width + x] = a;
                    self.dst[y * self.width + x + 1] = b;
                } else {
                    self.dst[y * self.width + x] = a;
                    self.dst[(y + 1) * self.width + x] = b;
                }
            }
            return Ok(());
        }
        if self.bits.bit()? == 0 {
            if self.bits.bit()? == 0 {
                // 100: horizontal split.
                if h < 2 {
                    return Err(Error::CorruptedData("horizontal split"));
                }
                self.decode_block(x, y, w, h / 2)?;
                self.decode_block(x, y + h / 2, w, h / 2)?;
            } else {
                // 101: vertical split.
                if w < 2 {
                    return Err(Error::CorruptedData("vertical split"));
                }
                self.decode_block(x, y, w / 2, h)?;
                self.decode_block(x + w / 2, y, w / 2, h)?;
            }
        } else if self.bits.bit()? == 0 {
            // 110: motion copy plus constant residual.
            let (dx, dy) = self.motion()?;
            let delta = self.pixel()?;
            self.add_block((x, y, w, h), dx, dy, delta);
        } else {
            // 111: solid fill.
            let color = self.pixel()?;
            self.fill_block(x, y, w, h, color);
        }
        Ok(())
    }

    fn add_block(&mut self, rect: (usize, usize, usize, usize), dx: i32, dy: i32, delta: u16) {
        let (x, y, w, h) = rect;
        let sx = x as i32 + dx;
        let sy = y as i32 + dy;
        if sx >= 0 && sy >= 0 && sx + w as i32 <= self.width as i32 && sy + h as i32 <= self.height as i32 {
            let (sx, sy) = (sx as usize, sy as usize);
            for row in 0..h {
                let src = (sy + row) * self.width + sx;
                let dst = (y + row) * self.width + x;
                for col in 0..w {
                    self.dst[dst + col] = self.prev[src + col].wrapping_add(delta);
                }
            }
            return;
        }
        for row in 0..h {
            for col in 0..w {
                let v = self.src_pixel(x as i32 + col as i32 + dx, y as i32 + row as i32 + dy);
                self.dst[(y + row) * self.width + (x + col)] = v.wrapping_add(delta);
            }
        }
    }

    fn fill_block(&mut self, x: usize, y: usize, w: usize, h: usize, color: u16) {
        for row in 0..h {
            for col in 0..w {
                self.dst[(y + row) * self.width + (x + col)] = color;
            }
        }
    }
}

/// Decode a Type 1 P-frame (or the P-frame stage of Type 2).
///
/// `frame` starts with two little-endian `u16` sub-stream lengths:
/// control bytes and pixel-stream bytes; the remainder is the
/// motion-vector stream. Motion-compensated reads outside the frame are
/// edge-clamped (the ARM code reads framebuffer memory directly; all
/// encoder-produced vectors stay in range for valid streams).
pub fn decode_pframe(frame: &[u8], prev: &[u16], dst: &mut [u16], width: u32, height: u32) -> Result<()> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || !w.is_multiple_of(8) || !h.is_multiple_of(8) {
        return Err(Error::InvalidDimensions { width, height });
    }
    if prev.len() < w * h || dst.len() < w * h {
        return Err(Error::UnexpectedEof);
    }
    if frame.len() < 4 {
        return Err(Error::UnexpectedEof);
    }
    let ctrl_len = u16::from_le_bytes([frame[0], frame[1]]) as usize;
    let pix_len = u16::from_le_bytes([frame[2], frame[3]]) as usize;
    let ctrl = frame.get(4..4 + ctrl_len).ok_or(Error::UnexpectedEof)?;
    let pixels = frame
        .get(4 + ctrl_len..4 + ctrl_len + pix_len)
        .ok_or(Error::UnexpectedEof)?;
    let mvs = frame
        .get(4 + ctrl_len + pix_len..)
        .ok_or(Error::UnexpectedEof)?;
    let mut state = PState {
        bits: BitReader::new(ctrl),
        pixels,
        pixel_pos: 0,
        mvs,
        mv_pos: 0,
        prev,
        dst,
        width: w,
        height: h,
    };
    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            state.decode_block(bx, by, 8, 8)?;
        }
    }
    Ok(())
}

/// Apply the Type 2 deblocking post-filter in place.
///
/// For every vertical 8-pixel boundary, the pixel right of the boundary
/// becomes `bgr555_avg(left, right)`; for every horizontal boundary, the
/// pixel below becomes `bgr555_avg(above, below)`. This matches the ARM
/// routine, which stores the average only on one side of each boundary.
pub fn apply_deblock(fb: &mut [u16], width: u32, height: u32) -> Result<()> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || fb.len() < w * h {
        return Err(Error::InvalidDimensions { width, height });
    }
    // Vertical boundaries: halfword average stored to the right pixel.
    for y in 0..h {
        let mut x = 8usize;
        while x < w {
            let i = y * w + x;
            fb[i] = bgr555_avg_second(fb[i - 1], fb[i]);
            x += 8;
        }
    }
    // Horizontal boundaries: packed word average stored to the row below.
    for y in (8..h).step_by(8) {
        for x in (0..w).step_by(2) {
            let above = (fb[(y - 1) * w + x] as u32) | ((fb[(y - 1) * w + x + 1] as u32) << 16);
            let below = (fb[y * w + x] as u32) | ((fb[y * w + x + 1] as u32) << 16);
            let avg = bgr555_avg_packed_second(above, below);
            fb[y * w + x] = avg as u16;
            fb[y * w + x + 1] = (avg >> 16) as u16;
        }
    }
    Ok(())
}

/// Decode any v1 video frame by type (0, 1, or 2) into `dst`.
///
/// `prev` is the previously decoded frame (ignored for I-frames).
pub fn decode_frame(
    frame_type: u8,
    frame: &[u8],
    prev: &[u16],
    dst: &mut [u16],
    width: u32,
    height: u32,
) -> Result<()> {
    match frame_type {
        0 => decode_iframe(frame, dst, width, height),
        1 => decode_pframe(frame, prev, dst, width, height),
        2 => {
            decode_pframe(frame, prev, dst, width, height)?;
            apply_deblock(dst, width, height)
        }
        other => Err(Error::InvalidFrameType(other)),
    }
}

/// Convert a BGR555 frame to RGBA8888 (8 bits per channel, alpha 255).
///
/// Uses the exact `<< 3` channel expansion of the ARM-era tooling; the
/// output length is `fb.len() * 4` bytes and `out` must be that large.
pub fn bgr555_to_rgba8888(fb: &[u16], out: &mut [u8]) -> Result<()> {
    if out.len() < fb.len() * 4 {
        return Err(Error::UnexpectedEof);
    }
    for (i, &c) in fb.iter().enumerate() {
        out[i * 4] = ((c & 31) << 3) as u8;
        out[i * 4 + 1] = (((c >> 5) & 31) << 3) as u8;
        out[i * 4 + 2] = (((c >> 10) & 31) << 3) as u8;
        out[i * 4 + 3] = 255;
    }
    Ok(())
}

/// Convert a BGR555 frame to RGB888 (3 bytes per pixel).
pub fn bgr555_to_rgb888(fb: &[u16], out: &mut [u8]) -> Result<()> {
    if out.len() < fb.len() * 3 {
        return Err(Error::UnexpectedEof);
    }
    for (i, &c) in fb.iter().enumerate() {
        out[i * 3] = ((c & 31) << 3) as u8;
        out[i * 3 + 1] = (((c >> 5) & 31) << 3) as u8;
        out[i * 3 + 2] = (((c >> 10) & 31) << 3) as u8;
    }
    Ok(())
}
