//! Clean-room **ActImagine Mobiclip GBA v2 (`VXGB`)** video decoder.
//!
//! Decodes contiguous bit-packed `VXGB` video bitstreams (starting at
//! `+0x0038` in a `VXGB` container) into a 4-framebuffer YUV420 ring
//! (`256`-byte stride Y + byte-interleaved `U, V`), with bit-exact
//! 2×2 checkerboard ordered-dithered YUV420→BGR555 conversion.

use crate::error::{Error, Result};
use crate::v2::cavlc::{build_quant_scales, decode_cavlc_4x4, dequant_idct_4x4_add, CBP_TABLE};
use crate::v2::container::VxgbHeader;

/// Row stride in bytes of the Y plane (`256` bytes).
pub const VXGB_Y_STRIDE: usize = 256;

/// Row stride in bytes of the byte-interleaved UV plane (`256` bytes).
pub const VXGB_UV_STRIDE: usize = 256;

/// Byte size of one Y framebuffer plane (`256 × 160 = 0xA000`).
pub const VXGB_Y_PLANE_SIZE: usize = 0xA000;

/// Byte size of one interleaved UV framebuffer plane (`256 × 80 = 0x5000`).
pub const VXGB_UV_PLANE_SIZE: usize = 0x5000;

const LUMA_NZ_SIZE: usize = 0xA69;
const LUMA_NZ_BASE: usize = 0x42;
const CHROMA_NZ_SIZE: usize = 0x2B5;
const CHROMA_NZ_BASE: usize = 0x22;
const MV_BUF_SIZE: usize = 0x318;
const MV_BASE: usize = 0x4C;

/// DS VX coded-block-pattern code -> pattern (bits 0..3 luma 4x4 blocks, bit 4 chroma).
const DS_CBP_TABLE: [u8; 32] = [
    0, 8, 4, 2, 1, 31, 15, 10, 5, 12, 3, 16, 14, 13, 11, 7, 9, 6, 30, 27, 26, 29, 23, 21, 24, 18,
    17, 28, 20, 19, 22, 25,
];

/// DS VX block code (the Exp-Golomb value) -> (GBA-numbered block mode, residual follows).
const DS_BLOCK_CODES: [(u8, bool); 24] = [
    (2, false),
    (0, false),
    (1, false),
    (5, false),
    (3, false),
    (9, false),
    (11, false),
    (4, false),
    (2, true),
    (8, false),
    (5, true),
    (6, false),
    (0, true),
    (1, true),
    (10, false),
    (7, false),
    (3, true),
    (9, true),
    (11, true),
    (7, true),
    (8, true),
    (10, true),
    (6, true),
    (4, true),
];

/// Stateful ActImagine Mobiclip GBA v2 (`VXGB`) video decoder: [`VxVideoCore`] sized for
/// `256 × 160` frames (the GBA screen).
pub type VxgbVideoDecoder = VxVideoCore<
    VXGB_Y_PLANE_SIZE,
    VXGB_UV_PLANE_SIZE,
    LUMA_NZ_SIZE,
    CHROMA_NZ_SIZE,
    MV_BUF_SIZE,
    160,
    false,
>;

#[inline]
fn clamp_u8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

#[inline]
fn median3(a: i32, b: i32, c: i32) -> i32 {
    let mn = a.min(b).min(c);
    let mx = a.max(b).max(c);
    a + b + c - mn - mx
}

#[inline]
fn luma_dc_shift(dim: usize) -> u32 {
    match dim {
        4 => 2,
        8 => 3,
        _ => 4,
    }
}

#[inline]
fn chroma_dc_shift(dim: usize) -> u32 {
    match dim {
        4 => 1,
        8 => 2,
        _ => 3,
    }
}

#[inline]
fn px_at(plane: &[u8], idx: isize) -> i32 {
    if idx < 0 {
        0
    } else {
        plane.get(idx as usize).copied().unwrap_or(0) as i32
    }
}

/// MSB-first 32-bit shift-register bitstream reader with 16-bit little-endian
/// halfword refill, matching the `VXGB` ARM7TDMI bitstream format.
#[derive(Debug, Clone)]
pub struct VxgbBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    cnt: i32,
}

impl<'a> VxgbBitReader<'a> {
    /// Create a new bitstream reader starting at bit 0 of `video_data`
    /// (which begins at `+0x0038` in a `VXGB` stream).
    pub fn new(video_data: &'a [u8]) -> Result<Self> {
        if video_data.len() < 2 {
            return Err(Error::UnexpectedEof);
        }
        let w0 = u16::from_le_bytes([video_data[0], video_data[1]]) as u32;
        Ok(Self {
            data: video_data,
            pos: 2,
            buf: w0 << 16,
            cnt: 0,
        })
    }

    /// Create a new bitstream reader positioned at an exact `bit_offset` from
    /// the start of `video_data` (for instant keyframe seeking via
    /// [`crate::v2::VxgbStreamView::seek_entry`]).
    pub fn from_bit_offset(video_data: &'a [u8], bit_offset: usize) -> Result<Self> {
        let byte_off = (bit_offset / 16) * 2;
        let rem_bits = (bit_offset % 16) as u8;
        let end = byte_off.checked_add(2).ok_or(Error::UnexpectedEof)?;
        if end > video_data.len() {
            return Err(Error::UnexpectedEof);
        }
        let w0 = u16::from_le_bytes([video_data[byte_off], video_data[byte_off + 1]]) as u32;
        let mut br = Self {
            data: video_data,
            pos: end,
            buf: w0 << 16,
            cnt: 0,
        };
        if rem_bits > 0 {
            br.skip_bits(rem_bits)?;
        }
        Ok(br)
    }

    /// Exact number of bits consumed from the start of `video_data`.
    #[inline]
    #[must_use]
    pub fn bit_offset(&self) -> usize {
        let buffered = (self.cnt + 16) as usize;
        self.pos * 8 - buffered
    }

    #[inline]
    fn refill(&mut self) {
        let w: u32 = if self.pos + 2 <= self.data.len() {
            u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]) as u32
        } else if self.pos < self.data.len() {
            self.data[self.pos] as u32
        } else {
            0
        };
        self.pos += 2;
        self.cnt += 16;
        let shift = (16 - self.cnt) as u32;
        self.buf |= w << shift;
    }

    #[inline]
    fn check_eof(&self) -> Result<()> {
        if self.bit_offset() > self.data.len().saturating_mul(8) {
            Err(Error::UnexpectedEof)
        } else {
            Ok(())
        }
    }

    /// Peek the next `n` bits (`0 <= n <= 16`) without advancing.
    #[inline]
    #[must_use]
    pub fn peek_bits(&self, n: u8) -> u32 {
        if n == 0 {
            0
        } else {
            self.buf >> (32 - n)
        }
    }

    /// Advance the bitstream by `n` bits (`0 <= n <= 16`).
    #[inline]
    pub fn skip_bits(&mut self, n: u8) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.buf = self.buf.wrapping_shl(n as u32);
        self.cnt -= n as i32;
        if self.cnt < 0 {
            self.refill();
        }
        self.check_eof()
    }

    /// Read `n` unsigned bits (`0 <= n <= 16`).
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        let val = self.buf >> (32 - n);
        self.buf = self.buf.wrapping_shl(n as u32);
        self.cnt -= n as i32;
        if self.cnt < 0 {
            self.refill();
        }
        self.check_eof()?;
        Ok(val)
    }

    /// Count leading zero bits until a terminating `1` bit (consuming both),
    /// returning the zero count (`<= max_zeros`).
    #[inline]
    pub(crate) fn read_leading_zeros_then_one(&mut self, max_zeros: u8) -> Result<u8> {
        let lz = self.buf.leading_zeros();
        if lz > u32::from(max_zeros) {
            return Err(Error::CorruptedData("bitstream zero run overflow"));
        }
        let k = lz as u8;
        self.buf <<= lz + 1;
        self.cnt -= (k as i32) + 1;
        if self.cnt < 0 {
            self.refill();
        }
        self.check_eof()?;
        Ok(k)
    }

    /// Read an unsigned Elias-Gamma code (`1`→0, `010`→1, `011`→2, `00100`→3, ...).
    #[inline]
    pub fn read_ue(&mut self) -> Result<u32> {
        let k = self.read_leading_zeros_then_one(15)?;
        if k == 0 {
            return Ok(0);
        }
        let rem = self.read_bits(k)?;
        Ok((1u32 << k) + rem - 1)
    }

    /// Read a signed Elias-Gamma code (`1`→0, `010`→+1, `011`→-1, `00100`→+2, ...).
    #[inline]
    pub fn read_se(&mut self) -> Result<i32> {
        let k = self.read_leading_zeros_then_one(15)?;
        let code: i32 = if k == 0 {
            1
        } else {
            let rem = self.read_bits(k)?;
            ((1u32 << k) + rem) as i32
        };
        if (code & 1) != 0 {
            Ok((1 - code) >> 1)
        } else {
            Ok(code >> 1)
        }
    }
}

/// The 4-slot frame ring of one plane. With `alloc` it lives on the heap, so building a
/// decoder (or [`VxVideoCore::new_boxed`]) never puts the ring (about 288 KiB for `VXDS`) on
/// the stack; without `alloc` it is inline.
#[cfg(feature = "alloc")]
type Ring<const N: usize> = alloc::boxed::Box<[[u8; N]; 4]>;
#[cfg(not(feature = "alloc"))]
type Ring<const N: usize> = [[u8; N]; 4];

#[cfg(feature = "alloc")]
fn new_ring<const N: usize>(fill: u8) -> Result<Ring<N>> {
    alloc::vec![[fill; N]; 4]
        .into_boxed_slice()
        .try_into()
        .map_err(|_| Error::CorruptedData("frame ring allocation"))
}

#[cfg(not(feature = "alloc"))]
fn new_ring<const N: usize>(fill: u8) -> Result<Ring<N>> {
    Ok([[fill; N]; 4])
}

/// Generic core of the VX-family video decoder (GBA `VXGB` and DS `VXDS` share the bitstream),
/// sized by its const parameters: Y / interleaved-UV plane bytes, the neighbour context grids and
/// the maximum frame height. Use [`VxgbVideoDecoder`] or [`crate::ds::VxdsVideoDecoder`].
///
/// Holds the 4-framebuffer YUV420 ring and macroblock neighbor context grids
/// (`luma_nz`, `chroma_nz`, `mv_buf`). With the `alloc` feature the ring is
/// heap-allocated, so the decoder itself is a few KiB; without `alloc` it is
/// completely `no_std` with zero heap allocation and the ring is inline (about
/// 240 KiB for `VXGB`, 288 KiB for `VXDS`).
pub struct VxVideoCore<
    const Y: usize,
    const UV: usize,
    const LNZ: usize,
    const CNZ: usize,
    const MV: usize,
    const MAXH: u32,
    const DS: bool,
> {
    width: u32,
    height: u32,
    q_scales: [i32; 8],
    fb_y: Ring<Y>,
    fb_uv: Ring<UV>,
    ref_idx: usize,
    dst_idx: usize,
    luma_nz: [u8; LNZ],
    chroma_nz: [u8; CNZ],
    mv_buf: [u8; MV],
    y_off: usize,
    uv_off: usize,
    lnz_off: usize,
    cnz_off: usize,
    mv_off: usize,
}

impl<
        const Y: usize,
        const UV: usize,
        const LNZ: usize,
        const CNZ: usize,
        const MV: usize,
        const MAXH: u32,
        const DS: bool,
    > VxVideoCore<Y, UV, LNZ, CNZ, MV, MAXH, DS>
{
    /// Create a new VX video decoder for the given dimensions and header
    /// `quant_param` (`VXGB`: `32` for `MSKE`/`M2SE`, `34` for `MSAE`; `VXDS`:
    /// the header's quantizer field).
    ///
    /// `width` must be a multiple of 16 in `16..=256` and `height` a multiple of
    /// 16 in `16..=MAXH` (160 for [`VxgbVideoDecoder`], 192 for
    /// [`crate::ds::VxdsVideoDecoder`]). With `alloc` the frame ring is
    /// heap-allocated (see the type docs).
    pub fn new(width: u32, height: u32, quant_param: u32) -> Result<Self> {
        if !(16..=256).contains(&width)
            || !width.is_multiple_of(16)
            || !(16..=MAXH).contains(&height)
            || !height.is_multiple_of(16)
        {
            return Err(Error::InvalidDimensions { width, height });
        }
        let q_scales = build_quant_scales(quant_param)?;
        Ok(Self {
            width,
            height,
            q_scales,
            fb_y: new_ring(0x00)?,
            fb_uv: new_ring(0x80)?,
            ref_idx: 2,
            dst_idx: 3,
            luma_nz: [0u8; LNZ],
            chroma_nz: [0u8; CNZ],
            mv_buf: [0u8; MV],
            y_off: 0,
            uv_off: 0,
            lnz_off: LUMA_NZ_BASE,
            cnz_off: CHROMA_NZ_BASE,
            mv_off: MV_BASE,
        })
    }

    /// Heap-allocate the decoder. The frame ring is on the heap under `alloc`
    /// anyway (see [`Self::new`]); this also boxes the few KiB of context grids.
    #[cfg(feature = "alloc")]
    pub fn new_boxed(width: u32, height: u32, quant_param: u32) -> Result<alloc::boxed::Box<Self>> {
        Ok(alloc::boxed::Box::new(Self::new(
            width,
            height,
            quant_param,
        )?))
    }

    /// Construct a decoder directly from a parsed [`VxgbHeader`].
    pub fn from_header(header: &VxgbHeader) -> Result<Self> {
        Self::new(header.width, header.height, header.quant_param)
    }

    /// Reset all 4 framebuffers and neighbor context grids to their initial
    /// stream-open state (Y = `0x00`, UV = `0x80`, ring indices reset).
    pub fn reset(&mut self) {
        for plane in self.fb_y.iter_mut() {
            plane.fill(0x00);
        }
        for plane in self.fb_uv.iter_mut() {
            plane.fill(0x80);
        }
        self.luma_nz.fill(0);
        self.chroma_nz.fill(0);
        self.mv_buf.fill(0);
        self.ref_idx = 2;
        self.dst_idx = 3;
    }

    /// Frame width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Most recently decoded frame's Y plane (`256`-byte row stride).
    #[must_use]
    pub fn current_y(&self) -> &[u8; Y] {
        &self.fb_y[self.ref_idx & 3]
    }

    /// Most recently decoded frame's byte-interleaved UV plane (`256`-byte row stride).
    #[must_use]
    pub fn current_uv(&self) -> &[u8; UV] {
        &self.fb_uv[self.ref_idx & 3]
    }

    /// Byte size of one cropped planar I420 frame (`w*h` luma + two `(w/2)*(h/2)` chroma planes).
    #[must_use]
    pub const fn i420_frame_size(&self) -> usize {
        let (w, h) = (self.width as usize, self.height as usize);
        w * h + 2 * (w / 2) * (h / 2)
    }

    /// Write the most recently decoded frame as cropped planar I420 (`Y`, then `Cb`, then `Cr`): the
    /// decoder's native planes, de-interleaved (even chroma byte `Cb`, odd byte `Cr`), no conversion.
    pub fn write_i420(&self, out: &mut [u8]) -> Result<()> {
        let (w, h) = (self.width as usize, self.height as usize);
        if out.len() < self.i420_frame_size() {
            return Err(Error::UnexpectedEof);
        }
        let (y, uv) = (self.current_y(), self.current_uv());
        let (cw, ch) = (w / 2, h / 2);
        for r in 0..h {
            out[r * w..r * w + w].copy_from_slice(&y[r * VXGB_Y_STRIDE..r * VXGB_Y_STRIDE + w]);
        }
        let (u_out, v_out) = out[w * h..w * h + 2 * cw * ch].split_at_mut(cw * ch);
        let (rows, _) = uv.as_chunks::<VXGB_UV_STRIDE>();
        for ((row, u), v) in rows
            .iter()
            .take(ch)
            .zip(u_out.chunks_exact_mut(cw))
            .zip(v_out.chunks_exact_mut(cw))
        {
            let (pairs, _) = row[..w].as_chunks::<2>();
            for ((pair, u), v) in pairs.iter().zip(u).zip(v) {
                *u = pair[0];
                *v = pair[1];
            }
        }
        Ok(())
    }

    /// Decode the next frame from `br` into the next ring framebuffer slot.
    pub fn decode_frame(&mut self, br: &mut VxgbBitReader<'_>) -> Result<()> {
        self.y_off = 0;
        self.uv_off = 0;
        self.lnz_off = LUMA_NZ_BASE;
        self.cnz_off = CHROMA_NZ_BASE;
        self.mv_off = MV_BASE;

        let mb_cols = (self.width / 16) as usize;
        let mb_rows = (self.height / 16) as usize;

        for _my in 0..mb_rows {
            for _mx in 0..mb_cols {
                self.write_mv(self.mv_off, 0);
                let (lx, ly) = self.unpack_mv(self.mv_off - Self::MV_W);
                let (tx, ty) = self.unpack_mv(self.mv_off - 18 * Self::MV_W);
                let (trx, try_) = self.unpack_mv(self.mv_off - 17 * Self::MV_W);
                let pred_mx = median3(lx, tx, trx);
                let pred_my = median3(ly, ty, try_);

                self.decode_block(br, 16, 16, pred_mx, pred_my)?;

                self.y_off += 0x10;
                self.uv_off += 0x10;
                self.lnz_off += 4;
                self.cnz_off += 2;
                self.mv_off += Self::MV_W;
            }

            self.y_off += 0x1000 - mb_cols * 0x10;
            self.uv_off += 0x800 - mb_cols * 0x10;
            self.lnz_off += 0x104 - mb_cols * 4;
            self.cnz_off += 0x42 - mb_cols * 2;
            self.mv_off += 18 * Self::MV_W - mb_cols * Self::MV_W;
        }

        self.ref_idx = self.ref_idx.wrapping_add(1);
        self.dst_idx = self.dst_idx.wrapping_add(1);
        Ok(())
    }

    /// Convert the most recently decoded YUV420 frame to GBA BGR555
    /// (`0b0BBBBBGGGGGRRRRR`) using the exact 2×2 checkerboard ordered dither
    /// from the retail `VXGB` player.
    pub fn to_bgr555_dithered(&self, out: &mut [u16]) -> Result<()> {
        let w = self.width as usize;
        let h = self.height as usize;
        if out.len() < w * h {
            return Err(Error::UnexpectedEof);
        }
        let y_plane = self.current_y();
        let uv_plane = self.current_uv();

        for cy in 0..(h / 2) {
            let y0_row = (cy * 2) * VXGB_Y_STRIDE;
            let y1_row = y0_row + VXGB_Y_STRIDE;
            let uv_row = cy * VXGB_UV_STRIDE;
            let out0_row = (cy * 2) * w;
            let out1_row = out0_row + w;

            for cx in 0..(w / 2) {
                let u = uv_plane[uv_row + cx * 2] as i32 - 128;
                let v = uv_plane[uv_row + cx * 2 + 1] as i32 - 128;
                let g_off = -(v + (u >> 1));
                let r_off = v << 1;
                let b_off = u << 1;

                let x = cx * 2;
                let y00 = y_plane[y0_row + x] as i32;
                let y01 = y_plane[y0_row + x + 1] as i32;
                let y10 = y_plane[y1_row + x] as i32;
                let y11 = y_plane[y1_row + x + 1] as i32;

                out[out0_row + x] = yuv_to_bgr555(y00, 0, r_off, g_off, b_off);
                out[out0_row + x + 1] = yuv_to_bgr555(y01, 4, r_off, g_off, b_off);
                out[out1_row + x] = yuv_to_bgr555(y10, 4, r_off, g_off, b_off);
                out[out1_row + x + 1] = yuv_to_bgr555(y11, 0, r_off, g_off, b_off);
            }
        }
        Ok(())
    }

    /// Convert the most recently decoded YUV420 frame to packed 24-bit RGB888.
    pub fn to_rgb888(&self, out: &mut [u8]) -> Result<()> {
        let w = self.width as usize;
        let h = self.height as usize;
        if out.len() < w * h * 3 {
            return Err(Error::UnexpectedEof);
        }
        let y_plane = self.current_y();
        let uv_plane = self.current_uv();

        for cy in 0..(h / 2) {
            let y0_row = (cy * 2) * VXGB_Y_STRIDE;
            let y1_row = y0_row + VXGB_Y_STRIDE;
            let uv_row = cy * VXGB_UV_STRIDE;
            let out0_row = (cy * 2) * w * 3;
            let out1_row = out0_row + w * 3;

            for cx in 0..(w / 2) {
                let u = uv_plane[uv_row + cx * 2] as i32 - 128;
                let v = uv_plane[uv_row + cx * 2 + 1] as i32 - 128;
                let g_off = -(v + (u >> 1));
                let r_off = v << 1;
                let b_off = u << 1;

                let x = cx * 2;
                let coords = [
                    (y_plane[y0_row + x] as i32, out0_row + x * 3),
                    (y_plane[y0_row + x + 1] as i32, out0_row + (x + 1) * 3),
                    (y_plane[y1_row + x] as i32, out1_row + x * 3),
                    (y_plane[y1_row + x + 1] as i32, out1_row + (x + 1) * 3),
                ];
                for (y, dst) in coords {
                    out[dst] = clamp_u8(y + r_off);
                    out[dst + 1] = clamp_u8(y + g_off);
                    out[dst + 2] = clamp_u8(y + b_off);
                }
            }
        }
        Ok(())
    }

    // --- Internal MV helpers ---

    /// Bytes per motion-vector grid entry: `u16` on GBA, `u32` on DS (taller frames).
    const MV_W: usize = if DS { 4 } else { 2 };

    #[inline]
    fn unpack_mv(&self, off: usize) -> (i32, i32) {
        let raw = if DS {
            i32::from_le_bytes([
                self.mv_buf[off],
                self.mv_buf[off + 1],
                self.mv_buf[off + 2],
                self.mv_buf[off + 3],
            ])
        } else {
            i16::from_le_bytes([self.mv_buf[off], self.mv_buf[off + 1]]) as i32
        };
        let mut mv_y = raw >> 8;
        let mv_x = (raw as i8) as i32;
        if mv_x < 0 {
            mv_y += 1;
        }
        (mv_x, mv_y)
    }

    #[inline]
    fn write_mv(&mut self, off: usize, packed: i32) {
        let b = packed.to_le_bytes();
        self.mv_buf[off] = b[0];
        self.mv_buf[off + 1] = b[1];
        if DS {
            self.mv_buf[off + 2] = b[2];
            self.mv_buf[off + 3] = b[3];
        }
    }

    #[inline]
    fn pack_mv(mv_x: i32, mv_y: i32) -> i32 {
        mv_x.wrapping_add(mv_y.wrapping_shl(8))
    }

    #[inline]
    fn ref_slot(&self, ref_id: usize) -> usize {
        self.ref_idx.wrapping_sub(ref_id) & 3
    }

    #[inline]
    fn dst_slot(&self) -> usize {
        self.dst_idx & 3
    }

    fn clear_nz(&mut self, w: usize, h: usize) {
        for r in 0..(h / 4) {
            let base = self.lnz_off + r * 0x41;
            for c in 0..(w / 4) {
                self.luma_nz[base + c] = 0;
            }
        }
        for r in 0..(h / 8) {
            let base = self.cnz_off + r * 0x21;
            for c in 0..(w / 8) {
                self.chroma_nz[base + c] = 0;
            }
        }
    }

    // --- Motion Compensation (Integer-Pel) ---

    fn mc_copy(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        ref_id: usize,
        w: usize,
        h: usize,
        pred_mv: (i32, i32),
        read_delta: bool,
    ) -> Result<()> {
        let (mut mv_x, mut mv_y) = pred_mv;
        if read_delta {
            mv_x = mv_x.wrapping_add(br.read_se()?);
            mv_y = mv_y.wrapping_add(br.read_se()?);
        }
        self.write_mv(self.mv_off, Self::pack_mv(mv_x, mv_y));

        let ref_slot = self.ref_slot(ref_id);
        let dst_slot = self.dst_slot();

        let y_delta = (mv_x as isize) + ((mv_y as isize) << 8);
        let uv_delta = ((mv_x & !1) as isize) + (((mv_y & !1) as isize) << 7);

        let sy0 = (self.y_off as isize) + y_delta;
        let suv0 = (self.uv_off as isize) + uv_delta;
        if sy0 < 0
            || (sy0 as usize) + (h - 1) * VXGB_Y_STRIDE + w > Y
            || suv0 < 0
            || (suv0 as usize) + (h / 2 - 1) * VXGB_UV_STRIDE + w > UV
        {
            return Err(Error::CorruptedData("motion vector out of bounds"));
        }

        let (src, dst) = two_slots(&mut self.fb_y, ref_slot, dst_slot)?;
        copy_rows(&src[..], &mut dst[..], sy0 as usize, self.y_off, w, h);
        let (src, dst) = two_slots(&mut self.fb_uv, ref_slot, dst_slot)?;
        copy_rows(&src[..], &mut dst[..], suv0 as usize, self.uv_off, w, h / 2);
        Ok(())
    }

    fn mc_dc_offset(&mut self, br: &mut VxgbBitReader<'_>, w: usize, h: usize) -> Result<()> {
        let mv_x = br.read_se()?;
        let mv_y = br.read_se()?;
        let dy_val = br.read_se()? << 1;
        let du_val = br.read_se()? << 1;
        let dv_val = br.read_se()? << 1;

        let ref_slot = self.ref_slot(0);
        let dst_slot = self.dst_slot();

        let y_delta = (mv_x as isize) + ((mv_y as isize) << 8);
        let uv_delta = ((mv_x & !1) as isize) + (((mv_y & !1) as isize) << 7);

        let sy0 = (self.y_off as isize) + y_delta;
        let suv0 = (self.uv_off as isize) + uv_delta;
        if sy0 < 0
            || (sy0 as usize) + (h - 1) * VXGB_Y_STRIDE + w > Y
            || suv0 < 0
            || (suv0 as usize) + (h / 2 - 1) * VXGB_UV_STRIDE + w > UV
        {
            return Err(Error::CorruptedData("abs motion vector out of bounds"));
        }

        let (src, dst) = two_slots(&mut self.fb_y, ref_slot, dst_slot)?;
        let (sy, dy) = (sy0 as usize, self.y_off);
        for r in 0..h {
            let o = r * VXGB_Y_STRIDE;
            for (d, &s) in dst[dy + o..dy + o + w]
                .iter_mut()
                .zip(&src[sy + o..sy + o + w])
            {
                *d = clamp_u8(s as i32 + dy_val);
            }
        }
        let (src, dst) = two_slots(&mut self.fb_uv, ref_slot, dst_slot)?;
        let (suv, duv) = (suv0 as usize, self.uv_off);
        for r in 0..(h / 2) {
            let o = r * VXGB_UV_STRIDE;
            let (d, _) = dst[duv + o..duv + o + w].as_chunks_mut::<2>();
            let (s, _) = src[suv + o..suv + o + w].as_chunks::<2>();
            for (d, s) in d.iter_mut().zip(s) {
                d[0] = clamp_u8(s[0] as i32 + du_val);
                d[1] = clamp_u8(s[1] as i32 + dv_val);
            }
        }
        Ok(())
    }

    // --- Bilinear Quadtree Fill ---

    fn bilinear_fill_plane(
        plane: &mut [u8],
        base: usize,
        w: usize,
        h: usize,
        step_x: usize,
        corner_val: u8,
    ) {
        if w == 1 && h == 1 {
            return;
        }
        let b = base as isize;
        let sx = step_x as isize;
        let cv = corner_val as i32;

        if w == 2 && h == 2 {
            let bl = ((px_at(plane, b + 0x100 - sx) + cv) >> 1) as u8;
            plane[base + 0x100] = bl;
            let tr = ((px_at(plane, b - 0x100 + sx) + cv) >> 1) as u8;
            plane[base + step_x] = tr;
            let tl = (((bl as i32) + px_at(plane, b - 0x100)) >> 1) as u8;
            plane[base] = tl;
            return;
        }
        if h == 1 {
            let hw = w / 2;
            let mid = ((px_at(plane, b - sx) + cv) >> 1) as u8;
            plane[base + (hw - 1) * step_x] = mid;
            Self::bilinear_fill_plane(plane, base, hw, 1, step_x, mid);
            Self::bilinear_fill_plane(plane, base + hw * step_x, hw, 1, step_x, corner_val);
            return;
        }
        if w == 1 {
            let hh = h / 2;
            let mid = ((px_at(plane, b - 0x100) + cv) >> 1) as u8;
            plane[base + (hh - 1) * 0x100] = mid;
            Self::bilinear_fill_plane(plane, base, 1, hh, step_x, mid);
            Self::bilinear_fill_plane(plane, base + hh * 0x100, 1, hh, step_x, corner_val);
            return;
        }

        let hw = w / 2;
        let hh = h / 2;
        let bm = ((px_at(plane, b + ((h - 1) as isize) * 0x100 - sx) + cv) >> 1) as u8;
        plane[base + (h - 1) * 0x100 + (hw - 1) * step_x] = bm;
        let rm = ((px_at(plane, b - 0x100 + ((w - 1) as isize) * sx) + cv) >> 1) as u8;
        plane[base + (hh - 1) * 0x100 + (w - 1) * step_x] = rm;

        let parity = (w.ilog2() ^ h.ilog2()) & 1;
        let ctr = if parity == 1 {
            (((rm as i32) + px_at(plane, b + ((hh - 1) as isize) * 0x100 - sx)) >> 1) as u8
        } else {
            (((bm as i32) + px_at(plane, b - 0x100 + ((hw - 1) as isize) * sx)) >> 1) as u8
        };
        plane[base + (hh - 1) * 0x100 + (hw - 1) * step_x] = ctr;

        Self::bilinear_fill_plane(plane, base, hw, hh, step_x, ctr);
        Self::bilinear_fill_plane(plane, base + hw * step_x, hw, hh, step_x, rm);
        Self::bilinear_fill_plane(plane, base + hh * 0x100, hw, hh, step_x, bm);
        Self::bilinear_fill_plane(
            plane,
            base + hh * 0x100 + hw * step_x,
            hw,
            hh,
            step_x,
            corner_val,
        );
    }

    fn intra_bilinear_residual(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        w: usize,
        h: usize,
    ) -> Result<()> {
        let dst_slot = self.dst_slot();
        let y_off = self.y_off;
        let uv_off = self.uv_off;

        // Luma corner residual
        {
            let y = &mut self.fb_y[dst_slot];
            let yb = y_off as isize;
            let tr_y = px_at(y, yb - 0x100 + (w - 1) as isize);
            let bl_y = px_at(y, yb + ((h - 1) as isize) * 0x100 - 1);
            let pred_y = (tr_y + bl_y + 1) >> 1;
            let dy = br.read_se()?;
            let val_y = (pred_y.wrapping_add(dy << 1)) as u8;
            y[y_off + (h - 1) * 0x100 + (w - 1)] = val_y;
            Self::bilinear_fill_plane(y, y_off, w, h, 1, val_y);
        }

        // Chroma U, V corner residuals
        let cw = w / 2;
        let ch = h / 2;
        for ch_off in 0..2 {
            let base = uv_off + ch_off;
            let uv = &mut self.fb_uv[dst_slot];
            let cb = base as isize;
            let tr_c = px_at(uv, cb - 0x100 + ((cw - 1) * 2) as isize);
            let bl_c = px_at(uv, cb + ((ch - 1) as isize) * 0x100 - 2);
            let pred_c = (tr_c + bl_c + 1) >> 1;
            let dc = br.read_se()?;
            let val_c = (pred_c.wrapping_add(dc << 1)) as u8;
            uv[base + (ch - 1) * 0x100 + (cw - 1) * 2] = val_c;
            Self::bilinear_fill_plane(uv, base, cw, ch, 2, val_c);
        }
        Ok(())
    }

    // --- Large-Block Intra Prediction ---

    fn intra_luma_large(&mut self, mode: u32, w: usize, h: usize) -> Result<()> {
        let dst_slot = self.dst_slot();
        let base = self.y_off;
        let y = &mut self.fb_y[dst_slot];

        match mode {
            0 => {
                // Vertical
                let mut top = [0u8; 16];
                for (i, slot) in top.iter_mut().enumerate().take(w) {
                    *slot = px_at(y, (base as isize) - 0x100 + (i as isize)) as u8;
                }
                for r in 0..h {
                    y[base + r * 0x100..base + r * 0x100 + w].copy_from_slice(&top[..w]);
                }
            }
            1 => {
                // Horizontal
                for r in 0..h {
                    let v = px_at(y, (base as isize) + (r as isize) * 0x100 - 1) as u8;
                    y[base + r * 0x100..base + r * 0x100 + w].fill(v);
                }
            }
            2 => {
                // DC
                let dc: u8 = if base == 0 {
                    0x80
                } else if (base & 0xFF) == 0 {
                    let mut s = 0i32;
                    for i in 0..w {
                        s += px_at(y, (base as isize) - 0x100 + (i as isize));
                    }
                    ((s + ((w >> 1) as i32)) >> luma_dc_shift(w)) as u8
                } else if (base & 0xFF00) == 0 {
                    let mut s = 0i32;
                    for r in 0..h {
                        s += px_at(y, (base as isize) + (r as isize) * 0x100 - 1);
                    }
                    ((s + ((h >> 1) as i32)) >> luma_dc_shift(h)) as u8
                } else {
                    let mut st = 0i32;
                    for i in 0..w {
                        st += px_at(y, (base as isize) - 0x100 + (i as isize));
                    }
                    st = (st + ((w >> 1) as i32)) >> luma_dc_shift(w);
                    let mut sl = 0i32;
                    for r in 0..h {
                        sl += px_at(y, (base as isize) + (r as isize) * 0x100 - 1);
                    }
                    sl = (sl + ((h >> 1) as i32)) >> luma_dc_shift(h);
                    ((st + sl + 1) >> 1) as u8
                };
                for r in 0..h {
                    y[base + r * 0x100..base + r * 0x100 + w].fill(dc);
                }
            }
            3 => {
                // Plane/Bilinear (zero corner residual)
                let yb = base as isize;
                let tr = px_at(y, yb - 0x100 + (w - 1) as isize);
                let bl = px_at(y, yb + ((h - 1) as isize) * 0x100 - 1);
                let c = ((tr + bl + 1) >> 1) as u8;
                y[base + (h - 1) * 0x100 + (w - 1)] = c;
                Self::bilinear_fill_plane(y, base, w, h, 1, c);
            }
            _ => return Err(Error::CorruptedData("invalid large luma intra mode")),
        }
        Ok(())
    }

    fn intra_chroma_large(&mut self, mode: u32, w: usize, h: usize) -> Result<()> {
        let dst_slot = self.dst_slot();
        let base = self.uv_off;
        let cw = w / 2;
        let ch = h / 2;
        let uv = &mut self.fb_uv[dst_slot];

        match mode {
            0 => {
                // DC
                let (du, dv): (u8, u8) = if base == 0 {
                    (0x80, 0x80)
                } else if (base & 0xFF) == 0 {
                    let mut su = 0i32;
                    let mut sv = 0i32;
                    for i in 0..cw {
                        su += px_at(uv, (base as isize) - 0x100 + (i * 2) as isize);
                        sv += px_at(uv, (base as isize) - 0x100 + (i * 2 + 1) as isize);
                    }
                    let sh = chroma_dc_shift(w);
                    (
                        ((su + ((w >> 2) as i32)) >> sh) as u8,
                        ((sv + ((w >> 2) as i32)) >> sh) as u8,
                    )
                } else if (base & 0xFF00) == 0 {
                    let mut su = 0i32;
                    let mut sv = 0i32;
                    for r in 0..ch {
                        su += px_at(uv, (base as isize) + (r as isize) * 0x100 - 2);
                        sv += px_at(uv, (base as isize) + (r as isize) * 0x100 - 1);
                    }
                    let sh = chroma_dc_shift(h);
                    (
                        ((su + ((h >> 2) as i32)) >> sh) as u8,
                        ((sv + ((h >> 2) as i32)) >> sh) as u8,
                    )
                } else {
                    let mut stu = 0i32;
                    let mut stv = 0i32;
                    for i in 0..cw {
                        stu += px_at(uv, (base as isize) - 0x100 + (i * 2) as isize);
                        stv += px_at(uv, (base as isize) - 0x100 + (i * 2 + 1) as isize);
                    }
                    let shw = chroma_dc_shift(w);
                    stu = (stu + ((w >> 2) as i32)) >> shw;
                    stv = (stv + ((w >> 2) as i32)) >> shw;

                    let mut slu = 0i32;
                    let mut slv = 0i32;
                    for r in 0..ch {
                        slu += px_at(uv, (base as isize) + (r as isize) * 0x100 - 2);
                        slv += px_at(uv, (base as isize) + (r as isize) * 0x100 - 1);
                    }
                    let shh = chroma_dc_shift(h);
                    slu = (slu + ((h >> 2) as i32)) >> shh;
                    slv = (slv + ((h >> 2) as i32)) >> shh;
                    (((stu + slu + 1) >> 1) as u8, ((stv + slv + 1) >> 1) as u8)
                };
                for r in 0..ch {
                    let row = base + r * 0x100;
                    for i in 0..cw {
                        uv[row + i * 2] = du;
                        uv[row + i * 2 + 1] = dv;
                    }
                }
            }
            1 => {
                // Horizontal
                for r in 0..ch {
                    let u = px_at(uv, (base as isize) + (r as isize) * 0x100 - 2) as u8;
                    let v = px_at(uv, (base as isize) + (r as isize) * 0x100 - 1) as u8;
                    let row = base + r * 0x100;
                    for i in 0..cw {
                        uv[row + i * 2] = u;
                        uv[row + i * 2 + 1] = v;
                    }
                }
            }
            2 => {
                // Vertical
                let mut top = [0u8; 16];
                for (i, slot) in top.iter_mut().enumerate().take(w) {
                    *slot = px_at(uv, (base as isize) - 0x100 + (i as isize)) as u8;
                }
                for r in 0..ch {
                    uv[base + r * 0x100..base + r * 0x100 + w].copy_from_slice(&top[..w]);
                }
            }
            3 => {
                // Plane/Bilinear
                for ch_off in 0..2 {
                    let b = base + ch_off;
                    let cb = b as isize;
                    let tr = px_at(uv, cb - 0x100 + ((cw - 1) * 2) as isize);
                    let bl = px_at(uv, cb + ((ch - 1) as isize) * 0x100 - 2);
                    let c = ((tr + bl + 1) >> 1) as u8;
                    uv[b + (ch - 1) * 0x100 + (cw - 1) * 2] = c;
                    Self::bilinear_fill_plane(uv, b, cw, ch, 2, c);
                }
            }
            _ => return Err(Error::CorruptedData("invalid large chroma intra mode")),
        }
        Ok(())
    }

    fn intra_large(&mut self, br: &mut VxgbBitReader<'_>, w: usize, h: usize) -> Result<()> {
        let lmode = br.read_ue()?;
        let cmode = br.read_ue()?;
        self.intra_luma_large(lmode, w, h)?;
        self.intra_chroma_large(cmode, w, h)
    }

    // --- 9-Mode H.264 4x4 Luma Intra Prediction ---

    fn intra_4x4_block(&mut self, mode: u8, base: usize) {
        let dst_slot = self.dst_slot();
        let y = &mut self.fb_y[dst_slot];
        let b = base as isize;

        match mode {
            0 => {
                // Vertical
                let top = [
                    px_at(y, b - 0x100) as u8,
                    px_at(y, b - 0xFF) as u8,
                    px_at(y, b - 0xFE) as u8,
                    px_at(y, b - 0xFD) as u8,
                ];
                for r in 0..4 {
                    y[base + r * 0x100..base + r * 0x100 + 4].copy_from_slice(&top);
                }
            }
            1 => {
                // Horizontal
                for r in 0..4 {
                    let v = px_at(y, b + (r as isize) * 0x100 - 1) as u8;
                    y[base + r * 0x100..base + r * 0x100 + 4].fill(v);
                }
            }
            2 => {
                // DC
                let dc: u8 = if base == 0 {
                    0x80
                } else {
                    let mut s = 0i32;
                    let mut sh = 1u32;
                    if (base & 0xFF) != 0 {
                        s += px_at(y, b - 1)
                            + px_at(y, b + 0xFF)
                            + px_at(y, b + 0x1FF)
                            + px_at(y, b + 0x2FF)
                            + 2;
                        sh += 1;
                    }
                    if (base & 0xFF00) != 0 {
                        s += px_at(y, b - 0x100)
                            + px_at(y, b - 0xFF)
                            + px_at(y, b - 0xFE)
                            + px_at(y, b - 0xFD)
                            + 2;
                        sh += 1;
                    }
                    (s >> sh) as u8
                };
                for r in 0..4 {
                    y[base + r * 0x100..base + r * 0x100 + 4].fill(dc);
                }
            }
            3 => {
                // Diagonal Down-Left
                let t = [
                    px_at(y, b - 0x100),
                    px_at(y, b - 0xFF),
                    px_at(y, b - 0xFE),
                    px_at(y, b - 0xFD),
                    px_at(y, b - 0xFC),
                    px_at(y, b - 0xFB),
                    px_at(y, b - 0xFA),
                    px_at(y, b - 0xF9),
                ];
                let p0 = ((t[0] + 2 * t[1] + t[2] + 2) >> 2) as u8;
                let p1 = ((t[1] + 2 * t[2] + t[3] + 2) >> 2) as u8;
                let p2 = ((t[2] + 2 * t[3] + t[4] + 2) >> 2) as u8;
                let p3 = ((t[3] + 2 * t[4] + t[5] + 2) >> 2) as u8;
                let p4 = ((t[4] + 2 * t[5] + t[6] + 2) >> 2) as u8;
                let p5 = ((t[5] + 2 * t[6] + t[7] + 2) >> 2) as u8;
                let p6 = ((t[6] + 3 * t[7] + 2) >> 2) as u8;
                y[base..base + 4].copy_from_slice(&[p0, p1, p2, p3]);
                y[base + 0x100..base + 0x104].copy_from_slice(&[p1, p2, p3, p4]);
                y[base + 0x200..base + 0x204].copy_from_slice(&[p2, p3, p4, p5]);
                y[base + 0x300..base + 0x304].copy_from_slice(&[p3, p4, p5, p6]);
            }
            4 => {
                // Diagonal Down-Right
                let l3 = px_at(y, b + 0x2FF);
                let l2 = px_at(y, b + 0x1FF);
                let l1 = px_at(y, b + 0xFF);
                let l0 = px_at(y, b - 1);
                let tl = px_at(y, b - 0x101);
                let t0 = px_at(y, b - 0x100);
                let t1 = px_at(y, b - 0xFF);
                let t2 = px_at(y, b - 0xFE);
                let t3 = px_at(y, b - 0xFD);
                let p0 = ((l3 + 2 * l2 + l1 + 2) >> 2) as u8;
                let p1 = ((l2 + 2 * l1 + l0 + 2) >> 2) as u8;
                let p2 = ((l1 + 2 * l0 + tl + 2) >> 2) as u8;
                let p3 = ((l0 + 2 * tl + t0 + 2) >> 2) as u8;
                let p4 = ((tl + 2 * t0 + t1 + 2) >> 2) as u8;
                let p5 = ((t0 + 2 * t1 + t2 + 2) >> 2) as u8;
                let p6 = ((t1 + 2 * t2 + t3 + 2) >> 2) as u8;
                y[base..base + 4].copy_from_slice(&[p3, p4, p5, p6]);
                y[base + 0x100..base + 0x104].copy_from_slice(&[p2, p3, p4, p5]);
                y[base + 0x200..base + 0x204].copy_from_slice(&[p1, p2, p3, p4]);
                y[base + 0x300..base + 0x304].copy_from_slice(&[p0, p1, p2, p3]);
            }
            5 => {
                // Vertical-Right
                let l2 = px_at(y, b + 0x1FF);
                let l1 = px_at(y, b + 0xFF);
                let l0 = px_at(y, b - 1);
                let tl = px_at(y, b - 0x101);
                let t0 = px_at(y, b - 0x100);
                let t1 = px_at(y, b - 0xFF);
                let t2 = px_at(y, b - 0xFE);
                let t3 = px_at(y, b - 0xFD);
                let vr0 = ((tl + t0 + 1) >> 1) as u8;
                let vr1 = ((t0 + t1 + 1) >> 1) as u8;
                let vr2 = ((t1 + t2 + 1) >> 1) as u8;
                let vr3 = ((t2 + t3 + 1) >> 1) as u8;
                let vr4 = ((l0 + 2 * tl + t0 + 2) >> 2) as u8;
                let vr5 = ((tl + 2 * t0 + t1 + 2) >> 2) as u8;
                let vr6 = ((t0 + 2 * t1 + t2 + 2) >> 2) as u8;
                let vr7 = ((t1 + 2 * t2 + t3 + 2) >> 2) as u8;
                let vr8 = ((l1 + 2 * l0 + tl + 2) >> 2) as u8;
                let vr9 = ((l2 + 2 * l1 + l0 + 2) >> 2) as u8;
                y[base..base + 4].copy_from_slice(&[vr0, vr1, vr2, vr3]);
                y[base + 0x100..base + 0x104].copy_from_slice(&[vr4, vr5, vr6, vr7]);
                y[base + 0x200..base + 0x204].copy_from_slice(&[vr8, vr0, vr1, vr2]);
                y[base + 0x300..base + 0x304].copy_from_slice(&[vr9, vr4, vr5, vr6]);
            }
            6 => {
                // Horizontal-Down
                let l3 = px_at(y, b + 0x2FF);
                let l2 = px_at(y, b + 0x1FF);
                let l1 = px_at(y, b + 0xFF);
                let l0 = px_at(y, b - 1);
                let tl = px_at(y, b - 0x101);
                let t0 = px_at(y, b - 0x100);
                let t1 = px_at(y, b - 0xFF);
                let t2 = px_at(y, b - 0xFE);
                let hd0 = ((tl + l0 + 1) >> 1) as u8;
                let hd1 = ((l0 + 2 * tl + t0 + 2) >> 2) as u8;
                let hd2 = ((tl + 2 * t0 + t1 + 2) >> 2) as u8;
                let hd3 = ((t0 + 2 * t1 + t2 + 2) >> 2) as u8;
                let hd4 = ((l0 + l1 + 1) >> 1) as u8;
                let hd5 = ((l1 + 2 * l0 + tl + 2) >> 2) as u8;
                let hd6 = ((l1 + l2 + 1) >> 1) as u8;
                let hd7 = ((l2 + 2 * l1 + l0 + 2) >> 2) as u8;
                let hd8 = ((l2 + l3 + 1) >> 1) as u8;
                let hd9 = ((l3 + 2 * l2 + l1 + 2) >> 2) as u8;
                y[base..base + 4].copy_from_slice(&[hd0, hd1, hd2, hd3]);
                y[base + 0x100..base + 0x104].copy_from_slice(&[hd4, hd5, hd0, hd1]);
                y[base + 0x200..base + 0x204].copy_from_slice(&[hd6, hd7, hd4, hd5]);
                y[base + 0x300..base + 0x304].copy_from_slice(&[hd8, hd9, hd6, hd7]);
            }
            7 => {
                // Vertical-Left
                let t = [
                    px_at(y, b - 0x100),
                    px_at(y, b - 0xFF),
                    px_at(y, b - 0xFE),
                    px_at(y, b - 0xFD),
                    px_at(y, b - 0xFC),
                    px_at(y, b - 0xFB),
                    px_at(y, b - 0xFA),
                ];
                let a0 = ((t[0] + t[1] + 1) >> 1) as u8;
                let a1 = ((t[1] + t[2] + 1) >> 1) as u8;
                let a2 = ((t[2] + t[3] + 1) >> 1) as u8;
                let a3 = ((t[3] + t[4] + 1) >> 1) as u8;
                let a4 = ((t[4] + t[5] + 1) >> 1) as u8;
                let b0 = ((t[0] + 2 * t[1] + t[2] + 2) >> 2) as u8;
                let b1 = ((t[1] + 2 * t[2] + t[3] + 2) >> 2) as u8;
                let b2 = ((t[2] + 2 * t[3] + t[4] + 2) >> 2) as u8;
                let b3 = ((t[3] + 2 * t[4] + t[5] + 2) >> 2) as u8;
                let b4 = ((t[4] + 2 * t[5] + t[6] + 2) >> 2) as u8;
                y[base..base + 4].copy_from_slice(&[a0, a1, a2, a3]);
                y[base + 0x100..base + 0x104].copy_from_slice(&[b0, b1, b2, b3]);
                y[base + 0x200..base + 0x204].copy_from_slice(&[a1, a2, a3, a4]);
                y[base + 0x300..base + 0x304].copy_from_slice(&[b1, b2, b3, b4]);
            }
            _ => {
                // 8: Horizontal-Up
                let l0 = px_at(y, b - 1);
                let l1 = px_at(y, b + 0xFF);
                let l2 = px_at(y, b + 0x1FF);
                let l3 = px_at(y, b + 0x2FF);
                let p0 = ((l0 + l1 + 1) >> 1) as u8;
                let p1 = ((l0 + 2 * l1 + l2 + 2) >> 2) as u8;
                let p2 = ((l1 + l2 + 1) >> 1) as u8;
                let p3 = ((l1 + 2 * l2 + l3 + 2) >> 2) as u8;
                let p4 = ((l2 + l3 + 1) >> 1) as u8;
                let p5 = ((l2 + 3 * l3 + 2) >> 2) as u8;
                let l3u = l3 as u8;
                y[base..base + 4].copy_from_slice(&[p0, p1, p2, p3]);
                y[base + 0x100..base + 0x104].copy_from_slice(&[p2, p3, p4, p5]);
                y[base + 0x200..base + 0x204].copy_from_slice(&[p4, p5, l3u, l3u]);
                y[base + 0x300..base + 0x304].copy_from_slice(&[l3u, l3u, l3u, l3u]);
            }
        }
    }

    fn intra_4x4(&mut self, br: &mut VxgbBitReader<'_>, w: usize, h: usize) -> Result<()> {
        let mut grid = [9u8; 25];
        let mut cur_y = self.y_off;
        for r in 0..(h / 4) {
            for c in 0..(w / 4) {
                let idx = (r + 1) * 5 + (c + 1);
                let mut mpm = grid[idx - 5].min(grid[idx - 1]);
                if mpm == 9 {
                    mpm = 2;
                }
                let mode = if br.read_bits(1)? != 0 {
                    mpm
                } else {
                    let rem = br.read_bits(3)? as u8;
                    if rem >= mpm {
                        rem + 1
                    } else {
                        rem
                    }
                };
                grid[idx] = mode;
                self.intra_4x4_block(mode, cur_y);
                cur_y += 4;
            }
            cur_y = cur_y - w + 0x400;
        }
        let cmode = br.read_ue()?;
        self.intra_chroma_large(cmode, w, h)
    }

    // --- H.264 CAVLC + 4x4 Integer IDCT Residual Decoding ---

    fn decode_residual(&mut self, br: &mut VxgbBitReader<'_>, w: usize, h: usize) -> Result<()> {
        let dst_slot = self.dst_slot();
        let q_scales = self.q_scales;
        let mut coeffs = [0i32; 16];

        let mut by = 0;
        while by < h {
            let mut bx = 0;
            while bx < w {
                let cbp_idx = br.read_ue()? as usize;
                let table = if DS { &DS_CBP_TABLE } else { &CBP_TABLE };
                let cbp = *table
                    .get(cbp_idx)
                    .ok_or(Error::CorruptedData("invalid cbp index"))?;

                let y_base = self.y_off + by * 0x100 + bx;
                let lnz_base = self.lnz_off + (by / 4) * 0x41 + (bx / 4);
                let uv_base = self.uv_off + (by / 2) * 0x100 + bx;
                let cnz_base = self.cnz_off + (by / 8) * 0x21 + (bx / 8);

                const LUMA_SUBS: [(u8, usize, usize, usize); 4] =
                    [(1, 0, 0, 0), (2, 0, 4, 1), (4, 4, 0, 0x41), (8, 4, 4, 0x42)];

                for &(bit, dy, dx, dlnz) in &LUMA_SUBS {
                    let l_off = lnz_base + dlnz;
                    if (cbp & bit) != 0 {
                        let nc = (self.luma_nz[l_off - 1] + self.luma_nz[l_off - 0x41] + 1) >> 1;
                        let tc = decode_cavlc_4x4(br, nc, &mut coeffs)?;
                        self.luma_nz[l_off] = tc;
                        if tc > 0 {
                            dequant_idct_4x4_add(
                                &coeffs,
                                &q_scales,
                                &mut self.fb_y[dst_slot],
                                y_base + dy * 0x100 + dx,
                                1,
                            );
                        }
                    } else {
                        self.luma_nz[l_off] = 0;
                    }
                }

                if (cbp & 0x10) != 0 {
                    let nc =
                        (self.chroma_nz[cnz_base - 1] + self.chroma_nz[cnz_base - 0x21] + 1) >> 1;
                    let nz_u = decode_cavlc_4x4(br, nc, &mut coeffs)?;
                    if nz_u > 0 {
                        dequant_idct_4x4_add(
                            &coeffs,
                            &q_scales,
                            &mut self.fb_uv[dst_slot],
                            uv_base,
                            2,
                        );
                    }
                    let nz_v = decode_cavlc_4x4(br, nc, &mut coeffs)?;
                    if nz_v > 0 {
                        dequant_idct_4x4_add(
                            &coeffs,
                            &q_scales,
                            &mut self.fb_uv[dst_slot],
                            uv_base + 1,
                            2,
                        );
                    }
                    self.chroma_nz[cnz_base] = (nz_u + nz_v + 1) >> 1;
                } else {
                    self.chroma_nz[cnz_base] = 0;
                }

                bx += 8;
            }
            by += 8;
        }
        Ok(())
    }

    // --- Recursive Binary-Tree Block Dispatcher ---

    fn decode_block(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        w: usize,
        h: usize,
        pred_mx: i32,
        pred_my: i32,
    ) -> Result<()> {
        let code = br.read_ue()?;
        let big = w >= 8 && h >= 8;
        let (mode, has_res) = if DS {
            // DS VX code -> (block mode, residual): the 24-entry 16x16..8x8 dispatch tables of the
            // retail decoder; smaller blocks have no residual codes.
            let (m, r) = *DS_BLOCK_CODES
                .get(code as usize)
                .ok_or(Error::CorruptedData("invalid vx block code"))?;
            if r && !big {
                return Err(Error::CorruptedData("vx residual code on a small block"));
            }
            (m as u32, r)
        } else if big && code >= 12 {
            (code - 12, true)
        } else {
            (code, false)
        };

        match mode {
            0 => self.mc_copy(br, 0, w, h, (pred_mx, pred_my), false)?,
            1 => {
                // Horizontal split
                if h <= 2 {
                    return Err(Error::CorruptedData("invalid horizontal split on h=2"));
                }
                let hh = h / 2;
                self.decode_block(br, w, hh, pred_mx, pred_my)?;
                self.y_off += hh * 0x100;
                self.uv_off += (hh / 2) * 0x100;
                if w >= 8 && h >= 8 && hh >= 8 {
                    self.lnz_off += (hh / 4) * 0x41;
                    self.cnz_off += (hh / 8) * 0x21;
                }
                self.decode_block(br, w, hh, pred_mx, pred_my)?;
                self.y_off -= hh * 0x100;
                self.uv_off -= (hh / 2) * 0x100;
                if w >= 8 && h >= 8 && hh >= 8 {
                    self.lnz_off -= (hh / 4) * 0x41;
                    self.cnz_off -= (hh / 8) * 0x21;
                }
                if has_res {
                    self.decode_residual(br, w, h)?;
                } else if w >= 8 && h >= 8 && hh < 8 {
                    self.clear_nz(w, h);
                }
                return Ok(());
            }
            2 => {
                // Vertical split
                if w <= 2 {
                    return Err(Error::CorruptedData("invalid vertical split on w=2"));
                }
                let hw = w / 2;
                self.decode_block(br, hw, h, pred_mx, pred_my)?;
                self.y_off += hw;
                self.uv_off += hw;
                if w >= 8 && h >= 8 && hw >= 8 {
                    self.lnz_off += hw / 4;
                    self.cnz_off += hw / 8;
                }
                self.decode_block(br, hw, h, pred_mx, pred_my)?;
                self.y_off -= hw;
                self.uv_off -= hw;
                if w >= 8 && h >= 8 && hw >= 8 {
                    self.lnz_off -= hw / 4;
                    self.cnz_off -= hw / 8;
                }
                if has_res {
                    self.decode_residual(br, w, h)?;
                } else if w >= 8 && h >= 8 && hw < 8 {
                    self.clear_nz(w, h);
                }
                return Ok(());
            }
            3 => self.mc_copy(br, 0, w, h, (pred_mx, pred_my), true)?,
            4 => self.intra_bilinear_residual(br, w, h)?,
            5 => self.mc_dc_offset(br, w, h)?,
            6 => {
                if w >= 4 && h >= 4 {
                    self.intra_large(br, w, h)?;
                }
            }
            7 => {
                if w >= 4 && h >= 4 {
                    self.intra_4x4(br, w, h)?;
                }
            }
            8 => self.mc_copy(br, 1, w, h, (pred_mx, pred_my), false)?,
            9 => self.mc_copy(br, 1, w, h, (pred_mx, pred_my), true)?,
            10 => self.mc_copy(br, 2, w, h, (pred_mx, pred_my), false)?,
            11 => self.mc_copy(br, 2, w, h, (pred_mx, pred_my), true)?,
            _ => return Err(Error::CorruptedData("invalid vxgb block mode")),
        }

        if w >= 8 && h >= 8 {
            if has_res {
                self.decode_residual(br, w, h)?;
            } else {
                self.clear_nz(w, h);
            }
        }
        Ok(())
    }
}

/// Copy `h` rows of `w` bytes (256-byte stride); constant widths become fixed-size moves.
#[inline]
fn copy_rows(src: &[u8], dst: &mut [u8], s: usize, d: usize, w: usize, h: usize) {
    #[inline(always)]
    fn rows(src: &[u8], dst: &mut [u8], s: usize, d: usize, w: usize, h: usize) {
        for r in 0..h {
            let o = r * VXGB_Y_STRIDE;
            dst[d + o..d + o + w].copy_from_slice(&src[s + o..s + o + w]);
        }
    }
    match w {
        16 => rows(src, dst, s, d, 16, h),
        8 => rows(src, dst, s, d, 8, h),
        4 => rows(src, dst, s, d, 4, h),
        2 => rows(src, dst, s, d, 2, h),
        _ => rows(src, dst, s, d, w, h),
    }
}

/// Borrow ring slot `src` shared and slot `dst` mutably (they always differ: the
/// reference is 1..=3 frames behind the destination).
#[inline]
fn two_slots<T>(a: &mut [T; 4], src: usize, dst: usize) -> Result<(&T, &mut T)> {
    if src < dst {
        let (l, r) = a.split_at_mut(dst);
        Ok((&l[src], &mut r[0]))
    } else if src > dst {
        let (l, r) = a.split_at_mut(src);
        Ok((&r[0], &mut l[dst]))
    } else {
        Err(Error::CorruptedData(
            "reference frame is the destination frame",
        ))
    }
}

#[inline]
fn yuv_to_bgr555(y: i32, dither: i32, r_off: i32, g_off: i32, b_off: i32) -> u16 {
    let yd = y - dither;
    let r = (clamp_u8(yd + r_off) as u16) >> 3;
    let g = (clamp_u8(yd + g_off) as u16) >> 3;
    let b = (clamp_u8(yd + b_off) as u16) >> 3;
    (b << 10) | (g << 5) | r
}
