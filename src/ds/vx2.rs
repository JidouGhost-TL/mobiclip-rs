//! Nintendo DS libMobiclip (`MODS`) video: the `Vx2` codec.
//!
//! Everything here was read from the retail `__Vx2Codec` (hand-written ARM linked into retail
//! DS games) and is checked frame by frame against it (see the crate's corpus tests):
//!
//! - the same 16-bit-word, MSB-first bit reader and Exp-Golomb codes as VX;
//! - intra frames: a 1-bit table select, a 6-bit quantizer, then per macroblock either one
//!   prediction mode for the whole macroblock or per-8x8 / per-4x4 predicted modes (H.264-style
//!   mode prediction), with 8x8 or 4x4 integer transforms;
//! - inter frames: a quantizer delta, motion vectors predicted by the median of the left, top
//!   and top-right neighbours, fractional-pel motion compensation from up to five reference
//!   frames;
//! - residuals: run/level/last VLCs with three escape modes, dequantised by H.264-style
//!   per-quantizer scales.
//!
//! Two builds of the codec exist, told apart by the `MODS` tag (see [`ModsVideoDecoder::for_tag`]):
//!
//! - `N2` / `N3`: libMobiclip 1.0RC2 .. 1.2.2, the player in nearly every retail title;
//! - `N1`: the early `MO` player. Its codec is the same machine code with two differences,
//!   both read from the retail build: other inter block-type codes (the partition tree, the
//!   types and the code lengths' roles are unchanged) and a narrower reconstruction clamp
//!   table (index -32..288 instead of -64..320). The run/level tables, the coded-block-pattern
//!   tables, the predictors, the transforms and the motion compensation are identical.
//!
//! A reconstructed sample outside the build's clamp table makes the retail decoder read
//! whatever bytes the game linked next to that table; this decoder refuses the frame there
//! with [`Error::OutsideRetailClampTable`] instead of guessing.
//!
//! The frame buffers keep the retail layout: a 256-byte row stride, Cb in bytes `0..128` and Cr
//! in bytes `128..256` of each chroma row. The deblocking filter is a display post-process
//! and is not part of this decoder's output.

use alloc::vec;
use alloc::vec::Vec;

use super::container::ModsHeader;
use crate::error::{Error, Result};
use crate::v2::video::VxgbBitReader;

const STRIDE: usize = 256;
const NBUF: usize = 6;
/// Tallest frame accepted (the DS screen; every retail `MODS` stream seen is at most 192 rows).
/// The frame buffers are allocated from it, so it bounds what a header can make us allocate.
const MAX_HEIGHT: u32 = 192;

include!("vx2_tables.rs");

/// Coded-block-pattern code -> pattern (bits 0..3: 8x8 luma blocks, bit 4 Cb, bit 5 Cr).
const CBP6: [u8; 64] = [
    0, 31, 63, 15, 8, 4, 2, 1, 11, 14, 27, 13, 3, 7, 12, 23, 29, 10, 30, 5, 16, 47, 55, 59, 19, 61,
    62, 9, 28, 6, 21, 26, 51, 17, 18, 20, 24, 32, 60, 53, 25, 22, 58, 48, 49, 50, 39, 52, 43, 45,
    57, 56, 35, 54, 46, 33, 37, 34, 36, 44, 42, 40, 41, 38,
];
/// Coded-block-pattern code -> pattern for inter macroblocks.
const CBP6_INTER: [u8; 64] = [
    0, 15, 4, 1, 8, 2, 12, 3, 5, 10, 13, 7, 14, 11, 31, 9, 6, 16, 63, 30, 23, 29, 27, 28, 19, 24,
    26, 18, 17, 20, 21, 32, 47, 22, 25, 55, 61, 62, 59, 60, 51, 53, 33, 36, 34, 40, 35, 44, 48, 39,
    45, 37, 58, 43, 46, 42, 49, 52, 56, 50, 41, 38, 57, 54,
];
/// 4x4 coded-block-pattern code -> pattern, intra 8x8 blocks split into 4x4. The code always
/// starts with the 0 bit that selected the split, so it is 1..=16.
const CBP4_INTRA: [u8; 17] = [0, 15, 0, 2, 1, 4, 8, 12, 3, 11, 13, 14, 7, 10, 5, 9, 6];
/// 4x4 coded-block-pattern code -> pattern, residual-only 8x8 blocks split into 4x4 (code 1..=16;
/// the retail table's 17th byte is the first byte of the following instruction, 0).
const CBP4_RESID: [u8; 17] = [0, 4, 1, 8, 2, 12, 3, 5, 10, 15, 7, 13, 14, 11, 9, 6, 0];

const ZIGZAG4: [u8; 16] = [0, 4, 1, 2, 5, 8, 12, 9, 6, 3, 7, 10, 13, 14, 11, 15];
const ZIGZAG8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
/// 4x4 dequantisation scales by `q % 6`, in scan order.
const SCALE4: [[u8; 16]; 6] = [
    [
        10, 13, 13, 10, 16, 10, 13, 13, 13, 13, 16, 10, 16, 13, 13, 16,
    ],
    [
        11, 14, 14, 11, 18, 11, 14, 14, 14, 14, 18, 11, 18, 14, 14, 18,
    ],
    [
        13, 16, 16, 13, 20, 13, 16, 16, 16, 16, 20, 13, 20, 16, 16, 20,
    ],
    [
        14, 18, 18, 14, 23, 14, 18, 18, 18, 18, 23, 14, 23, 18, 18, 23,
    ],
    [
        16, 20, 20, 16, 25, 16, 20, 20, 20, 20, 25, 16, 25, 20, 20, 25,
    ],
    [
        18, 23, 23, 18, 29, 18, 23, 23, 23, 23, 29, 18, 29, 23, 23, 29,
    ],
];
/// A run/level VLC table (12-bit lookup) with its escape limits.
struct Vlc {
    lut: Vec<u16>,
    lmax: &'static [u8; 128],
    rmax: &'static [u8; 128],
}

impl Vlc {
    fn new(
        codes: &[(u16, u8, u8, u8, u8)],
        lmax: &'static [u8; 128],
        rmax: &'static [u8; 128],
    ) -> Self {
        let mut lut = vec![0u16; 4096];
        // shortest codes first so the 0-bit filler entry is overwritten by every real code
        let mut sorted: Vec<_> = codes.to_vec();
        sorted.sort_by_key(|c| c.1);
        for &(code, bits, run, level, last) in &sorted {
            let e = u16::from(bits + 1)
                | (u16::from(level) << 4)
                | (u16::from(run) << 9)
                | (u16::from(last) << 15);
            let span = 1usize << (12 - bits);
            let start = (code as usize) << (12 - bits);
            for v in &mut lut[start..start + span] {
                *v = e;
            }
        }
        Self { lut, lmax, rmax }
    }
}

/// One frame-buffer slot: luma and the Cb|Cr chroma rows.
#[derive(Clone)]
struct Frame {
    y: Vec<u8>,
    c: Vec<u8>,
}

/// DS libMobiclip `Vx2` video decoder (`MODS` movies).
pub struct ModsVideoDecoder {
    width: usize,
    height: usize,
    frames: Vec<Frame>,
    /// Ring position: frame `n` is decoded into slot `n % 6`.
    cur: usize,
    q: i32,
    scan4: [u32; 16],
    scan8: [u32; 64],
    mode_cache: [u8; 0x28],
    coeffs: [i32; 64],
    tables: [Vlc; 2],
    table: usize,
    mv_row: Vec<(i32, i32)>,
    intra_flag: bool,
    part: &'static [PartVlc; 16],
    /// The retail clamp table's index range: `lo..hi`.
    clip: (i32, i32),
    /// Payloads given to `decode_frame_payload` so far.
    frame: u32,
}

#[inline]
fn pack4(v: [i32; 4]) -> [u8; 4] {
    let w = (v[0] as u32) | ((v[1] as u32) << 8) | ((v[2] as u32) << 16) | ((v[3] as u32) << 24);
    w.to_le_bytes()
}

#[inline]
fn rd(p: &[u8], i: isize) -> Result<i32> {
    if i < 0 {
        return Err(Error::CorruptedData("vx2 reads before the frame buffer"));
    }
    p.get(i as usize)
        .map(|&b| i32::from(b))
        .ok_or(Error::CorruptedData("vx2 reads past the frame buffer"))
}

#[inline]
fn wr4(p: &mut [u8], i: usize, v: [i32; 4]) -> Result<()> {
    p.get_mut(i..i + 4)
        .ok_or(Error::CorruptedData("vx2 writes past the frame buffer"))?
        .copy_from_slice(&pack4(v));
    Ok(())
}

impl ModsVideoDecoder {
    /// Decoder for `N2` / `N3` movies of `width` x `height` frames (multiples of 16, width up
    /// to 256, height up to 192). See [`Self::for_tag`] for other tags.
    #[deprecated(
        since = "0.2.1",
        note = "assumes the N3 codec build, which decodes N1 movies wrongly; use `from_header` or `for_tag`"
    )]
    pub fn new(width: u32, height: u32) -> Result<Self> {
        Self::for_tag(*b"N3", width, height)
    }

    /// Decoder for the movie described by `header`: the codec build of its tag and its frame
    /// size (see [`Self::for_tag`]).
    pub fn from_header(header: &ModsHeader) -> Result<Self> {
        Self::for_tag(header.tag, header.width, header.height)
    }

    /// Decoder for a movie with the `MODS` header tag `tag` (`N1`, `N2` or `N3`) and
    /// `width` x `height` frames (multiples of 16, width up to 256, height up to 192). Any
    /// other tag is refused with [`Error::InvalidHeader`], other sizes with
    /// [`Error::InvalidDimensions`].
    pub fn for_tag(tag: [u8; 2], width: u32, height: u32) -> Result<Self> {
        let (part, clip) = match &tag {
            b"N1" => (&PART_N1, (-32, 288)),
            b"N2" | b"N3" => (&PART, (-64, 320)),
            _ => {
                return Err(Error::InvalidHeader(
                    "MODS tag without a known Vx2 codec build",
                ))
            }
        };
        if width == 0
            || height == 0
            || width > 256
            || height > MAX_HEIGHT
            || !width.is_multiple_of(16)
            || !height.is_multiple_of(16)
        {
            return Err(Error::InvalidDimensions { width, height });
        }
        let (w, h) = (width as usize, height as usize);
        let fr = Frame {
            y: vec![0u8; h * STRIDE],
            c: vec![0x80u8; h / 2 * STRIDE],
        };
        Ok(Self {
            width: w,
            height: h,
            frames: vec![fr; NBUF],
            cur: 0,
            q: 0,
            scan4: [0; 16],
            scan8: [0; 64],
            mode_cache: [0; 0x28],
            coeffs: [0; 64],
            tables: [
                Vlc::new(&VLC_T0, &LMAX_T0, &RMAX_T0),
                Vlc::new(&VLC_T1, &LMAX_T1, &RMAX_T1),
            ],
            table: 0,
            mv_row: vec![(0, 0); w / 16 + 2],
            intra_flag: false,
            part,
            clip,
            frame: 0,
        })
    }

    /// Byte size of one cropped planar I420 frame.
    #[must_use]
    pub fn i420_frame_size(&self) -> usize {
        self.width * self.height * 3 / 2
    }

    /// Write the most recently decoded frame as cropped planar I420 (Y, Cb, Cr).
    pub fn write_i420(&self, out: &mut [u8]) -> Result<()> {
        let (w, h) = (self.width, self.height);
        if out.len() < self.i420_frame_size() {
            return Err(Error::UnexpectedEof);
        }
        let f = &self.frames[(self.cur + NBUF - 1) % NBUF];
        for r in 0..h {
            out[r * w..r * w + w].copy_from_slice(&f.y[r * STRIDE..r * STRIDE + w]);
        }
        let (cw, ch) = (w / 2, h / 2);
        let (ub, vb) = (w * h, w * h + cw * ch);
        for r in 0..ch {
            out[ub + r * cw..ub + r * cw + cw].copy_from_slice(&f.c[r * STRIDE..r * STRIDE + cw]);
            out[vb + r * cw..vb + r * cw + cw]
                .copy_from_slice(&f.c[r * STRIDE + 128..r * STRIDE + 128 + cw]);
        }
        Ok(())
    }

    /// Decode the video of one `MODS` frame payload; returns the video length in bits.
    ///
    /// A frame whose reconstruction leaves the retail clamp table is refused with
    /// [`Error::OutsideRetailClampTable`], numbered by the payloads this decoder was given
    /// before it. After any error the frame being decoded is partly written and stays in the
    /// reference ring, so later frames decoded against it are not exact; stop decoding the
    /// stream ([`crate::ds::MovieDecoder`] does).
    pub fn decode_frame_payload(&mut self, payload: &[u8]) -> Result<usize> {
        let frame = self.frame;
        self.frame = frame.saturating_add(1);
        self.decode_payload(payload).map_err(|e| match e {
            Error::OutsideRetailClampTable { .. } => Error::OutsideRetailClampTable { frame },
            e => e,
        })
    }

    fn decode_payload(&mut self, payload: &[u8]) -> Result<usize> {
        let mut br = VxgbBitReader::new(payload)?;
        if br.read_bits(1)? == 1 {
            self.decode_intra(&mut br)?;
        } else {
            self.decode_inter(&mut br)?;
        }
        self.cur = (self.cur + 1) % NBUF;
        Ok(br.bit_offset())
    }

    fn set_q(&mut self, q: i32) -> Result<()> {
        if !(0..54).contains(&q) {
            return Err(Error::CorruptedData("vx2 quantizer out of range"));
        }
        self.q = q;
        let (shift, m) = ((q / 6) as u32, (q % 6) as usize);
        for i in 0..16 {
            self.scan4[i] = u32::from(ZIGZAG4[i]) | (u32::from(SCALE4[m][i]) << (shift + 8));
        }
        for i in 0..64 {
            self.scan8[i] = u32::from(ZIGZAG8[i]) | (u32::from(SCALE8[m][i]) << (shift + 6));
        }
        for i in [1usize, 2, 3, 4, 8, 0x10, 0x18, 0x20] {
            self.mode_cache[i] = 9;
        }
        Ok(())
    }

    fn decode_intra(&mut self, br: &mut VxgbBitReader<'_>) -> Result<()> {
        self.intra_flag = br.read_bits(1)? == 1;
        self.table = br.read_bits(1)? as usize;
        let q = br.read_bits(6)? as i32;
        if q != self.q {
            self.set_q(q)?;
        }
        let dst = self.cur;
        let mut frame = core::mem::replace(
            &mut self.frames[dst],
            Frame {
                y: Vec::new(),
                c: Vec::new(),
            },
        );
        let r = self.intra_mbs(br, &mut frame);
        self.frames[dst] = frame;
        r
    }

    fn decode_inter(&mut self, br: &mut VxgbBitReader<'_>) -> Result<()> {
        let dq = br.read_se()?;
        if dq != 0 {
            self.set_q(self.q + dq)?;
        }
        self.table = 0;
        self.mv_row.fill((0, 0));
        let dst = self.cur;
        let mut frame = core::mem::replace(
            &mut self.frames[dst],
            Frame {
                y: Vec::new(),
                c: Vec::new(),
            },
        );
        let r = self.inter_mbs(br, &mut frame);
        self.frames[dst] = frame;
        r
    }

    fn inter_mbs(&mut self, br: &mut VxgbBitReader<'_>, f: &mut Frame) -> Result<()> {
        for my in 0..self.height / 16 {
            for mx in 0..self.width / 16 {
                let off = my * 16 * STRIDE + mx * 16;
                let (a, b, c) = (self.mv_row[mx], self.mv_row[mx + 1], self.mv_row[mx + 2]);
                let pred = (median3(a.0, b.0, c.0), median3(a.1, b.1, c.1));
                self.mv_row[mx + 1] = (0, 0);
                let mut mv = (0, 0);
                let intra = self.inter_block(br, f, off, 16, 16, pred, &mut mv)?;
                self.mv_row[mx + 1] = mv;
                if !intra {
                    self.inter_resid(br, f, off)?;
                }
            }
        }
        Ok(())
    }

    /// One block of the inter partition tree; returns true for an intra macroblock.
    #[allow(clippy::too_many_arguments)]
    fn inter_block(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        f: &mut Frame,
        off: usize,
        w: usize,
        h: usize,
        pred: (i32, i32),
        mv: &mut (i32, i32),
    ) -> Result<bool> {
        let (_, _, bits, types, lens) = *self
            .part
            .iter()
            .find(|p| usize::from(p.0) == w && usize::from(p.1) == h)
            .ok_or(Error::CorruptedData("vx2 block size"))?;
        let t = types[br.peek_bits(bits) as usize];
        let len = *lens.get(t as usize).unwrap_or(&0);
        if len == 0 {
            return Err(Error::CorruptedData("vx2 inter block type"));
        }
        br.skip_bits(len)?;
        match t {
            0 => {
                *mv = pred;
                self.mc(f, off, w, h, 1, pred)?;
            }
            1..=5 => {
                let dx = br.read_se()?;
                let dy = br.read_se()?;
                *mv = (pred.0 + dx, pred.1 + dy);
                self.mc(f, off, w, h, usize::from(t), *mv)?;
            }
            6 => {
                self.intra_mb_whole(br, f, off)?;
                return Ok(true);
            }
            7 => {
                self.intra_mb_split(br, f, off)?;
                return Ok(true);
            }
            8 => {
                self.inter_block(br, f, off, w, h / 2, pred, mv)?;
                self.inter_block(br, f, off + h / 2 * STRIDE, w, h / 2, pred, mv)?;
            }
            _ => {
                self.inter_block(br, f, off, w / 2, h, pred, mv)?;
                self.inter_block(br, f, off + w / 2, w / 2, h, pred, mv)?;
            }
        }
        Ok(false)
    }

    /// Half-pel motion compensation from reference `k` (1 = the previous frame).
    fn mc(
        &self,
        f: &mut Frame,
        off: usize,
        w: usize,
        h: usize,
        k: usize,
        mv: (i32, i32),
    ) -> Result<()> {
        let r = &self.frames[(self.cur + NBUF - k) % NBUF];
        let (mx, my) = mv;
        let src = off as isize + (my >> 1) as isize * STRIDE as isize + (mx >> 1) as isize;
        mc_plane(&r.y, &mut f.y, src, off, w, h, mx & 1 != 0, my & 1 != 0)?;
        let (cw, ch) = ((w / 2).max(1), h / 2);
        let coff = off >> 1;
        let csrc = coff as isize + (my >> 2) as isize * STRIDE as isize + (mx >> 2) as isize;
        let (hx, hy) = ((mx >> 1) & 1 != 0, (my >> 1) & 1 != 0);
        mc_plane(&r.c, &mut f.c, csrc, coff, cw, ch, hx, hy)?;
        mc_plane(&r.c, &mut f.c, csrc + 0x80, coff + 0x80, cw, ch, hx, hy)
    }

    fn inter_resid(&mut self, br: &mut VxgbBitReader<'_>, f: &mut Frame, off: usize) -> Result<()> {
        let cbp = *CBP6_INTER
            .get(br.read_ue()? as usize)
            .ok_or(Error::CorruptedData("vx2 cbp code"))?;
        for (k, q) in [0usize, 8, 8 * STRIDE, 8 * STRIDE + 8]
            .into_iter()
            .enumerate()
        {
            if cbp & (1 << k) != 0 {
                self.resid8(br, &mut f.y, off + q)?;
            }
        }
        let coff = off >> 1;
        for (bit, b) in [(0x10u8, coff), (0x20, coff + 0x80)] {
            if cbp & bit != 0 {
                self.resid8(br, &mut f.c, b)?;
            }
        }
        Ok(())
    }

    /// A residual-only 8x8 block: one 8x8 transform or coded 4x4 blocks.
    fn resid8(&mut self, br: &mut VxgbBitReader<'_>, p: &mut [u8], b: usize) -> Result<()> {
        if br.peek_bits(1) == 1 {
            br.skip_bits(1)?;
            return self.resid8x8(br, p, b);
        }
        let cbp4 = *CBP4_RESID
            .get(br.read_ue()? as usize)
            .ok_or(Error::CorruptedData("vx2 cbp4 code"))?;
        for (j, dq) in [0usize, 4, 4 * STRIDE, 4 * STRIDE + 4]
            .into_iter()
            .enumerate()
        {
            if cbp4 & (1 << j) != 0 {
                self.resid4x4(br, p, b + dq)?;
            }
        }
        Ok(())
    }

    fn intra_mbs(&mut self, br: &mut VxgbBitReader<'_>, f: &mut Frame) -> Result<()> {
        for my in 0..self.height / 16 {
            for mx in 0..self.width / 16 {
                let off = my * 16 * STRIDE + mx * 16;
                if br.read_bits(1)? == 1 {
                    self.intra_mb_split(br, f, off)?;
                } else {
                    self.intra_mb_whole(br, f, off)?;
                }
            }
        }
        Ok(())
    }

    /// Intra macroblock with one prediction mode for all of it.
    fn intra_mb_whole(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        f: &mut Frame,
        off: usize,
    ) -> Result<()> {
        let cbp = *CBP6
            .get(br.read_ue()? as usize)
            .ok_or(Error::CorruptedData("vx2 cbp code"))?;
        let mut mode = br.read_bits(3)? as u8;
        if mode == 2 {
            mode = 9;
            let s = br.read_se()?;
            bilinear(&mut f.y, off, 16, s)?;
        }
        for (k, q) in [0usize, 8, 8 * STRIDE, 8 * STRIDE + 8]
            .into_iter()
            .enumerate()
        {
            if cbp & (1 << k) != 0 {
                self.intra_resid8(br, &mut f.y, 0, off + q, mode)?;
            } else {
                predict(br, &mut f.y, 0, off + q, mode)?;
            }
        }
        self.intra_chroma(br, f, off, cbp)
    }

    /// Intra macroblock with predicted per-block modes.
    fn intra_mb_split(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        f: &mut Frame,
        off: usize,
    ) -> Result<()> {
        let cbp = *CBP6
            .get(br.read_ue()? as usize)
            .ok_or(Error::CorruptedData("vx2 cbp code"))?;
        for (k, (q, c)) in [
            (0usize, 9usize),
            (8, 11),
            (8 * STRIDE, 0x19),
            (8 * STRIDE + 8, 0x1b),
        ]
        .into_iter()
        .enumerate()
        {
            let b = off + q;
            if cbp & (1 << k) == 0 {
                let m = self.read_mode(br, c)?;
                self.store_mode2(c, m);
                predict(br, &mut f.y, 0, b, m)?;
            } else if br.peek_bits(1) == 1 {
                br.skip_bits(1)?;
                let m = self.read_mode(br, c)?;
                self.store_mode2(c, m);
                predict(br, &mut f.y, 0, b, m)?;
                self.resid8x8(br, &mut f.y, b)?;
            } else {
                let cbp4 = *CBP4_INTRA
                    .get(br.read_ue()? as usize)
                    .ok_or(Error::CorruptedData("vx2 cbp4 code"))?;
                for (j, (dq, dc)) in [
                    (0usize, 0usize),
                    (4, 1),
                    (4 * STRIDE, 8),
                    (4 * STRIDE + 4, 9),
                ]
                .into_iter()
                .enumerate()
                {
                    let m = self.read_mode(br, c + dc)?;
                    self.mode_cache[c + dc] = m;
                    predict(br, &mut f.y, 0, b + dq, m + 10)?;
                    if cbp4 & (1 << j) != 0 {
                        self.resid4x4(br, &mut f.y, b + dq)?;
                    }
                }
            }
        }
        self.intra_chroma(br, f, off, cbp)
    }

    fn read_mode(&self, br: &mut VxgbBitReader<'_>, c: usize) -> Result<u8> {
        let mut p = self.mode_cache[c - 8].min(self.mode_cache[c - 1]);
        if p == 9 {
            p = 3;
        }
        let mut r = br.peek_bits(4) as u8;
        if r >= p {
            r += 1;
        }
        if r < 9 {
            br.skip_bits(4)?;
            Ok(r)
        } else {
            br.skip_bits(1)?;
            Ok(p)
        }
    }

    fn store_mode2(&mut self, c: usize, m: u8) {
        for d in [0, 1, 8, 9] {
            self.mode_cache[c + d] = m;
        }
    }

    fn intra_chroma(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        f: &mut Frame,
        off: usize,
        cbp: u8,
    ) -> Result<()> {
        let mut mode = br.read_bits(3)? as u8;
        let coff = off >> 1;
        if mode == 2 {
            mode = 9;
            let s = br.read_se()?;
            bilinear(&mut f.c, coff, 8, s)?;
            let s = br.read_se()?;
            bilinear(&mut f.c, coff + 0x80, 8, s)?;
        }
        for (bit, org) in [(0x10u8, 0usize), (0x20, 0x80)] {
            if cbp & bit != 0 {
                self.intra_resid8(br, &mut f.c, org, coff + org, mode)?;
            } else {
                predict(br, &mut f.c, org, coff + org, mode)?;
            }
        }
        Ok(())
    }

    /// A coded 8x8 block with a known prediction mode: one 8x8 transform or four 4x4.
    fn intra_resid8(
        &mut self,
        br: &mut VxgbBitReader<'_>,
        p: &mut [u8],
        org: usize,
        b: usize,
        mode: u8,
    ) -> Result<()> {
        if br.peek_bits(1) == 1 {
            br.skip_bits(1)?;
            predict(br, p, org, b, mode)?;
            return self.resid8x8(br, p, b);
        }
        let cbp4 = *CBP4_INTRA
            .get(br.read_ue()? as usize)
            .ok_or(Error::CorruptedData("vx2 cbp4 code"))?;
        for (j, dq) in [0usize, 4, 4 * STRIDE, 4 * STRIDE + 4]
            .into_iter()
            .enumerate()
        {
            predict(br, p, org, b + dq, mode + 10)?;
            if cbp4 & (1 << j) != 0 {
                self.resid4x4(br, p, b + dq)?;
            }
        }
        Ok(())
    }

    /// Read run/level/last codes into `coeffs` through `scan` (dequantised).
    fn read_coeffs(&mut self, br: &mut VxgbBitReader<'_>, eight: bool) -> Result<()> {
        let vlc = &self.tables[self.table];
        let n = if eight { 64 } else { 16 };
        let mut idx = 0usize;
        loop {
            let (run, mut level, last);
            if br.peek_bits(7) == 3 {
                let b8 = br.peek_bits(8) & 1;
                if b8 == 0 {
                    br.skip_bits(8)?;
                    let e = vlc.lut[br.peek_bits(12) as usize];
                    let l = (e & 15) as u8;
                    let rl = (e >> 9) as usize;
                    level = i32::from((e >> 4) & 0x1f) + i32::from(vlc.lmax[rl & 0x7f]);
                    br.skip_bits(l - 1)?;
                    let sign = br.read_bits(1)?;
                    if sign == 1 {
                        level = -level;
                    }
                    run = rl & 0x3f;
                    last = rl >> 6;
                } else if br.peek_bits(9) & 1 == 0 {
                    br.skip_bits(9)?;
                    let e = vlc.lut[br.peek_bits(12) as usize];
                    let l = (e & 15) as u8;
                    let lv = ((e >> 4) & 0x1f) as usize;
                    let lst = (e >> 15) as usize;
                    let r = ((e >> 9) & 0x3f) as usize;
                    br.skip_bits(l - 1)?;
                    level = lv as i32;
                    if br.read_bits(1)? == 1 {
                        level = -level;
                    }
                    run = r + vlc.rmax[(lv + lst * 64) & 0x7f] as usize;
                    last = lst;
                } else {
                    br.skip_bits(9)?;
                    last = br.read_bits(1)? as usize;
                    run = br.read_bits(6)? as usize;
                    let v = br.read_bits(12)? as i32;
                    level = (v << 20) >> 20;
                }
            } else {
                let e = vlc.lut[br.peek_bits(12) as usize];
                let l = (e & 15) as u8;
                br.skip_bits(l - 1)?;
                level = i32::from((e >> 4) & 0x1f);
                if br.read_bits(1)? == 1 {
                    level = -level;
                }
                run = ((e >> 9) & 0x3f) as usize;
                last = (e >> 15) as usize;
            }
            idx += run;
            if idx >= n {
                return Err(Error::CorruptedData("vx2 coefficient run past the block"));
            }
            let s = if eight {
                self.scan8[idx]
            } else {
                self.scan4[idx]
            };
            idx += 1;
            let scale = i32::from((s >> 8) as u16 as i16);
            let lv = i32::from(level as i16);
            *self
                .coeffs
                .get_mut((s & 0xff) as usize)
                .ok_or(Error::CorruptedData(
                    "vx2 coefficient position (quantizer below 12)",
                ))? = lv.wrapping_mul(scale);
            if last != 0 {
                return Ok(());
            }
        }
    }

    fn resid8x8(&mut self, br: &mut VxgbBitReader<'_>, p: &mut [u8], b: usize) -> Result<()> {
        self.coeffs = [0; 64];
        self.read_coeffs(br, true)?;
        idct8_add(&self.coeffs, p, b, self.clip)
    }

    fn resid4x4(&mut self, br: &mut VxgbBitReader<'_>, p: &mut [u8], b: usize) -> Result<()> {
        self.coeffs[..16].fill(0);
        self.read_coeffs(br, false)?;
        idct4_add(&self.coeffs, p, b, self.clip)
    }
}

#[inline]
fn median3(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

/// Copy a `w` x `h` block from `src` (in `r`) to `dst` (in `p`) with truncating half-pel
/// interpolation: `(a >> 1) + (b >> 1)` per direction, the diagonal as the same of two rows.
#[allow(clippy::too_many_arguments)]
fn mc_plane(
    r: &[u8],
    p: &mut [u8],
    src: isize,
    dst: usize,
    w: usize,
    h: usize,
    hx: bool,
    hy: bool,
) -> Result<()> {
    let (ex, ey) = (usize::from(hx), usize::from(hy));
    let last = src + ((h - 1 + ey) * STRIDE + w - 1 + ex) as isize;
    if src < 0 || last as usize >= r.len() {
        return Err(Error::CorruptedData(
            "vx2 motion vector outside the reference frame",
        ));
    }
    let s = src as usize;
    if dst + (h - 1) * STRIDE + w > p.len() {
        return Err(Error::CorruptedData("vx2 writes past the frame buffer"));
    }
    // constant widths let the row loops unroll into fixed-size moves
    match w {
        16 => mc_rows(r, p, s, dst, 16, h, hx, hy),
        8 => mc_rows(r, p, s, dst, 8, h, hx, hy),
        4 => mc_rows(r, p, s, dst, 4, h, hx, hy),
        2 => mc_rows(r, p, s, dst, 2, h, hx, hy),
        _ => mc_rows(r, p, s, dst, w, h, hx, hy),
    }
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_rows(r: &[u8], p: &mut [u8], s: usize, dst: usize, w: usize, h: usize, hx: bool, hy: bool) {
    for y in 0..h {
        let d = &mut p[dst + y * STRIDE..dst + y * STRIDE + w];
        let a = s + y * STRIDE;
        match (hx, hy) {
            (false, false) => d.copy_from_slice(&r[a..a + w]),
            (true, false) => {
                for ((o, &x0), &x1) in d.iter_mut().zip(&r[a..a + w]).zip(&r[a + 1..a + 1 + w]) {
                    *o = (x0 >> 1) + (x1 >> 1);
                }
            }
            (false, true) => {
                let b = a + STRIDE;
                for ((o, &x0), &x1) in d.iter_mut().zip(&r[a..a + w]).zip(&r[b..b + w]) {
                    *o = (x0 >> 1) + (x1 >> 1);
                }
            }
            (true, true) => {
                let b = a + STRIDE;
                let (r0, r1) = (&r[a..a + w + 1], &r[b..b + w + 1]);
                for (x, o) in d.iter_mut().enumerate() {
                    let t = ((r0[x] >> 1) + (r0[x + 1] >> 1)) >> 1;
                    let u = ((r1[x] >> 1) + (r1[x + 1] >> 1)) >> 1;
                    *o = t + u;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// Intra prediction (modes 0..8 on 8x8, 10..18 on 4x4; 9 / 19 = already predicted).

/// Predict the block at `b`; `org` is the plane origin the DC predictor measures availability
/// from (the Cr half of a chroma row counts as its own plane).
fn predict(br: &mut VxgbBitReader<'_>, p: &mut [u8], org: usize, b: usize, mode: u8) -> Result<()> {
    let (n, m) = if mode >= 10 {
        (4, mode - 10)
    } else {
        (8, mode)
    };
    match m {
        9 => Ok(()),
        2 => {
            let s = br.read_se()?;
            bilinear(p, b, n, s)
        }
        3 => dc(p, b, b - org, n),
        _ => directional(p, b, n, m),
    }
}

fn dc(p: &mut [u8], b: usize, rel: usize, n: usize) -> Result<()> {
    let left = rel & 0xff != 0;
    let top = rel >= STRIDE;
    let bi = b as isize;
    let sum_t = || -> Result<i32> { (0..n).map(|x| rd(p, bi - 256 + x as isize)).sum() };
    let sum_l = || -> Result<i32> { (0..n).map(|y| rd(p, bi - 1 + (y * STRIDE) as isize)).sum() };
    let sh = if n == 8 { 3 } else { 2 };
    let v = match (top, left) {
        (true, true) => (sum_t()? + sum_l()? + n as i32) >> (sh + 1),
        (true, false) => (sum_t()? + (n as i32 >> 1)) >> sh,
        (false, true) => (sum_l()? + (n as i32 >> 1)) >> sh,
        (false, false) => 128,
    };
    for y in 0..n {
        for x in (0..n).step_by(4) {
            wr4(p, b + y * STRIDE + x, [v; 4])?;
        }
    }
    Ok(())
}

fn directional(p: &mut [u8], b: usize, n: usize, m: u8) -> Result<()> {
    let bi = b as isize;
    let mut t = [0i32; 16];
    let mut l = [0i32; 8];
    let need_top = matches!(m, 0 | 5 | 6 | 7 | 8);
    let need_left = matches!(m, 1 | 4 | 5 | 6 | 7);
    if need_top {
        let tn = if m == 8 { n + n / 2 + 1 } else { n };
        for (x, v) in t.iter_mut().enumerate().take(tn) {
            *v = rd(p, bi - 256 + x as isize)?;
        }
    }
    if need_left {
        for (y, v) in l.iter_mut().enumerate().take(n) {
            *v = rd(p, bi - 1 + (y * STRIDE) as isize)?;
        }
    }
    let c = if matches!(m, 5..=7) {
        rd(p, bi - 257)?
    } else {
        0
    };
    // neighbour lookups with the corner at index -1
    let tt = |i: isize| -> i32 {
        if i >= 0 {
            t[i as usize]
        } else if i == -1 {
            c
        } else {
            l[(-i - 2) as usize]
        }
    };
    let ll = |i: isize| -> i32 {
        if i >= 0 {
            l[i as usize]
        } else if i == -1 {
            c
        } else {
            t[(-i - 2) as usize]
        }
    };
    let ni = n as isize;
    let mut blk = [[0i32; 8]; 8];
    for y in 0..ni {
        for x in 0..ni {
            let v = match m {
                0 => t[x as usize],
                1 => l[y as usize],
                4 => {
                    let z = x + 2 * y;
                    let i = (y + (x >> 1)) as usize;
                    if z == 2 * ni - 3 {
                        (l[n - 2] + 3 * l[n - 1] + 2) >> 2
                    } else if z > 2 * ni - 3 {
                        l[n - 1]
                    } else if z % 2 == 0 {
                        (l[i] + l[i + 1] + 1) >> 1
                    } else {
                        (l[i] + 2 * l[i + 1] + l[i + 2] + 2) >> 2
                    }
                }
                5 => {
                    let z = 2 * y - x;
                    let k = y - (x >> 1);
                    if z >= 0 && z % 2 == 0 {
                        (ll(k - 1) + ll(k) + 1) >> 1
                    } else if z >= 0 {
                        (ll(k - 2) + 2 * ll(k - 1) + ll(k) + 2) >> 2
                    } else if z == -1 {
                        (l[0] + 2 * c + t[0] + 2) >> 2
                    } else {
                        (tt(x - 2 * y - 1) + 2 * tt(x - 2 * y - 2) + tt(x - 2 * y - 3) + 2) >> 2
                    }
                }
                6 => {
                    let z = 2 * x - y;
                    let k = x - (y >> 1);
                    if z >= 0 && z % 2 == 0 {
                        (tt(k - 1) + tt(k) + 1) >> 1
                    } else if z >= 0 {
                        (tt(k - 2) + 2 * tt(k - 1) + tt(k) + 2) >> 2
                    } else if z == -1 {
                        (l[0] + 2 * c + t[0] + 2) >> 2
                    } else {
                        (ll(y - 2 * x - 1) + 2 * ll(y - 2 * x - 2) + ll(y - 2 * x - 3) + 2) >> 2
                    }
                }
                7 => {
                    if x > y {
                        (tt(x - y - 2) + 2 * tt(x - y - 1) + tt(x - y) + 2) >> 2
                    } else if x < y {
                        (ll(y - x - 2) + 2 * ll(y - x - 1) + ll(y - x) + 2) >> 2
                    } else {
                        (t[0] + 2 * c + l[0] + 2) >> 2
                    }
                }
                8 => {
                    let i = (x + (y >> 1)) as usize;
                    if y % 2 == 0 {
                        (t[i] + t[i + 1] + 1) >> 1
                    } else {
                        (t[i] + 2 * t[i + 1] + t[i + 2] + 2) >> 2
                    }
                }
                _ => return Err(Error::CorruptedData("vx2 intra mode")),
            };
            blk[y as usize][x as usize] = v;
        }
    }
    for (y, row) in blk.iter().enumerate().take(n) {
        for x in (0..n).step_by(4) {
            wr4(
                p,
                b + y * STRIDE + x,
                [row[x], row[x + 1], row[x + 2], row[x + 3]],
            )?;
        }
    }
    Ok(())
}

/// The plane-fit ("bilinear") predictor: a corner value `avg(top-right, bottom-left) + 2s`
/// interpolated against the top row and left column. 16x16 steps by half increments.
fn bilinear(p: &mut [u8], b: usize, n: usize, s: i32) -> Result<()> {
    let bi = b as isize;
    let mut t = [0i32; 16];
    for (x, v) in t.iter_mut().enumerate().take(n) {
        *v = rd(p, bi - 256 + x as isize)?;
    }
    let ln = rd(p, bi + ((n - 1) * STRIDE) as isize - 1)?;
    let tn = t[n - 1];
    let corner = ((ln + tn + 1) >> 1) + (s << 1);
    let (sh_in, sh_out, round, half) = match n {
        16 => (3, 6, 0x40, true),
        8 => (3, 6, 0x40, false),
        _ => (2, 4, 0x10, false),
    };
    let step = |v: i32| if half { v >> 1 } else { v };
    let one = i32::from(half);
    let mut a = [0i32; 16];
    let mut d = [0i32; 16];
    let r6 = corner - ln + one;
    let mut r4 = ln << sh_in;
    for x in 0..n {
        r4 += step(r6);
        a[x] = t[x] << sh_out;
        d[x] = r4 - (t[x] << sh_in) + one;
    }
    let sb = corner - tn + one;
    let mut sl = tn << sh_in;
    for y in 0..n {
        sl += step(sb);
        let lj = rd(p, bi + (y * STRIDE) as isize - 1)?;
        let r7 = sl - (lj << sh_in) + one;
        let mut r8 = lj << sh_out;
        let mut row = [0i32; 16];
        for x in 0..n {
            a[x] += step(d[x]);
            r8 += step(r7);
            row[x] = (a[x] + r8 + round) >> (sh_out + 1);
        }
        for x in (0..n).step_by(4) {
            wr4(
                p,
                b + y * STRIDE + x,
                [row[x], row[x + 1], row[x + 2], row[x + 3]],
            )?;
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------
// Inverse transforms (H.264 integer 8x8 / 4x4), added to the prediction with clamping.

/// The retail clamp: a table lookup over `clip.0..clip.1`; outside it the retail decoder reads
/// unrelated memory, so the sample is refused.
#[inline]
fn clamp_px(v: i32, clip: (i32, i32)) -> Result<u8> {
    if v < clip.0 || v >= clip.1 {
        // the frame number is filled in by `decode_frame_payload`
        return Err(Error::OutsideRetailClampTable { frame: 0 });
    }
    Ok(v.clamp(0, 255) as u8)
}

fn idct8_1d(d: [i32; 8]) -> [i32; 8] {
    let a0 = d[0] + d[4];
    let a4 = d[0] - d[4];
    let a2 = (d[2] >> 1) - d[6];
    let a6 = d[2] + (d[6] >> 1);
    let b0 = a0 + a6;
    let b2 = a4 + a2;
    let b4 = a4 - a2;
    let b6 = a0 - a6;
    let e1 = d[1] + d[7] - d[3] - (d[3] >> 1);
    let e3 = d[7] - d[1] + d[5] + (d[5] >> 1);
    let e5 = d[5] - d[7] - (d[7] >> 1) - d[3];
    let e7 = d[3] + d[5] + d[1] + (d[1] >> 1);
    let b1 = e5 + (e7 >> 2);
    let b7 = e7 - (e5 >> 2);
    let b3 = e1 + (e3 >> 2);
    let b5 = (e1 >> 2) - e3;
    [
        b0 + b7,
        b2 + b5,
        b4 + b3,
        b6 + b1,
        b6 - b1,
        b4 - b3,
        b2 - b5,
        b0 - b7,
    ]
}

/// DC-only block: both 1-D passes of `[x, 0, ..]` give `x` everywhere, so every sample gets
/// `(c[0] + 32) >> 6` (the same arithmetic as the full transform).
fn dc_add<const N: usize>(dc: i32, p: &mut [u8], b: usize, clip: (i32, i32)) -> Result<()> {
    let d = (dc + 32) >> 6;
    for k in 0..N {
        let r = b + k * STRIDE;
        let px = p
            .get_mut(r..r + N)
            .ok_or(Error::CorruptedData("vx2 writes past the frame buffer"))?;
        for v in px {
            *v = clamp_px(i32::from(*v) + d, clip)?;
        }
    }
    Ok(())
}

fn idct8_add(c: &[i32; 64], p: &mut [u8], b: usize, clip: (i32, i32)) -> Result<()> {
    if c[1..].iter().all(|&x| x == 0) {
        return dc_add::<8>(c[0], p, b, clip);
    }
    let mut tmp = [[0i32; 8]; 8];
    for i in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&c[i * 8..i * 8 + 8]);
        if i != 0 && row == [0; 8] {
            continue;
        }
        if i == 0 {
            row[0] += 32;
        }
        let o = idct8_1d(row);
        for k in 0..8 {
            tmp[k][i] = o[k];
        }
    }
    for (k, t) in tmp.iter().enumerate() {
        let o = idct8_1d(*t);
        let r = b + k * STRIDE;
        let px = p
            .get_mut(r..r + 8)
            .ok_or(Error::CorruptedData("vx2 writes past the frame buffer"))?;
        for j in 0..8 {
            px[j] = clamp_px(i32::from(px[j]) + (o[j] >> 6), clip)?;
        }
    }
    Ok(())
}

fn idct4_1d(d: [i32; 4]) -> [i32; 4] {
    let e0 = d[0] + d[2];
    let e1 = d[0] - d[2];
    let e2 = (d[1] >> 1) - d[3];
    let e3 = d[1] + (d[3] >> 1);
    [e0 + e3, e1 + e2, e1 - e2, e0 - e3]
}

fn idct4_add(c: &[i32; 64], p: &mut [u8], b: usize, clip: (i32, i32)) -> Result<()> {
    if c[1..16].iter().all(|&x| x == 0) {
        return dc_add::<4>(c[0], p, b, clip);
    }
    let mut tmp = [[0i32; 4]; 4];
    for i in 0..4 {
        let mut row = [c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]];
        if i == 0 {
            row[0] += 32;
        }
        let o = idct4_1d(row);
        for k in 0..4 {
            tmp[k][i] = o[k];
        }
    }
    for (k, t) in tmp.iter().enumerate() {
        let o = idct4_1d(*t);
        let r = b + k * STRIDE;
        let px = p
            .get_mut(r..r + 4)
            .ok_or(Error::CorruptedData("vx2 writes past the frame buffer"))?;
        for j in 0..4 {
            px[j] = clamp_px(i32::from(px[j]) + (o[j] >> 6), clip)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags() {
        for t in [*b"N1", *b"N2", *b"N3"] {
            assert!(ModsVideoDecoder::for_tag(t, 256, 192).is_ok());
        }
        for t in [*b"N0", *b"N4", *b"VX", [0, 0]] {
            assert!(matches!(
                ModsVideoDecoder::for_tag(t, 256, 192),
                Err(Error::InvalidHeader(_))
            ));
        }
    }

    #[test]
    fn clamp_table_ranges() {
        for (clip, lo, hi) in [((-64, 320), -64, 319), ((-32, 288), -32, 287)] {
            assert_eq!(clamp_px(lo, clip), Ok(0));
            assert_eq!(clamp_px(hi, clip), Ok(255));
            assert_eq!(clamp_px(100, clip), Ok(100));
            assert_eq!(
                clamp_px(lo - 1, clip),
                Err(Error::OutsideRetailClampTable { frame: 0 })
            );
            assert!(clamp_px(hi + 1, clip).is_err());
        }
    }

    /// Every block-type table is a complete prefix code over its peek width, each used type's
    /// length matches the run of entries it fills, and both builds share the partition tree.
    #[test]
    fn partition_codes_are_complete() {
        for part in [&PART, &PART_N1] {
            for &(w, h, bits, types, lens) in part {
                assert_eq!(types.len(), 1 << bits, "{w}x{h}");
                let mut i = 0;
                while i < types.len() {
                    let t = usize::from(types[i]);
                    let len = lens[t];
                    assert!(len >= 1 && len <= bits, "{w}x{h} type {t}");
                    let span = 1usize << (bits - len);
                    assert_eq!(i % span, 0);
                    assert!(types[i..i + span].iter().all(|&x| usize::from(x) == t));
                    i += span;
                }
            }
        }
        for (a, b) in PART.iter().zip(PART_N1.iter()) {
            assert_eq!((a.0, a.1), (b.0, b.1));
            let used = |p: &PartVlc| -> Vec<bool> { p.4.iter().map(|&l| l != 0).collect() };
            assert_eq!(used(a), used(b), "{}x{} type set", a.0, a.1);
        }
    }
}
