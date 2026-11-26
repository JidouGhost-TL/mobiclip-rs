//! Byte-exact ActImagine Standard Audio (`__SxCodec`, Mobiclip GBA v2 `VXGB`/`VX++`
//! & Nintendo DS `VX`/`MODS` codec 1) audio decoder.
//!
//! ActImagine's Standard Audio codec is a fixed-point 8-pole all-pole LPC/CELP
//! audio codec used by the 64 MiB DreamWorks *Game Boy Advance Video* cartridges
//! (`VXGB` and `VX++` streams) and Nintendo DS Mobiclip (`VXDS` / `MODS` codec 1).
//! Each compressed packet is 10, 12, 14, or 20 bytes and decodes to **128 internal
//! 16-bit fixed-point samples** ([`StandardAudioDecoder::decode_frame_i16`]), which
//! on GBA are 4× linearly upsampled and quantized through a 2nd-order error-diffusion
//! noise shaper into **512 signed 8-bit DirectSound PCM samples**
//! ([`StandardAudioDecoder::decode_frame`]).
//!
//! Note: Earlier versions of this crate referred to this codec as "FastAudio".
//! In the Nintendo DS SDK, this 3,124-byte codebook codec is the **Standard**
//! codec (`__SxCodec`), whereas DS "FastAudio" (`-fa` / `__FaCodec`) is a separate
//! fixed-rate codebook-less codec. The old `FastAudio*` names are retained as
//! deprecated aliases for backwards compatibility.

use crate::error::{Error, Result};

/// Exact byte length of the Standard Audio (`__SxCodec`) VQ codebook header (`0x0C34` bytes).
pub const STANDARD_AUDIO_CODEBOOK_SIZE: usize = 0x0C34;

/// Number of native 16-bit internal PCM samples produced per packet (used directly on DS).
pub const STANDARD_AUDIO_INTERNAL_SAMPLES: usize = 128;

/// Number of signed 8-bit GBA DirectSound PCM samples produced per packet (4× upsampled).
pub const STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME: usize = 512;

/// Packet byte sizes indexed by the 2-bit excitation `mode` field (`0..=3`).
pub const STANDARD_AUDIO_MODE_PACKET_SIZES: [usize; 4] = [20, 14, 12, 10];

/// Return the compressed packet byte length for a 2-bit Standard Audio `mode` (`0..=3`).
#[inline]
#[must_use]
pub const fn standard_audio_packet_size(mode: u8) -> usize {
    STANDARD_AUDIO_MODE_PACKET_SIZES[(mode & 3) as usize]
}

/// Deprecated alias for [`STANDARD_AUDIO_CODEBOOK_SIZE`].
#[deprecated(
    since = "0.1.1",
    note = "renamed to STANDARD_AUDIO_CODEBOOK_SIZE (__SxCodec; DS FastAudio -fa is a separate codec)"
)]
pub const FASTAUDIO_CODEBOOK_SIZE: usize = STANDARD_AUDIO_CODEBOOK_SIZE;

/// Deprecated alias for [`STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME`].
#[deprecated(
    since = "0.1.1",
    note = "renamed to STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME (__SxCodec; DS FastAudio -fa is a separate codec)"
)]
pub const FASTAUDIO_SAMPLES_PER_FRAME: usize = STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME;

/// Deprecated alias for [`STANDARD_AUDIO_MODE_PACKET_SIZES`].
#[deprecated(
    since = "0.1.1",
    note = "renamed to STANDARD_AUDIO_MODE_PACKET_SIZES (__SxCodec; DS FastAudio -fa is a separate codec)"
)]
pub const FASTAUDIO_MODE_PACKET_SIZES: [usize; 4] = STANDARD_AUDIO_MODE_PACKET_SIZES;

/// Deprecated alias for [`standard_audio_packet_size`].
#[deprecated(
    since = "0.1.1",
    note = "renamed to standard_audio_packet_size (__SxCodec; DS FastAudio -fa is a separate codec)"
)]
#[inline]
#[must_use]
pub const fn fastaudio_packet_size(mode: u8) -> usize {
    standard_audio_packet_size(mode)
}

fn read_u16_le(data: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or(Error::UnexpectedEof)?;
    let b = data.get(off..end).ok_or(Error::UnexpectedEof)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_i16_le(data: &[u8], off: usize) -> Result<i16> {
    let end = off.checked_add(2).ok_or(Error::UnexpectedEof)?;
    let b = data.get(off..end).ok_or(Error::UnexpectedEof)?;
    Ok(i16::from_le_bytes([b[0], b[1]]))
}

fn read_i32_le(data: &[u8], off: usize) -> Result<i32> {
    let end = off.checked_add(4).ok_or(Error::UnexpectedEof)?;
    let b = data.get(off..end).ok_or(Error::UnexpectedEof)?;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// One step of the 2nd-order error-diffusion noise shaper.
#[inline(always)]
fn ns_step(x: i32, ip: &mut i32, fp: &mut i32) -> i8 {
    let q = (x.wrapping_add(0x80).wrapping_sub(*fp) >> 8).clamp(-128, 127);
    let prev_ip = *ip;
    let new_ip = q.wrapping_shl(8).wrapping_sub(x);
    let new_fp = prev_ip.wrapping_add(new_ip.wrapping_shl(1));
    *ip = new_ip;
    *fp = new_fp.wrapping_sub(new_fp >> 4);
    q as i8
}

/// 8-pole Q14 all-pole IIR synthesis over disjoint excitation/output slices.
///
/// `ex.len()` and `out.len()` must be equal multiples of 8 (32 or 128 in
/// FastAudio), preserving the exact circular-buffer layout of `lpc_hist`
/// while keeping all 8 history taps and 8 LPC coefficients in registers and
/// minimizing the loop-carried dependency chain to a single multiply-add-shift.
#[inline(always)]
fn iir_filter_slice(lpc_hist: &mut [i32; 8], ex: &[i32], out: &mut [i32], lpc: &[i32; 8]) {
    let [mut h0, mut h1, mut h2, mut h3, mut h4, mut h5, mut h6, mut h7] = *lpc_hist;
    let [t0, t1, t2, t3, t4, t5, t6, t7] = *lpc;
    for (&e, dst) in ex.iter().zip(out.iter_mut()) {
        // Tree-reduce the 7 older taps + excitation in parallel so `t0 * h7`
        // (the only loop-carried dependency on `y[i - 1]`) is added last.
        let s12 = t1.wrapping_mul(h6).wrapping_add(t2.wrapping_mul(h5));
        let s34 = t3.wrapping_mul(h4).wrapping_add(t4.wrapping_mul(h3));
        let s56 = t5.wrapping_mul(h2).wrapping_add(t6.wrapping_mul(h1));
        let s7e = t7.wrapping_mul(h0).wrapping_add(e.wrapping_shl(14));
        let sum_old = s12.wrapping_add(s34).wrapping_add(s56.wrapping_add(s7e));
        let y = sum_old.wrapping_add(t0.wrapping_mul(h7)) >> 14;
        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = y;
        *dst = y;
    }
    *lpc_hist = [h0, h1, h2, h3, h4, h5, h6, h7];
}

/// Parsed 3,124-byte (`0x0C34`) ActImagine Standard Audio (`__SxCodec`) VQ codebook header.
///
/// Stored at the beginning of the audio track in GBA `VXGB`/`VX++` and Nintendo DS
/// `VX`/`MODS` streams (loaded into VRAM `0x06015300..0x06015F34` on GBA hardware).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandardAudioCodebook {
    /// Three 64-entry × 8-element `i16` reflection-coefficient VQ codebooks.
    pub cb: [[[i16; 8]; 64]; 3],
    /// Eight Q13 fixed-point gain multipliers (`gain = (mult * gain) >> 13`).
    pub gain_mult: [i16; 8],
    /// Initial Q15 reflection coefficients restored on every keyframe (`pitch == 127`).
    pub init_rc: [i32; 8],
    /// Initial excitation gain restored on every keyframe (`pitch == 127`).
    pub init_gain: i32,
}

/// Deprecated alias for [`StandardAudioCodebook`].
#[deprecated(
    since = "0.1.1",
    note = "renamed to StandardAudioCodebook (__SxCodec; DS FastAudio -fa is a separate codec)"
)]
pub type FastAudioCodebook = StandardAudioCodebook;

impl StandardAudioCodebook {
    /// Parse a 3,124-byte (`0x0C34`) Standard Audio codebook header from `data`.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < STANDARD_AUDIO_CODEBOOK_SIZE {
            return Err(Error::UnexpectedEof);
        }
        let mut cb = [[[0i16; 8]; 64]; 3];
        for (stage, stage_cb) in cb.iter_mut().enumerate() {
            let stage_base = stage * 0x400;
            for (entry, vec) in stage_cb.iter_mut().enumerate() {
                let entry_base = stage_base + entry * 16;
                for (k, coeff) in vec.iter_mut().enumerate() {
                    *coeff = read_i16_le(data, entry_base + k * 2)?;
                }
            }
        }
        let mut gain_mult = [0i16; 8];
        for (i, g) in gain_mult.iter_mut().enumerate() {
            *g = read_i16_le(data, 0x0C00 + i * 2)?;
        }
        let mut init_rc = [0i32; 8];
        for (i, r) in init_rc.iter_mut().enumerate() {
            *r = read_i32_le(data, 0x0C10 + i * 4)?;
        }
        let init_gain = read_i32_le(data, 0x0C30)?;
        Ok(Self {
            cb,
            gain_mult,
            init_rc,
            init_gain,
        })
    }
}

/// Streaming ActImagine Standard Audio (`__SxCodec`) decoder.
///
/// Reproduces the ARM7TDMI decoder math bit-for-bit (0-tolerance verified
/// against unmodified retail GBA Video ARM7TDMI machine code) and decodes
/// Nintendo DS `VX` / `MODS` codec-1 packets via [`Self::decode_frame_i16`].
/// That DS path is proven byte-exact against the Standard decoder in retail DS games
/// (ARM946 machine code shared by every libMobiclip 1.0RC2..1.2.2 build): 54,192 packets
/// (6,936,576 samples) from 10 retail tracks, covering all four modes, pitched, unvoiced and
/// key packets, and saturation (corpus key `mobiclip-ds-standard-audio`). It is also proven
/// against the libVX build (`SxUnpack`, `VXDS` movies): 272,282 packets (34,852,096 samples)
/// from 10 retail tracks (corpus key `mobiclip-ds-vx-standard-audio`).
#[derive(Debug, Clone)]
pub struct StandardAudioDecoder {
    codebook: StandardAudioCodebook,
    gain: i32,
    buf_idx: usize,
    lpc_hist: [i32; 8],
    rc: [i32; 8],
    lpc_prev: [[i32; 8]; 2],
    buf: [[i32; 256]; 2],
    ns_ip: i32,
    ns_fp: i32,
    prev_sample: i32,
}

/// Deprecated alias for [`StandardAudioDecoder`].
#[deprecated(
    since = "0.1.1",
    note = "renamed to StandardAudioDecoder (__SxCodec; DS FastAudio -fa is a separate codec)"
)]
pub type FastAudioDecoder = StandardAudioDecoder;

impl StandardAudioDecoder {
    /// Create a new decoder initialized with `codebook`.
    #[must_use]
    pub fn new(codebook: StandardAudioCodebook) -> Self {
        let init_gain = codebook.init_gain;
        Self {
            codebook,
            gain: init_gain,
            buf_idx: 1,
            lpc_hist: [0; 8],
            rc: [0; 8],
            lpc_prev: [[0; 8]; 2],
            buf: [[0; 256]; 2],
            ns_ip: 0,
            ns_fp: 0,
            prev_sample: 0,
        }
    }

    /// Reset all streaming filter, pitch, and noise-shaper state (identical to
    /// hardware keyframe reset).
    pub fn reset(&mut self) {
        self.gain = self.codebook.init_gain;
        self.buf_idx = 1;
        self.lpc_hist = [0; 8];
        self.rc = [0; 8];
        self.lpc_prev = [[0; 8]; 2];
        self.buf = [[0; 256]; 2];
        self.ns_ip = 0;
        self.ns_fp = 0;
        self.prev_sample = 0;
    }

    /// Borrow the underlying codebook.
    #[must_use]
    pub const fn codebook(&self) -> &StandardAudioCodebook {
        &self.codebook
    }

    /// Update reflection coefficients with 3 VQ deltas and run the exact Q15
    /// 8-order Levinson-Durbin step-up to Q14 negated direct-form LPC taps.
    fn rc_to_lpc(&mut self, base_rc: [i32; 8], cb0: usize, cb1: usize, cb2: usize) -> [i32; 8] {
        let mut r = base_rc;
        for (i, val) in r.iter_mut().enumerate() {
            let d = (self.codebook.cb[0][cb0][i] as i32)
                .wrapping_add(self.codebook.cb[1][cb1][i] as i32)
                .wrapping_add(self.codebook.cb[2][cb2][i] as i32);
            *val = val.wrapping_add(d);
        }
        self.rc = r;

        let mut a = r;
        // Order 1
        a[0] = a[0].wrapping_add(a[0].wrapping_mul(a[1]) >> 15);
        // Order 2
        let (t0, t1) = (a[0], a[1]);
        a[0] = t0.wrapping_add(t1.wrapping_mul(a[2]) >> 15);
        a[1] = t1.wrapping_add(t0.wrapping_mul(a[2]) >> 15);
        // Order 3
        let (t0, t1, t2) = (a[0], a[1], a[2]);
        a[0] = t0.wrapping_add(t2.wrapping_mul(a[3]) >> 15);
        a[2] = t2.wrapping_add(t0.wrapping_mul(a[3]) >> 15);
        a[1] = t1.wrapping_add(t1.wrapping_mul(a[3]) >> 15);
        // Order 4
        let (t0, t1, t2, t3) = (a[0], a[1], a[2], a[3]);
        a[0] = t0.wrapping_add(t3.wrapping_mul(a[4]) >> 15);
        a[3] = t3.wrapping_add(t0.wrapping_mul(a[4]) >> 15);
        a[1] = t1.wrapping_add(t2.wrapping_mul(a[4]) >> 15);
        a[2] = t2.wrapping_add(t1.wrapping_mul(a[4]) >> 15);
        // Order 5
        let (t0, t1, t2, t3, t4) = (a[0], a[1], a[2], a[3], a[4]);
        a[0] = t0.wrapping_add(t4.wrapping_mul(a[5]) >> 15);
        a[4] = t4.wrapping_add(t0.wrapping_mul(a[5]) >> 15);
        a[1] = t1.wrapping_add(t3.wrapping_mul(a[5]) >> 15);
        a[3] = t3.wrapping_add(t1.wrapping_mul(a[5]) >> 15);
        a[2] = t2.wrapping_add(t2.wrapping_mul(a[5]) >> 15);
        // Order 6
        let (t0, t1, t2, t3, t4, t5) = (a[0], a[1], a[2], a[3], a[4], a[5]);
        a[0] = t0.wrapping_add(t5.wrapping_mul(a[6]) >> 15);
        a[5] = t5.wrapping_add(t0.wrapping_mul(a[6]) >> 15);
        a[1] = t1.wrapping_add(t4.wrapping_mul(a[6]) >> 15);
        a[4] = t4.wrapping_add(t1.wrapping_mul(a[6]) >> 15);
        a[2] = t2.wrapping_add(t3.wrapping_mul(a[6]) >> 15);
        a[3] = t3.wrapping_add(t2.wrapping_mul(a[6]) >> 15);
        // Order 7
        let (t0, t1, t2, t3, t4, t5, t6) = (a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
        a[0] = t0.wrapping_add(t6.wrapping_mul(a[7]) >> 15);
        a[6] = t6.wrapping_add(t0.wrapping_mul(a[7]) >> 15);
        a[1] = t1.wrapping_add(t5.wrapping_mul(a[7]) >> 15);
        a[5] = t5.wrapping_add(t1.wrapping_mul(a[7]) >> 15);
        a[2] = t2.wrapping_add(t4.wrapping_mul(a[7]) >> 15);
        a[4] = t4.wrapping_add(t2.wrapping_mul(a[7]) >> 15);
        a[3] = t3.wrapping_add(t3.wrapping_mul(a[7]) >> 15);

        let mut lpc = [0i32; 8];
        for (dst, &src) in lpc.iter_mut().zip(a.iter()) {
            *dst = (src >> 1).wrapping_neg();
        }
        lpc
    }

    /// Decode one compressed Standard Audio packet into internal fixed-point
    /// synthesis buffer `self.buf[r4_idx][..128]`.
    ///
    /// Returns `(pkt_len, r4_idx)`.
    fn decode_frame_internal(&mut self, packet: &[u8]) -> Result<(usize, usize)> {
        let w0 = read_u16_le(packet, 0)?;
        let w1 = read_u16_le(packet, 2)?;
        let pitch = (w0 >> 9) as usize;
        let gain_idx = ((w0 >> 6) & 7) as usize;
        let cb0 = (w0 & 0x3F) as usize;
        let phase = ((w1 >> 14) & 3) as usize;
        let mode = ((w1 >> 12) & 3) as u8;
        let cb1 = ((w1 >> 6) & 0x3F) as usize;
        let cb2 = (w1 & 0x3F) as usize;

        let pkt_len = standard_audio_packet_size(mode);
        if packet.len() < pkt_len {
            return Err(Error::UnexpectedEof);
        }

        let (r3_idx, r4_idx) = if pitch == 0x7F {
            self.reset();
            self.buf[1][128..256].fill(0);
            (1usize, 0usize)
        } else {
            let r3 = self.buf_idx;
            let r4 = self.buf_idx ^ 1;
            let (b0, b1) = self.buf.split_at_mut(1);
            let (dst_buf, src_buf) = if r3 == 0 {
                (&mut b0[0], &b1[0])
            } else {
                (&mut b1[0], &b0[0])
            };
            // Shift previous excitation tail into current history head.
            dst_buf[..128].copy_from_slice(&src_buf[128..256]);
            if pitch == 0x7E {
                dst_buf[128..256].fill(0);
            } else {
                let src_off = 127 - pitch;
                let src_win = &src_buf[src_off..src_off + 128];
                let dst_win = &mut dst_buf[128..256];
                // 7-sample linear fade-in: k / 16 for k = 1..=7
                dst_win[0] = src_win[0] >> 4;
                dst_win[1] = src_win[1].wrapping_mul(2) >> 4;
                dst_win[2] = src_win[2].wrapping_mul(3) >> 4;
                dst_win[3] = src_win[3].wrapping_mul(4) >> 4;
                dst_win[4] = src_win[4].wrapping_mul(5) >> 4;
                dst_win[5] = src_win[5].wrapping_mul(6) >> 4;
                dst_win[6] = src_win[6].wrapping_mul(7) >> 4;
                // 114 middle samples: x >> 1
                for (d, &s) in dst_win[7..121].iter_mut().zip(&src_win[7..121]) {
                    *d = s >> 1;
                }
                // 7-sample linear fade-out: k / 16 for k = 7..=1
                dst_win[121] = src_win[121].wrapping_mul(7) >> 4;
                dst_win[122] = src_win[122].wrapping_mul(6) >> 4;
                dst_win[123] = src_win[123].wrapping_mul(5) >> 4;
                dst_win[124] = src_win[124].wrapping_mul(4) >> 4;
                dst_win[125] = src_win[125].wrapping_mul(3) >> 4;
                dst_win[126] = src_win[126].wrapping_mul(2) >> 4;
                dst_win[127] = src_win[127] >> 4;
            }
            (r3, r4)
        };

        // Update excitation gain (Q13)
        let gain = (self.codebook.gain_mult[gain_idx] as i32).wrapping_mul(self.gain) >> 13;
        self.gain = gain;

        // Add sparse pulse excitation
        let ex_buf = &mut self.buf[r3_idx];
        let (words, _) = packet[4..pkt_len].as_chunks::<2>();
        if mode == 0 {
            // 3-bit pulses, stride 3 samples (42 pulses across 8 words + 2 LSB-packed pulses)
            let step = gain.wrapping_shl(1);
            let base_d = gain
                .wrapping_neg()
                .wrapping_sub(step.wrapping_shl(1))
                .wrapping_sub(step);
            let mut idx = 128 + phase;
            let mut extra = 0u32;
            for &wb in &words[..8] {
                let pw = u16::from_le_bytes(wb) as u32;
                for shift in [13u32, 10, 7, 4, 1] {
                    let code = ((pw >> shift) & 7) as i32;
                    let delta = step.wrapping_mul(code).wrapping_add(base_d);
                    ex_buf[idx] = ex_buf[idx].wrapping_add(delta);
                    idx += 3;
                }
                extra = ((extra << 1) | (pw & 1)) & 0xFF;
            }
            for shift in [5u32, 2] {
                let code = ((extra >> shift) & 7) as i32;
                let delta = step.wrapping_mul(code).wrapping_add(base_d);
                ex_buf[idx] = ex_buf[idx].wrapping_add(delta);
                idx += 3;
            }
        } else {
            // 2-bit pulses: mode 1 -> (5 words, stride 3), mode 2 -> (4 words, stride 4), mode 3 -> (3 words, stride 5)
            let stride = match mode {
                1 => 3usize,
                2 => 4usize,
                _ => 5usize,
            };
            let step = gain.wrapping_shl(1);
            let base_d = gain.wrapping_neg().wrapping_sub(step);
            let mut idx = 128 + phase;
            for &wb in words {
                let pw = u16::from_le_bytes(wb) as u32;
                for shift in [14u32, 12, 10, 8, 6, 4, 2, 0] {
                    let code = ((pw >> shift) & 3) as i32;
                    let delta = step.wrapping_mul(code).wrapping_add(base_d);
                    ex_buf[idx] = ex_buf[idx].wrapping_add(delta);
                    idx += stride;
                }
            }
        }

        // 8-pole all-pole LPC synthesis (direct on keyframe, 4-subframe interpolated on P-frame)
        if pitch == 0x7F {
            let lpc = self.rc_to_lpc(self.codebook.init_rc, cb0, cb1, cb2);
            self.lpc_prev[1] = lpc;
            let (b0, b1) = self.buf.split_at_mut(1);
            iir_filter_slice(
                &mut self.lpc_hist,
                &b1[0][128..256],
                &mut b0[0][..128],
                &lpc,
            );
        } else {
            let lpc_cur = self.rc_to_lpc(self.rc, cb0, cb1, cb2);
            let (cur_slot, prev_slot) = if self.buf_idx == 1 { (1, 0) } else { (0, 1) };
            self.lpc_prev[cur_slot] = lpc_cur;
            let prev_lpc = self.lpc_prev[prev_slot];
            let mut lpc_mid = [0i32; 8];
            let mut lpc_q1 = [0i32; 8];
            let mut lpc_q3 = [0i32; 8];
            for i in 0..8 {
                let mid = lpc_cur[i].wrapping_add(prev_lpc[i]) >> 1;
                lpc_mid[i] = mid;
                lpc_q1[i] = mid.wrapping_add(prev_lpc[i]) >> 1;
                lpc_q3[i] = mid.wrapping_add(lpc_cur[i]) >> 1;
            }
            let (b0, b1) = self.buf.split_at_mut(1);
            let (ex_slice, out_slice) = if r3_idx == 0 {
                (&b0[0][128..256], &mut b1[0][..128])
            } else {
                (&b1[0][128..256], &mut b0[0][..128])
            };
            iir_filter_slice(
                &mut self.lpc_hist,
                &ex_slice[0..32],
                &mut out_slice[0..32],
                &lpc_q1,
            );
            iir_filter_slice(
                &mut self.lpc_hist,
                &ex_slice[32..64],
                &mut out_slice[32..64],
                &lpc_mid,
            );
            iir_filter_slice(
                &mut self.lpc_hist,
                &ex_slice[64..96],
                &mut out_slice[64..96],
                &lpc_q3,
            );
            iir_filter_slice(
                &mut self.lpc_hist,
                &ex_slice[96..128],
                &mut out_slice[96..128],
                &lpc_cur,
            );
        }

        self.buf_idx ^= 1;
        Ok((pkt_len, r4_idx))
    }

    /// Decode one compressed Standard Audio (`__SxCodec`) packet from the start
    /// of `packet` into `out` (**128 native signed 16-bit PCM samples**).
    ///
    /// This outputs the internal 128-sample LPC synthesis buffer directly, without GBA's
    /// 4× linear upsampling or 8-bit DirectSound noise shaper. Each sample is saturated
    /// to `[-32768, 32767]`, with no scaling and no rounding. The retail DS decoder's output
    /// stage does exactly this (`cmp`/`movgt 0x7fff`, `cmp`/`movlt 0xffff8000`, `strh`), and
    /// this method matches retail Nintendo DS Mobiclip (`VXDS` / `MODS` codec 1) output byte
    /// for byte.
    ///
    /// Returns the number of compressed input bytes consumed (`10`, `12`, `14`,
    /// or `20`).
    pub fn decode_frame_i16(
        &mut self,
        packet: &[u8],
        out: &mut [i16; STANDARD_AUDIO_INTERNAL_SAMPLES],
    ) -> Result<usize> {
        let (pkt_len, r4_idx) = self.decode_frame_internal(packet)?;
        let synth = &self.buf[r4_idx][..STANDARD_AUDIO_INTERNAL_SAMPLES];
        for (dst, &s) in out.iter_mut().zip(synth.iter()) {
            *dst = s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        Ok(pkt_len)
    }

    /// Decode one compressed Standard Audio (`__SxCodec`) packet from the start
    /// of `packet` into `out` (**512 signed 8-bit GBA DirectSound PCM samples**,
    /// 4× linearly upsampled with 2nd-order error-diffusion noise shaping).
    ///
    /// Returns the number of compressed input bytes consumed (`10`, `12`, `14`,
    /// or `20`).
    pub fn decode_frame(
        &mut self,
        packet: &[u8],
        out: &mut [i8; STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME],
    ) -> Result<usize> {
        let (pkt_len, r4_idx) = self.decode_frame_internal(packet)?;

        // 4x linear upsampling + 2nd-order error-diffusion noise shaping -> 512 i8 samples
        let mut ip = self.ns_ip;
        let mut fp = self.ns_fp;
        let mut sl = self.prev_sample;
        let synth = &self.buf[r4_idx][..STANDARD_AUDIO_INTERNAL_SAMPLES];
        let (out_chunks, _) = out.as_chunks_mut::<4>();
        for (&sb, dst) in synth.iter().zip(out_chunks.iter_mut()) {
            let s0 = sl.wrapping_mul(3).wrapping_add(sb) >> 2;
            let s1 = sb.wrapping_add(sl) >> 1;
            let s2 = sb.wrapping_mul(3).wrapping_add(sl) >> 2;
            dst[0] = ns_step(s0, &mut ip, &mut fp);
            dst[1] = ns_step(s1, &mut ip, &mut fp);
            dst[2] = ns_step(s2, &mut ip, &mut fp);
            dst[3] = ns_step(sb, &mut ip, &mut fp);
            sl = sb;
        }
        self.ns_ip = ip;
        self.ns_fp = fp;
        self.prev_sample = sl;

        Ok(pkt_len)
    }

    /// Decode a contiguous slice of Standard Audio packets into native 16-bit
    /// PCM (`out`, 128 samples per packet) until either `packets` is exhausted
    /// or `out` cannot hold another 128-sample frame.
    ///
    /// Returns `(bytes_consumed, samples_written)`.
    pub fn decode_stream_i16_into(
        &mut self,
        packets: &[u8],
        out: &mut [i16],
    ) -> Result<(usize, usize)> {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let (out_frames, _) = out.as_chunks_mut::<STANDARD_AUDIO_INTERNAL_SAMPLES>();
        for frame_out in out_frames {
            if in_pos + 4 > packets.len() {
                break;
            }
            let w1 = read_u16_le(packets, in_pos + 2)?;
            let mode = ((w1 >> 12) & 3) as u8;
            let pkt_len = standard_audio_packet_size(mode);
            if in_pos + pkt_len > packets.len() {
                break;
            }
            let used = self.decode_frame_i16(&packets[in_pos..], frame_out)?;
            in_pos += used;
            out_pos += STANDARD_AUDIO_INTERNAL_SAMPLES;
        }
        Ok((in_pos, out_pos))
    }

    /// Decode up to `max_frames` Standard Audio packets into an owned `Vec<i16>`
    /// (128 native 16-bit samples per packet).
    #[cfg(feature = "alloc")]
    pub fn decode_stream_i16(
        &mut self,
        packets: &[u8],
        max_frames: usize,
    ) -> Result<alloc::vec::Vec<i16>> {
        let est_frames = max_frames.min(packets.len() / 10);
        let mut out = alloc::vec::Vec::with_capacity(est_frames * STANDARD_AUDIO_INTERNAL_SAMPLES);
        let mut in_pos = 0usize;
        let mut frames = 0usize;
        let mut frame = [0i16; STANDARD_AUDIO_INTERNAL_SAMPLES];
        while frames < max_frames && in_pos + 4 <= packets.len() {
            let w1 = read_u16_le(packets, in_pos + 2)?;
            let mode = ((w1 >> 12) & 3) as u8;
            let pkt_len = standard_audio_packet_size(mode);
            if in_pos + pkt_len > packets.len() {
                break;
            }
            let used = self.decode_frame_i16(&packets[in_pos..], &mut frame)?;
            out.extend_from_slice(&frame);
            in_pos += used;
            frames += 1;
        }
        Ok(out)
    }

    /// Decode a contiguous slice of Standard Audio packets into GBA 8-bit
    /// DirectSound PCM (`out`, 512 samples per packet) until either `packets`
    /// is exhausted or `out` cannot hold another 512-sample frame.
    ///
    /// Returns `(bytes_consumed, samples_written)`.
    pub fn decode_stream_into(&mut self, packets: &[u8], out: &mut [i8]) -> Result<(usize, usize)> {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let (out_frames, _) = out.as_chunks_mut::<STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME>();
        for frame_out in out_frames {
            if in_pos + 4 > packets.len() {
                break;
            }
            let w1 = read_u16_le(packets, in_pos + 2)?;
            let mode = ((w1 >> 12) & 3) as u8;
            let pkt_len = standard_audio_packet_size(mode);
            if in_pos + pkt_len > packets.len() {
                break;
            }
            let used = self.decode_frame(&packets[in_pos..], frame_out)?;
            in_pos += used;
            out_pos += STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME;
        }
        Ok((in_pos, out_pos))
    }

    /// Decode up to `max_frames` Standard Audio packets into an owned `Vec<i8>`
    /// (512 GBA 8-bit DirectSound samples per packet).
    #[cfg(feature = "alloc")]
    pub fn decode_stream(
        &mut self,
        packets: &[u8],
        max_frames: usize,
    ) -> Result<alloc::vec::Vec<i8>> {
        let est_frames = max_frames.min(packets.len() / 10);
        let mut out =
            alloc::vec::Vec::with_capacity(est_frames * STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME);
        let mut in_pos = 0usize;
        let mut frames = 0usize;
        let mut frame = [0i8; STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME];
        while frames < max_frames && in_pos + 4 <= packets.len() {
            let w1 = read_u16_le(packets, in_pos + 2)?;
            let mode = ((w1 >> 12) & 3) as u8;
            let pkt_len = standard_audio_packet_size(mode);
            if in_pos + pkt_len > packets.len() {
                break;
            }
            let used = self.decode_frame(&packets[in_pos..], &mut frame)?;
            out.extend_from_slice(&frame);
            in_pos += used;
            frames += 1;
        }
        Ok(out)
    }
}
