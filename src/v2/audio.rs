//! Byte-exact ActImagine FastAudio (Mobiclip GBA v2) audio decoder.
//!
//! ActImagine FastAudio is a fixed-point 8-pole all-pole LPC/CELP audio codec
//! used by the 64 MiB DreamWorks *Game Boy Advance Video* cartridges (`VXGB`
//! and `VX++` streams). Each compressed packet is 10, 12, 14, or 20 bytes and
//! decodes to 128 internal fixed-point samples, which are 4× linearly
//! upsampled and quantized through a 2nd-order error-diffusion noise shaper
//! into **512 signed 8-bit DirectSound PCM samples**.

use crate::error::{Error, Result};

/// Exact byte length of the FastAudio VQ codebook header (`0x0C34` bytes).
pub const FASTAUDIO_CODEBOOK_SIZE: usize = 0x0C34;

/// Number of signed 8-bit DirectSound PCM samples produced per FastAudio packet.
pub const FASTAUDIO_SAMPLES_PER_FRAME: usize = 512;

/// Packet byte sizes indexed by the 2-bit excitation `mode` field (`0..=3`).
pub const FASTAUDIO_MODE_PACKET_SIZES: [usize; 4] = [20, 14, 12, 10];

/// Return the compressed packet byte length for a 2-bit FastAudio `mode` (`0..=3`).
#[inline]
#[must_use]
pub const fn fastaudio_packet_size(mode: u8) -> usize {
    FASTAUDIO_MODE_PACKET_SIZES[(mode & 3) as usize]
}

fn read_u16_le(data: &[u8], off: usize) -> Result<u16> {
    let b = data.get(off..off + 2).ok_or(Error::UnexpectedEof)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_i16_le(data: &[u8], off: usize) -> Result<i16> {
    let b = data.get(off..off + 2).ok_or(Error::UnexpectedEof)?;
    Ok(i16::from_le_bytes([b[0], b[1]]))
}

fn read_i32_le(data: &[u8], off: usize) -> Result<i32> {
    let b = data.get(off..off + 4).ok_or(Error::UnexpectedEof)?;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Parsed 3,124-byte (`0x0C34`) ActImagine FastAudio VQ codebook header.
///
/// Stored at the beginning of the audio track in `VXGB` and `VX++` streams and
/// loaded into VRAM `0x06015300..0x06015F34` on hardware.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastAudioCodebook {
    /// Three 64-entry × 8-element `i16` reflection-coefficient VQ codebooks.
    pub cb: [[[i16; 8]; 64]; 3],
    /// Eight Q13 fixed-point gain multipliers (`gain = (mult * gain) >> 13`).
    pub gain_mult: [i16; 8],
    /// Initial Q15 reflection coefficients restored on every keyframe (`pitch == 127`).
    pub init_rc: [i32; 8],
    /// Initial excitation gain restored on every keyframe (`pitch == 127`).
    pub init_gain: i32,
}

impl FastAudioCodebook {
    /// Parse a 3,124-byte (`0x0C34`) FastAudio codebook header from `data`.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < FASTAUDIO_CODEBOOK_SIZE {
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

/// Streaming ActImagine FastAudio decoder.
///
/// Reproduces the ARM7TDMI decoder math bit-for-bit (0-tolerance verified
/// against unmodified retail GBA Video ARM7TDMI machine code).
#[derive(Debug, Clone)]
pub struct FastAudioDecoder {
    codebook: FastAudioCodebook,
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

impl FastAudioDecoder {
    /// Create a new decoder initialized with `codebook`.
    #[must_use]
    pub fn new(codebook: FastAudioCodebook) -> Self {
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
    pub const fn codebook(&self) -> &FastAudioCodebook {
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

    fn iir_filter(
        &mut self,
        ex_buf: usize,
        ex_off: usize,
        out_buf: usize,
        out_off: usize,
        count: usize,
        lpc: &[i32; 8],
    ) {
        for i in 0..count {
            let slot = i & 7;
            let mut acc = self.buf[ex_buf][ex_off + i].wrapping_shl(14);
            for (k, &tap) in lpc.iter().enumerate() {
                let hist = self.lpc_hist[slot.wrapping_sub(1 + k) & 7];
                acc = acc.wrapping_add(tap.wrapping_mul(hist));
            }
            let y = acc >> 14;
            self.lpc_hist[slot] = y;
            self.buf[out_buf][out_off + i] = y;
        }
    }

    /// Decode one compressed FastAudio packet from the start of `packet` into
    /// `out` (512 signed 8-bit DirectSound PCM samples).
    ///
    /// Returns the number of compressed input bytes consumed (`10`, `12`, `14`,
    /// or `20`).
    pub fn decode_frame(&mut self, packet: &[u8], out: &mut [i8; FASTAUDIO_SAMPLES_PER_FRAME]) -> Result<usize> {
        let w0 = read_u16_le(packet, 0)?;
        let w1 = read_u16_le(packet, 2)?;
        let pitch = (w0 >> 9) as usize;
        let gain_idx = ((w0 >> 6) & 7) as usize;
        let cb0 = (w0 & 0x3F) as usize;
        let phase = ((w1 >> 14) & 3) as usize;
        let mode = ((w1 >> 12) & 3) as u8;
        let cb1 = ((w1 >> 6) & 0x3F) as usize;
        let cb2 = (w1 & 0x3F) as usize;

        let pkt_len = fastaudio_packet_size(mode);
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
            // Shift previous excitation tail into current history head.
            for i in 0..128 {
                self.buf[r3][i] = self.buf[r4][128 + i];
            }
            if pitch == 0x7E {
                self.buf[r3][128..256].fill(0);
            } else {
                let src_off = 127 - pitch;
                // 7-sample linear fade-in: k / 16 for k = 1..=7
                self.buf[r3][128] = self.buf[r4][src_off] >> 4;
                for k in 2..=7usize {
                    let s = self.buf[r4][src_off + k - 1];
                    self.buf[r3][128 + k - 1] = s.wrapping_mul(k as i32) >> 4;
                }
                // 114 middle samples: x >> 1
                for i in 7..121usize {
                    self.buf[r3][128 + i] = self.buf[r4][src_off + i] >> 1;
                }
                // 7-sample linear fade-out: k / 16 for k = 7..=1
                for idx in 0..6usize {
                    let k = (7 - idx) as i32;
                    let s = self.buf[r4][src_off + 121 + idx];
                    self.buf[r3][128 + 121 + idx] = s.wrapping_mul(k) >> 4;
                }
                self.buf[r3][128 + 127] = self.buf[r4][src_off + 127] >> 4;
            }
            (r3, r4)
        };

        // Update excitation gain (Q13)
        self.gain = (self.codebook.gain_mult[gain_idx] as i32).wrapping_mul(self.gain) >> 13;

        // Add sparse pulse excitation
        let mut pos = 4usize;
        if mode == 0 {
            // 3-bit pulses, stride 3 samples (42 pulses across 8 words + 2 LSB-packed pulses)
            let step = self.gain.wrapping_shl(1);
            let base_d = self
                .gain
                .wrapping_neg()
                .wrapping_sub(step.wrapping_shl(1))
                .wrapping_sub(step);
            let mut idx = 128 + phase;
            let mut extra = 0u32;
            for _ in 0..8 {
                let pw = read_u16_le(packet, pos)? as u32;
                pos += 2;
                for shift in [13u32, 10, 7, 4, 1] {
                    let code = ((pw >> shift) & 7) as i32;
                    let delta = step.wrapping_mul(code).wrapping_add(base_d);
                    self.buf[r3_idx][idx] = self.buf[r3_idx][idx].wrapping_add(delta);
                    idx += 3;
                }
                extra = ((extra << 1) | (pw & 1)) & 0xFF;
            }
            for shift in [5u32, 2] {
                let code = ((extra >> shift) & 7) as i32;
                let delta = step.wrapping_mul(code).wrapping_add(base_d);
                self.buf[r3_idx][idx] = self.buf[r3_idx][idx].wrapping_add(delta);
                idx += 3;
            }
        } else {
            // 2-bit pulses: mode 1 -> (5 words, stride 3), mode 2 -> (4 words, stride 4), mode 3 -> (3 words, stride 5)
            let (nwords, stride) = match mode {
                1 => (5usize, 3usize),
                2 => (4usize, 4usize),
                _ => (3usize, 5usize),
            };
            let step = self.gain.wrapping_shl(1);
            let base_d = self.gain.wrapping_neg().wrapping_sub(step);
            let mut idx = 128 + phase;
            for _ in 0..nwords {
                let pw = read_u16_le(packet, pos)? as u32;
                pos += 2;
                let mut shift = 14i32;
                while shift >= 0 {
                    let code = ((pw >> (shift as u32)) & 3) as i32;
                    let delta = step.wrapping_mul(code).wrapping_add(base_d);
                    self.buf[r3_idx][idx] = self.buf[r3_idx][idx].wrapping_add(delta);
                    idx += stride;
                    shift -= 2;
                }
            }
        }

        // 8-pole all-pole LPC synthesis (direct on keyframe, 4-subframe interpolated on P-frame)
        if pitch == 0x7F {
            let lpc = self.rc_to_lpc(self.codebook.init_rc, cb0, cb1, cb2);
            self.lpc_prev[1] = lpc;
            self.iir_filter(r3_idx, 128, r4_idx, 0, 128, &lpc);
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
            self.iir_filter(r3_idx, 128, r4_idx, 0, 32, &lpc_q1);
            self.iir_filter(r3_idx, 160, r4_idx, 32, 32, &lpc_mid);
            self.iir_filter(r3_idx, 192, r4_idx, 64, 32, &lpc_q3);
            self.iir_filter(r3_idx, 224, r4_idx, 96, 32, &lpc_cur);
        }

        self.buf_idx ^= 1;

        // 4x linear upsampling + 2nd-order error-diffusion noise shaping -> 512 i8 samples
        let mut ip = self.ns_ip;
        let mut fp = self.ns_fp;
        let mut sl = self.prev_sample;
        let mut o = 0usize;
        for i in 0..128 {
            let sb = self.buf[r4_idx][i];
            let s0 = sl.wrapping_mul(3).wrapping_add(sb) >> 2;
            let s1 = sb.wrapping_add(sl) >> 1;
            let s2 = sb.wrapping_mul(3).wrapping_add(sl) >> 2;
            let s3 = sb;
            for x in [s0, s1, s2, s3] {
                let q = (x.wrapping_add(0x80).wrapping_sub(fp) >> 8).clamp(-128, 127);
                fp = ip;
                ip = q.wrapping_shl(8).wrapping_sub(x);
                fp = fp.wrapping_add(ip.wrapping_shl(1));
                fp = fp.wrapping_sub(fp >> 4);
                out[o] = q as i8;
                o += 1;
            }
            sl = sb;
        }
        self.ns_ip = ip;
        self.ns_fp = fp;
        self.prev_sample = sl;

        Ok(pkt_len)
    }

    /// Decode a contiguous slice of FastAudio packets into `out` until either
    /// `packets` is exhausted or `out` cannot hold another 512-sample frame.
    ///
    /// Returns `(bytes_consumed, samples_written)`.
    pub fn decode_stream_into(&mut self, packets: &[u8], out: &mut [i8]) -> Result<(usize, usize)> {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut frame = [0i8; FASTAUDIO_SAMPLES_PER_FRAME];
        while in_pos + 4 <= packets.len() && out_pos + FASTAUDIO_SAMPLES_PER_FRAME <= out.len() {
            let w1 = read_u16_le(packets, in_pos + 2)?;
            let mode = ((w1 >> 12) & 3) as u8;
            let pkt_len = fastaudio_packet_size(mode);
            if in_pos + pkt_len > packets.len() {
                break;
            }
            let used = self.decode_frame(&packets[in_pos..], &mut frame)?;
            out[out_pos..out_pos + FASTAUDIO_SAMPLES_PER_FRAME].copy_from_slice(&frame);
            in_pos += used;
            out_pos += FASTAUDIO_SAMPLES_PER_FRAME;
        }
        Ok((in_pos, out_pos))
    }

    /// Decode up to `max_frames` FastAudio packets into an owned `Vec<i8>`.
    #[cfg(feature = "alloc")]
    pub fn decode_stream(
        &mut self,
        packets: &[u8],
        max_frames: usize,
    ) -> Result<alloc::vec::Vec<i8>> {
        let mut out = alloc::vec::Vec::new();
        let mut in_pos = 0usize;
        let mut frames = 0usize;
        let mut frame = [0i8; FASTAUDIO_SAMPLES_PER_FRAME];
        while frames < max_frames && in_pos + 4 <= packets.len() {
            let w1 = read_u16_le(packets, in_pos + 2)?;
            let mode = ((w1 >> 12) & 3) as u8;
            let pkt_len = fastaudio_packet_size(mode);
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
