//! Byte-exact ActImagine Mobiclip GBA v1 audio decoding.
//!
//! `codec_id == 2` is a 2-bit IMA-style ADPCM: each channel payload starts
//! with a 4-byte state header (`pred: i16`, `step_idx: u16`), followed by
//! little-endian `u32` words holding 16 two-bit codes, LSB-first. The
//! predictor accumulates a wrapping `i16` delta with **no clamping**, and
//! output is the DirectSound FIFO byte `(pred >> 8) as i8`.

use crate::error::{Error, Result};

/// Standard 89-entry IMA ADPCM step table.
pub const IMA_STEP_TABLE: [u16; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22358, 24633, 27086, 29794, 32767,
];

const fn build_delta_table() -> [[i16; 4]; 89] {
    let mut table = [[0i16; 4]; 89];
    let mut i = 0usize;
    while i < 89 {
        let step = IMA_STEP_TABLE[i] as i32;
        let half = step / 2;
        // `as i16` reproduces the ARM `strh`/`ldrsh` 16-bit truncation,
        // which wraps for step indices >= 84.
        table[i][0] = half as i16;
        table[i][1] = (step + half) as i16;
        table[i][2] = (-half) as i16;
        table[i][3] = (-(step + half)) as i16;
        i += 1;
    }
    table
}

/// Wrapping `89 x 4` delta table exactly as built by the ARM SDK at
/// stream open (`DELTA[step_idx][code]`).
pub const DELTA_TABLE: [[i16; 4]; 89] = build_delta_table();

/// Convert a DirectSound `i8` sample to 16-bit WAV scaling (`sample << 8`).
#[inline]
#[must_use]
pub const fn i8_to_i16_wav(sample: i8) -> i16 {
    (sample as i16) << 8
}

/// Streaming state of one 2-bit ADPCM channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioDecoderState {
    /// Signed predictor (never clamped, matching ARM behaviour).
    pub pred: i32,
    /// Step table index, clamped to `0..=88` after every code.
    pub step_idx: u8,
}

impl AudioDecoderState {
    /// Create a state from an explicit predictor and step index (clamped to `0..=88`).
    #[must_use]
    pub const fn new(pred: i32, step_idx: u8) -> Self {
        Self {
            pred,
            step_idx: if step_idx > 88 { 88 } else { step_idx },
        }
    }

    /// Parse the 4-byte channel state header at the start of a payload.
    pub fn from_header(payload: &[u8]) -> Result<Self> {
        if payload.len() < 4 {
            return Err(Error::UnexpectedEof);
        }
        let pred = i16::from_le_bytes([payload[0], payload[1]]) as i32;
        let step_idx = u16::from_le_bytes([payload[2], payload[3]]);
        if step_idx > 88 {
            return Err(Error::CorruptedData("adpcm step index"));
        }
        Ok(Self {
            pred,
            step_idx: step_idx as u8,
        })
    }

    /// Decode one sample for two-bit `code`, returning the FIFO byte.
    #[inline]
    pub fn decode_sample(&mut self, code: u32) -> i8 {
        let code = (code & 3) as usize;
        let idx = (self.step_idx as usize).min(88);
        let delta = DELTA_TABLE[idx][code] as i32;
        self.pred = self.pred.wrapping_add(delta);
        let out = (self.pred >> 8) as i8;
        self.step_idx = if code & 1 != 0 {
            (idx + 1).min(88) as u8
        } else {
            idx.saturating_sub(1) as u8
        };
        out
    }

    /// Decode one 32-bit word into exactly 16 samples (LSB-first codes).
    #[inline]
    pub fn decode_word(&mut self, word: u32, out: &mut [i8; 16]) {
        let mut pred = self.pred;
        let mut step_idx = (self.step_idx as usize).min(88);
        let mut w = word;
        for sample in out.iter_mut() {
            let code = (w & 3) as usize;
            w >>= 2;
            let delta = DELTA_TABLE[step_idx][code] as i32;
            pred = pred.wrapping_add(delta);
            *sample = (pred >> 8) as i8;
            step_idx = if code & 1 != 0 {
                (step_idx + 1).min(88)
            } else {
                step_idx.saturating_sub(1)
            };
        }
        self.pred = pred;
        self.step_idx = step_idx as u8;
    }

    /// Decode `num_pcm16_bytes / 32` words from `payload[4..]` into `out`.
    ///
    /// `out` must hold `num_pcm16_bytes / 2` samples. Returns the number
    /// of samples written.
    pub fn decode_payload(
        &mut self,
        payload: &[u8],
        num_pcm16_bytes: u32,
        out: &mut [i8],
    ) -> Result<usize> {
        let words = (num_pcm16_bytes / 32) as usize;
        let needed = words * 16;
        let Some(payload_end) = words.checked_mul(4).and_then(|n| n.checked_add(4)) else {
            return Err(Error::UnexpectedEof);
        };
        if out.len() < needed || payload.len() < payload_end {
            return Err(Error::UnexpectedEof);
        }
        let mut pred = self.pred;
        let mut step_idx = (self.step_idx as usize).min(88);
        let (out_chunks, _) = out[..needed].as_chunks_mut::<16>();
        let (word_chunks, _) = payload[4..payload_end].as_chunks::<4>();
        for (wb, dst) in word_chunks.iter().zip(out_chunks.iter_mut()) {
            let mut w = u32::from_le_bytes(*wb);
            for sample in dst.iter_mut() {
                let code = (w & 3) as usize;
                w >>= 2;
                let delta = DELTA_TABLE[step_idx][code] as i32;
                pred = pred.wrapping_add(delta);
                *sample = (pred >> 8) as i8;
                step_idx = if code & 1 != 0 {
                    (step_idx + 1).min(88)
                } else {
                    step_idx.saturating_sub(1)
                };
            }
        }
        self.pred = pred;
        self.step_idx = step_idx as u8;
        Ok(needed)
    }
}

/// Decode one complete ADPCM channel payload into `out`.
///
/// Returns the number of samples written (`num_pcm16_bytes / 2`).
pub fn decode_adpcm2_channel(
    payload: &[u8],
    num_pcm16_bytes: u32,
    out: &mut [i8],
) -> Result<usize> {
    let mut state = AudioDecoderState::from_header(payload)?;
    state.decode_payload(payload, num_pcm16_bytes, out)
}

/// Decode `codec_id == 0` raw PCM16 into DirectSound `i8` bytes
/// (`(sample >> 8) as i8` per little-endian `i16`).
pub fn decode_pcm16_to_i8(payload: &[u8], num_pcm16_bytes: u32, out: &mut [i8]) -> Result<usize> {
    let count = (num_pcm16_bytes / 2) as usize;
    let Some(byte_len) = count.checked_mul(2) else {
        return Err(Error::UnexpectedEof);
    };
    if out.len() < count || payload.len() < byte_len {
        return Err(Error::UnexpectedEof);
    }
    let (pairs, _) = payload[..byte_len].as_chunks::<2>();
    for (dst, &pair) in out[..count].iter_mut().zip(pairs.iter()) {
        *dst = (i16::from_le_bytes(pair) >> 8) as i8;
    }
    Ok(count)
}

/// Frame-level audio decoder holding per-channel streaming state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioDecoder {
    /// Channel count from the stream header (1 or 2).
    pub channels: u32,
    /// Codec id from the stream header (0 or 2 in practice).
    pub codec_id: u32,
}

impl AudioDecoder {
    /// Create a decoder for a stream with the given channel/codec pair.
    #[must_use]
    pub const fn new(channels: u32, codec_id: u32) -> Self {
        Self { channels, codec_id }
    }

    /// Decode one audio frame (4-byte `num_pcm16_bytes` header plus
    /// payload) into interleaved DirectSound `i8` samples in `out`.
    ///
    /// Returns the number of samples written. Each channel payload
    /// re-initialises its predictor from its own 4-byte state header,
    /// exactly as the ARM decoder does per frame.
    pub fn decode_frame(&self, frame: &[u8], out: &mut [i8]) -> Result<usize> {
        if frame.len() < 4 {
            return Err(Error::UnexpectedEof);
        }
        let num_pcm16_bytes = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
        let payload = &frame[4..];
        match (self.channels, self.codec_id) {
            (1, 2) => decode_adpcm2_channel(payload, num_pcm16_bytes, out),
            (1, 0) => decode_pcm16_to_i8(payload, num_pcm16_bytes, out),
            (2, 2) => {
                let half_bytes = num_pcm16_bytes >> 1;
                let half_payload = payload.len() / 2;
                decode_stereo_adpcm(payload, half_payload, half_bytes, out)
            }
            (2, 0) => {
                // Interleaved PCM16 frames are stored per channel in v1.
                let half_bytes = num_pcm16_bytes >> 1;
                let half_payload = payload.len() / 2;
                let per_channel = (half_bytes / 2) as usize;
                let Some(chan_bytes) = per_channel.checked_mul(2) else {
                    return Err(Error::UnexpectedEof);
                };
                if out.len() < chan_bytes || half_payload < chan_bytes {
                    return Err(Error::UnexpectedEof);
                }
                let (l_pairs, _) = payload[..chan_bytes].as_chunks::<2>();
                let (r_pairs, _) =
                    payload[half_payload..half_payload + chan_bytes].as_chunks::<2>();
                let (out_pairs, _) = out[..chan_bytes].as_chunks_mut::<2>();
                for ((dst, &lp), &rp) in out_pairs.iter_mut().zip(l_pairs).zip(r_pairs) {
                    dst[0] = (i16::from_le_bytes(lp) >> 8) as i8;
                    dst[1] = (i16::from_le_bytes(rp) >> 8) as i8;
                }
                Ok(chan_bytes)
            }
            (_, 1) => Ok(0),
            _ => Err(Error::InvalidCodec(self.codec_id)),
        }
    }
}

fn decode_stereo_adpcm(
    payload: &[u8],
    half_payload: usize,
    half_bytes: u32,
    out: &mut [i8],
) -> Result<usize> {
    let lwords = (half_bytes / 32) as usize;
    let Some(chan_end) = lwords.checked_mul(4).and_then(|n| n.checked_add(4)) else {
        return Err(Error::UnexpectedEof);
    };
    let Some(total_samples) = lwords.checked_mul(32) else {
        return Err(Error::UnexpectedEof);
    };
    if half_payload < chan_end || payload.len() < half_payload * 2 || out.len() < total_samples {
        return Err(Error::UnexpectedEof);
    }
    let mut left = AudioDecoderState::from_header(&payload[..half_payload])?;
    let mut right = AudioDecoderState::from_header(&payload[half_payload..])?;
    let mut lchunk = [0i8; 16];
    let mut rchunk = [0i8; 16];
    let (l_words, _) = payload[4..chan_end].as_chunks::<4>();
    let (r_words, _) = payload[half_payload + 4..half_payload + chan_end].as_chunks::<4>();
    let (out_blocks, _) = out[..total_samples].as_chunks_mut::<32>();
    for ((dst, &lw), &rw) in out_blocks.iter_mut().zip(l_words).zip(r_words) {
        left.decode_word(u32::from_le_bytes(lw), &mut lchunk);
        right.decode_word(u32::from_le_bytes(rw), &mut rchunk);
        let (dst_pairs, _) = dst.as_chunks_mut::<2>();
        for ((pair, &l), &r) in dst_pairs.iter_mut().zip(&lchunk).zip(&rchunk) {
            pair[0] = l;
            pair[1] = r;
        }
    }
    Ok(total_samples)
}

/// Decode one ADPCM channel into an owned vector.
#[cfg(feature = "alloc")]
pub fn decode_adpcm2_channel_vec(
    payload: &[u8],
    num_pcm16_bytes: u32,
) -> Result<alloc::vec::Vec<i8>> {
    // Validate the payload before sizing the output from the header-supplied length.
    let words = (num_pcm16_bytes / 32) as usize;
    if words
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .is_none_or(|n| payload.len() < n)
    {
        return Err(Error::UnexpectedEof);
    }
    let mut out = alloc::vec![0i8; (num_pcm16_bytes / 2) as usize];
    let n = decode_adpcm2_channel(payload, num_pcm16_bytes, &mut out)?;
    out.truncate(n);
    Ok(out)
}
