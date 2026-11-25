//! Nintendo DS FastAudio (`__FaCodec`, codec 2).
//!
//! FastAudio produces **256 signed 16-bit samples per packet** per track.
//!
//! ## FastAudio (`__FaCodec`)
//! FastAudio is a fixed-rate, codebook-less CELP codec. It is distinct from the codebook
//! Standard codec (`__SxCodec`, codec 1), which older versions of this crate called
//! "FastAudio". Each 40-byte packet holds ten little-endian `u32` words, each made of two
//! `u16` halves (low half first):
//!
//! - word 0: eight scalar-quantised reflection coefficients (6/6/5/5/4/–/3/3 bits; the
//!   sixth coefficient's 4-bit index is spread over bit 0 of words 3, 5, 7 and 9);
//! - word 1: per 64-sample subframe, a 6-bit gain index and a 2-bit pulse phase;
//! - words 2..9: four subframes of 21 3-bit pulses. Each pulse is placed every 3 samples
//!   from the phase, and scaled by a gain-row level.
//!
//! Synthesis runs an 8-stage Q15 lattice filter over all 256 excitation samples, using the
//! packet's reflection coefficients (no interpolation). A first-order de-emphasis
//! (`0x6E14` / 2^15) follows, and the output is `2 * y` saturated to `i16`. The lattice
//! and de-emphasis memories carry over from packet to packet; there is no in-band reset.

use crate::error::{Error, Result};

/// DS audio codec id from a `MODS` header (`u16` at offset `0x18`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AudioCodec {
    /// Standard (`__SxCodec`): codebook LPC, 10/12/14/20-byte packets, 128 samples.
    Standard,
    /// FastAudio (`__FaCodec`): 40-byte packets, 256 samples, no codebook.
    FastAudio,
    /// IMA-ADPCM: 128-byte packets (plus a 4-byte header on key frames), 256 samples.
    ImaAdpcm,
    /// Raw signed 16-bit PCM: 512-byte packets, 256 samples.
    Pcm,
}

impl AudioCodec {
    /// Map a header codec id (`1..=4`) to a codec.
    pub const fn from_id(id: u16) -> Result<Self> {
        match id {
            1 => Ok(Self::Standard),
            2 => Ok(Self::FastAudio),
            3 => Ok(Self::ImaAdpcm),
            4 => Ok(Self::Pcm),
            _ => Err(Error::InvalidCodec(id as u32)),
        }
    }

    /// The header codec id.
    #[must_use]
    pub const fn id(self) -> u16 {
        match self {
            Self::Standard => 1,
            Self::FastAudio => 2,
            Self::ImaAdpcm => 3,
            Self::Pcm => 4,
        }
    }

    /// Samples one packet decodes to, per track.
    #[must_use]
    pub const fn samples_per_packet(self) -> usize {
        match self {
            Self::Standard => crate::v2::STANDARD_AUDIO_INTERNAL_SAMPLES,
            _ => DS_SAMPLES_PER_PACKET,
        }
    }
}

/// Samples per packet for FastAudio (and the DS IMA-ADPCM and PCM codecs).
pub const DS_SAMPLES_PER_PACKET: usize = 256;
/// FastAudio packet size in bytes (fixed).
pub const FAST_AUDIO_PACKET_SIZE: usize = 40;

// ------------------------------------------------------------------------------------------
// FastAudio tables (Q15 reflection-coefficient quantiser levels and per-gain pulse levels).
/// Q15 levels for reflection coefficients 0 and 1 (6-bit index).
const K0_K1: [i16; 64] = [
    -32665, -32460, -32256, -32051, -31846, -31641, -31436, -31232, -30719, -29901, -29081, -28261,
    -27443, -26623, -25805, -24985, -24165, -23347, -22527, -21300, -19660, -18024, -16384, -14744,
    -13108, -11468, -9832, -8192, -6552, -4916, -3276, -1640, 0, 1640, 3276, 4916, 6552, 8192,
    9832, 11468, 13108, 14744, 16384, 18024, 19660, 21300, 22527, 23347, 24167, 24985, 25805,
    26623, 27443, 28261, 29081, 29901, 30719, 31232, 31436, 31641, 31846, 32051, 32256, 32460,
];
/// Q15 levels for reflection coefficient 2 (5-bit index).
const K2: [i16; 32] = [
    -27443, -26623, -25805, -24985, -24165, -23347, -22527, -21300, -19660, -18024, -16384, -14744,
    -13108, -11468, -9832, -8192, -6552, -4916, -3276, -1640, 0, 1640, 3276, 4916, 6552, 8192,
    9832, 11468, 13108, 14744, 16384, 18024,
];
/// Q15 levels for reflection coefficient 3 (5-bit index).
const K3: [i16; 32] = [
    -18024, -16384, -14744, -13108, -11468, -9832, -8192, -6552, -4916, -3276, -1640, 0, 1640,
    3276, 4916, 6552, 8192, 9832, 11468, 13108, 14744, 16384, 18024, 19660, 21300, 22527, 23347,
    24167, 24985, 25805, 26623, 27443,
];
/// Q15 levels for reflection coefficient 4 (4-bit index).
const K4: [i16; 16] = [
    -19664, -17260, -14860, -12456, -10052, -7648, -5248, -2844, -440, 1960, 4364, 6768, 9172,
    11572, 13976, 16380,
];
/// Q15 levels for reflection coefficient 5 (4-bit index from bit 0 of words 3, 5, 7, 9).
const K5: [i16; 16] = [
    -9832, -7644, -5460, -3276, -1092, 1092, 3276, 5460, 7644, 9832, 12016, 14200, 16384, 18568,
    20752, 22527,
];
/// Q15 levels for reflection coefficient 6 (3-bit index).
const K6: [i16; 8] = [-13108, -9176, -5244, -1312, 2620, 6552, 10484, 14412];
/// Q15 levels for reflection coefficient 7 (3-bit index).
const K7: [i16; 8] = [-6556, -2844, 872, 4584, 8296, 12012, 15724, 19436];
/// Excitation pulse amplitudes: row = 6-bit subframe gain index, column = 3-bit pulse code.
const PULSE_LEVELS: [[i16; 8]; 64] = [
    [-28, -20, -12, -4, 4, 12, 20, 28],
    [-56, -40, -24, -8, 8, 24, 40, 56],
    [-84, -60, -36, -12, 12, 36, 60, 84],
    [-112, -80, -48, -16, 16, 48, 80, 112],
    [-140, -100, -60, -20, 20, 60, 100, 140],
    [-168, -120, -72, -24, 24, 72, 120, 168],
    [-196, -140, -84, -28, 28, 84, 140, 196],
    [-224, -160, -96, -32, 32, 96, 160, 224],
    [-252, -180, -108, -36, 36, 108, 180, 252],
    [-280, -200, -120, -40, 40, 120, 200, 280],
    [-308, -220, -132, -44, 44, 132, 220, 308],
    [-336, -240, -144, -48, 48, 144, 240, 336],
    [-364, -260, -156, -52, 52, 156, 260, 364],
    [-392, -280, -168, -56, 56, 168, 280, 392],
    [-420, -300, -180, -60, 60, 180, 300, 420],
    [-448, -320, -192, -64, 64, 192, 320, 448],
    [-504, -360, -216, -72, 72, 216, 360, 504],
    [-560, -400, -240, -80, 80, 240, 400, 560],
    [-616, -440, -264, -88, 88, 264, 440, 616],
    [-672, -480, -288, -96, 96, 288, 480, 672],
    [-728, -520, -312, -104, 104, 312, 520, 728],
    [-784, -560, -336, -112, 112, 336, 560, 784],
    [-840, -600, -360, -120, 120, 360, 600, 840],
    [-896, -640, -384, -128, 128, 384, 640, 896],
    [-1008, -720, -432, -144, 144, 432, 720, 1008],
    [-1120, -800, -480, -160, 160, 480, 800, 1120],
    [-1232, -880, -528, -176, 176, 528, 880, 1232],
    [-1344, -960, -576, -192, 192, 576, 960, 1344],
    [-1456, -1040, -624, -208, 208, 624, 1040, 1456],
    [-1568, -1120, -672, -224, 224, 672, 1120, 1568],
    [-1680, -1200, -720, -240, 240, 720, 1200, 1680],
    [-1792, -1280, -768, -256, 256, 768, 1280, 1792],
    [-2016, -1440, -864, -288, 288, 864, 1440, 2016],
    [-2240, -1600, -960, -320, 320, 960, 1600, 2240],
    [-2464, -1760, -1056, -352, 352, 1056, 1760, 2464],
    [-2688, -1920, -1152, -384, 384, 1152, 1920, 2688],
    [-2912, -2080, -1248, -416, 416, 1248, 2080, 2912],
    [-3136, -2240, -1344, -448, 448, 1344, 2240, 3136],
    [-3360, -2400, -1440, -480, 480, 1440, 2400, 3360],
    [-3584, -2560, -1536, -512, 512, 1536, 2560, 3584],
    [-4032, -2880, -1728, -576, 576, 1728, 2880, 4032],
    [-4480, -3200, -1920, -640, 640, 1920, 3200, 4480],
    [-4928, -3520, -2112, -704, 704, 2112, 3520, 4928],
    [-5376, -3840, -2304, -768, 768, 2304, 3840, 5376],
    [-5824, -4160, -2496, -832, 832, 2496, 4160, 5824],
    [-6272, -4480, -2688, -896, 896, 2688, 4480, 6272],
    [-6720, -4800, -2880, -960, 960, 2880, 4800, 6720],
    [-7168, -5120, -3072, -1024, 1024, 3072, 5120, 7168],
    [-8063, -5759, -3456, -1152, 1152, 3456, 5760, 8064],
    [-8959, -6399, -3840, -1280, 1280, 3840, 6400, 8960],
    [-9855, -7039, -4224, -1408, 1408, 4224, 7040, 9856],
    [-10751, -7679, -4608, -1536, 1536, 4608, 7680, 10752],
    [-11647, -8319, -4992, -1664, 1664, 4992, 8320, 11648],
    [-12543, -8959, -5376, -1792, 1792, 5376, 8960, 12544],
    [-13439, -9599, -5760, -1920, 1920, 5760, 9600, 13440],
    [-14335, -10239, -6144, -2048, 2048, 6144, 10240, 14336],
    [-16127, -11519, -6912, -2304, 2304, 6912, 11519, 16127],
    [-17919, -12799, -7680, -2560, 2560, 7680, 12799, 17919],
    [-19711, -14079, -8448, -2816, 2816, 8448, 14079, 19711],
    [-21503, -15359, -9216, -3072, 3072, 9216, 15359, 21503],
    [-23295, -16639, -9984, -3328, 3328, 9984, 16639, 23295],
    [-25087, -17919, -10752, -3584, 3584, 10752, 17919, 25087],
    [-26879, -19199, -11520, -3840, 3840, 11520, 19199, 26879],
    [-28671, -20479, -12288, -4096, 4096, 12288, 20479, 28671],
];

const FA_DEEMPHASIS: i32 = 0x6E14;
const FA_ROUND: i32 = 0x4000;

#[inline(always)]
fn q15(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b).wrapping_add(FA_ROUND) >> 15
}

#[inline(always)]
fn fa_word(p: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]])
}

/// Streaming DS FastAudio (`__FaCodec`, codec 2) decoder for one track.
///
/// The decoder keeps the lattice filter and de-emphasis memories between packets. Use one
/// decoder per track, start it from zero (as the retail player does when it opens a
/// movie), and feed it every packet in order.
#[derive(Debug, Clone, Default)]
pub struct FastAudioDecoder {
    lattice: [i32; 8],
    deemphasis: i32,
}

impl FastAudioDecoder {
    /// A decoder with all filter memories zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lattice: [0; 8],
            deemphasis: 0,
        }
    }

    /// Clear the filter memories (the state of a freshly opened movie).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decode one 40-byte packet from the start of `packet` into 256 samples.
    ///
    /// Returns the number of bytes consumed (always [`FAST_AUDIO_PACKET_SIZE`]).
    pub fn decode_packet(
        &mut self,
        packet: &[u8],
        out: &mut [i16; DS_SAMPLES_PER_PACKET],
    ) -> Result<usize> {
        let p = packet
            .get(..FAST_AUDIO_PACKET_SIZE)
            .ok_or(Error::UnexpectedEof)?;
        let w: [u32; 10] = core::array::from_fn(|i| fa_word(p, i));
        let a = w[0];
        let k5 = ((w[3] & 1) << 3) | ((w[5] & 1) << 2) | ((w[7] & 1) << 1) | (w[9] & 1);
        let k: [i32; 8] = [
            K0_K1[(a >> 26) as usize] as i32,
            K0_K1[((a >> 20) & 63) as usize] as i32,
            K2[((a >> 15) & 31) as usize] as i32,
            K3[((a >> 10) & 31) as usize] as i32,
            K4[((a >> 6) & 15) as usize] as i32,
            K5[k5 as usize] as i32,
            K6[((a >> 3) & 7) as usize] as i32,
            K7[(a & 7) as usize] as i32,
        ];

        // Excitation: per 64-sample subframe, `phase` zeros, then 21 pulses 3 samples apart.
        let mut exc = [0i32; DS_SAMPLES_PER_PACKET];
        let b = w[1];
        for sf in 0..4 {
            let gain = ((b >> (8 + 6 * sf)) & 63) as usize;
            let phase = ((b >> (2 * sf)) & 3) as usize;
            let levels = &PULSE_LEVELS[gain];
            let (hi, lo) = (w[2 + 2 * sf], w[3 + 2 * sf]);
            let base = sf * 64 + phase;
            for j in 0..10 {
                let sh = 29 - 3 * j;
                exc[base + 3 * j] = levels[((hi >> sh) & 7) as usize] as i32;
                exc[base + 3 * (10 + j)] = levels[((lo >> sh) & 7) as usize] as i32;
            }
            let last = (((hi & 3) << 1) | ((lo >> 1) & 1)) as usize;
            exc[base + 60] = levels[last] as i32;
        }

        let mut m = self.lattice;
        let mut de = self.deemphasis;
        for (&e, dst) in exc.iter().zip(out.iter_mut()) {
            let mut x = e;
            for i in (0..8).rev() {
                x = x.wrapping_sub(q15(k[i], m[i]));
                if i < 7 {
                    m[i + 1] = m[i].wrapping_add(q15(k[i], x));
                }
            }
            m[0] = x;
            de = x.wrapping_add(q15(de, FA_DEEMPHASIS));
            *dst = de.wrapping_add(de).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        self.lattice = m;
        self.deemphasis = de;
        Ok(FAST_AUDIO_PACKET_SIZE)
    }

    /// Decode every whole 40-byte packet in `packets` (one track's packets, concatenated)
    /// into an owned sample vector.
    #[cfg(feature = "alloc")]
    pub fn decode_stream(&mut self, packets: &[u8]) -> alloc::vec::Vec<i16> {
        let mut out = alloc::vec::Vec::with_capacity(
            packets.len() / FAST_AUDIO_PACKET_SIZE * DS_SAMPLES_PER_PACKET,
        );
        let mut frame = [0i16; DS_SAMPLES_PER_PACKET];
        for p in packets.as_chunks::<FAST_AUDIO_PACKET_SIZE>().0 {
            if self.decode_packet(p, &mut frame).is_ok() {
                out.extend_from_slice(&frame);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_ids_round_trip() {
        for id in 1..=4 {
            assert_eq!(AudioCodec::from_id(id).unwrap().id(), id);
        }
        assert!(AudioCodec::from_id(0).is_err());
        assert_eq!(AudioCodec::Standard.samples_per_packet(), 128);
        assert_eq!(AudioCodec::FastAudio.samples_per_packet(), 256);
    }

    #[test]
    fn fastaudio_packet_size_is_fixed() {
        let mut d = FastAudioDecoder::new();
        let mut out = [0i16; DS_SAMPLES_PER_PACKET];
        assert_eq!(d.decode_packet(&[0u8; 40], &mut out).unwrap(), 40);
        assert!(d.decode_packet(&[0u8; 39], &mut out).is_err());
    }
}
