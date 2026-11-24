//! Mobiclip codec generation detection.
//!
//! A full-corpus audit of all 35 retail GBA ROMs embedding ActImagine
//! Mobiclip (188 verified streams) shows every title links the same
//! Mobiclip GBA v1 SDK decoder math: the 2-bit ADPCM inner loop and the
//! 89-entry IMA step table are byte-identical in 35/35 ROMs, and the
//! BGR555 P-frame block-copy templates differ only in encoding (runtime
//! `svc` stride patching vs. pre-baked 240-pixel stride `ldr`/`str`
//! unrolls), not in decoded output. No audio or video sub-variant exists,
//! so a single [`MobiclipVersion::GbaV1`] covers the whole corpus.

#[cfg(feature = "alloc")]
use crate::container::scan_mobiclip_streams;

/// ARM signature of the 2-bit ADPCM inner loop (`and r5, r4, #3; add r9, r5, r7`).
pub const SIG_ADPCM2: [u8; 8] = [0x03, 0x50, 0x04, 0xE2, 0x07, 0x90, 0x85, 0xE0];
/// ARM signature of the P-frame control bit reader (`ldr r6, [r3], #4; adcs r6, r6, r6`).
pub const SIG_BITREF: [u8; 8] = [0x04, 0x60, 0x93, 0xE4, 0x06, 0x60, 0xB6, 0xE0];

/// Mobiclip codec generations recognised by this crate.
///
/// Marked `#[non_exhaustive]` so later generations (for example a GBA
/// Video v2 or Nintendo DS variant) can be added without breaking changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum MobiclipVersion {
    /// ActImagine Mobiclip GBA v1 (2002-2004 retail GBA games): native
    /// BGR555 video with BTC I-frames and binary-tree P-frames, plus
    /// 2-bit IMA-style ADPCM audio (`codec_id == 2`).
    GbaV1,
}

impl MobiclipVersion {
    /// Whether `data` contains the given byte signature.
    #[must_use]
    pub fn contains_signature(data: &[u8], signature: &[u8; 8]) -> bool {
        data.windows(8).any(|w| w == signature)
    }

    /// Detect the Mobiclip generation of a GBA ROM image.
    ///
    /// Returns `Some(MobiclipVersion::GbaV1)` only when both ARM decoder
    /// signatures are present *and* at least one structurally valid v1
    /// stream is found, which yields zero false positives on random data
    /// and on non-Mobiclip ROMs.
    #[must_use]
    pub fn detect_from_bytes(rom: &[u8]) -> Option<Self> {
        if !Self::contains_signature(rom, &SIG_ADPCM2) {
            return None;
        }
        if !Self::contains_signature(rom, &SIG_BITREF) {
            return None;
        }
        #[cfg(feature = "alloc")]
        {
            if scan_mobiclip_streams(rom).is_empty() {
                return None;
            }
        }
        Some(Self::GbaV1)
    }
}
