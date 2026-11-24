//! Mobiclip & Game Boy Advance Video codec generation detection.
//!
//! Full-corpus audits across all 35 retail GBA games embedding ActImagine
//! Mobiclip (188 verified streams) and all 32 standalone *Game Boy Advance
//! Video* cartridges (27 × 32 MiB TV carts + 5 × 64 MiB movie/collection carts)
//! identify five distinct retail player/codec generations:
//!
//! - [`MobiclipVersion::GbaV1`]: 35 retail GBA games (2002–2004) embedding the
//!   ActImagine Mobiclip GBA v1 SDK (native BGR555 BTC/binary-tree video +
//!   2-bit IMA-style ADPCM audio).
//! - [`MobiclipVersion::GbaV1Video`]: 4 Nintendo *Pokémon* GBA Video 32 MiB
//!   cartridges (`MPAE`–`MPDE`) linking the ActImagine Mobiclip v1 native
//!   BGR555 BTC/binary-tree video codec in a standalone cartridge player.
//! - [`MobiclipVersion::GbaV2`]: 4 DreamWorks 64 MiB bank-switched GBA Video
//!   cartridges (`MSKE`, `M2SE`, `MSAE`, `MSTE`) using the **ActImagine
//!   Mobiclip GBA v2** (`VXGB` / `VX++`) container, GBA Matrix 64 MiB mapper,
//!   YUV420 quadtree + Signed Elias-Gamma video, and **ActImagine FastAudio**.
//! - [`MobiclipVersion::GbaVideoMajescoV1`]: 14 early Majesco/4Kids 32 MiB TV
//!   cartridges using the Hydrogen `StreamBase` codebook video + `SoundPlayer_ADPCM`
//!   player.
//! - [`MobiclipVersion::GbaVideoMajescoV2`]: 10 late Majesco/4Kids `SFCD` /
//!   `.mmstr` cartridges (9 × 32 MiB + `MDSE`, which is 32 MiB of data padded
//!   with `0xFF` to 64 MiB).

#[cfg(feature = "alloc")]
use crate::container::scan_mobiclip_streams;
use crate::v2::container::SfcdArchive;

/// ARM signature of the Mobiclip v1 2-bit ADPCM inner loop (`and r5, r4, #3; add r9, r5, r7`).
pub const SIG_ADPCM2: [u8; 8] = [0x03, 0x50, 0x04, 0xE2, 0x07, 0x90, 0x85, 0xE0];

/// ARM signature of the Mobiclip v1 P-frame control bit reader (`ldr r6, [r3], #4; adcs r6, r6, r6`).
pub const SIG_BITREF: [u8; 8] = [0x04, 0x60, 0x93, 0xE4, 0x06, 0x60, 0xB6, 0xE0];

/// ARM signature of the Pokémon GBA Video Mobiclip v1-Video BTC I-frame decoder
/// (`mov sl, #0x1f; ldrh r0, [r5]; ldrh r1, [r5, #2]`).
pub const SIG_V1_VIDEO_BTC: [u8; 12] = [
    0x1F, 0xA0, 0xA0, 0xE3, 0xB0, 0x00, 0xD5, 0xE1, 0xB2, 0x10, 0xD5, 0xE1,
];

/// ARM signature of the ActImagine Mobiclip GBA v2 FastAudio frame entry
/// (`push {r4-ip, lr}; ldrh r5, [r0], #2; lsr r6, r5, #9; cmp r6, #0x7f`).
pub const SIG_V2_FASTAUDIO: [u8; 16] = [
    0xF0, 0x5F, 0x2D, 0xE9, 0xB2, 0x50, 0xD0, 0xE0, 0xA5, 0x64, 0xA0, 0xE1, 0x7F, 0x00, 0x56, 0xE3,
];

/// ARM signature of the ActImagine Mobiclip GBA v2 Signed Elias-Gamma bit reader
/// (`mov sl, #0; adds r3, r3, r3; bhs +8; add sl, sl, #1`).
pub const SIG_V2_ELIAS: [u8; 16] = [
    0x00, 0xA0, 0xA0, 0xE3, 0x03, 0x30, 0x93, 0xE0, 0x02, 0x00, 0x00, 0x2A, 0x01, 0xA0, 0x8A, 0xE2,
];

/// Mobiclip & Game Boy Advance Video codec generations recognised by this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum MobiclipVersion {
    /// ActImagine Mobiclip GBA v1 (2002–2004 retail GBA games): native BGR555
    /// video with BTC I-frames and binary-tree P-frames, plus 2-bit IMA-style
    /// ADPCM audio (`codec_id == 2`).
    GbaV1,
    /// ActImagine Mobiclip GBA v1-Video (4 Nintendo *Pokémon* GBA Video 32 MiB
    /// cartridges): standalone cartridge player with native BGR555 BTC/binary-tree
    /// video relocated from the ROM tail into IWRAM.
    GbaV1Video,
    /// ActImagine Mobiclip GBA v2 (4 DreamWorks 64 MiB GBA Video cartridges):
    /// `VXGB` / `VX++` streams over the 64 MiB GBA Matrix bank-switching mapper,
    /// YUV420 quadtree + Signed Elias-Gamma video, and ActImagine FastAudio.
    GbaV2,
    /// Majesco / 4Kids GBA Video v1 (14 early 32 MiB TV cartridges): Hydrogen
    /// `StreamBase` codebook video + `SoundPlayer_ADPCM` audio.
    GbaVideoMajescoV1,
    /// Majesco / 4Kids GBA Video v2 (10 late `SFCD` / `.mmstr` cartridges,
    /// including 64 MiB `0xFF`-padded `MDSE`): `SFCD` archive with `*.mmstr`
    /// codebook video streams and `main.bin` player.
    GbaVideoMajescoV2,
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

impl MobiclipVersion {
    /// Whether `data` contains the given 8-byte signature.
    #[must_use]
    pub fn contains_signature(data: &[u8], signature: &[u8; 8]) -> bool {
        contains_bytes(data, signature)
    }

    /// Whether this generation uses an ActImagine Mobiclip codec (`GbaV1`,
    /// `GbaV1Video`, or `GbaV2`) rather than the Majesco/4Kids codebook player.
    #[must_use]
    pub const fn is_actimagine_mobiclip(self) -> bool {
        matches!(self, Self::GbaV1 | Self::GbaV1Video | Self::GbaV2)
    }

    /// Detect the Mobiclip or GBA Video generation of a GBA ROM image.
    ///
    /// Returns `None` on non-Mobiclip/non-GBA-Video ROMs and random data
    /// (verified with zero false positives across 3,377 standard GBA ROMs and
    /// 67/67 exact detection across 35 Mobiclip v1 + 32 GBA Video ROMs).
    #[must_use]
    pub fn detect_from_bytes(rom: &[u8]) -> Option<Self> {
        let head = &rom[..rom.len().min(256 * 1024)];

        // 1. ActImagine Mobiclip GBA v2 (64 MiB DreamWorks VXGB / VX++ carts)
        if contains_bytes(head, &SIG_V2_FASTAUDIO) && contains_bytes(head, &SIG_V2_ELIAS) {
            return Some(Self::GbaV2);
        }

        // 2. Late Majesco GBA Video (SFCD archive containing *.mmstr entries)
        if let Some(arch) = SfcdArchive::find_in_rom(rom) {
            let has_mmstr = arch
                .entries()
                .flatten()
                .any(|e| e.name.ends_with(".mmstr"));
            if has_mmstr {
                return Some(Self::GbaVideoMajescoV2);
            }
        }

        // 3. Early Majesco GBA Video (Hydrogen StreamBase + SoundPlayer_ADPCM)
        if contains_bytes(head, b"StreamBase::") && contains_bytes(head, b"SoundPlayer_ADPCM") {
            return Some(Self::GbaVideoMajescoV1);
        }

        // 4. Nintendo Pokemon GBA Video (Mobiclip v1-Video BTC decoder in ROM tail)
        let tail_start = rom.len().saturating_sub(2 * 1024 * 1024);
        if contains_bytes(&rom[tail_start..], &SIG_V1_VIDEO_BTC) {
            return Some(Self::GbaV1Video);
        }

        // 5. Embedded ActImagine Mobiclip GBA v1 (35 retail GBA games)
        if Self::contains_signature(rom, &SIG_ADPCM2) && Self::contains_signature(rom, &SIG_BITREF) {
            #[cfg(feature = "alloc")]
            {
                if scan_mobiclip_streams(rom).is_empty() {
                    return None;
                }
            }
            return Some(Self::GbaV1);
        }

        None
    }
}
