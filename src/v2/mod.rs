//! ActImagine Mobiclip GBA v2 (`VXGB` / `VX++`) & GBA Video container support.
//!
//! This module provides:
//! - [`audio`]: Byte-exact **ActImagine FastAudio** decoder (8-pole LPC + 3-stage
//!   reflection-coefficient VQ + sparse pulse excitation + 4× linear upsampler
//!   with 2nd-order noise shaping to signed 8-bit DirectSound PCM).
//! - [`container`]: Hardware-accurate 64 MiB **GBA Matrix** bank-switching mapper
//!   (`0x08800180` / `0x08000180`), zero-copy [`VxgbStreamView`] (`VXGB` / `VX++`)
//!   stream parser, and [`SfcdArchive`] (`SFCD` / `.mmstr`) directory parser.

pub mod audio;
pub mod container;

pub use audio::{
    fastaudio_packet_size, FastAudioCodebook, FastAudioDecoder, FASTAUDIO_CODEBOOK_SIZE,
    FASTAUDIO_SAMPLES_PER_FRAME,
};
#[cfg(feature = "alloc")]
pub use container::{scan_vxgb_streams, VxgbStreamInfo};
pub use container::{
    GbaMatrixMapper, SfcdArchive, SfcdEntry, VxgbHeader, VxgbStreamView, MAGIC_SFCD, MAGIC_VXGB,
    MAGIC_VXPP, MATRIX_BUSY_MASK, MATRIX_REG_CTRL, MATRIX_REG_STATUS, MATRIX_SECTOR_SIZE,
};
