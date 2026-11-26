//! ActImagine Mobiclip GBA v2 (`VXGB` / `VX++`), DS `VX`/`MODS` Standard Audio,
//! & GBA Video container support.
//!
//! This module provides:
//! - [`audio`]: Byte-exact **ActImagine Standard Audio** (`__SxCodec`) decoder
//!   (8-pole LPC + 3-stage reflection-coefficient VQ + sparse pulse excitation,
//!   producing either 128 native 16-bit PCM samples for Nintendo DS `VX`/`MODS`
//!   codec 1 or 512 4×-upsampled noise-shaped 8-bit DirectSound samples for GBA).
//! - [`container`]: Hardware-accurate 64 MiB **GBA Matrix** bank-switching mapper
//!   (`0x08800180` / `0x08000180`), zero-copy [`VxgbStreamView`] (`VXGB` / `VX++`)
//!   stream parser, and [`SfcdArchive`] (`SFCD` / `.mmstr`) directory parser.
//! - [`cavlc`]: Clean-room ITU-T H.264 CAVLC tables, 4×4 zigzag dequantizer,
//!   and 2D integer IDCT.
//! - [`video`]: Bit-exact **ActImagine Mobiclip GBA v2 (`VXGB`)** YUV420 video
//!   decoder ([`VxgbVideoDecoder`], [`VxgbBitReader`]) with 2×2 ordered-dithered
//!   BGR555 output.

pub mod audio;
pub mod cavlc;
pub mod container;
pub mod video;

#[allow(deprecated)]
pub use audio::{
    fastaudio_packet_size, FastAudioCodebook, FastAudioDecoder, FASTAUDIO_CODEBOOK_SIZE,
    FASTAUDIO_SAMPLES_PER_FRAME,
};
pub use audio::{
    standard_audio_packet_size, StandardAudioCodebook, StandardAudioDecoder,
    STANDARD_AUDIO_CODEBOOK_SIZE, STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME,
    STANDARD_AUDIO_INTERNAL_SAMPLES, STANDARD_AUDIO_MODE_PACKET_SIZES,
};
#[cfg(feature = "alloc")]
pub use container::{scan_vxgb_streams, VxgbStreamInfo};
pub use container::{
    GbaMatrixMapper, SfcdArchive, SfcdEntry, VxgbHeader, VxgbStreamView, MAGIC_SFCD, MAGIC_VXGB,
    MAGIC_VXPP, MATRIX_BUSY_MASK, MATRIX_REG_CTRL, MATRIX_REG_STATUS, MATRIX_SECTOR_SIZE,
    VXGB_HEADER_SIZE, VXGB_VIDEO_DATA_OFFSET,
};
pub use video::{
    VxgbBitReader, VxgbVideoDecoder, VXGB_UV_PLANE_SIZE, VXGB_UV_STRIDE, VXGB_Y_PLANE_SIZE,
    VXGB_Y_STRIDE,
};
