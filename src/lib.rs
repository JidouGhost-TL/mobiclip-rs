//! # mobiclip
//!
//! Pure Rust, zero-dependency, byte-exact decoder for **ActImagine
//! Mobiclip GBA v1** audio and native BGR555 video, as embedded in 35
//! retail Game Boy Advance games (188 verified streams).
//!
//! ## Features
//! - **Zero dependencies**, `#![deny(unsafe_code)]`, `no_std` compatible
//!   (`std`/`alloc` are optional cargo features).
//! - **Container**: 32-byte little-endian stream header, zero-allocation
//!   [`MobiclipStreamView`] frame tables, and a ROM stream scanner with
//!   zero false positives.
//! - **Audio**: bit-exact 2-bit IMA-style ADPCM (`codec_id == 2`) with
//!   the wrapping `89 x 4` delta table, no predictor clamp, and
//!   DirectSound `i8` output, plus raw PCM16 downshift (`codec_id == 0`).
//! - **Video**: quarter-resolution BTC I-frames with 4x BGR555 bilinear
//!   upsampling, hierarchical binary-tree P-frames (skip, motion copy,
//!   splits, motion-plus-residual, solid fill, two-pixel literals), and
//!   the Type 2 8x8-boundary deblocking post-filter.
//! - **Golden tested**: decoded output is verified byte-for-byte
//!   (`assert_eq!`, zero tolerance) against the real ARM7TDMI decoder
//!   routines executed in an ARM emulator on clean-room synthetic frames.
//!
//! ## Example
//! ```rust
//! use mobiclip::AudioDecoderState;
//!
//! let mut state = AudioDecoderState::new(0, 0);
//! let _sample = state.decode_sample(1);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod audio;
pub mod container;
pub mod error;
pub mod version;
pub mod video;

pub use audio::{
    decode_adpcm2_channel, decode_pcm16_to_i8, i8_to_i16_wav, AudioDecoder, AudioDecoderState,
    DELTA_TABLE, IMA_STEP_TABLE,
};
#[cfg(feature = "alloc")]
pub use audio::decode_adpcm2_channel_vec;
pub use container::{MobiclipHeader, MobiclipStreamView, HEADER_SIZE};
#[cfg(feature = "alloc")]
pub use container::{scan_mobiclip_streams, StreamInfo};
pub use error::{Error, Result};
pub use version::MobiclipVersion;
pub use video::{
    apply_deblock, bgr555_avg, bgr555_to_rgb888, bgr555_to_rgba8888, decode_frame, decode_iframe,
    decode_pframe, div3_lut,
};
