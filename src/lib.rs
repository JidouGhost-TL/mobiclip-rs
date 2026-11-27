//! # mobiclip
//!
//! Pure Rust, zero-dependency, byte-exact decoder for **ActImagine Mobiclip
//! GBA v1** (35 retail GBA games, 188 verified streams) and **ActImagine
//! Mobiclip GBA v2** (*Game Boy Advance Video* 64 MiB `VXGB` / `VX++`
//! cartridges), plus full generation detection across all 32 retail *Game Boy
//! Advance Video* cartridges.
//!
//! ## Features
//! - **Zero dependencies**, `#![forbid(unsafe_code)]`, `no_std` compatible
//!   (`std`/`alloc` are optional cargo features).
//! - **Mobiclip GBA v1**: 32-byte little-endian stream header, zero-allocation
//!   [`MobiclipStreamView`] frame tables, ROM stream scanner, bit-exact 2-bit
//!   IMA-style ADPCM (`codec_id == 2`), raw PCM16 downshift (`codec_id == 0`),
//!   and native BGR555 BTC I-frames, binary-tree P-frames, and 8×8 deblocking.
//! - **Mobiclip GBA v2 (`v2`)**: hardware-accurate 64 MiB **GBA Matrix**
//!   bank-switching mapper ([`v2::GbaMatrixMapper`]), zero-copy `VXGB` / `VX++`
//!   stream parser ([`v2::VxgbStreamView`]), Majesco `SFCD` archive parser
//!   ([`v2::SfcdArchive`]), and bit-exact **ActImagine Standard Audio**
//!   (`__SxCodec`) 8-pole LPC decoder ([`v2::StandardAudioDecoder`], producing
//!   either 128 native 16-bit PCM samples for DS `VX`/`MODS` codec 1 or 512
//!   4×-upsampled 8-bit GBA DirectSound samples).
//! - **Nintendo DS audio (`ds`)**: the other `MODS` / `VXDS` audio codecs, each producing
//!   256 `i16` samples per packet: FastAudio (`__FaCodec`, codec 2,
//!   [`ds::FastAudioDecoder`]), IMA-ADPCM (codec 3, [`ds::ImaAdpcmDecoder`]) and PCM
//!   (codec 4, [`ds::decode_pcm_packet`]).
//! - **Nintendo DS video (`ds`)**: libVX `VXDS` ([`ds::VxdsVideoDecoder`]) and libMobiclip
//!   `MODS` `Vx2` ([`ds::ModsVideoDecoder`], `alloc`) as YUV 4:2:0, and whole-movie decoding
//!   (video, demux and every audio track) with [`ds::MovieDecoder`] (`alloc`).
//! - **Golden tested**: decoded output is verified byte-for-byte
//!   (`assert_eq!`, zero tolerance) against the real ARM7TDMI decoder
//!   routines executed in an ARM emulator on clean-room synthetic inputs.
//!   The Nintendo DS paths are also checked against the output of retail DS decoders
//!   on real streams. Those goldens live in an external corpus (`tests/corpus.rs`,
//!   skipped unless `FORMATKIT_CORPUS_DIR` is set).
//!
//! ## Quickstart
//! ```rust
//! use mobiclip::{decode_adpcm2_channel, AudioDecoderState};
//!
//! let mut state = AudioDecoderState::new(0, 0);
//! let _sample = state.decode_sample(1);
//!
//! let payload: &[u8] = &[0, 0, 0, 0, 0, 0, 0, 0];
//! let mut out = [0i8; 16];
//! let written = decode_adpcm2_channel(payload, 32, &mut out).unwrap();
//! assert_eq!(written, 16);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod audio;
pub mod container;
pub mod ds;
pub mod error;
pub mod v2;
pub mod version;
pub mod video;

#[cfg(feature = "alloc")]
pub use audio::decode_adpcm2_channel_vec;
pub use audio::{
    decode_adpcm2_channel, decode_pcm16_to_i8, i8_to_i16_wav, AudioDecoder, AudioDecoderState,
    DELTA_TABLE, IMA_STEP_TABLE,
};
#[cfg(feature = "alloc")]
pub use container::{scan_mobiclip_streams, StreamInfo};
pub use container::{MobiclipHeader, MobiclipStreamView, HEADER_SIZE};
pub use error::{Error, Result};
#[allow(deprecated)]
pub use v2::{
    fastaudio_packet_size, FastAudioCodebook, FastAudioDecoder, FASTAUDIO_CODEBOOK_SIZE,
    FASTAUDIO_SAMPLES_PER_FRAME,
};
#[cfg(feature = "alloc")]
pub use v2::{scan_vxgb_streams, VxgbStreamInfo};
pub use v2::{
    standard_audio_packet_size, GbaMatrixMapper, SfcdArchive, SfcdEntry, StandardAudioCodebook,
    StandardAudioDecoder, VxgbBitReader, VxgbHeader, VxgbStreamView, VxgbVideoDecoder,
    STANDARD_AUDIO_CODEBOOK_SIZE, STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME,
    STANDARD_AUDIO_INTERNAL_SAMPLES, STANDARD_AUDIO_MODE_PACKET_SIZES,
};
pub use version::MobiclipVersion;

/// The README's code blocks, compiled and run as doctests.
#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
pub use video::{
    apply_deblock, bgr555_avg, bgr555_to_rgb888, bgr555_to_rgba8888, decode_frame, decode_iframe,
    decode_pframe, div3_lut,
};
