//! Nintendo DS Mobiclip (`MODS`) and VX (`VXDS`): containers, VX video and the audio codecs.
//!
//! A DS movie names its audio codec in the header (`MODS` offset `0x18`):
//!
//! | id | SDK name | decoder |
//! |----|----------|---------|
//! | 1 | Standard (`__SxCodec`) | [`crate::v2::StandardAudioDecoder::decode_frame_i16`] (3,124-byte codebook, 128 samples per packet) |
//! | 2 | FastAudio (`__FaCodec`) | [`FastAudioDecoder`] (fixed 40-byte packets, 256 samples, no codebook) |
//! | 3 | IMA-ADPCM | [`ImaAdpcmDecoder`] (128-byte packets, 256 samples, 4-byte key header) |
//! | 4 | PCM | [`decode_pcm_packet`] (512-byte packets, 256 samples) |
//!
//! Every decoder here produces signed 16-bit samples for one track. It matches the output of
//! the decoders in retail DS games byte for byte (see the crate's corpus tests).

pub mod audio;
pub mod container;
#[cfg(feature = "alloc")]
pub mod movie;
pub mod video;
#[cfg(feature = "alloc")]
pub mod vx2;

pub use audio::{
    decode_pcm_packet, AudioCodec, FastAudioDecoder, ImaAdpcmDecoder, DS_IMA_INDEX_TABLE,
    DS_IMA_STEP_TABLE, DS_SAMPLES_PER_PACKET, FAST_AUDIO_PACKET_SIZE, IMA_ADPCM_KEY_HEADER_SIZE,
    IMA_ADPCM_PACKET_SIZE, PCM_PACKET_SIZE,
};
pub use container::{
    audio_start, mods_is_key_frame, split_mods_audio, split_vxds_audio, DsFrame, ModsFrames,
    ModsHeader, ModsMovie, VxdsFrames, VxdsHeader, VxdsMovie, MAGIC_MODS, MAGIC_VXDS,
    VXDS_HEADER_SIZE,
};
#[cfg(feature = "alloc")]
pub use movie::{MovieDecoder, MovieInfo, MovieKind};
#[cfg(feature = "alloc")]
pub use video::y4m_header;
pub use video::{VxdsVideoDecoder, VXDS_UV_PLANE_SIZE, VXDS_Y_PLANE_SIZE};
#[cfg(feature = "alloc")]
pub use vx2::ModsVideoDecoder;
