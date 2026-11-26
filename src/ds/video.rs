//! Nintendo DS libVX (`VXDS`) video.
//!
//! The DS VX bitstream is the GBA `VXGB` one (16-bit-word Exp-Golomb, block tree, CAVLC
//! residuals, H.264-style dequantisation) with three differences, all read from the retail
//! decoder (`VxUnpack`, ARM946 code linked into retail DS games):
//!
//! - the block codes map to the block modes through a different table (24 codes on blocks of
//!   8x8 and up, 16 below);
//! - the coded-block-pattern codes use a different table;
//! - motion vectors are kept 32-bit wide (frames up to 256x192).
//!
//! The decoder output matches the retail decoder frame for frame (see the crate's corpus
//! tests); its planes are the codec's own YUV 4:2:0, written out by
//! [`VxdsVideoDecoder::write_i420`] without colour conversion.

use crate::error::Result;
use crate::v2::video::{VxVideoCore, VxgbBitReader};

/// Byte size of one DS Y plane (`256 x 192`, 256-byte stride).
pub const VXDS_Y_PLANE_SIZE: usize = 256 * 192;
/// Byte size of one DS byte-interleaved chroma plane (`256 x 96`).
pub const VXDS_UV_PLANE_SIZE: usize = 256 * 96;

/// DS libVX video decoder (frames up to 256x192). Create it from the `VXDS` header
/// (`width`, `height`, `quantizer`), then feed every frame payload in order.
pub type VxdsVideoDecoder =
    VxVideoCore<VXDS_Y_PLANE_SIZE, VXDS_UV_PLANE_SIZE, 0xC71, 0x339, 0x3A8, 192, true>;

impl VxdsVideoDecoder {
    /// Decode the video of one `VXDS` frame payload; returns the video length in bits (the
    /// audio packets start at [`crate::ds::audio_start`] of it).
    pub fn decode_frame_payload(&mut self, payload: &[u8]) -> Result<usize> {
        let mut br = VxgbBitReader::new(payload)?;
        self.decode_frame(&mut br)?;
        Ok(br.bit_offset())
    }
}

/// YUV4MPEG2 (`.y4m`) stream header for frames from [`VxdsVideoDecoder::write_i420`]:
/// progressive, square pixels, 4:2:0, the frame rate as the exact fraction `fps_num/fps_den`.
/// Each frame then follows as `FRAME\n` plus the I420 bytes.
#[cfg(feature = "alloc")]
#[must_use]
pub fn y4m_header(width: u32, height: u32, fps_num: u32, fps_den: u32) -> alloc::string::String {
    let (mut a, mut b) = (fps_num.max(1), fps_den.max(1));
    while b != 0 {
        (a, b) = (b, a % b);
    }
    alloc::format!(
        "YUV4MPEG2 W{width} H{height} F{}:{} Ip A1:1 C420\n",
        fps_num.max(1) / a,
        fps_den.max(1) / a
    )
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    #[test]
    fn y4m_header_reduces_the_rate() {
        assert_eq!(
            super::y4m_header(256, 192, 15 << 16, 1 << 16),
            "YUV4MPEG2 W256 H192 F15:1 Ip A1:1 C420\n"
        );
    }
}
