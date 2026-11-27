//! Error types for Mobiclip parsing and decoding.

use core::fmt;

/// Errors returned when parsing Mobiclip headers, containers, or frames.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Input buffer ended before a complete header or payload could be read.
    UnexpectedEof,
    /// A header field failed structural validation.
    InvalidHeader(&'static str),
    /// Frame dimensions are unsupported by the requested decoder.
    InvalidDimensions {
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
    },
    /// A video frame type byte was not 0, 1, or 2.
    InvalidFrameType(u8),
    /// An audio codec id is not supported by this decoder path.
    InvalidCodec(u32),
    /// A frame index was out of range for the stream.
    InvalidFrameIndex(u32),
    /// Corrupted or unsupported stream data.
    CorruptedData(&'static str),
    /// A `MODS` (`Vx2`) frame reconstructs a sample outside the retail decoder's clamp table.
    /// The retail decoder reads whatever the game linked next to that table there, so its
    /// output is undefined and this crate refuses the frame instead of guessing. The stream is
    /// not necessarily corrupt: two retail streams hit this.
    OutsideRetailClampTable {
        /// The refused frame's 0-based number: the movie frame number from
        /// `ds::MovieDecoder`, or the count of payloads decoded before it from
        /// `ds::ModsVideoDecoder`.
        frame: u32,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => {
                write!(f, "Unexpected end of data while parsing Mobiclip stream")
            }
            Self::InvalidHeader(msg) => write!(f, "Invalid Mobiclip header: {msg}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "Invalid Mobiclip frame dimensions {width}x{height}")
            }
            Self::InvalidFrameType(t) => write!(f, "Invalid Mobiclip video frame type {t}"),
            Self::InvalidCodec(id) => write!(f, "Unsupported Mobiclip audio codec id {id}"),
            Self::InvalidFrameIndex(i) => write!(f, "Invalid Mobiclip frame index {i}"),
            Self::CorruptedData(msg) => write!(f, "Corrupted Mobiclip data: {msg}"),
            Self::OutsideRetailClampTable { frame } => write!(
                f,
                "Mobiclip frame {frame} reconstructs a sample outside the retail clamp table \
                 (retail output undefined)"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

/// Convenience result alias for `mobiclip`.
pub type Result<T> = core::result::Result<T, Error>;
