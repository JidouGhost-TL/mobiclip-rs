//! Whole-movie decoding: video frames and every audio track of a `VXDS` or `MODS` movie.
//!
//! [`MovieDecoder`] chains the pieces of this module the way the retail players do: it walks
//! the frames, decodes each frame's video (which gives the video length), cuts the frame's
//! audio packets out after it and feeds every track's packets, in order, to that track's
//! decoder. [`MovieDecoder::y4m_header`] and [`MovieDecoder::write_i420`] frame the video as
//! YUV4MPEG2, and the audio comes out as signed 16-bit samples per track.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use super::audio::{
    decode_pcm_packet, AudioCodec, FastAudioDecoder, ImaAdpcmDecoder, DS_SAMPLES_PER_PACKET,
    IMA_ADPCM_KEY_HEADER_SIZE, IMA_ADPCM_PACKET_SIZE,
};
use super::container::{
    split_mods_audio, split_vxds_audio, ModsFrames, ModsMovie, VxdsFrames, VxdsMovie, MAGIC_MODS,
    MAGIC_VXDS,
};
use super::video::{y4m_header, VxdsVideoDecoder};
use super::vx2::ModsVideoDecoder;
use crate::error::{Error, Result};
use crate::v2::{StandardAudioCodebook, StandardAudioDecoder, STANDARD_AUDIO_INTERNAL_SAMPLES};

/// Most audio tracks a movie may declare. [`MovieDecoder::new`] builds one decoder per track
/// before reading any frame, so this bounds what a header alone can make it allocate. Retail
/// movies carry at most 14 (`MODS`) and 2 (`VXDS`).
const MAX_TRACKS: u32 = 16;

/// Which DS movie container a [`MovieDecoder`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovieKind {
    /// libVX `VXDS` (`.vx`).
    Vxds,
    /// libMobiclip `MODS` (`.mods`).
    Mods,
}

/// Movie parameters, from the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovieInfo {
    /// The container.
    pub kind: MovieKind,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Declared frame count.
    pub frames: u32,
    /// Frame rate as the exact fraction `fps_num / fps_den`.
    pub fps_num: u32,
    /// See `fps_num`.
    pub fps_den: u32,
    /// Audio codec (`VXDS` movies always use Standard); `None` without audio.
    pub audio_codec: Option<AudioCodec>,
    /// Number of audio tracks (0 without audio).
    pub audio_tracks: u32,
    /// Audio sample rate in Hz.
    pub audio_rate: u32,
}

/// One audio track's decoder.
#[allow(clippy::large_enum_variant)]
enum Track {
    Standard(Box<StandardAudioDecoder>),
    Fast(FastAudioDecoder),
    Ima(ImaAdpcmDecoder),
    Pcm,
}

impl Track {
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<()> {
        match self {
            Self::Standard(d) => {
                let mut f = [0i16; STANDARD_AUDIO_INTERNAL_SAMPLES];
                d.decode_frame_i16(packet, &mut f)?;
                out.extend_from_slice(&f);
            }
            Self::Fast(d) => {
                let mut f = [0i16; DS_SAMPLES_PER_PACKET];
                d.decode_packet(packet, &mut f)?;
                out.extend_from_slice(&f);
            }
            Self::Ima(d) => {
                let mut f = [0i16; DS_SAMPLES_PER_PACKET];
                let key = packet.len() == IMA_ADPCM_PACKET_SIZE + IMA_ADPCM_KEY_HEADER_SIZE;
                d.decode_packet_with_header(packet, key, &mut f)?;
                out.extend_from_slice(&f);
            }
            Self::Pcm => {
                let mut f = [0i16; DS_SAMPLES_PER_PACKET];
                decode_pcm_packet(packet, &mut f)?;
                out.extend_from_slice(&f);
            }
        }
        Ok(())
    }
}

enum Inner<'a> {
    Vxds {
        movie: VxdsMovie<'a>,
        frames: VxdsFrames<'a>,
        video: Box<VxdsVideoDecoder>,
    },
    Mods {
        movie: ModsMovie<'a>,
        frames: ModsFrames<'a>,
        video: Box<ModsVideoDecoder>,
    },
}

/// Decodes a whole `VXDS` or `MODS` movie, frame by frame: the video as YUV 4:2:0 and every
/// audio track as signed 16-bit samples.
///
/// ```no_run
/// # fn run(data: &[u8]) -> mobiclip::Result<()> {
/// use mobiclip::ds::MovieDecoder;
///
/// let mut movie = MovieDecoder::new(data)?;
/// let mut y4m = movie.y4m_header().into_bytes();
/// let mut frame = vec![0u8; movie.i420_frame_size()];
/// let mut pcm = vec![Vec::new(); movie.info().audio_tracks as usize];
/// while movie.decode_next(&mut pcm)?.is_some() {
///     movie.write_i420(&mut frame)?;
///     y4m.extend_from_slice(b"FRAME\n");
///     y4m.extend_from_slice(&frame);
/// }
/// # Ok(()) }
/// ```
pub struct MovieDecoder<'a> {
    inner: Inner<'a>,
    info: MovieInfo,
    tracks: Vec<Track>,
    /// Frames returned so far.
    decoded: u32,
    /// Set by the first error: the reference frames and audio state are no longer the
    /// retail decoder's, so every later call fails too.
    failed: bool,
}

impl<'a> MovieDecoder<'a> {
    /// Parse the movie header (`VXDS` or `MODS`, by its magic) and set up the decoders.
    ///
    /// The header is checked before anything is allocated from it: frames at most 256 x 192,
    /// at most 16 audio tracks.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        match data.get(..4) {
            Some(m) if m == MAGIC_VXDS => Self::new_vxds(data),
            Some(m) if m == MAGIC_MODS => Self::new_mods(data),
            Some(_) => Err(Error::InvalidHeader("not a VXDS or MODS movie")),
            None => Err(Error::UnexpectedEof),
        }
    }

    fn new_vxds(data: &'a [u8]) -> Result<Self> {
        let movie = VxdsMovie::parse(data)?;
        let h = movie.header;
        if h.audio_tracks > MAX_TRACKS {
            return Err(Error::InvalidHeader("more than 16 audio tracks"));
        }
        let video = VxdsVideoDecoder::new_boxed(h.width, h.height, h.quantizer)?;
        let mut tracks = Vec::new();
        for t in 0..h.audio_tracks {
            let cb = StandardAudioCodebook::parse(movie.codebook(t)?)?;
            tracks.push(Track::Standard(Box::new(StandardAudioDecoder::new(cb))));
        }
        let info = MovieInfo {
            kind: MovieKind::Vxds,
            width: h.width,
            height: h.height,
            frames: h.frames,
            fps_num: h.fps_16_16,
            fps_den: 1 << 16,
            audio_codec: (h.audio_tracks > 0).then_some(AudioCodec::Standard),
            audio_tracks: h.audio_tracks,
            audio_rate: h.audio_rate,
        };
        Ok(Self {
            inner: Inner::Vxds {
                frames: movie.frames(),
                movie,
                video,
            },
            info,
            tracks,
            decoded: 0,
            failed: false,
        })
    }

    fn new_mods(data: &'a [u8]) -> Result<Self> {
        let movie = ModsMovie::parse(data)?;
        let h = movie.header;
        let video = Box::new(ModsVideoDecoder::from_header(&h)?);
        // The `N1` (MO) player opens only Standard and FastAudio movies.
        if h.tag == *b"N1" && h.audio_codec > 2 {
            return Err(Error::InvalidCodec(u32::from(h.audio_codec)));
        }
        let codec = match h.audio_codec {
            0 => None,
            c => Some(AudioCodec::from_id(c)?),
        };
        let n = if codec.is_some() {
            u32::from(h.audio_tracks)
        } else {
            0
        };
        if n > MAX_TRACKS {
            return Err(Error::InvalidHeader("more than 16 audio tracks"));
        }
        let mut tracks = Vec::new();
        for t in 0..n {
            tracks.push(match codec {
                Some(AudioCodec::Standard) => {
                    let cb = StandardAudioCodebook::parse(movie.codebook(t)?)?;
                    Track::Standard(Box::new(StandardAudioDecoder::new(cb)))
                }
                Some(AudioCodec::FastAudio) => Track::Fast(FastAudioDecoder::new()),
                Some(AudioCodec::ImaAdpcm) => Track::Ima(ImaAdpcmDecoder::new()),
                _ => Track::Pcm,
            });
        }
        let info = MovieInfo {
            kind: MovieKind::Mods,
            width: h.width,
            height: h.height,
            frames: h.frames,
            fps_num: h.fps_8_24,
            fps_den: 1 << 24,
            audio_codec: codec,
            audio_tracks: n,
            audio_rate: h.audio_rate,
        };
        Ok(Self {
            inner: Inner::Mods {
                frames: movie.frames(),
                movie,
                video,
            },
            info,
            tracks,
            decoded: 0,
            failed: false,
        })
    }

    /// The movie parameters.
    #[must_use]
    pub const fn info(&self) -> &MovieInfo {
        &self.info
    }

    /// The YUV4MPEG2 stream header for this movie's frames (see [`y4m_header`]).
    #[must_use]
    pub fn y4m_header(&self) -> String {
        y4m_header(
            self.info.width,
            self.info.height,
            self.info.fps_num,
            self.info.fps_den,
        )
    }

    /// Byte size of one I420 frame from [`Self::write_i420`].
    #[must_use]
    pub fn i420_frame_size(&self) -> usize {
        match &self.inner {
            Inner::Vxds { video, .. } => video.i420_frame_size(),
            Inner::Mods { video, .. } => video.i420_frame_size(),
        }
    }

    /// Write the last decoded frame as I420 (Y, then Cb, then Cr), the codec's own planes
    /// without colour conversion. `MODS` frames are written before the player's display
    /// deblock.
    pub fn write_i420(&self, out: &mut [u8]) -> Result<()> {
        match &self.inner {
            Inner::Vxds { video, .. } => video.write_i420(out),
            Inner::Mods { video, .. } => video.write_i420(out),
        }
    }

    /// Decode the next frame's video and audio. Each track's samples are appended to
    /// `audio[track]` (tracks past `audio.len()` are decoded and dropped). Returns the frame
    /// number, or `None` after the last frame.
    ///
    /// The samples are appended, so a caller streaming a long movie can drain (`clear`)
    /// each `audio[track]` after every call.
    ///
    /// # Errors
    ///
    /// - [`Error::OutsideRetailClampTable`] with the frame number when a `MODS` frame
    ///   reconstructs a sample outside the retail clamp table: the retail output is undefined
    ///   there, so the frame is refused instead of guessed. That frame's audio is not
    ///   returned.
    /// - [`Error::UnexpectedEof`] when the frame records end before the declared frame count.
    /// - Other variants for corrupt frames or audio packets.
    ///
    /// After any error the decoder is latched: every later call fails with
    /// [`Error::CorruptedData`] (the reference frames and audio state no longer match the
    /// retail decoder's, so later frames would not be exact). [`Self::write_i420`] still
    /// writes the last frame that decoded without error.
    pub fn decode_next(&mut self, audio: &mut [Vec<i16>]) -> Result<Option<u32>> {
        if self.failed {
            return Err(Error::CorruptedData(
                "movie decoding stopped at an earlier error",
            ));
        }
        let r = self.decode_next_frame(audio);
        match r {
            Ok(Some(_)) => self.decoded += 1,
            Ok(None) if self.decoded < self.info.frames => {
                self.failed = true;
                return Err(Error::UnexpectedEof);
            }
            Ok(None) => {}
            Err(_) => self.failed = true,
        }
        r
    }

    fn decode_next_frame(&mut self, audio: &mut [Vec<i16>]) -> Result<Option<u32>> {
        let tracks = &mut self.tracks;
        let mut status = Ok(());
        let mut sink = |t: u32, pkt: &[u8]| {
            if status.is_err() {
                return;
            }
            let mut scratch = Vec::new();
            let out = audio.get_mut(t as usize).unwrap_or(&mut scratch);
            if let Some(track) = tracks.get_mut(t as usize) {
                status = track.decode(pkt, out);
            }
        };
        let index = match &mut self.inner {
            Inner::Vxds {
                movie,
                frames,
                video,
            } => {
                let Some(f) = frames.next() else {
                    return Ok(None);
                };
                let f = f?;
                let bits = video.decode_frame_payload(f.payload)?;
                if movie.header.audio_tracks > 0 {
                    split_vxds_audio(
                        f.payload,
                        bits,
                        movie.header.audio_tracks,
                        f.audio_packets,
                        &mut sink,
                    )?;
                }
                f.index
            }
            Inner::Mods {
                movie,
                frames,
                video,
            } => {
                let Some(f) = frames.next() else {
                    return Ok(None);
                };
                let f = f?;
                let bits = video.decode_frame_payload(f.payload).map_err(|e| match e {
                    Error::OutsideRetailClampTable { .. } => {
                        Error::OutsideRetailClampTable { frame: f.index }
                    }
                    e => e,
                })?;
                if movie.header.audio_codec != 0 {
                    split_mods_audio(&movie.header, f.payload, bits, f.audio_packets, &mut sink)?;
                }
                f.index
            }
        };
        status?;
        Ok(Some(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Deterministic noise after a plausible header: every outcome is an error or a clean end,
    /// never a panic.
    #[test]
    fn noise_movies_do_not_panic() {
        let mut x = 0x2545_f491_u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x as u8
                })
                .collect()
        };
        for round in 0..64 {
            for magic in [MAGIC_VXDS, MAGIC_MODS] {
                let mut d = noise(4096);
                d[..4].copy_from_slice(&magic);
                if magic == MAGIC_MODS {
                    d[4..8].copy_from_slice(b"N3\n\0");
                }
                // width 256, height 192, few frames, one track of a codec 1..=4
                d[8..12].copy_from_slice(&4u32.to_le_bytes());
                d[12..16].copy_from_slice(&256u32.to_le_bytes());
                d[16..20].copy_from_slice(&192u32.to_le_bytes());
                if magic == MAGIC_MODS {
                    d[0x18..0x1a].copy_from_slice(&(1 + round % 4u16).to_le_bytes());
                    d[0x1a..0x1c].copy_from_slice(&1u16.to_le_bytes());
                    d[0x24..0x28].copy_from_slice(&0u32.to_le_bytes());
                    d[0x28..0x2c].copy_from_slice(&0u32.to_le_bytes());
                }
                let Ok(mut m) = MovieDecoder::new(&d) else {
                    continue;
                };
                let mut audio = vec![Vec::new(); m.info().audio_tracks as usize];
                let mut frame = vec![0u8; m.i420_frame_size()];
                for _ in 0..8 {
                    match m.decode_next(&mut audio) {
                        Ok(Some(_)) => m.write_i420(&mut frame).unwrap(),
                        _ => break,
                    }
                }
            }
        }
        assert!(MovieDecoder::new(b"RIFF").is_err());
        assert!(MovieDecoder::new(b"MO").is_err());
        assert!(MovieDecoder::new(b"MODSN").is_err());
    }
}
