//! Nintendo DS movie containers: libVX `VXDS` and libMobiclip `MODS`.
//!
//! Both containers interleave video and audio per frame. A frame's payload holds the video
//! bitstream first and then the audio packets of every track (`t0, t1, t0, t1, ...`), and
//! neither container stores where the video ends. The video decoders report it (see
//! [`crate::ds::VxdsVideoDecoder::decode_frame_payload`] and
//! [`crate::ds::ModsVideoDecoder::decode_frame_payload`]); [`split_vxds_audio`] and
//! [`split_mods_audio`] then cut the audio packets out of the rest of the frame.
//!
//! Layouts (all little-endian), read from the retail players' open and frame routines:
//!
//! ```text
//! VXDS header (0x30): "VXDS", frames, width, height, fps (16.16), quantizer, audio rate,
//!                     tracks, largest frame, codebook offset, key-frame index offset,
//!                     key-frame count                                  (u32 each)
//! VXDS frame        : u16 n | u16 audio packets per track | n - 2 payload bytes
//! MODS header (0x30): "MODS", tag ("N2"/"N3"), u16, frames, width, height, fps (8.24),
//!                     u16 audio codec, u16 tracks, audio rate, largest frame,
//!                     codebook offset, key-frame index offset, key-frame count;
//!                     "N3" adds 4 bytes (frames start at 0x34)
//! MODS frame        : u16 audio packets per track | u16 n | 4n payload bytes
//! key-frame index   : count x (u32 frame number, u32 file offset)
//! codebooks         : tracks x 3,124 bytes (Standard audio only)
//! ```

use crate::error::{Error, Result};
use crate::v2::{standard_audio_packet_size, STANDARD_AUDIO_CODEBOOK_SIZE};

/// `VXDS` magic.
pub const MAGIC_VXDS: [u8; 4] = *b"VXDS";
/// `MODS` magic.
pub const MAGIC_MODS: [u8; 4] = *b"MODS";
/// Size of the `VXDS` header; the first frame follows it.
pub const VXDS_HEADER_SIZE: usize = 0x30;

#[inline]
fn u16_at(d: &[u8], o: usize) -> Result<u16> {
    d.get(o..o + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or(Error::UnexpectedEof)
}

#[inline]
fn u32_at(d: &[u8], o: usize) -> Result<u32> {
    d.get(o..o + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or(Error::UnexpectedEof)
}

/// Parsed `VXDS` (libVX) header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VxdsHeader {
    /// Number of frames.
    pub frames: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frame rate, 16.16 fixed point.
    pub fps_16_16: u32,
    /// Video quantizer (H.264-style `QP`, `0..=51`).
    pub quantizer: u32,
    /// Audio sample rate in Hz (0 without audio).
    pub audio_rate: u32,
    /// Number of audio tracks (Standard audio, one codebook each).
    pub audio_tracks: u32,
    /// Size of the largest frame in bytes.
    pub largest_frame: u32,
    /// File offset of the audio codebooks (0 without audio).
    pub codebook_offset: u32,
    /// File offset of the key-frame index.
    pub keyframe_index_offset: u32,
    /// Number of key-frame index entries.
    pub keyframe_count: u32,
}

impl VxdsHeader {
    /// Parse the 0x30-byte header at the start of a `VXDS` file.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.get(..4) != Some(&MAGIC_VXDS[..]) {
            return Err(Error::InvalidHeader("not a VXDS movie"));
        }
        let f = |i: usize| u32_at(data, 4 + 4 * i);
        let h = Self {
            frames: f(0)?,
            width: f(1)?,
            height: f(2)?,
            fps_16_16: f(3)?,
            quantizer: f(4)?,
            audio_rate: f(5)?,
            audio_tracks: f(6)?,
            largest_frame: f(7)?,
            codebook_offset: f(8)?,
            keyframe_index_offset: f(9)?,
            keyframe_count: f(10)?,
        };
        if h.width == 0
            || h.height == 0
            || !h.width.is_multiple_of(16)
            || !h.height.is_multiple_of(16)
        {
            return Err(Error::InvalidDimensions {
                width: h.width,
                height: h.height,
            });
        }
        if h.quantizer > 51 {
            return Err(Error::InvalidHeader("VXDS quantizer out of range"));
        }
        Ok(h)
    }

    /// Frame rate in frames per second.
    #[must_use]
    pub fn fps(&self) -> f64 {
        f64::from(self.fps_16_16) / 65536.0
    }
}

/// One `VXDS` or `MODS` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsFrame<'a> {
    /// Frame number (0-based).
    pub index: u32,
    /// File offset of the frame record.
    pub offset: usize,
    /// Audio packets per track in this frame.
    pub audio_packets: u16,
    /// Video bitstream followed by the interleaved audio packets.
    pub payload: &'a [u8],
}

/// A `VXDS` movie: header, frames, key-frame index and audio codebooks.
#[derive(Debug, Clone, Copy)]
pub struct VxdsMovie<'a> {
    data: &'a [u8],
    /// The parsed header.
    pub header: VxdsHeader,
}

impl<'a> VxdsMovie<'a> {
    /// Parse a whole `VXDS` file.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Ok(Self {
            header: VxdsHeader::parse(data)?,
            data,
        })
    }

    /// The frames in file order. The iterator stops at the declared frame count, at the
    /// codebooks / key-frame index, or at the first truncated record (yielding an error).
    #[must_use]
    pub fn frames(&self) -> VxdsFrames<'a> {
        let h = self.header;
        let end = match h.codebook_offset {
            0 => h.keyframe_index_offset,
            c => c,
        } as usize;
        let end = if end == 0 || end > self.data.len() {
            self.data.len()
        } else {
            end
        };
        VxdsFrames {
            data: self.data,
            pos: VXDS_HEADER_SIZE,
            end,
            index: 0,
            count: h.frames,
        }
    }

    /// Key-frame index entry `i`: (frame number, file offset).
    pub fn keyframe(&self, i: u32) -> Result<(u32, u32)> {
        if i >= self.header.keyframe_count {
            return Err(Error::InvalidFrameIndex(i));
        }
        let o = self.header.keyframe_index_offset as usize + 8 * i as usize;
        Ok((u32_at(self.data, o)?, u32_at(self.data, o + 4)?))
    }

    /// The 3,124-byte Standard-audio codebook of `track`.
    pub fn codebook(&self, track: u32) -> Result<&'a [u8]> {
        codebook(
            self.data,
            self.header.codebook_offset,
            self.header.audio_tracks,
            track,
        )
    }
}

fn codebook(data: &[u8], offset: u32, tracks: u32, track: u32) -> Result<&[u8]> {
    if offset == 0 || track >= tracks {
        return Err(Error::InvalidCodec(track));
    }
    let o = offset as usize + STANDARD_AUDIO_CODEBOOK_SIZE * track as usize;
    data.get(o..o + STANDARD_AUDIO_CODEBOOK_SIZE)
        .ok_or(Error::UnexpectedEof)
}

/// Iterator over the frames of a [`VxdsMovie`].
#[derive(Debug, Clone)]
pub struct VxdsFrames<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
    index: u32,
    count: u32,
}

impl<'a> Iterator for VxdsFrames<'a> {
    type Item = Result<DsFrame<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count || self.pos >= self.end {
            return None;
        }
        let rec = (|| {
            let n = u16_at(self.data, self.pos)? as usize;
            let packets = u16_at(self.data, self.pos + 2)?;
            if n < 2 {
                return Err(Error::CorruptedData("VXDS frame shorter than its header"));
            }
            let payload = self
                .data
                .get(self.pos + 4..self.pos + 2 + n)
                .ok_or(Error::UnexpectedEof)?;
            Ok((n, packets, payload))
        })();
        match rec {
            Ok((n, packets, payload)) => {
                let f = DsFrame {
                    index: self.index,
                    offset: self.pos,
                    audio_packets: packets,
                    payload,
                };
                self.pos += 2 + n;
                self.index += 1;
                Some(Ok(f))
            }
            Err(e) => {
                self.pos = self.end;
                Some(Err(e))
            }
        }
    }
}

/// Byte offset in a frame payload where the audio starts, given the video length in bits
/// (the video bitstream is read in 16-bit words).
#[must_use]
pub const fn audio_start(video_bits: usize) -> usize {
    video_bits.div_ceil(16) * 2
}

/// Cut a `VXDS` frame's Standard-audio packets out of its payload.
///
/// `video_bits` is the decoded video length; `tracks` and `packets_per_track` come from the
/// header and the frame. Calls `sink(track, packet)` for every packet in stream order and
/// returns the number of padding bytes after the last packet (0..=3). Fails if the packet
/// chain does not end inside the last 3 bytes of the payload.
pub fn split_vxds_audio<'a>(
    payload: &'a [u8],
    video_bits: usize,
    tracks: u32,
    packets_per_track: u16,
    mut sink: impl FnMut(u32, &'a [u8]),
) -> Result<usize> {
    let mut o = audio_start(video_bits);
    if o > payload.len() {
        return Err(Error::CorruptedData("video runs past the frame"));
    }
    let count = u32::from(packets_per_track)
        .checked_mul(tracks)
        .ok_or(Error::CorruptedData("VXDS audio packet count overflows"))?;
    for k in 0..count {
        let mode = (u16_at(payload, o + 2)? >> 12) as u8;
        let size = standard_audio_packet_size(mode);
        let pkt = payload.get(o..o + size).ok_or(Error::UnexpectedEof)?;
        sink(k % tracks, pkt);
        o += size;
    }
    let pad = payload.len() - o;
    if pad > 3 {
        return Err(Error::CorruptedData(
            "audio packets do not reach the end of the frame",
        ));
    }
    Ok(pad)
}

/// Whether a `MODS` frame payload is a key (intra) frame: bit 15 of its first `u16`.
#[must_use]
pub fn mods_is_key_frame(payload: &[u8]) -> bool {
    payload.get(1).is_some_and(|b| b & 0x80 != 0)
}

/// Cut a `MODS` frame's audio packets out of its payload.
///
/// `video_bits` is the decoded video length ([`crate::ds::ModsVideoDecoder::decode_frame_payload`]).
/// On `N3` key frames 4 bytes follow the video. Packet sizes come from the codec: Standard (1)
/// by each packet's mode bits, FastAudio (2) 40 bytes, IMA-ADPCM (3) 128 bytes plus a 4-byte
/// header before each track's first packet of a key frame, PCM (4) 512 bytes. Calls
/// `sink(track, packet)` in stream order (IMA key headers are passed with their packet) and returns
/// the padding after the last packet (0..=3).
pub fn split_mods_audio<'a>(
    header: &ModsHeader,
    payload: &'a [u8],
    video_bits: usize,
    packets_per_track: u16,
    mut sink: impl FnMut(u32, &'a [u8]),
) -> Result<usize> {
    let key = mods_is_key_frame(payload);
    let mut o = audio_start(video_bits) + if key && header.tag == *b"N3" { 4 } else { 0 };
    let tracks = u32::from(header.audio_tracks);
    if o > payload.len() {
        return Err(Error::CorruptedData("video runs past the frame"));
    }
    for k in 0..u32::from(packets_per_track) * tracks {
        let size = match header.audio_codec {
            1 => standard_audio_packet_size((u16_at(payload, o + 2)? >> 12) as u8),
            2 => 40,
            3 => 128 + if key && k < tracks { 4 } else { 0 },
            4 => 512,
            c => return Err(Error::InvalidCodec(u32::from(c))),
        };
        let pkt = payload.get(o..o + size).ok_or(Error::UnexpectedEof)?;
        sink(k % tracks, pkt);
        o += size;
    }
    let pad = payload.len() - o;
    if pad > 3 {
        return Err(Error::CorruptedData(
            "audio packets do not reach the end of the frame",
        ));
    }
    Ok(pad)
}

/// Parsed `MODS` (libMobiclip) header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModsHeader {
    /// Two-character format tag (`N2`, `N3`, ...).
    pub tag: [u8; 2],
    /// Number of frames.
    pub frames: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frame rate, 8.24 fixed point.
    pub fps_8_24: u32,
    /// Audio codec id (see [`crate::ds::AudioCodec`]; 0 = none).
    pub audio_codec: u16,
    /// Number of audio tracks.
    pub audio_tracks: u16,
    /// Audio sample rate in Hz.
    pub audio_rate: u32,
    /// Size of the largest frame in bytes.
    pub largest_frame: u32,
    /// File offset of the Standard-audio codebooks (0 if none).
    pub codebook_offset: u32,
    /// File offset of the key-frame index.
    pub keyframe_index_offset: u32,
    /// Number of key-frame index entries.
    pub keyframe_count: u32,
}

impl ModsHeader {
    /// Parse the header at the start of a `MODS` file.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.get(..4) != Some(&MAGIC_MODS[..]) {
            return Err(Error::InvalidHeader("not a MODS movie"));
        }
        let tag = match data.get(4..6) {
            Some(&[a, b]) => [a, b],
            _ => return Err(Error::UnexpectedEof),
        };
        let h = Self {
            tag,
            frames: u32_at(data, 8)?,
            width: u32_at(data, 12)?,
            height: u32_at(data, 16)?,
            fps_8_24: u32_at(data, 20)?,
            audio_codec: u16_at(data, 0x18)?,
            audio_tracks: u16_at(data, 0x1A)?,
            audio_rate: u32_at(data, 0x1C)?,
            largest_frame: u32_at(data, 0x20)?,
            codebook_offset: u32_at(data, 0x24)?,
            keyframe_index_offset: u32_at(data, 0x28)?,
            keyframe_count: u32_at(data, 0x2C)?,
        };
        if h.width == 0 || h.height == 0 {
            return Err(Error::InvalidDimensions {
                width: h.width,
                height: h.height,
            });
        }
        Ok(h)
    }

    /// File offset of the first frame (`0x34` for `N3`, else `0x30`).
    #[must_use]
    pub const fn data_offset(&self) -> usize {
        if self.tag[0] == b'N' && self.tag[1] == b'3' {
            0x34
        } else {
            0x30
        }
    }

    /// Frame rate in frames per second.
    #[must_use]
    pub fn fps(&self) -> f64 {
        f64::from(self.fps_8_24) / 16_777_216.0
    }
}

/// A `MODS` movie: header, frames, key-frame index and audio codebooks.
#[derive(Debug, Clone, Copy)]
pub struct ModsMovie<'a> {
    data: &'a [u8],
    /// The parsed header.
    pub header: ModsHeader,
}

impl<'a> ModsMovie<'a> {
    /// Parse a whole `MODS` file.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Ok(Self {
            header: ModsHeader::parse(data)?,
            data,
        })
    }

    /// The frames in file order (see [`VxdsMovie::frames`] for when it stops).
    #[must_use]
    pub fn frames(&self) -> ModsFrames<'a> {
        let h = self.header;
        let end = match h.codebook_offset {
            0 => h.keyframe_index_offset,
            c => c,
        } as usize;
        let end = if end == 0 || end > self.data.len() {
            self.data.len()
        } else {
            end
        };
        ModsFrames {
            data: self.data,
            pos: h.data_offset(),
            end,
            index: 0,
            count: h.frames,
        }
    }

    /// Key-frame index entry `i`: (frame number, file offset).
    pub fn keyframe(&self, i: u32) -> Result<(u32, u32)> {
        if i >= self.header.keyframe_count {
            return Err(Error::InvalidFrameIndex(i));
        }
        let o = self.header.keyframe_index_offset as usize + 8 * i as usize;
        Ok((u32_at(self.data, o)?, u32_at(self.data, o + 4)?))
    }

    /// The 3,124-byte Standard-audio codebook of `track` (codec 1 only).
    pub fn codebook(&self, track: u32) -> Result<&'a [u8]> {
        codebook(
            self.data,
            self.header.codebook_offset,
            u32::from(self.header.audio_tracks),
            track,
        )
    }
}

/// Iterator over the frames of a [`ModsMovie`].
#[derive(Debug, Clone)]
pub struct ModsFrames<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
    index: u32,
    count: u32,
}

impl<'a> Iterator for ModsFrames<'a> {
    type Item = Result<DsFrame<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count || self.pos >= self.end {
            return None;
        }
        let rec = (|| {
            let packets = u16_at(self.data, self.pos)?;
            let n = u16_at(self.data, self.pos + 2)? as usize;
            let payload = self
                .data
                .get(self.pos + 4..self.pos + 4 + 4 * n)
                .ok_or(Error::UnexpectedEof)?;
            Ok((n, packets, payload))
        })();
        match rec {
            Ok((n, packets, payload)) => {
                let f = DsFrame {
                    index: self.index,
                    offset: self.pos,
                    audio_packets: packets,
                    payload,
                };
                self.pos += 4 + 4 * n;
                self.index += 1;
                Some(Ok(f))
            }
            Err(e) => {
                self.pos = self.end;
                Some(Err(e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vxds(frames: &[(&[u8], u16)]) -> [u8; 128] {
        let mut d = [0u8; 128];
        d[..4].copy_from_slice(b"VXDS");
        let hdr = [frames.len() as u32, 32, 16, 15 << 16, 24, 0, 0, 0, 0, 0, 0];
        for (i, v) in hdr.iter().enumerate() {
            d[4 + 4 * i..8 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        let mut o = VXDS_HEADER_SIZE;
        for (p, k) in frames {
            d[o..o + 2].copy_from_slice(&((p.len() + 2) as u16).to_le_bytes());
            d[o + 2..o + 4].copy_from_slice(&k.to_le_bytes());
            d[o + 4..o + 4 + p.len()].copy_from_slice(p);
            o += 4 + p.len();
        }
        d
    }

    #[test]
    fn vxds_frames_walk() {
        let d = vxds(&[(&[1, 2, 3, 4], 0), (&[5, 6], 2)]);
        let m = VxdsMovie::parse(&d).unwrap();
        assert_eq!(
            (m.header.width, m.header.height, m.header.quantizer),
            (32, 16, 24)
        );
        assert_eq!(m.header.fps(), 15.0);
        let mut it = m.frames().map(Result::unwrap);
        let f = [it.next().unwrap(), it.next().unwrap()];
        assert!(it.next().is_none());
        assert_eq!(f[0].payload, &[1, 2, 3, 4]);
        assert_eq!((f[1].payload, f[1].audio_packets), (&[5u8, 6][..], 2));
    }

    #[test]
    fn audio_start_rounds_to_words() {
        assert_eq!(audio_start(0), 0);
        assert_eq!(audio_start(1), 2);
        assert_eq!(audio_start(16), 2);
        assert_eq!(audio_start(17), 4);
    }

    #[test]
    fn mods_rejects_other_magic() {
        assert!(ModsHeader::parse(b"VXDS\0\0\0\0").is_err());
        assert!(VxdsHeader::parse(b"MODS\0\0\0\0").is_err());
    }
}
