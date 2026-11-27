//! Mobiclip GBA v1 container: 32-byte stream header, frame tables, and
//! zero-allocation stream views over a ROM or standalone stream buffer.

use crate::error::{Error, Result};

/// Byte length of the little-endian Mobiclip v1 stream header.
pub const HEADER_SIZE: usize = 32;

fn read_u16(data: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or(Error::UnexpectedEof)?;
    let b = data.get(off..end).ok_or(Error::UnexpectedEof)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32(data: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::UnexpectedEof)?;
    let b = data.get(off..end).ok_or(Error::UnexpectedEof)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Parsed 32-byte little-endian Mobiclip GBA v1 stream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MobiclipHeader {
    /// Frame width in pixels (multiple of 8, at most 288).
    pub width: u32,
    /// Frame height in pixels (multiple of 8).
    pub height: u32,
    /// Raw IEEE-754 bits of the frame rate.
    pub fps_bits: u32,
    /// Total number of video frames.
    pub num_video_frames: u32,
    /// Total number of audio frames (0 if silent).
    pub num_audio_frames: u32,
    /// Audio channel count: 0 = silent, 1 = mono, 2 = stereo.
    pub audio_channels: u32,
    /// Audio sample rate in Hz (0 if silent).
    pub audio_sample_rate: u32,
    /// Audio codec id: 0 = PCM16 to PCM8, 1 = unused stub, 2 = 2-bit ADPCM.
    pub audio_codec_id: u32,
}

impl MobiclipHeader {
    /// Parse and validate a header at the start of `data`.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < HEADER_SIZE {
            return Err(Error::UnexpectedEof);
        }
        let header = Self {
            width: read_u32(data, 0)?,
            height: read_u32(data, 4)?,
            fps_bits: read_u32(data, 8)?,
            num_video_frames: read_u32(data, 12)?,
            num_audio_frames: read_u32(data, 16)?,
            audio_channels: read_u32(data, 20)?,
            audio_sample_rate: read_u32(data, 24)?,
            audio_codec_id: read_u32(data, 28)?,
        };
        header.validate()?;
        Ok(header)
    }

    /// Validate header fields against the v1 structural rules.
    pub fn validate(&self) -> Result<()> {
        if !(64..=288).contains(&self.width) || !self.width.is_multiple_of(8) {
            return Err(Error::InvalidHeader("width"));
        }
        if !(48..=160).contains(&self.height) || !self.height.is_multiple_of(8) {
            return Err(Error::InvalidHeader("height"));
        }
        let fps = self.fps();
        if !(5.0..=60.0).contains(&fps) {
            return Err(Error::InvalidHeader("fps"));
        }
        if !(2..=200_000).contains(&self.num_video_frames) {
            return Err(Error::InvalidHeader("num_video_frames"));
        }
        if self.num_audio_frames > 200_000 {
            return Err(Error::InvalidHeader("num_audio_frames"));
        }
        if self.audio_channels > 2 {
            return Err(Error::InvalidHeader("audio_channels"));
        }
        if self.audio_channels > 0 && !(4_000..=48_000).contains(&self.audio_sample_rate) {
            return Err(Error::InvalidHeader("audio_sample_rate"));
        }
        if self.audio_channels == 0 && self.audio_sample_rate != 0 {
            return Err(Error::InvalidHeader("audio_sample_rate"));
        }
        if self.audio_codec_id > 16 {
            return Err(Error::InvalidHeader("audio_codec_id"));
        }
        Ok(())
    }

    /// Frame rate in frames per second.
    #[must_use]
    pub fn fps(&self) -> f32 {
        f32::from_bits(self.fps_bits)
    }

    /// Whether this stream carries an audio track.
    #[must_use]
    pub const fn has_audio(&self) -> bool {
        self.audio_channels != 0
    }
}

/// Zero-allocation view over one Mobiclip GBA v1 stream inside `data`.
///
/// The view borrows the frame type/size tables and the concatenated frame
/// payloads; individual frames are sliced on demand with no copying.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MobiclipStreamView<'a> {
    /// Stream header.
    pub header: MobiclipHeader,
    /// Byte offset of the stream within the scanned buffer.
    pub offset: usize,
    /// Video frame type bytes (0 = I, 1 = P, 2 = P + deblock), one per frame.
    pub video_frame_types: &'a [u8],
    /// Maximum single video frame size in bytes.
    pub video_max_frame_size: u16,
    video_sizes: &'a [u8],
    video_data: &'a [u8],
    /// Maximum single audio frame size in bytes (0 if silent).
    pub audio_max_frame_size: u16,
    audio_sizes: &'a [u8],
    audio_data: &'a [u8],
    /// Total byte length of the stream, header included.
    pub total_size: usize,
}

impl<'a> MobiclipStreamView<'a> {
    /// Parse a stream at `offset` within `data`, validating every table.
    pub fn parse_at(data: &'a [u8], offset: usize) -> Result<Self> {
        let rest = data.get(offset..).ok_or(Error::UnexpectedEof)?;
        let header = MobiclipHeader::parse(rest)?;
        let nvf = header.num_video_frames as usize;
        let naf = header.num_audio_frames as usize;
        let mut pos = HEADER_SIZE;

        let v_type_size = read_u32(rest, pos)? as usize;
        pos = pos.checked_add(4).ok_or(Error::UnexpectedEof)?;
        if v_type_size < nvf {
            return Err(Error::CorruptedData("video type table"));
        }
        let v_type_end = pos.checked_add(v_type_size).ok_or(Error::UnexpectedEof)?;
        let v_types = rest.get(pos..v_type_end).ok_or(Error::UnexpectedEof)?;
        if let Some(&bad) = v_types[..nvf].iter().find(|&&t| t > 2) {
            return Err(Error::InvalidFrameType(bad));
        }
        let video_frame_types = &v_types[..nvf];
        pos = v_type_end;

        let v_size_table = read_u32(rest, pos)? as usize;
        let v_data_size = read_u32(rest, pos.checked_add(4).ok_or(Error::UnexpectedEof)?)? as usize;
        pos = pos.checked_add(8).ok_or(Error::UnexpectedEof)?;
        if v_size_table < 2 + 2 * nvf {
            return Err(Error::CorruptedData("video size table"));
        }
        let video_max_frame_size = read_u16(rest, pos)?;
        let v_sizes_start = pos.checked_add(2).ok_or(Error::UnexpectedEof)?;
        let v_sizes_end = pos.checked_add(v_size_table).ok_or(Error::UnexpectedEof)?;
        let video_sizes = rest
            .get(v_sizes_start..v_sizes_end)
            .ok_or(Error::UnexpectedEof)?;
        pos = v_sizes_end;
        let v_data_end = pos.checked_add(v_data_size).ok_or(Error::UnexpectedEof)?;
        let video_data = rest.get(pos..v_data_end).ok_or(Error::UnexpectedEof)?;
        if Self::sum_sizes(video_sizes, nvf)? != v_data_size {
            return Err(Error::CorruptedData("video data size"));
        }
        pos = v_data_end;

        let (audio_max_frame_size, audio_sizes, audio_data): (u16, &[u8], &[u8]) =
            if header.has_audio() {
                let a_type_size = read_u32(rest, pos)? as usize;
                pos = pos
                    .checked_add(4)
                    .and_then(|v| v.checked_add(a_type_size))
                    .ok_or(Error::UnexpectedEof)?;
                let a_size_table = read_u32(rest, pos)? as usize;
                let a_data_size =
                    read_u32(rest, pos.checked_add(4).ok_or(Error::UnexpectedEof)?)? as usize;
                pos = pos.checked_add(8).ok_or(Error::UnexpectedEof)?;
                if a_size_table < 2 + 2 * naf {
                    return Err(Error::CorruptedData("audio size table"));
                }
                let max = read_u16(rest, pos)?;
                let a_sizes_start = pos.checked_add(2).ok_or(Error::UnexpectedEof)?;
                let a_sizes_end = pos.checked_add(a_size_table).ok_or(Error::UnexpectedEof)?;
                let sizes = rest
                    .get(a_sizes_start..a_sizes_end)
                    .ok_or(Error::UnexpectedEof)?;
                pos = a_sizes_end;
                let a_data_end = pos.checked_add(a_data_size).ok_or(Error::UnexpectedEof)?;
                let payload = rest.get(pos..a_data_end).ok_or(Error::UnexpectedEof)?;
                if Self::sum_sizes(sizes, naf)? != a_data_size {
                    return Err(Error::CorruptedData("audio data size"));
                }
                pos = a_data_end;
                (max, sizes, payload)
            } else {
                (0, &[][..], &[][..])
            };

        Ok(Self {
            header,
            offset,
            video_frame_types,
            video_max_frame_size,
            video_sizes,
            video_data,
            audio_max_frame_size,
            audio_sizes,
            audio_data,
            total_size: pos,
        })
    }

    fn sum_sizes(sizes: &[u8], count: usize) -> Result<usize> {
        let mut total = 0usize;
        for i in 0..count {
            let sz = read_u16(sizes, i * 2)? as usize;
            total = total.checked_add(sz).ok_or(Error::UnexpectedEof)?;
        }
        Ok(total)
    }

    fn frame_size(sizes: &[u8], index: usize) -> Result<u16> {
        read_u16(sizes, index * 2)
    }

    fn frame_at<'s>(sizes: &[u8], data: &'s [u8], count: usize, index: u32) -> Result<&'s [u8]> {
        if (index as usize) >= count {
            return Err(Error::InvalidFrameIndex(index));
        }
        let mut off = 0usize;
        for i in 0..index as usize {
            let sz = Self::frame_size(sizes, i)? as usize;
            off = off.checked_add(sz).ok_or(Error::UnexpectedEof)?;
        }
        let size = Self::frame_size(sizes, index as usize)? as usize;
        let end = off.checked_add(size).ok_or(Error::UnexpectedEof)?;
        data.get(off..end).ok_or(Error::UnexpectedEof)
    }

    /// Compressed bytes of video frame `index`.
    ///
    /// The stream stores only frame sizes, so this sums the sizes of every earlier frame:
    /// it costs O(`index`), and calling it for every frame is O(n²). Use
    /// [`Self::video_frames`] to walk the frames in linear time.
    pub fn video_frame(&self, index: u32) -> Result<&'a [u8]> {
        Self::frame_at(
            self.video_sizes,
            self.video_data,
            self.header.num_video_frames as usize,
            index,
        )
    }

    /// Compressed bytes of audio frame `index`.
    ///
    /// The stream stores only frame sizes, so this sums the sizes of every earlier frame:
    /// it costs O(`index`), and calling it for every frame is O(n²). Use
    /// [`Self::audio_frames`] to walk the frames in linear time.
    pub fn audio_frame(&self, index: u32) -> Result<&'a [u8]> {
        Self::frame_at(
            self.audio_sizes,
            self.audio_data,
            self.header.num_audio_frames as usize,
            index,
        )
    }

    /// Frame type (0, 1, or 2) of video frame `index`.
    pub fn video_frame_type(&self, index: u32) -> Result<u8> {
        self.video_frame_types
            .get(index as usize)
            .copied()
            .ok_or(Error::InvalidFrameIndex(index))
    }

    /// Iterator over all compressed video frames in order.
    #[must_use]
    pub fn video_frames(&self) -> FrameIter<'a> {
        FrameIter {
            sizes: self.video_sizes,
            data: self.video_data,
            count: self.header.num_video_frames as usize,
            index: 0,
            offset: 0,
        }
    }

    /// Iterator over all compressed audio frames in order.
    #[must_use]
    pub fn audio_frames(&self) -> FrameIter<'a> {
        FrameIter {
            sizes: self.audio_sizes,
            data: self.audio_data,
            count: self.header.num_audio_frames as usize,
            index: 0,
            offset: 0,
        }
    }
}

/// Iterator over compressed frames of one track without allocation.
#[derive(Debug, Clone, Copy)]
pub struct FrameIter<'a> {
    sizes: &'a [u8],
    data: &'a [u8],
    count: usize,
    index: usize,
    offset: usize,
}

impl<'a> Iterator for FrameIter<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count {
            return None;
        }
        let size = read_u16(self.sizes, self.index * 2).ok()? as usize;
        let end = self.offset.checked_add(size)?;
        let frame = self.data.get(self.offset..end)?;
        self.offset = end;
        self.index += 1;
        Some(frame)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.count - self.index;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for FrameIter<'_> {}

/// Summary of one stream found by [`scan_mobiclip_streams`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamInfo {
    /// Byte offset of the stream within the scanned buffer.
    pub offset: usize,
    /// Stream header.
    pub header: MobiclipHeader,
    /// Total byte length of the stream, header included.
    pub total_size: usize,
}

/// Scan a ROM image for structurally valid Mobiclip GBA v1 streams.
///
/// Every 4-byte-aligned offset whose header and frame tables validate
/// (including exact size-table sums) is reported; random data yields no
/// matches. Streams are returned in file order without overlap.
#[cfg(feature = "alloc")]
#[must_use]
pub fn scan_mobiclip_streams(rom: &[u8]) -> alloc::vec::Vec<StreamInfo> {
    let mut out = alloc::vec::Vec::new();
    let mut pos = 0usize;
    while pos + HEADER_SIZE <= rom.len() {
        match MobiclipStreamView::parse_at(rom, pos) {
            Ok(view) if view.total_size > 0 => {
                out.push(StreamInfo {
                    offset: pos,
                    header: view.header,
                    total_size: view.total_size,
                });
                pos += view.total_size;
                // Keep 4-byte alignment after a stream.
                pos = pos.next_multiple_of(4).min(rom.len());
            }
            _ => pos += 4,
        }
    }
    out
}
