//! GBA Video v2 containers (`VXGB` / `VX++`), 64 MiB GBA Matrix bank-switching
//! mapper, and Majesco `SFCD` archive parser.

use crate::error::{Error, Result};
use crate::v2::audio::{StandardAudioCodebook, StandardAudioDecoder, STANDARD_AUDIO_CODEBOOK_SIZE};

/// FourCC magic for single-movie 64 MiB Mobiclip GBA v2 streams (*Shrek*,
/// *Shrek 2*, *Shark Tale*).
pub const MAGIC_VXGB: [u8; 4] = *b"VXGB";

/// FourCC magic for multi-movie 64 MiB Mobiclip GBA v2 streams (*Shrek + Shark Tale*).
pub const MAGIC_VXPP: [u8; 4] = *b"VX++";

/// FourCC magic for late Majesco GBA Video file archives (`*.mmstr`, `main.bin`).
pub const MAGIC_SFCD: [u8; 4] = *b"SFCD";

/// Byte size of one GBA Matrix hardware sector (`512` bytes).
pub const MATRIX_SECTOR_SIZE: usize = 512;

/// Write-only GBA Matrix bank-control register base (`+0x00` cmd, `+0x04` paddr,
/// `+0x08` vaddr, `+0x0C` 512-byte sector count).
pub const MATRIX_REG_CTRL: u32 = 0x0880_0180;

/// Read-only GBA Matrix status register (`bit 12` = busy).
pub const MATRIX_REG_STATUS: u32 = 0x0800_0180;

/// Busy bit mask polled on [`MATRIX_REG_STATUS`].
pub const MATRIX_BUSY_MASK: u32 = 0x1000;

/// Byte length of the `VXGB` / `VX++` fixed stream header (`56` bytes, `+0x00..+0x37`).
pub const VXGB_HEADER_SIZE: usize = 56;

/// Byte offset of the contiguous video bitstream relative to the start of a
/// `VXGB` / `VX++` stream (`+0x0038`, immediately after the 56-byte header).
pub const VXGB_VIDEO_DATA_OFFSET: usize = 0x0038;

fn read_u16_le(data: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).ok_or(Error::UnexpectedEof)?;
    let b = data.get(off..end).ok_or(Error::UnexpectedEof)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32_le(data: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).ok_or(Error::UnexpectedEof)?;
    let b = data.get(off..end).ok_or(Error::UnexpectedEof)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Hardware-accurate model of the 64 MiB **GBA Matrix** cartridge mapper.
///
/// The 64 MiB DreamWorks *Game Boy Advance Video* cartridges (`MSKE`, `M2SE`,
/// `MSAE`, `MSTE`) store linear 64 MiB ROM data (`0x0000_0000..0x03FF_FFFF`)
/// accessed on GBA hardware by writing `(paddr, vaddr, sector_count, cmd)` to
/// `0x0880_0180..0x0880_018C` and polling `0x0800_0180 & 0x1000`.
///
/// This mapper both exposes clean linear byte reads over a 64 MiB `.gba` image
/// and faithfully simulates the hardware sector-window transfer into a 4 KiB
/// virtual window (`0x0800_1000..0x0800_1FFF`).
#[derive(Debug, Clone)]
pub struct GbaMatrixMapper<'a> {
    rom: &'a [u8],
    /// Virtual window (`0x0800_1000..0x0800_1FFF`, 4 KiB = 8 sectors).
    window: [u8; 0x1000],
}

impl<'a> GbaMatrixMapper<'a> {
    /// Wrap a linear GBA ROM image (32 MiB or 64 MiB).
    #[must_use]
    pub const fn new(rom: &'a [u8]) -> Self {
        Self {
            rom,
            window: [0u8; 0x1000],
        }
    }

    /// Underlying ROM length in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.rom.len()
    }

    /// Whether the underlying ROM slice is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rom.is_empty()
    }

    /// Convert a hardware GBA physical ROM bus address (`0x0800_0000..=0x0BFF_FFFF`)
    /// to a linear byte offset within the 64 MiB `.gba` file.
    #[inline]
    #[must_use]
    pub const fn bus_addr_to_offset(bus_addr: u32) -> Option<usize> {
        if bus_addr >= 0x0800_0000 && bus_addr < 0x0C00_0000 {
            Some((bus_addr - 0x0800_0000) as usize)
        } else {
            None
        }
    }

    /// Read a contiguous slice at linear physical `offset` (up to 64 MiB).
    pub fn read_linear(&self, offset: usize, len: usize) -> Result<&'a [u8]> {
        let end = offset.checked_add(len).ok_or(Error::UnexpectedEof)?;
        self.rom.get(offset..end).ok_or(Error::UnexpectedEof)
    }

    /// Simulate a hardware Matrix sector-map command (`[0x0880_0184] = paddr`,
    /// `[0x0880_0188] = vaddr`, `[0x0880_018C] = sector_count`, `[0x0880_0180] = cmd`).
    ///
    /// Copies `sector_count * 512` bytes from 512-byte-aligned `paddr` into the
    /// virtual window slot `(vaddr & 0x0FFF)` (supporting `0x0800_1000..0x0800_1FFF`).
    pub fn map_sectors(&mut self, paddr: u32, vaddr: u32, sector_count: u32) -> Result<()> {
        let phys_off = Self::bus_addr_to_offset(paddr & !0x1FF)
            .ok_or(Error::CorruptedData("matrix paddr out of 64 MiB ROM range"))?;
        let win_off = (vaddr as usize)
            .checked_sub(0x0800_1000)
            .ok_or(Error::CorruptedData("matrix vaddr out of 4 KiB window"))?;
        let byte_len = (sector_count as usize)
            .checked_mul(MATRIX_SECTOR_SIZE)
            .ok_or(Error::CorruptedData("matrix sector_count overflow"))?;
        let win_end = win_off
            .checked_add(byte_len)
            .ok_or(Error::CorruptedData("matrix window overflow"))?;
        if win_end > self.window.len() {
            return Err(Error::CorruptedData("matrix vaddr out of 4 KiB window"));
        }
        let src = self.read_linear(phys_off, byte_len)?;
        self.window[win_off..win_end].copy_from_slice(src);
        Ok(())
    }

    /// Borrow the 4 KiB virtual ROM window (`0x0800_1000..0x0800_1FFF`).
    #[must_use]
    pub const fn window(&self) -> &[u8; 0x1000] {
        &self.window
    }
}

/// Parsed 56-byte Mobiclip GBA v2 (`VXGB` / `VX++`) stream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VxgbHeader {
    /// FourCC magic: [`MAGIC_VXGB`] (`b"VXGB"`) or [`MAGIC_VXPP`] (`b"VX++"`).
    pub magic: [u8; 4],
    /// Total number of video frames in the stream.
    pub num_frames: u32,
    /// Frame width in pixels (240 in all retail DreamWorks carts).
    pub width: u32,
    /// Frame height in pixels (160 in single-movie carts, 112 in 2-in-1 movies).
    pub height: u32,
    /// DirectSound audio playback sample rate in Hz (`12_483` in retail carts).
    pub audio_sample_rate: u32,
    /// Quantizer / stream parameter word at `+0x14` (`32`/`34` for `VXGB`, `0` for `VX++`).
    pub quant_param: u32,
    /// Audio/video ring buffer size word at `+0x18` (typically `0x4000`).
    pub buffer_size: u32,
    /// Relative byte offset from stream start to the Standard Audio codebook + track.
    pub audio_offset: u32,
    /// Relative byte offset from stream start to the chapter/scene table.
    pub chapter_offset: u32,
    /// Metadata word at `+0x24` (frame/audio sync count).
    pub sync_count: u32,
    /// Relative byte offset from stream start to the keyframe seek table.
    pub seek_offset: u32,
    /// Number of 16-byte keyframe seek entries at `seek_offset`.
    pub seek_count: u32,
    /// Stream metadata word 0 at `+0x30`.
    pub meta_word_0: u32,
    /// Stream metadata word 1 at `+0x34`.
    pub meta_word_1: u32,
}

impl VxgbHeader {
    /// Parse and structurally validate a `VXGB` or `VX++` header at `data[0..56]`.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < VXGB_HEADER_SIZE {
            return Err(Error::UnexpectedEof);
        }
        let magic = [data[0], data[1], data[2], data[3]];
        if magic != MAGIC_VXGB && magic != MAGIC_VXPP {
            return Err(Error::InvalidHeader("vxgb magic"));
        }
        let header = Self {
            magic,
            num_frames: read_u32_le(data, 0x04)?,
            width: read_u32_le(data, 0x08)?,
            height: read_u32_le(data, 0x0C)?,
            audio_sample_rate: read_u32_le(data, 0x10)?,
            quant_param: read_u32_le(data, 0x14)?,
            buffer_size: read_u32_le(data, 0x18)?,
            audio_offset: read_u32_le(data, 0x1C)?,
            chapter_offset: read_u32_le(data, 0x20)?,
            sync_count: read_u32_le(data, 0x24)?,
            seek_offset: read_u32_le(data, 0x28)?,
            seek_count: read_u32_le(data, 0x2C)?,
            meta_word_0: read_u32_le(data, 0x30)?,
            meta_word_1: read_u32_le(data, 0x34)?,
        };
        header.validate()?;
        Ok(header)
    }

    /// Validate structural invariants of a `VXGB` / `VX++` stream header.
    pub fn validate(&self) -> Result<()> {
        if self.magic != MAGIC_VXGB && self.magic != MAGIC_VXPP {
            return Err(Error::InvalidHeader("vxgb magic"));
        }
        if !(64..=288).contains(&self.width) || !self.width.is_multiple_of(8) {
            return Err(Error::InvalidHeader("vxgb width"));
        }
        if !(48..=160).contains(&self.height) || !self.height.is_multiple_of(8) {
            return Err(Error::InvalidHeader("vxgb height"));
        }
        if self.num_frames == 0 || self.num_frames > 500_000 {
            return Err(Error::InvalidHeader("vxgb num_frames"));
        }
        if !(4_000..=48_000).contains(&self.audio_sample_rate) {
            return Err(Error::InvalidHeader("vxgb audio_sample_rate"));
        }
        if (self.audio_offset as usize) < VXGB_VIDEO_DATA_OFFSET
            || !self.audio_offset.is_multiple_of(MATRIX_SECTOR_SIZE as u32)
        {
            return Err(Error::InvalidHeader("vxgb audio_offset"));
        }
        if self.chapter_offset < self.audio_offset {
            return Err(Error::InvalidHeader("vxgb chapter_offset"));
        }
        Ok(())
    }
}

/// Zero-copy view over one Mobiclip GBA v2 (`VXGB` / `VX++`) stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VxgbStreamView<'a> {
    /// Parsed 48-byte stream header.
    pub header: VxgbHeader,
    /// Byte offset of the stream within the scanned ROM buffer.
    pub offset: usize,
    stream: &'a [u8],
}

impl<'a> VxgbStreamView<'a> {
    /// Parse a `VXGB` / `VX++` stream starting at `offset` within `rom`.
    pub fn parse_at(rom: &'a [u8], offset: usize) -> Result<Self> {
        let rest = rom.get(offset..).ok_or(Error::UnexpectedEof)?;
        let header = VxgbHeader::parse(rest)?;
        let aud_off = header.audio_offset as usize;
        let ch_off = header.chapter_offset as usize;
        let aud_cb_end = aud_off
            .checked_add(STANDARD_AUDIO_CODEBOOK_SIZE)
            .ok_or(Error::UnexpectedEof)?;
        if rest.len() < ch_off || aud_cb_end > ch_off {
            return Err(Error::UnexpectedEof);
        }
        Ok(Self {
            header,
            offset,
            stream: rest,
        })
    }

    /// Raw video track payload (`+0x0038..header.audio_offset`).
    #[must_use]
    pub fn video_data(&self) -> &'a [u8] {
        &self.stream[VXGB_VIDEO_DATA_OFFSET..self.header.audio_offset as usize]
    }

    /// Raw 3,124-byte (`0x0C34`) Standard Audio (`__SxCodec`) VQ codebook header.
    #[must_use]
    pub fn standard_audio_codebook_bytes(&self) -> &'a [u8] {
        let start = self.header.audio_offset as usize;
        &self.stream[start..start + STANDARD_AUDIO_CODEBOOK_SIZE]
    }

    /// Packed Standard Audio packet stream (`header.audio_offset + 0x0C34 .. header.chapter_offset`).
    #[must_use]
    pub fn standard_audio_packets(&self) -> &'a [u8] {
        let start = self.header.audio_offset as usize + STANDARD_AUDIO_CODEBOOK_SIZE;
        let end = self.header.chapter_offset as usize;
        &self.stream[start..end]
    }

    /// Construct a ready-to-use [`StandardAudioDecoder`] initialized with this
    /// stream's VQ codebook.
    pub fn standard_audio_decoder(&self) -> Result<StandardAudioDecoder> {
        let cb = StandardAudioCodebook::parse(self.standard_audio_codebook_bytes())?;
        Ok(StandardAudioDecoder::new(cb))
    }

    /// Deprecated alias for [`Self::standard_audio_codebook_bytes`].
    #[deprecated(since = "0.1.1", note = "renamed to standard_audio_codebook_bytes")]
    #[must_use]
    pub fn fastaudio_codebook_bytes(&self) -> &'a [u8] {
        self.standard_audio_codebook_bytes()
    }

    /// Deprecated alias for [`Self::standard_audio_packets`].
    #[deprecated(since = "0.1.1", note = "renamed to standard_audio_packets")]
    #[must_use]
    pub fn fastaudio_packets(&self) -> &'a [u8] {
        self.standard_audio_packets()
    }

    /// Deprecated alias for [`Self::standard_audio_decoder`].
    #[deprecated(since = "0.1.1", note = "renamed to standard_audio_decoder")]
    pub fn fastaudio_decoder(&self) -> Result<StandardAudioDecoder> {
        self.standard_audio_decoder()
    }

    /// Number of chapters listed in the chapter table at `header.chapter_offset`.
    pub fn chapter_count(&self) -> Result<u32> {
        read_u32_le(self.stream, self.header.chapter_offset as usize)
    }

    /// Starting frame number of chapter `index`.
    pub fn chapter_start_frame(&self, index: u32) -> Result<u32> {
        let count = self.chapter_count()?;
        if index >= count {
            return Err(Error::InvalidFrameIndex(index));
        }
        let off = (self.header.chapter_offset as usize)
            .checked_add(4)
            .and_then(|v| v.checked_add((index as usize).checked_mul(4)?))
            .ok_or(Error::UnexpectedEof)?;
        read_u32_le(self.stream, off)
    }

    /// Read keyframe seek entry `index` at `header.seek_offset`.
    ///
    /// Returns `(frame_idx, video_bit_offset, audio_byte_offset)` where:
    /// - `frame_idx`: 0-based video frame number of the keyframe.
    /// - `video_bit_offset`: exact bit offset from `+0x0038` ([`VXGB_VIDEO_DATA_OFFSET`]).
    /// - `audio_byte_offset`: byte offset from `header.audio_offset` (`0x0C34` for frame 0).
    pub fn seek_entry(&self, index: u32) -> Result<(u32, u32, u32)> {
        if index >= self.header.seek_count {
            return Err(Error::InvalidFrameIndex(index));
        }
        let off = (self.header.seek_offset as usize)
            .checked_add(
                (index as usize)
                    .checked_mul(16)
                    .ok_or(Error::UnexpectedEof)?,
            )
            .ok_or(Error::UnexpectedEof)?;
        let frame_idx = read_u32_le(self.stream, off)?;
        let video_bit_offset = read_u32_le(self.stream, off + 4)?;
        let audio_byte_offset = read_u32_le(self.stream, off + 8)?;
        let _reserved = read_u32_le(self.stream, off + 12)?;
        Ok((frame_idx, video_bit_offset, audio_byte_offset))
    }
}

/// Summary of one `VXGB` / `VX++` stream found by [`scan_vxgb_streams`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VxgbStreamInfo {
    /// Byte offset of the stream within the scanned ROM.
    pub offset: usize,
    /// Parsed `VXGB` / `VX++` header.
    pub header: VxgbHeader,
}

/// Scan a 32 MiB or 64 MiB GBA ROM image at 512-byte sector boundaries for
/// structurally valid Mobiclip GBA v2 (`VXGB` / `VX++`) streams.
#[cfg(feature = "alloc")]
#[must_use]
pub fn scan_vxgb_streams(rom: &[u8]) -> alloc::vec::Vec<VxgbStreamInfo> {
    let mut out = alloc::vec::Vec::new();
    let mut off = 0usize;
    while off + VXGB_HEADER_SIZE <= rom.len() {
        let tag = &rom[off..off + 4];
        if tag == MAGIC_VXGB || tag == MAGIC_VXPP {
            if let Ok(view) = VxgbStreamView::parse_at(rom, off) {
                out.push(VxgbStreamInfo {
                    offset: off,
                    header: view.header,
                });
            }
        }
        off += MATRIX_SECTOR_SIZE;
    }
    out
}

/// One file entry inside a late Majesco `SFCD` archive (`*.mmstr`, `main.bin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SfcdEntry<'a> {
    /// NUL-terminated ASCII filename (for example `"movie_1.mmstr"`).
    pub name: &'a str,
    /// Byte length of the file payload.
    pub size: usize,
    /// Absolute byte offset of the file payload within the ROM buffer.
    pub offset: usize,
    /// File payload slice.
    pub data: &'a [u8],
}

/// Zero-allocation parser for late Majesco GBA Video `SFCD` archives.
///
/// Present in 10 retail GBA Video cartridges (`MCME`, `MCNE`, `MCPE`, `MCSE`,
/// `MC2E`, `MDCE`, `MDSE`, `MDBE`, `MN2E`, `MS3E`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfcdArchive<'a> {
    rom: &'a [u8],
    archive_offset: usize,
    data_base: usize,
    file_count: usize,
}

impl<'a> SfcdArchive<'a> {
    /// Parse an `SFCD` archive at `offset` within `rom`.
    pub fn parse_at(rom: &'a [u8], offset: usize) -> Result<Self> {
        let hdr_end = offset.checked_add(12).ok_or(Error::UnexpectedEof)?;
        let hdr = rom.get(offset..hdr_end).ok_or(Error::UnexpectedEof)?;
        if hdr[0..4] != MAGIC_SFCD {
            return Err(Error::InvalidHeader("sfcd magic"));
        }
        let dir_size = read_u16_le(hdr, 4)? as usize;
        let file_count = read_u32_le(hdr, 8)? as usize;
        if file_count == 0 || file_count > 64 {
            return Err(Error::InvalidHeader("sfcd file_count"));
        }
        let data_base = offset
            .checked_add(8)
            .and_then(|v| v.checked_add(dir_size))
            .ok_or(Error::UnexpectedEof)?;
        if data_base > rom.len() {
            return Err(Error::UnexpectedEof);
        }
        Ok(Self {
            rom,
            archive_offset: offset,
            data_base,
            file_count,
        })
    }

    /// Locate the first valid `SFCD` header within the first 64 KiB of `rom`.
    #[must_use]
    pub fn find_in_rom(rom: &'a [u8]) -> Option<Self> {
        let limit = rom.len().min(0x10000);
        let mut pos = 0usize;
        while pos + 12 <= limit {
            if rom[pos..pos + 4] == MAGIC_SFCD {
                if let Ok(arch) = Self::parse_at(rom, pos) {
                    return Some(arch);
                }
            }
            pos += 4;
        }
        None
    }

    /// Number of files stored in this `SFCD` archive.
    #[must_use]
    pub const fn file_count(&self) -> usize {
        self.file_count
    }

    /// Byte offset of the `SFCD` header within the ROM.
    #[must_use]
    pub const fn archive_offset(&self) -> usize {
        self.archive_offset
    }

    /// Iterate over every file entry in the archive.
    #[must_use]
    pub fn entries(&self) -> SfcdEntryIter<'a> {
        SfcdEntryIter {
            rom: self.rom,
            pos: self.archive_offset + 12,
            data_base: self.data_base,
            remaining: self.file_count,
        }
    }
}

/// Iterator over [`SfcdEntry`] items in an [`SfcdArchive`].
#[derive(Debug, Clone, Copy)]
pub struct SfcdEntryIter<'a> {
    rom: &'a [u8],
    pos: usize,
    data_base: usize,
    remaining: usize,
}

impl<'a> Iterator for SfcdEntryIter<'a> {
    type Item = Result<SfcdEntry<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let Some(name_start) = self.pos.checked_add(8) else {
            return Some(Err(Error::CorruptedData("sfcd directory overflow")));
        };
        if name_start > self.data_base {
            return Some(Err(Error::CorruptedData("sfcd directory truncated")));
        }
        let size = match read_u32_le(self.rom, self.pos) {
            Ok(v) => v as usize,
            Err(e) => return Some(Err(e)),
        };
        let rel_off = match read_u32_le(self.rom, self.pos + 4) {
            Ok(v) => v as usize,
            Err(e) => return Some(Err(e)),
        };
        let Some(nul_rel) = self
            .rom
            .get(name_start..self.data_base)
            .and_then(|s| s.iter().position(|&b| b == 0))
        else {
            return Some(Err(Error::CorruptedData("sfcd unterminated filename")));
        };
        let name_bytes = &self.rom[name_start..name_start + nul_rel];
        let name = match core::str::from_utf8(name_bytes) {
            Ok(s) => s,
            Err(_) => return Some(Err(Error::CorruptedData("sfcd non-utf8 filename"))),
        };
        self.pos = (name_start + nul_rel + 1).next_multiple_of(4);

        let Some(abs_off) = self.data_base.checked_add(rel_off) else {
            return Some(Err(Error::UnexpectedEof));
        };
        let Some(end) = abs_off.checked_add(size) else {
            return Some(Err(Error::UnexpectedEof));
        };
        let Some(data) = self.rom.get(abs_off..end) else {
            return Some(Err(Error::UnexpectedEof));
        };
        Some(Ok(SfcdEntry {
            name,
            size,
            offset: abs_off,
            data,
        }))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for SfcdEntryIter<'_> {}
