# Changelog

All notable changes to this crate. Versions follow [Semantic Versioning](https://semver.org/);
before 1.0, a minor version (0.x) may break the API and a patch version does not.

## 0.2.1

The public API is compatible with 0.2.0 (checked with cargo-semver-checks for default
features, `alloc` only and no features). Some **behaviour** changes, all toward refusing
output that does not match the retail decoders.

### Behaviour changes

- **`MODS` samples outside the retail clamp table are refused.** The retail `Vx2` inverse
  transforms clamp through a table (index -64..319; `N1` -32..287). Past it, the retail
  decoder reads whatever the game linked next to the table, so its output is undefined.
  0.2.0 clamped and went on. 0.2.1 returns the new
  `Error::OutsideRetailClampTable { frame }` for that frame. Two retail streams of the
  1,677-stream sweep do this; for example, one stream stops at frame 11 of 718 and
  another at frame 32 of 103.
- **`ds::MovieDecoder::new` refuses unknown `MODS` builds.** Tags other than `N1`/`N2`/`N3`
  are refused with `Error::InvalidHeader`. `N1` movies with an audio codec above FastAudio
  (2) are refused with `Error::InvalidCodec`, because the `N1` (`MO`) player opens only
  Standard and FastAudio.
- **`N1` video is now exact.** 0.2.0 decoded `N1` movies with the `N2`/`N3` codec build
  and no error, so their video was wrong. `ds::ModsVideoDecoder::for_tag` (new) and
  `ds::MovieDecoder` pick the build from the tag. All 68 retail `N1` streams (12,258
  frames) and the 5 `N2` movies (11,360 frames) match the retail decoders.
- **A truncated movie is an error.** `MovieDecoder::decode_next` returns
  `Error::UnexpectedEof` when the frame records end before the header's frame count.
  0.2.0 returned `Ok(None)`, so a cut file looked like a shorter movie.
- **`MovieDecoder` is latched after an error.** Once `decode_next` fails, every later call
  fails with `Error::CorruptedData`. The reference frames and audio state no longer match the
  retail decoder's, so later frames would not be exact. 0.2.0 went on decoding.
  `write_i420` still writes the last frame that decoded without error.
- **Header-controlled sizes are bounded** before anything is allocated:
  - `MODS` frame height is limited to 192 rows (`Error::InvalidDimensions`), as `VXDS`
    already was. A 52-byte header could request any amount of memory, for example
    32 GiB at height 2^24.
  - `MovieDecoder::new` refuses more than 16 audio tracks (`Error::InvalidHeader`). The
    retail maximum is 14 (`MODS`) and 2 (`VXDS`).
- `decode_adpcm2_channel_vec` checks the payload before sizing its output. The error for
  a short payload is unchanged (`UnexpectedEof`).

### Fixed

- `ModsHeader::parse` (and so `ModsMovie::parse` and `MovieDecoder::new`) panicked on the
  5-byte input `MODSN`.
- `split_vxds_audio`: `packets_per_track * tracks` overflowed `u32`. That was a panic in
  debug builds and a wrap in release; it is now `Error::CorruptedData`.
- Building a VX decoder (`VxdsVideoDecoder` / `VxgbVideoDecoder`, `new_boxed`,
  `MovieDecoder::new` on a `VXDS` movie) put the about 288 KiB frame ring on the stack.
  That took about 2 MiB of stack in debug builds and 320 KiB in release. With `alloc`, the
  ring is now on the heap, and the regression test builds all three on a 256 KiB thread.
  Without `alloc`, the ring stays inline.

### Added

- `Error::OutsideRetailClampTable { frame }` (see above). `Error` is `#[non_exhaustive]`.
- `ds::ModsVideoDecoder::for_tag` and `ds::ModsVideoDecoder::from_header(&ModsHeader)`.

### Deprecated

- `ds::ModsVideoDecoder::new`: it assumes the `N3` build, which decodes `N1` wrongly. Use
  `from_header` or `for_tag`.

### Performance

The output is byte-identical to 0.2.0 on every corpus stream outside the behaviour changes
above. Measured on the four reference streams:

| Stream | Speedup |
|---|---|
| `MODS` `N3` | 1.77× |
| `MODS` `N1` | 1.80× |
| `MODS` `N2` | 1.59× |
| `VXDS` | 1.62× |

The changes:
- slice-based motion compensation;
- 9-bit CAVLC lookup tables;
- a `leading_zeros` Exp-Golomb reader;
- a DC-only shortcut in the `MODS` IDCT.

### Other

- `#![forbid(unsafe_code)]` (was `deny`) and `#![warn(missing_docs)]`.
- `rust-version = "1.88"`.
- The README's code blocks are doctested, and the README uses the Standard Audio names. The
  DS quickstart streams a `.y4m` and one WAV per track.
- Added `CHANGELOG.md`, `tests/hostile_input.rs` (synthetic inputs only) and `fuzz/`
  (libFuzzer targets; seeds and corpora stay outside the repository).

## 0.2.0

Nintendo DS support and the GBA v2 video decoder.

- **DS containers** (`ds::VxdsMovie`, `ds::ModsMovie`): headers, frame walk, key-frame
  index and Standard codebooks. `ds::split_vxds_audio` and `ds::split_mods_audio` cut a
  frame's audio packets out after the video.
- **DS video:**
  - libVX `VXDS` (`ds::VxdsVideoDecoder`), frame-exact against the retail `VxUnpack`;
  - libMobiclip `MODS` `Vx2` (`ds::ModsVideoDecoder`), built for `N2`/`N3`;
  - `write_i420`, and `ds::y4m_header` for YUV4MPEG2 framing.
- **DS audio:**
  - FastAudio (`__FaCodec`, `ds::FastAudioDecoder`);
  - IMA-ADPCM (`ds::ImaAdpcmDecoder`);
  - PCM (`ds::decode_pcm_packet`);
  - Standard as native `i16` (`StandardAudioDecoder::decode_frame_i16`).
  - Each is byte-exact against the retail decoders.
- **Whole movies** (`ds::MovieDecoder`): video, demux and every audio track, plus
  `examples/ds_movie_export.rs`.
- **GBA v2 `VXGB` video decoder** (`VxgbVideoDecoder`). The `VXGB` header layout was
  corrected (video data at `0x0038`), which changed `VXGB_HEADER_SIZE` and `VxgbHeader`.
  That is why this release is 0.2 and not 0.1.x.
- Known issues, fixed in 0.2.1:
  - `N1` `MODS` video decodes wrongly with no error;
  - samples outside the retail clamp table are clamped instead of refused;
  - a 5-byte `MODS` input panics;
  - `MODS` height is unbounded.

## 0.1.1

- The GBA v2 audio codec is renamed from "FastAudio" to Standard Audio (`__SxCodec`):
  `StandardAudioDecoder`, `StandardAudioCodebook` and `STANDARD_AUDIO_*`.
- The old `FastAudio*` / `FASTAUDIO_*` / `fastaudio_*` names remain as deprecated aliases.
- Added a 128-sample `i16` decode API for the DS.

## 0.1.0

- First release: GBA v1 audio and BGR555 video, GBA v2 `VXGB`/`VX++` containers, the GBA
  Matrix mapper, `SFCD` archives, Standard Audio, and generation detection for the retail
  *Game Boy Advance Video* cartridges.
