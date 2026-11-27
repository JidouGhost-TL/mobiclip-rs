# mobiclip

[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#license)
[![no_std](https://img.shields.io/badge/no__std-compatible-success.svg)](#features)

**Pure Rust, zero-dependency decoder for ActImagine Mobiclip: GBA v1 audio + BGR555 video, GBA v2 `VXGB`/`VX++` video + audio, GBA Video containers, and Nintendo DS VX (`VXDS`) and Mobiclip (`MODS`) movies (video and every audio codec).**

> **Looking for a ready-to-use GBA reverse-engineering CLI?** Explore **[gbakit](https://github.com/JidouGhost-TL/gbakit)** for corpus-wide GBA ROM scanning, audio/video extraction, and tooling across the entire gbakit ecosystem.

This crate implements the **ActImagine Mobiclip GBA v1** codec found in 35 retail GBA games (188 verified streams) and **ActImagine Mobiclip GBA v2** (`VXGB` / `VX++` container, 64 MiB GBA Matrix mapper, and byte-exact **Standard Audio** (`__SxCodec`) LPC/CELP decoder) from the 64 MiB DreamWorks *Game Boy Advance Video* cartridges, plus full generation detection across all 32 retail *Game Boy Advance Video* cartridges, and the Nintendo DS libVX (`VXDS`) and libMobiclip (`MODS`) movie formats — with byte-exact ARM7TDMI golden tests, `no_std` support, and zero external dependencies.

## Features

- **Zero external dependencies** (`[dependencies]` is empty), `#![forbid(unsafe_code)]`
- `#![cfg_attr(not(feature = "std"), no_std)]` with `std` (default) and `alloc` cargo features
- Minimum supported Rust version: 1.88
- Dual-licensed `MIT OR Apache-2.0`

## Installation

```toml
[dependencies]
mobiclip = "0.2.1"
```

| Feature | Default | What it adds |
|---|---|---|
| `std` | yes | `std::error::Error` for `Error`; implies `alloc` |
| `alloc` | via `std` | `ds::ModsVideoDecoder`, `ds::MovieDecoder`, `ds::y4m_header`, the ROM stream scanners, `new_boxed` and the other `Vec`/`Box`-returning helpers; the VX frame ring moves to the heap |
| (none) | | `no_std` without allocation: GBA v1/v2, VX video, every audio codec, the containers |

Use 0.2.1 or later for DS `MODS` movies: 0.2.0 decodes `N1` movies wrongly without an error. See [CHANGELOG.md](CHANGELOG.md) for the behaviour changes between releases.

### Version & Generation Detection

`MobiclipVersion` (`#[non_exhaustive]`) covers all 5 retail GBA generations via `MobiclipVersion::detect_from_bytes(rom: &[u8])` and `is_actimagine_mobiclip()`:

| Generation | Corpus Share | Container / Format | Codec Stack |
|---|---:|---|---|
| `GbaV1` | 35 GBA games (188 streams) | 32-byte Mobiclip header | Native BGR555 BTC/binary-tree video + 2-bit ADPCM / PCM16 audio |
| `GbaV1Video` | 4 carts (*Pokémon* GBA Video, 32 MiB) | Standalone cartridge player | ActImagine Mobiclip v1 native BGR555 BTC/binary-tree video |
| `GbaV2` | 4 carts (DreamWorks, 64 MiB Matrix) | `VXGB` / `VX++` | YUV420 quadtree video + ActImagine Standard Audio (`__SxCodec`) 8-pole LPC |
| `GbaVideoMajescoV1` | 14 carts (early Majesco/4Kids, 32 MiB) | Hydrogen `StreamBase` | Codebook video + `SoundPlayer_ADPCM` |
| `GbaVideoMajescoV2` | 10 carts (late Majesco, 32 MiB) | `SFCD` / `.mmstr` archive | Late Majesco GBA Video player |

### Mobiclip GBA v1 Container, Audio & Video

- **Container**: 32-byte little-endian `MobiclipHeader`, zero-allocation `MobiclipStreamView<'a>` (video frame table, optional audio frame table, frame iterators), and the ROM stream scanner `scan_mobiclip_streams(rom)` with 0 false positives on random/non-Mobiclip data.
- **Audio (`codec_id == 2` & `0`)**: Bit-exact ActImagine **2-bit IMA-style ADPCM** decoder (`89 × 4` `i16` wrapping delta table with exact 16-bit truncation for `step_idx >= 84`, no predictor clamp, 2-bit LSB-first codes, 16 samples per `u32`, `step_idx ± 1` clamped `[0, 88]`, `(pred >> 8) as i8` DirectSound FIFO output + optional `i16` WAV scaling via `i8_to_i16_wav`). `AudioDecoderState` supports streaming frame-by-frame decode; `AudioDecoder` handles mono/stereo frames and raw PCM16→PCM8 (`codec_id == 0`).
- **Video (Native BGR555)**:
  - **I-Frame (`type 0`)**: quarter-res 8-byte BGR555 2-color BTC/DXT1 blocks, with 2-pass 4× horizontal & row-major vertical bitwise BGR555 bilinear upsampling (`(((a & 0x7BDF) + (b & 0x7BDF)) >> 1) | (a & 0x0420)`), including the ARM packed-word interpolation quirks.
  - **P-Frame (`type 1`)**: 3 sub-streams (MSB-first control bitstream, BGR555 pixel/residual stream, 8-bit `(-8..+7, -8..+7)` MV stream) with hierarchical binary-tree partitioning (`8×8` down to `2×1`/`1×2`: Skip `00`, MV Copy `01`, H/V Split `100`/`101`, MV + constant BGR555 residual `110`, Solid Fill `111`, 2-pixel literal on `2×1`/`1×2` leaves).
  - **Post-Filter (`type 2`)**: P-frame followed by 50/50 BGR555 averaging across 8×8 vertical and horizontal block boundaries, written only into the pixel right of / below each boundary.
  - Conversion helpers to RGB888 / RGBA8888 slices (`bgr555_to_rgba8888`, `bgr555_to_rgb888`).

### Mobiclip GBA v2 (`v2`) — 64 MiB Banking, `VXGB`/`VX++`, `SFCD` & Standard Audio

- **64 MiB GBA Matrix Mapper (`GbaMatrixMapper`)**: hardware-accurate model of the 64 MiB GBA Matrix bank-switching mapper (`0x0880_0180` control, `0x0800_0180` busy status, 512-byte sectors mapped into the 4 KiB virtual window `0x0800_1000..0x0800_1FFF`) plus linear 64 MiB reads.
- **`VXGB` / `VX++` Container (`VxgbHeader`, `VxgbStreamView`, `scan_vxgb_streams`)**: zero-copy 48-byte header & stream parser exposing raw video track, 3,124-byte (`0x0C34`) Standard Audio VQ codebook, packed Standard Audio packets, and chapter tables.
- **Majesco `SFCD` Archive (`SfcdArchive`, `SfcdEntry`)**: zero-allocation directory parser for late Majesco GBA Video `*.mmstr` / `main.bin` archives.
- **ActImagine Standard Audio (`__SxCodec`; `StandardAudioCodebook`, `StandardAudioDecoder`)**: bit-exact 8-pole Q14 all-pole LPC/CELP decoder with 3-stage reflection-coefficient VQ, Levinson-Durbin step-up, 4-subframe LPC interpolation, sparse 2/3-bit pulse excitation (10/12/14/20-byte packets), 4× linear upsampling, and 2nd-order error-diffusion noise shaping to 512 signed 8-bit DirectSound PCM samples per packet. Versions before 0.1.1 called this codec "FastAudio"; the old names (`FastAudioDecoder`, `FASTAUDIO_*`, `fastaudio_*`) remain as deprecated aliases. The DS FastAudio codec (`__FaCodec`) is a different codec: `ds::FastAudioDecoder`.

### Nintendo DS audio (`MODS` / `VXDS`)

- **Standard (codec 1, `__SxCodec`)**: `v2::StandardAudioDecoder::decode_frame_i16` produces the 128 native `i16` samples per packet. Each is saturated to `[-32768, 32767]` with no scaling, byte-exact against the retail DS decoder (54,192 packets from 10 retail tracks, all four modes). The same holds for libVX (`VXDS`) movies through the retail libVX `SxUnpack` build: 272,282 packets from 10 tracks of 6 movies, located with the retail `VxUnpack`.
- **FastAudio (codec 2, `__FaCodec`)**: `ds::FastAudioDecoder` handles the fixed 40-byte, codebook-less packets, at 256 `i16` samples each. Eight scalar-quantised reflection coefficients drive an 8-stage Q15 lattice synthesis. The excitation is four 64-sample subframes of 21 gain-scaled 3-bit pulses, followed by first-order de-emphasis and `2·y` saturation. Byte-exact against the retail decoder: 30,755 packets from 10 retail tracks, 7 movies, libMobiclip 1.0RC2..1.2.1. This is a different codec from Standard, which older versions of this crate called "FastAudio".
- **IMA-ADPCM (codec 3)**: `ds::ImaAdpcmDecoder` takes 128-byte packets of 256 samples, low nibble first, using the standard 89-step IMA table. The predictor saturates to `i16` and the step index to `0..=88`. On key frames each track's first packet carries a 4-byte header (`u8` step index, pad byte, `i16` predictor). Byte-exact against the retail player's decoder: 18 tracks, 4,743,936 samples, including a 14-track movie.
- **PCM (codec 4)**: `ds::decode_pcm_packet` copies 512-byte packets of 256 little-endian `i16` samples. Checked against 4 retail tracks.

### Nintendo DS video and containers

- **Containers (`ds::VxdsMovie`, `ds::ModsMovie`)**: header, frame walk, key-frame index and Standard-audio codebooks for libVX `VXDS` and libMobiclip `MODS` movies. Neither container stores where a frame's video ends, so `ds::split_vxds_audio` / `ds::split_mods_audio` cut a frame's audio packets out after the video decoder has reported the video length.
- **libVX video (`ds::VxdsVideoDecoder`)**: the GBA `VXGB` bitstream with the DS block-code and coded-block-pattern tables and 32-bit motion vectors, frames up to 256x192. `write_i420` gives the codec's own YUV 4:2:0 planes without colour conversion, and `ds::y4m_header` frames them as YUV4MPEG2 (`examples/ds_vx_y4m.rs`). Frame-exact against the retail `VxUnpack`: all 325 distinct `VXDS` movies of 69 retail titles, 290,488 frames; every one of the 1,798 libVX demo frames consumes exactly the bit length the encoder stored for it (`examples/ds_vx_bitgate.rs`).
- **libMobiclip video (`ds::ModsVideoDecoder`, `alloc`)**: the `Vx2` codec of `MODS` movies. Intra frames use H.264-style 8x8/4x4 intra prediction with predicted modes, a plane-fit predictor and 8x8/4x4 integer transforms; inter frames use a 16x16-to-2x2 partition tree, median-predicted motion vectors, truncating half-pel motion compensation from up to five reference frames; residuals are run/level/last VLCs with three escape modes. `write_i420` gives the decoded planes before the player's display deblock (`examples/ds_mods_y4m.rs`), and `ds::split_mods_audio` cuts each frame's audio out after the video. Both retail builds of the codec are supported, chosen by the movie's tag (`ds::ModsVideoDecoder::for_tag`): `N2`/`N3` (libMobiclip 1.0RC2 to 1.2.2) and `N1` (the early `MO` player, whose codec differs only in its inter block-type codes and a narrower clamp table). Checked frame by frame against the retail decoders (see the corpus tests). The retail inverse transforms clamp through a table (index -64..319, `N1` -32..287); when a residual overflows it the retail output depends on the bytes the game linked around that table, so this decoder refuses that frame with `Error::OutsideRetailClampTable { frame }` instead of guessing (2 of the 1,677 retail `MODS` streams of the sweep do this). Tags other than `N1`/`N2`/`N3` are refused.

- **Whole movies (`ds::MovieDecoder`, `alloc`)**: opens a `VXDS` or `MODS` movie by its magic and decodes it frame by frame: the video (`write_i420`, framed by `y4m_header`) and every audio track as `i16` samples, chaining video decode, audio demux and each track's codec the way the retail players do (`examples/ds_movie_export.rs` writes a `.y4m` plus one WAV per track). Checked whole-movie against the retail decoders (corpus test `ds_movie_decoder_matches_retail_tracks`): 33 movies (27 `MODS` of all three tags, 6 `VXDS`) and their 63 tracks across all four audio codecs reproduce the retail output, 49 tracks whole and the 14 tracks of one IMA-ADPCM movie up to where the retail run stopped. The video of the 64 movies in the two video keys of 0.2.0 (25,517 frames) was also checked frame by frame through this path. Every audio track is mono `i16` at `info().audio_rate` Hz. After any error the decoder is latched (every later `decode_next` fails), and a movie whose frame records end before the declared count is an `UnexpectedEof` error, not a short success.

## Quickstart

```rust
use mobiclip::{decode_adpcm2_channel, AudioDecoderState};

// Mobiclip GBA v1: decode one ADPCM channel payload (4-byte state header + u32 words).
let mut state = AudioDecoderState::new(0, 0);
let _sample = state.decode_sample(1);

let payload: &[u8] = &[0, 0, 0, 0, 0, 0, 0, 0]; // pred=0, step=0, one zero word
let mut out = [0i8; 16];
let written = decode_adpcm2_channel(payload, 32, &mut out).unwrap();
assert_eq!(written, 16);
```

```rust
use mobiclip::{VxgbStreamView, STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME};

// Mobiclip GBA v2: parse a VXGB/VX++ stream and decode its first Standard Audio packet
// (512 i8 GBA DirectSound samples per packet).
fn decode_first_v2_audio_frame(
    rom: &[u8],
    offset: usize,
) -> mobiclip::Result<[i8; STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME]> {
    let view = VxgbStreamView::parse_at(rom, offset)?;
    let mut dec = view.standard_audio_decoder()?;
    let mut pcm = [0i8; STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME];
    let _consumed = dec.decode_frame(view.standard_audio_packets(), &mut pcm)?;
    Ok(pcm)
}
```

Nintendo DS `VXDS` / `MODS`: stream a whole movie to `out.y4m` plus one WAV per audio track
(`out.track0.wav`, ...). Every track is mono 16-bit at `info().audio_rate` Hz. Nothing grows
with the movie's length: each frame is written as it is decoded, and each track's samples are
appended to its WAV and drained. [`examples/ds_movie_export.rs`](examples/ds_movie_export.rs)
is a ready-made command-line version (`cargo run --release --example ds_movie_export -- movie.mods out`).

```rust,no_run
use mobiclip::ds::MovieDecoder;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};

/// A 16-bit mono WAV header for `bytes` bytes of samples.
fn wav_header(rate: u32, bytes: u32) -> Vec<u8> {
    let mut h = Vec::with_capacity(44);
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&(36 + bytes).to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    h.extend_from_slice(&16u32.to_le_bytes());
    h.extend_from_slice(&1u16.to_le_bytes()); // PCM
    h.extend_from_slice(&1u16.to_le_bytes()); // mono
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&(rate * 2).to_le_bytes()); // bytes per second
    h.extend_from_slice(&2u16.to_le_bytes()); // bytes per sample
    h.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    h.extend_from_slice(b"data");
    h.extend_from_slice(&bytes.to_le_bytes());
    h
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read("movie.mods")?; // or a .vx (VXDS) movie
    let mut movie = MovieDecoder::new(&data)?;
    let info = *movie.info();

    let mut y4m = BufWriter::new(File::create("out.y4m")?);
    y4m.write_all(movie.y4m_header().as_bytes())?;
    let mut wavs = Vec::new();
    for t in 0..info.audio_tracks {
        let mut w = BufWriter::new(File::create(format!("out.track{t}.wav"))?);
        w.write_all(&wav_header(info.audio_rate, 0))?; // sizes patched at the end
        wavs.push((w, 0u32));
    }

    let mut frame = vec![0u8; movie.i420_frame_size()];
    let mut audio = vec![Vec::new(); info.audio_tracks as usize];
    while movie.decode_next(&mut audio)?.is_some() {
        movie.write_i420(&mut frame)?;
        y4m.write_all(b"FRAME\n")?;
        y4m.write_all(&frame)?;
        for ((w, bytes), samples) in wavs.iter_mut().zip(&mut audio) {
            *bytes += 2 * samples.len() as u32;
            for s in samples.drain(..) {
                w.write_all(&s.to_le_bytes())?;
            }
        }
    }
    y4m.flush()?;
    for (mut w, bytes) in wavs {
        w.seek(SeekFrom::Start(0))?;
        w.write_all(&wav_header(info.audio_rate, bytes))?;
        w.flush()?;
    }
    Ok(())
}
```

## Architecture & Golden Tests

Execute the **real unmodified ARM7TDMI audio & video decoder routines** from retail Mobiclip v1 and v2 ROMs inside an ARM emulator (Unicorn) on **clean-room synthetic deterministic audio & video frames** (no copyrighted audio or video frames are committed!). Verify EVERY audio byte (v1 ADPCM + v2 Standard Audio across all 4 excitation modes, unvoiced, pitched, and clamping sequences) AND EVERY decoded BGR555 video pixel (I-frame, P-frame with all partition/MV/residual/solid/literal opcodes, and Type-2 deblock post-filter) across **52 ARM7TDMI golden files** with **strict `assert_eq!` (0 tolerance)** in `tests/golden_tests.rs`.

The Nintendo DS decoders are checked against **real retail streams**. A ds-research harness runs the decoder machine code of retail DS games (ARM946) on their own movies, cross-checks each stream across several retail builds where more than one exists (the `N1` player ships in a single title), and stores the streams with the retail output in an **external golden corpus**. Nothing from that corpus is in this repository. `tests/corpus.rs` digests each key through [`formatkit-corpus-test`](https://crates.io/crates/formatkit-corpus-test) (a dev-dependency only). It skips unless `FORMATKIT_CORPUS_DIR` is set, and with `FORMATKIT_CORPUS_REQUIRED=1` a missing corpus fails. Run it through the bounded runner:

```sh
FORMATKIT_CORPUS_DIR=/path/to/corpus FORMATKIT_CORPUS_REQUIRED=1 tools/run-corpus-safe.sh --release --test corpus
```

## Benchmarks

Run:

```sh
cargo bench --bench bench_mobiclip
```

The benchmark (`harness = false`) reports v1 ADPCM audio decode, v1 video I-frame / P-frame / Type-2 / deblock decode, and v2 `StandardAudioDecoder` throughput:

| Benchmark | Throughput |
|---|---:|
| v1 ADPCM audio decode | ~288 MSamples/s |
| v1 video I-frame (`240×160` BGR555) | ~203,800 fps (~7.83 GPixels/s) |
| v1 video P-frame (skip, `240×160`) | ~114,600 fps (~4.40 GPixels/s) |
| v1 video Type-2 (skip + deblock, `240×160`) | ~84,700 fps (~3.26 GPixels/s) |
| v1 deblock pass (`240×160`) | ~378,900 fps (~14.55 GPixels/s) |
| v2 `StandardAudioDecoder` (512 samples/frame) | ~1.19 µs/frame (~429 MSamples/s) |

## Provenance

The decoders were written from our own analysis of the retail decoders' behaviour and checked against their output (above). No third-party decoder source is included or vendored, and every test input that ships in this repository is synthetic; the retail streams used for the DS goldens stay in the external corpus.

## Community & Support

Come discuss the wonders of GBA RE, modding, etc. — also the best way to report issues or bugs, or ask for help on your own project: https://discord.gg/khwxFSVNrS

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
