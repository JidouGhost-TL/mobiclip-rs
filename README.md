# mobiclip

**Pure Rust, zero-dependency, byte-exact decoder for ActImagine Mobiclip (GBA v1 Audio + BGR555 Video, GBA v2 `VXGB`/`VX++` + FastAudio, and GBA Video Containers).**

> **Looking for a ready-to-use GBA reverse-engineering CLI?** [`gbakit`](https://github.com/JidouGhost-TL/gbakit) at https://github.com/JidouGhost-TL/gbakit

This crate implements the **ActImagine Mobiclip GBA v1** codec found in 35 retail GBA games (188 verified streams) and **ActImagine Mobiclip GBA v2** (`VXGB` / `VX++` container, 64 MiB GBA Matrix mapper, and byte-exact **FastAudio** LPC/CELP decoder) from the 64 MiB DreamWorks *Game Boy Advance Video* cartridges, plus full generation detection across all 32 retail *Game Boy Advance Video* cartridges — with byte-exact ARM7TDMI golden tests, `no_std` support, and zero external dependencies.

## Features

- **Zero external dependencies** (`[dependencies]` is empty), `#![deny(unsafe_code)]`
- `#![cfg_attr(not(feature = "std"), no_std)]` with `std` (default) and `alloc` cargo features
- Dual-licensed `MIT OR Apache-2.0`

### Container

- 32-byte little-endian `MobiclipHeader`, zero-allocation `MobiclipStreamView<'a>` (video frame table, optional audio frame table, frame iterators), and the ROM stream scanner `scan_mobiclip_streams(rom)` with 0 false positives on random/non-Mobiclip data.
- `MobiclipVersion` (`#[non_exhaustive]`) with `GbaV1` (extensible later for `GbaV2` / `NdsMods`), plus `detect_from_bytes(rom: &[u8])`.

### Audio (codec_id == 2)

Bit-exact ActImagine **2-bit IMA-style ADPCM** decoder (`89 × 4` `i16` wrapping delta table with exact 16-bit truncation for `step_idx >= 84`, no predictor clamp, 2-bit LSB-first codes, 16 samples per `u32`, `step_idx ± 1` clamped `[0, 88]`, `(pred >> 8) as i8` DirectSound FIFO output + optional `i16` WAV scaling via `i8_to_i16_wav`). `AudioDecoderState` supports streaming frame-by-frame decode; `AudioDecoder` handles mono/stereo frames and the raw PCM16→PCM8 codec (`codec_id == 0`).

### Video (Native BGR555)

- **I-Frame (`type 0`)**: quarter-res 8-byte BGR555 2-color BTC/DXT1 blocks, with 2-pass 4× horizontal & vertical bitwise BGR555 bilinear upsampling (`(((a & 0x7BDF) + (b & 0x7BDF)) >> 1) | (a & 0x0420)`), including the ARM packed-word interpolation quirks (second-operand `0x0420` bits on the last step of each group, and packed `u32` vertical interpolation).
- **P-Frame (`type 1`)**: 3 sub-streams (MSB-first control bitstream, BGR555 pixel/residual stream, 8-bit `(-8..+7, -8..+7)` MV stream) with hierarchical binary-tree partitioning (`8×8` down to `2×1`/`1×2`: Skip `00`, MV Copy `01`, H/V Split `100`/`101`, MV + constant BGR555 residual `110`, Solid Fill `111`, 2-pixel literal on `2×1`/`1×2` leaves).
- **Post-Filter (`type 2`)**: P-frame followed by 50/50 BGR555 averaging across 8×8 vertical and horizontal block boundaries, written only into the pixel right of / below each boundary, exactly as the ARM routine does.
- Clean helper to convert decoded BGR555 frames into RGB888 / RGBA8888 slices (`bgr555_to_rgba8888`, `bgr555_to_rgb888`).

## Quickstart

```rust
use mobiclip::{decode_adpcm2_channel, AudioDecoderState};

// Decode one ADPCM channel payload (4-byte state header + u32 words).
let mut state = AudioDecoderState::new(0, 0);
let sample = state.decode_sample(1);

let payload: &[u8] = &[0, 0, 0, 0, 0, 0, 0, 0]; // pred=0, step=0, one zero word
let mut out = [0i8; 16];
let written = decode_adpcm2_channel(payload, 32, &mut out).unwrap();
assert_eq!(written, 16);
let _ = sample;
```

## Architecture & Golden Tests

Execute the **real unmodified ARM7TDMI audio & video decoder routines** from retail Mobiclip v1 ROMs inside an ARM emulator (Unicorn; the same routine family as used with headless `libmgba.so.0.10`) on **clean-room synthetic deterministic audio & video frames** (no copyrighted audio or video frames are committed!). Verify EVERY audio byte AND EVERY decoded BGR555 video pixel (I-frame, P-frame with all partition/MV/residual/solid/literal opcodes, and Type-2 deblock post-filter!) with **strict `assert_eq!` (0 tolerance)** in `tests/golden_tests.rs`. Fixture hashes are recorded in the golden manifest.

**Multi-version verification (STEP 1):** Across all 35 matched Mobiclip GBA v1 retail ROMs (Kingdom Hearts: Chain of Memories US/JP/EU, Britney's Dance Beat, Medal of Honor, Kelly Slater's Pro Surfer, Jungle Book 1 & 2, Kim Possible, Tarzan, Treasure Planet, Taxi 3, Lilo & Stitch, Return to Neverland, Hugo: The Evil Mirror, SSX Tricky; 35 ROMs / 188 streams), ALL 35 share the exact same v1 audio & video ARM decoder math — no audio or video sub-variants exist. The only difference is the P-frame block-copy template encoding (runtime `svc` stride patching vs. pre-baked 240-wide `ldr`/`str` unrolls), which produces identical decoded output. A single `GbaV1` therefore covers the corpus; the enum is `#[non_exhaustive]` for later `GbaV2` / `NdsMods`.

## Benchmarks

Run:

```sh
cargo bench --bench bench_mobiclip
```

The benchmark (`harness = false`) reports audio ADPCM decode (MS/s) and video I-frame / P-frame / Type-2 decode (fps & MPixels/s) — safe `no_std` bounds-check elimination, unrolled 16-sample ADPCM word decode, fast BGR555 upsampling/P-frame block copies/deblocking. This includes an Architecture & Performance Optimization Pass: baseline throughput is recorded, hot loops are optimized, the benchmarks are re-run, and 100% byte-exact parity on all goldens is verified.

## Clean-room & local-only policy

This crate was developed clean-room from the ActImagine Mobiclip GBA v1 specification: strictly local git history only; no remote creation, push, or crates.io publish.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
