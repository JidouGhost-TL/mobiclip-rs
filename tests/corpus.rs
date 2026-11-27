//! Golden-corpus tests over real Nintendo DS Mobiclip audio.
//!
//! Each key holds track streams taken from retail DS movies. A sample is one track's
//! packets, concatenated exactly as the player feeds them. Its golden is the output of the
//! retail game's own decoder: ARM946 machine code run in an emulator by the ds-research
//! harness, cross-checked across several retail builds. The digest decodes the packets
//! with this crate and records the per-stream fields, the coverage atoms and the SHA-256 of
//! the decoded little-endian `i16` samples. A decoded sample that differs from the
//! `expected_pcm16` companion is reported with its position.
//!
//! The samples and goldens live only in the external corpus (`FORMATKIT_CORPUS_DIR`), never
//! in this repository. With the variable unset, every test here skips. Set
//! `FORMATKIT_CORPUS_REQUIRED=1` to make a missing corpus or an empty key a failure. Run
//! these tests through `tools/run-corpus-safe.sh`.

use formatkit_corpus_test::{corpus_root, hash_bytes, run_dir, Args, Digest};
use mobiclip::ds::{
    decode_pcm_packet, mods_is_key_frame, split_mods_audio, split_vxds_audio, FastAudioDecoder,
    ImaAdpcmDecoder, ModsMovie, ModsVideoDecoder, MovieDecoder, VxdsMovie, VxdsVideoDecoder,
    DS_SAMPLES_PER_PACKET, FAST_AUDIO_PACKET_SIZE, IMA_ADPCM_KEY_HEADER_SIZE,
    IMA_ADPCM_PACKET_SIZE, PCM_PACKET_SIZE,
};
use mobiclip::v2::{
    standard_audio_packet_size, StandardAudioCodebook, StandardAudioDecoder,
    STANDARD_AUDIO_INTERNAL_SAMPLES,
};
use serde_json::{json, Value};

type Res<T> = formatkit_core::Result<T>;

fn malformed(what: &str, e: impl std::fmt::Display) -> formatkit_core::Error {
    formatkit_core::Error::Malformed(format!("{what}: {e}"))
}

fn companion(key: &str, name: &str) -> Res<Vec<u8>> {
    let path = corpus_root(&format!("{key} companion"))
        .ok_or_else(|| malformed("corpus", "no corpus configured"))?
        .join(key)
        .join(name);
    std::fs::read(&path).map_err(|e| malformed(name, e))
}

fn pcm_bytes(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn saturated(samples: &[i16]) -> usize {
    samples
        .iter()
        .filter(|&&s| s == i16::MAX || s == i16::MIN)
        .count()
}

/// Compare the decode with the `expected_pcm16` companion, when the sample has one, so a
/// mismatch names its first differing sample instead of only failing the hash.
fn check_expected(key: &str, args: &Args, per_packet: usize, got: &[i16]) -> Res<()> {
    let Some(name) = args.str("expected_pcm16") else {
        return Ok(());
    };
    let want = companion(key, name)?;
    let (pairs, _) = want.as_chunks::<2>();
    let want: Vec<i16> = pairs.iter().map(|b| i16::from_le_bytes(*b)).collect();
    if let Some(i) = (0..got.len().min(want.len())).find(|&i| got[i] != want[i]) {
        return Err(malformed(
            "decode",
            format!(
                "sample {i} (packet {}, +{}) = {}, retail decoder gave {}",
                i / per_packet,
                i % per_packet,
                got[i],
                want[i]
            ),
        ));
    }
    if got.len() != want.len() {
        return Err(malformed(
            "decode",
            format!("{} samples, retail decoder gave {}", got.len(), want.len()),
        ));
    }
    Ok(())
}

fn sorted(mut atoms: Vec<String>) -> Vec<String> {
    atoms.sort();
    atoms
}

// ------------------------------------------------------------------------------------------
// Standard (`__SxCodec`, codec 1) through `decode_frame_i16`.

/// Standard packets of one track: the libMobiclip (`MODS`) build of the retail decoder and
/// the libVX (`VXDS`, `SxUnpack`) build share this view. The key names the companion
/// directory.
struct StandardAudio(&'static str);

impl Digest for StandardAudio {
    fn digest(&self, bytes: &[u8], args: &Args) -> Res<Value> {
        let key = self.0;
        let cb_name = args
            .str("codebook")
            .ok_or_else(|| malformed("args", "missing codebook"))?;
        let cb_bytes = companion(key, cb_name)?;
        let cb = StandardAudioCodebook::parse(&cb_bytes).map_err(|e| malformed("codebook", e))?;
        let mut dec = StandardAudioDecoder::new(cb);
        let mut pcm = Vec::new();
        let mut frame = [0i16; STANDARD_AUDIO_INTERNAL_SAMPLES];
        let (mut modes, mut keys, mut unvoiced, mut pitched) = ([0u64; 4], 0u64, 0u64, 0u64);
        let mut pos = 0usize;
        while pos < bytes.len() {
            let w = |o: usize| -> Res<u16> {
                bytes
                    .get(pos + o..pos + o + 2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .ok_or_else(|| malformed("packets", "truncated packet"))
            };
            let (w0, w1) = (w(0)?, w(2)?);
            let mode = ((w1 >> 12) & 3) as usize;
            modes[mode] += 1;
            match w0 >> 9 {
                0x7F => keys += 1,
                0x7E => unvoiced += 1,
                _ => pitched += 1,
            }
            let used = dec
                .decode_frame_i16(&bytes[pos..], &mut frame)
                .map_err(|e| malformed("decode", e))?;
            if used != standard_audio_packet_size(mode as u8) {
                return Err(malformed("decode", "packet size disagrees with its mode"));
            }
            pcm.extend_from_slice(&frame);
            pos += used;
        }
        check_expected(key, args, STANDARD_AUDIO_INTERNAL_SAMPLES, &pcm)?;
        let sat = saturated(&pcm);
        let mut cov: Vec<String> = (0..4)
            .filter(|&m| modes[m] > 0)
            .map(|m| format!("mode:{m}"))
            .collect();
        for (name, n) in [("key", keys), ("unvoiced", unvoiced), ("pitched", pitched)] {
            if n > 0 {
                cov.push(format!("pitch:{name}"));
            }
        }
        if sat > 0 {
            cov.push("clamp:saturates".into());
        }
        if keys > 1 {
            cov.push("reset:in-stream".into());
        }
        if bytes.len() >= 2 && (u16::from_le_bytes([bytes[0], bytes[1]]) >> 9) != 0x7F {
            cov.push("start:not-key".into());
        }
        Ok(json!({
            "coverage": sorted(cov),
            "fields": {
                "packets": modes.iter().sum::<u64>(),
                "samples": pcm.len(),
                "packet_bytes": bytes.len(),
                "modes": modes,
                "pitch": {"key": keys, "unvoiced": unvoiced, "pitched": pitched},
                "saturated_samples": sat,
            },
            "file_hash": hash_bytes(bytes),
            "codebook_hash": hash_bytes(&cb_bytes),
            "pcm16_hash": hash_bytes(&pcm_bytes(&pcm)),
        }))
    }
}

#[test]
fn ds_standard_audio_matches_retail_decoder() {
    run_dir(
        "mobiclip-ds-standard-audio",
        &StandardAudio("mobiclip-ds-standard-audio"),
    );
}

/// libVX (`VXDS`) movies: the same codec through `SxUnpack`, the libVX build, which writes
/// its output contiguously and has no stride field.
#[test]
fn ds_vx_standard_audio_matches_retail_decoder() {
    run_dir(
        "mobiclip-ds-vx-standard-audio",
        &StandardAudio("mobiclip-ds-vx-standard-audio"),
    );
}

// ------------------------------------------------------------------------------------------
// FastAudio (`__FaCodec`, codec 2).

struct FastAudio;

impl Digest for FastAudio {
    fn digest(&self, bytes: &[u8], args: &Args) -> Res<Value> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(FAST_AUDIO_PACKET_SIZE) {
            return Err(malformed(
                "packets",
                "not a whole number of 40-byte packets",
            ));
        }
        let mut dec = FastAudioDecoder::new();
        let mut pcm = Vec::with_capacity(bytes.len() / FAST_AUDIO_PACKET_SIZE * 256);
        let mut frame = [0i16; DS_SAMPLES_PER_PACKET];
        let mut phases = [false; 4];
        for p in bytes.as_chunks::<FAST_AUDIO_PACKET_SIZE>().0 {
            let b = u32::from_le_bytes([p[4], p[5], p[6], p[7]]);
            for sf in 0..4 {
                phases[((b >> (2 * sf)) & 3) as usize] = true;
            }
            dec.decode_packet(p, &mut frame)
                .map_err(|e| malformed("decode", e))?;
            pcm.extend_from_slice(&frame);
        }
        check_expected("mobiclip-ds-fastaudio", args, DS_SAMPLES_PER_PACKET, &pcm)?;
        let sat = saturated(&pcm);
        let mut cov: Vec<String> = (0..4)
            .filter(|&p| phases[p])
            .map(|p| format!("phase:{p}"))
            .collect();
        if sat > 0 {
            cov.push("clamp:saturates".into());
        }
        Ok(json!({
            "coverage": sorted(cov),
            "fields": {
                "packets": bytes.len() / FAST_AUDIO_PACKET_SIZE,
                "samples": pcm.len(),
                "packet_bytes": bytes.len(),
                "saturated_samples": sat,
            },
            "file_hash": hash_bytes(bytes),
            "pcm16_hash": hash_bytes(&pcm_bytes(&pcm)),
        }))
    }
}

#[test]
fn ds_fastaudio_matches_retail_decoder() {
    run_dir("mobiclip-ds-fastaudio", &FastAudio);
}

// ------------------------------------------------------------------------------------------
// IMA-ADPCM (codec 3): `args.key_packets` lists the packets preceded by a 4-byte key header.

struct ImaAdpcm;

impl Digest for ImaAdpcm {
    fn digest(&self, bytes: &[u8], args: &Args) -> Res<Value> {
        let keys: Vec<u64> = args
            .get("key_packets")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed("args", "missing key_packets"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| malformed("args", "key_packets entry"))
            })
            .collect::<Res<_>>()?;
        let mut dec = ImaAdpcmDecoder::new();
        let mut pcm = Vec::new();
        let mut frame = [0i16; DS_SAMPLES_PER_PACKET];
        let (mut pos, mut n, mut k) = (0usize, 0u64, 0usize);
        while pos < bytes.len() {
            let header = keys.get(k) == Some(&n);
            if header {
                k += 1;
            }
            pos += dec
                .decode_packet_with_header(&bytes[pos..], header, &mut frame)
                .map_err(|e| malformed("decode", e))?;
            pcm.extend_from_slice(&frame);
            n += 1;
        }
        if k != keys.len() {
            return Err(malformed("args", "key_packets past the end of the stream"));
        }
        debug_assert_eq!(
            bytes.len(),
            n as usize * IMA_ADPCM_PACKET_SIZE + keys.len() * IMA_ADPCM_KEY_HEADER_SIZE
        );
        check_expected("mobiclip-ds-ima-adpcm", args, DS_SAMPLES_PER_PACKET, &pcm)?;
        let sat = saturated(&pcm);
        let mut cov = vec![if keys.first() == Some(&0) {
            "header:start".to_string()
        } else {
            "start:no-header".to_string()
        }];
        if keys.len() > 1 {
            cov.push("header:in-stream".into());
        }
        if sat > 0 {
            cov.push("clamp:saturates".into());
        }
        Ok(json!({
            "coverage": sorted(cov),
            "fields": {
                "packets": n,
                "samples": pcm.len(),
                "packet_bytes": bytes.len(),
                "saturated_samples": sat,
                "key_headers": keys.len(),
            },
            "file_hash": hash_bytes(bytes),
            "pcm16_hash": hash_bytes(&pcm_bytes(&pcm)),
        }))
    }
}

#[test]
fn ds_ima_adpcm_matches_retail_decoder() {
    run_dir("mobiclip-ds-ima-adpcm", &ImaAdpcm);
}

// ------------------------------------------------------------------------------------------
// PCM (codec 4).

struct Pcm;

impl Digest for Pcm {
    fn digest(&self, bytes: &[u8], _args: &Args) -> Res<Value> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(PCM_PACKET_SIZE) {
            return Err(malformed(
                "packets",
                "not a whole number of 512-byte packets",
            ));
        }
        let mut pcm = Vec::with_capacity(bytes.len() / 2);
        let mut frame = [0i16; DS_SAMPLES_PER_PACKET];
        for p in bytes.as_chunks::<PCM_PACKET_SIZE>().0 {
            decode_pcm_packet(p, &mut frame).map_err(|e| malformed("decode", e))?;
            pcm.extend_from_slice(&frame);
        }
        let sat = saturated(&pcm);
        let mut cov = vec!["pcm:s16le".to_string()];
        if sat > 0 {
            cov.push("clamp:saturates".into());
        }
        Ok(json!({
            "coverage": sorted(cov),
            "fields": {
                "packets": bytes.len() / PCM_PACKET_SIZE,
                "samples": pcm.len(),
                "packet_bytes": bytes.len(),
                "saturated_samples": sat,
            },
            "file_hash": hash_bytes(bytes),
            "pcm16_hash": hash_bytes(&pcm_bytes(&pcm)),
        }))
    }
}

#[test]
fn ds_pcm_matches_retail_player() {
    run_dir("mobiclip-ds-pcm", &Pcm);
}

// ------------------------------------------------------------------------------------------
// libVX (`VXDS`) video. A sample is a whole retail movie; its `expected_frames` companion
// holds the SHA-256 of every frame the retail `VxUnpack` decoded (I420, 32 bytes per frame).

struct VxVideo;

impl Digest for VxVideo {
    fn digest(&self, bytes: &[u8], args: &Args) -> Res<Value> {
        let movie = VxdsMovie::parse(bytes).map_err(|e| malformed("header", e))?;
        let h = movie.header;
        let want = match args.str("expected_frames") {
            Some(name) => Some(companion("mobiclip-ds-vx-video", name)?),
            None => None,
        };
        let mut dec = VxdsVideoDecoder::new_boxed(h.width, h.height, h.quantizer)
            .map_err(|e| malformed("decoder", e))?;
        let mut frame = vec![0u8; dec.i420_frame_size()];
        let mut all = Vec::new();
        let (mut frames, mut video_bytes) = (0usize, 0usize);
        for f in movie.frames() {
            let f = f.map_err(|e| malformed("frame", e))?;
            let bits = dec
                .decode_frame_payload(f.payload)
                .map_err(|e| malformed(&format!("frame {}", f.index), e))?;
            let pad = split_vxds_audio(f.payload, bits, h.audio_tracks, f.audio_packets, |_, _| {})
                .map_err(|e| malformed(&format!("frame {} audio", f.index), e))?;
            let _ = pad;
            dec.write_i420(&mut frame)
                .map_err(|e| malformed("i420", e))?;
            let got = hash_bytes(&frame);
            if let Some(w) = &want {
                let exp: String = w
                    .get(32 * frames..32 * frames + 32)
                    .ok_or_else(|| malformed("decode", format!("frame {frames} past the golden")))?
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                if got != exp {
                    return Err(malformed(
                        "decode",
                        format!("frame {frames} differs from the retail decoder"),
                    ));
                }
            }
            all.extend_from_slice(got.as_bytes());
            frames += 1;
            video_bytes += mobiclip::ds::audio_start(bits);
        }
        if let Some(w) = &want {
            if w.len() != 32 * frames {
                return Err(malformed(
                    "decode",
                    format!("{frames} frames, retail decoder gave {}", w.len() / 32),
                ));
            }
        }
        let mut cov = vec![
            format!("size:{}x{}", h.width, h.height),
            format!("q:{}", h.quantizer),
            "frames:key".to_string(),
        ];
        if frames > h.keyframe_count as usize {
            cov.push("frames:inter".into());
        }
        let frames_hash = match &want {
            Some(w) => hash_bytes(w),
            None => hash_bytes(&all),
        };
        Ok(json!({
            "coverage": sorted(cov),
            "fields": {
                "frames": frames,
                "width": h.width,
                "height": h.height,
                "q": h.quantizer,
                "keyframes": h.keyframe_count,
                "video_bytes": video_bytes,
            },
            "file_hash": hash_bytes(bytes),
            "frames_hash": frames_hash,
        }))
    }
}

#[test]
fn ds_vx_video_matches_retail_decoder() {
    run_dir("mobiclip-ds-vx-video", &VxVideo);
}

// ------------------------------------------------------------------------------------------
// libMobiclip (`MODS`) video. A sample is a whole retail movie; `expected_frames` holds the
// SHA-256 of every frame the retail `__Vx2Codec` decoded (I420, 32 bytes per frame). Every
// frame's audio must also close the frame exactly (the demux check).

struct ModsVideo;

impl Digest for ModsVideo {
    fn digest(&self, bytes: &[u8], args: &Args) -> Res<Value> {
        let movie = ModsMovie::parse(bytes).map_err(|e| malformed("header", e))?;
        let h = movie.header;
        let want = match args.str("expected_frames") {
            Some(name) => Some(companion("mobiclip-ds-mods-video", name)?),
            None => None,
        };
        let mut dec = ModsVideoDecoder::for_tag(h.tag, h.width, h.height)
            .map_err(|e| malformed("decoder", e))?;
        let mut frame = vec![0u8; dec.i420_frame_size()];
        let mut all = Vec::new();
        let (mut frames, mut video_bytes, mut keys) = (0usize, 0usize, 0usize);
        for f in movie.frames() {
            let f = f.map_err(|e| malformed("frame", e))?;
            keys += usize::from(mods_is_key_frame(f.payload));
            let bits = dec
                .decode_frame_payload(f.payload)
                .map_err(|e| malformed(&format!("frame {}", f.index), e))?;
            if h.audio_codec != 0 {
                split_mods_audio(&h, f.payload, bits, f.audio_packets, |_, _| {})
                    .map_err(|e| malformed(&format!("frame {} audio", f.index), e))?;
            }
            dec.write_i420(&mut frame)
                .map_err(|e| malformed("i420", e))?;
            let got = hash_bytes(&frame);
            if let Some(w) = &want {
                let exp: String = w
                    .get(32 * frames..32 * frames + 32)
                    .ok_or_else(|| malformed("decode", format!("frame {frames} past the golden")))?
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                if got != exp {
                    return Err(malformed(
                        "decode",
                        format!("frame {frames} differs from the retail decoder"),
                    ));
                }
            }
            all.extend_from_slice(got.as_bytes());
            frames += 1;
            video_bytes += mobiclip::ds::audio_start(bits);
        }
        if let Some(w) = &want {
            if w.len() != 32 * frames {
                return Err(malformed(
                    "decode",
                    format!("{frames} frames, retail decoder gave {}", w.len() / 32),
                ));
            }
        }
        let tag = String::from_utf8_lossy(&h.tag).into_owned();
        let mut cov = vec![
            format!("size:{}x{}", h.width, h.height),
            format!("tag:{tag}"),
            format!("audio:{}", h.audio_codec),
            "frames:key".to_string(),
        ];
        if frames > keys {
            cov.push("frames:inter".into());
        }
        let frames_hash = match &want {
            Some(w) => hash_bytes(w),
            None => hash_bytes(&all),
        };
        Ok(json!({
            "coverage": sorted(cov),
            "fields": {
                "frames": frames,
                "width": h.width,
                "height": h.height,
                "key_frames": keys,
                "video_bytes": video_bytes,
            },
            "file_hash": hash_bytes(bytes),
            "frames_hash": frames_hash,
        }))
    }
}

#[test]
fn ds_mods_video_matches_retail_decoder() {
    run_dir("mobiclip-ds-mods-video", &ModsVideo);
}

// ------------------------------------------------------------------------------------------
// Whole movies through `ds::MovieDecoder`: video, demux and every track's decoder together.
// `args.retail_tracks` lists, per track, the sample count and SHA-256 of the retail decoder's
// output for that track (a prefix where the retail run stopped early); the decode must
// reproduce it.

struct Movie;

fn hex_bytes(h: &str) -> Vec<u8> {
    (0..h.len() / 2)
        .map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap_or(0))
        .collect()
}

impl Digest for Movie {
    fn digest(&self, bytes: &[u8], args: &Args) -> Res<Value> {
        let mut movie = MovieDecoder::new(bytes).map_err(|e| malformed("header", e))?;
        let info = *movie.info();
        let mut audio = vec![Vec::new(); info.audio_tracks as usize];
        let mut frame = vec![0u8; movie.i420_frame_size()];
        let mut frame_digests = Vec::new();
        let mut frames = 0usize;
        while let Some(i) = movie
            .decode_next(&mut audio)
            .map_err(|e| malformed(&format!("frame {frames}"), e))?
        {
            movie
                .write_i420(&mut frame)
                .map_err(|e| malformed(&format!("frame {i} i420"), e))?;
            frame_digests.extend_from_slice(&hex_bytes(&hash_bytes(&frame)));
            frames += 1;
        }
        let retail = args
            .get("retail_tracks")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed("args", "missing retail_tracks"))?;
        let mut cov = vec![
            format!("kind:{:?}", info.kind),
            format!("tracks:{}", info.audio_tracks),
        ];
        if let Some(c) = info.audio_codec {
            cov.push(format!("audio:{}", c.id()));
        }
        for t in retail {
            let track = t["track"]
                .as_u64()
                .ok_or_else(|| malformed("args", "track"))? as usize;
            let n = t["samples"]
                .as_u64()
                .ok_or_else(|| malformed("args", "samples"))? as usize;
            let want = t["pcm16_hash"]
                .as_str()
                .ok_or_else(|| malformed("args", "pcm16_hash"))?;
            let got = audio
                .get(track)
                .ok_or_else(|| malformed("decode", format!("no track {track}")))?;
            if got.len() < n {
                return Err(malformed(
                    "decode",
                    format!("track {track}: {} samples, retail gave {n}", got.len()),
                ));
            }
            if hash_bytes(&pcm_bytes(&got[..n])) != want {
                return Err(malformed(
                    "decode",
                    format!("track {track} differs from the retail decoder"),
                ));
            }
            cov.push(if got.len() == n {
                "retail:whole-track".to_string()
            } else {
                "retail:prefix".to_string()
            });
        }
        cov.sort();
        cov.dedup();
        let tracks: Vec<Value> = audio
            .iter()
            .map(|s| json!({"samples": s.len(), "pcm16_hash": hash_bytes(&pcm_bytes(s))}))
            .collect();
        Ok(json!({
            "coverage": cov,
            "fields": {
                "frames": frames,
                "width": info.width,
                "height": info.height,
                "fps": [info.fps_num, info.fps_den],
                "audio_rate": info.audio_rate,
                "tracks": tracks,
                "retail_tracks_checked": retail.len(),
            },
            "file_hash": hash_bytes(bytes),
            "frames_hash": hash_bytes(&frame_digests),
            "y4m_header": movie.y4m_header(),
        }))
    }
}

#[test]
fn ds_movie_decoder_matches_retail_tracks() {
    run_dir("mobiclip-ds-movie", &Movie);
}
