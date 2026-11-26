use std::hint::black_box;
use std::time::Instant;

use mobiclip::{
    apply_deblock, decode_adpcm2_channel, decode_frame, decode_iframe, StandardAudioCodebook,
    StandardAudioDecoder, STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME,
};

fn main() {
    println!("=== mobiclip Benchmarks ===");

    // Audio: 4096 ADPCM words = 65536 samples.
    let mut payload = Vec::new();
    payload.extend_from_slice(&0i16.to_le_bytes());
    payload.extend_from_slice(&44u16.to_le_bytes());
    let mut seed = 0x1234_5678u32;
    for _ in 0..4096 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        payload.extend_from_slice(&seed.to_le_bytes());
    }
    let num_bytes = 4096 * 32;
    let mut audio_out = vec![0i8; 65536];
    let iters = 2000;
    let start = Instant::now();
    for _ in 0..iters {
        decode_adpcm2_channel(black_box(&payload), num_bytes, black_box(&mut audio_out)).unwrap();
    }
    let elapsed = start.elapsed();
    println!(
        "audio ADPCM decode: {:.2} ns/iter ({:.2} MSamples/sec)",
        elapsed.as_nanos() as f64 / iters as f64,
        ((iters * 65536) as f64 / elapsed.as_secs_f64()) / 1_000_000.0
    );

    // Video I-frame 240x160.
    let (w, h) = (240u32, 160u32);
    let mut iframe = Vec::new();
    let mut s2 = 99u32;
    for _ in 0..(240 / 16) * (160 / 16) {
        s2 = s2.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        iframe.extend_from_slice(&((s2 & 0x7FFF) as u16).to_le_bytes());
        s2 = s2.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        iframe.extend_from_slice(&((s2 & 0x7FFF) as u16).to_le_bytes());
        s2 = s2.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        iframe.extend_from_slice(&s2.to_le_bytes());
    }
    let mut fb = vec![0u16; (w * h) as usize];
    let iters = 2000;
    let start = Instant::now();
    for _ in 0..iters {
        decode_iframe(black_box(&iframe), black_box(&mut fb), w, h).unwrap();
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    println!(
        "video I-frame 240x160: {:.2} ns/iter ({:.2} fps, {:.2} MPixels/sec)",
        elapsed.as_nanos() as f64 / iters as f64,
        iters as f64 / secs,
        ((iters * 240 * 160) as f64 / secs) / 1_000_000.0
    );

    // P-frame: all-skip control stream over a patterned previous frame.
    let prev: Vec<u16> = (0..(w * h)).map(|i| (i % 32768) as u16).collect();
    let nblocks = (240 / 8) * (160 / 8);
    let mut bits = vec![0u8; nblocks * 2];
    let mut ctrl = Vec::new();
    while !bits.len().is_multiple_of(32) {
        bits.push(0);
    }
    for chunk in bits.chunks(32) {
        let mut v = 0u32;
        for (j, b) in chunk.iter().enumerate() {
            v |= (*b as u32) << (31 - j);
        }
        ctrl.extend_from_slice(&v.to_le_bytes());
    }
    let _ = &mut bits;
    let mut pframe = Vec::new();
    pframe.extend_from_slice(&(ctrl.len() as u16).to_le_bytes());
    pframe.extend_from_slice(&0u16.to_le_bytes());
    pframe.extend_from_slice(&ctrl);
    let mut dst = vec![0u16; (w * h) as usize];
    let iters = 2000;
    let start = Instant::now();
    for _ in 0..iters {
        decode_frame(
            1,
            black_box(&pframe),
            black_box(&prev),
            black_box(&mut dst),
            w,
            h,
        )
        .unwrap();
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    println!(
        "video P-frame (skip) 240x160: {:.2} ns/iter ({:.2} fps, {:.2} MPixels/sec)",
        elapsed.as_nanos() as f64 / iters as f64,
        iters as f64 / secs,
        ((iters * 240 * 160) as f64 / secs) / 1_000_000.0
    );

    // Type 2: P-frame plus deblock.
    let iters = 2000;
    let start = Instant::now();
    for _ in 0..iters {
        decode_frame(
            2,
            black_box(&pframe),
            black_box(&prev),
            black_box(&mut dst),
            w,
            h,
        )
        .unwrap();
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    println!(
        "video Type-2 (skip+deblock) 240x160: {:.2} ns/iter ({:.2} fps, {:.2} MPixels/sec)",
        elapsed.as_nanos() as f64 / iters as f64,
        iters as f64 / secs,
        ((iters * 240 * 160) as f64 / secs) / 1_000_000.0
    );

    // Deblock alone.
    let iters = 5000;
    let mut fb2 = fb.clone();
    let start = Instant::now();
    for _ in 0..iters {
        apply_deblock(black_box(&mut fb2), w, h).unwrap();
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    println!(
        "deblock 240x160: {:.2} ns/iter ({:.2} fps, {:.2} MPixels/sec)",
        elapsed.as_nanos() as f64 / iters as f64,
        iters as f64 / secs,
        ((iters * 240 * 160) as f64 / secs) / 1_000_000.0
    );

    // Mobiclip GBA v2 / DS Standard Audio (__SxCodec): decode 128 frames (65536 GBA samples) mixing keyframe + pitched/unvoiced P-frames.
    let cb = StandardAudioCodebook::parse(include_bytes!("../tests/golden/fastaudio_synth_cb.bin"))
        .unwrap();
    let seq_pitched = include_bytes!("../tests/golden/fastaudio_seq_pitched_in.bin");
    let seq_unvoiced = include_bytes!("../tests/golden/fastaudio_seq_unvoiced_in.bin");
    let mut fastaudio_stream = Vec::new();
    // Repeat pitched + unvoiced sequences to get 128 frames (= 65536 samples).
    for _ in 0..16 {
        fastaudio_stream.extend_from_slice(seq_pitched);
        fastaudio_stream.extend_from_slice(seq_unvoiced);
    }
    let mut fastaudio_dec = StandardAudioDecoder::new(cb);
    let mut fa_out = vec![0i8; 256 * STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME];
    // Warm up and verify exact sample count.
    let (fa_bytes, fa_samples) = fastaudio_dec
        .decode_stream_into(&fastaudio_stream, &mut fa_out)
        .unwrap();
    assert_eq!(fa_bytes, fastaudio_stream.len());
    assert!(fa_samples > 0);
    fa_out.truncate(fa_samples);
    let fa_iters = 500;
    let start = Instant::now();
    for _ in 0..fa_iters {
        let _ = fastaudio_dec
            .decode_stream_into(black_box(&fastaudio_stream), black_box(&mut fa_out))
            .unwrap();
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    let frames_per_iter = fa_samples / STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME;
    println!(
        "v2 StandardAudio ({} frames / {} samples): {:.2} ns/frame ({:.2} MSamples/sec)",
        frames_per_iter,
        fa_samples,
        elapsed.as_nanos() as f64 / (fa_iters * frames_per_iter) as f64,
        ((fa_iters * fa_samples) as f64 / secs) / 1_000_000.0
    );
}
