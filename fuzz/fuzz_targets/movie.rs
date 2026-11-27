#![no_main]
use libfuzzer_sys::fuzz_target;
use mobiclip::ds::MovieDecoder;

fuzz_target!(|data: &[u8]| {
    let Ok(mut m) = MovieDecoder::new(data) else { return };
    let info = *m.info();
    let _ = m.y4m_header();
    let mut audio = vec![Vec::new(); (info.audio_tracks as usize).min(8)];
    let mut frame = vec![0u8; m.i420_frame_size()];
    for _ in 0..256 {
        match m.decode_next(&mut audio) {
            Ok(Some(_)) => m.write_i420(&mut frame).unwrap(),
            _ => break,
        }
    }
});
