#![no_main]
use libfuzzer_sys::fuzz_target;
use mobiclip::*;

fuzz_target!(|data: &[u8]| {
    let _ = MobiclipVersion::detect_from_bytes(data);
    let _ = scan_mobiclip_streams(data);
    let Ok(v) = MobiclipStreamView::parse_at(data, 0) else {
        // raw codec paths on unstructured bytes
        if data.len() > 6 {
            let (w, h) = (u32::from(data[0] & 15) * 16 + 16, u32::from(data[1] & 7) * 16 + 16);
            let n = (w * h) as usize;
            let prev = vec![0u16; n];
            let mut dst = vec![0u16; n];
            let _ = decode_frame(data[2] % 3, &data[3..], &prev, &mut dst, w, h);
            let mut out = vec![0i8; 4096];
            let nb = u32::from(u16::from_le_bytes([data[3], data[4]]));
            let _ = decode_adpcm2_channel(&data[5..], nb, &mut out);
            let _ = decode_pcm16_to_i8(&data[5..], nb, &mut out);
            for ch in 1..=2 { for c in 0..=2 { let _ = AudioDecoder::new(ch, c).decode_frame(&data[3..], &mut out); } }
        }
        return;
    };
    let h = v.header;
    let (w, ht) = (h.width, h.height);
    let n = (w * ht) as usize;
    let mut prev = vec![0u16; n];
    let mut dst = vec![0u16; n];
    for (i, f) in v.video_frames().take(64).enumerate() {
        let t = v.video_frame_type(i as u32).unwrap_or(0);
        let _ = decode_frame(t, f, &prev, &mut dst, w, ht);
        core::mem::swap(&mut prev, &mut dst);
    }
    let _ = v.video_frame(u32::MAX);
    let mut out = vec![0i8; 1 << 16];
    let ad = AudioDecoder::new(h.audio_channels, h.audio_codec_id);
    for f in v.audio_frames().take(64) {
        let _ = ad.decode_frame(f, &mut out);
    }
});
