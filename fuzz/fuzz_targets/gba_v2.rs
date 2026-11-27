#![no_main]
use libfuzzer_sys::fuzz_target;
use mobiclip::v2::*;

fuzz_target!(|data: &[u8]| {
    let _ = scan_vxgb_streams(data);
    if let Some(a) = SfcdArchive::find_in_rom(data) {
        for e in a.entries().take(128) { let _ = e; }
    }
    let _ = SfcdArchive::parse_at(data, 0);
    let mut m = GbaMatrixMapper::new(data);
    if data.len() >= 12 {
        let w = |i: usize| u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        let _ = m.map_sectors(w(0), w(4), w(8));
        let _ = m.read_linear(w(0) as usize, w(4) as usize);
    }
    let Ok(v) = VxgbStreamView::parse_at(data, 0) else { return };
    let _ = v.chapter_count();
    for i in 0..8 { let _ = v.chapter_start_frame(i); let _ = v.seek_entry(i); }
    let _ = v.chapter_start_frame(u32::MAX);
    let _ = v.seek_entry(u32::MAX);
    if let Ok(mut a) = v.standard_audio_decoder() {
        let _ = a.decode_stream(v.standard_audio_packets(), 256);
    }
    let Ok(mut d) = VxgbVideoDecoder::from_header(&v.header) else { return };
    let Ok(mut br) = VxgbBitReader::new(v.video_data()) else { return };
    let mut bgr = vec![0u16; 256 * 160];
    for _ in 0..v.header.num_frames.min(32) {
        if d.decode_frame(&mut br).is_err() { break; }
        let _ = d.to_bgr555_dithered(&mut bgr);
    }
    if let Ok((_, bit, _)) = v.seek_entry(0) {
        let _ = VxgbBitReader::from_bit_offset(v.video_data(), bit as usize);
    }
});
