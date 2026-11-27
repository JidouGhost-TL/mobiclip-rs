#![no_main]
use libfuzzer_sys::fuzz_target;
use mobiclip::ds::ModsVideoDecoder;

// layout: tag(2) | w/16 (1) | h/16 (1) | { u16 len | payload }*
fuzz_target!(|data: &[u8]| {
    if data.len() < 4 { return; }
    let tag = [data[0], data[1]];
    let w = u32::from(data[2]) * 16;
    let h = (u32::from(data[3]) % 32) * 16; // up to 496 rows: beyond the DS screen on purpose
    let Ok(mut d) = ModsVideoDecoder::for_tag(tag, w, h) else { return };
    let mut frame = vec![0u8; d.i420_frame_size()];
    let mut rest = &data[4..];
    while rest.len() >= 2 {
        let n = usize::from(u16::from_le_bytes([rest[0], rest[1]])).min(rest.len() - 2);
        let p = &rest[2..2 + n];
        rest = &rest[2 + n..];
        match d.decode_frame_payload(p) {
            Ok(bits) => { assert!(bits <= p.len() * 8 + 16, "bits {bits} > payload {}", p.len()); }
            Err(_) => {}
        }
        d.write_i420(&mut frame).unwrap();
    }
});
