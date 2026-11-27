#![no_main]
use libfuzzer_sys::fuzz_target;
use mobiclip::ds::VxdsVideoDecoder;
use mobiclip::v2::{VxgbBitReader, VxgbVideoDecoder};

// layout: gen(1) | w/16 (1) | h/16 (1) | q (1) | { u16 len | payload }*
fuzz_target!(|data: &[u8]| {
    if data.len() < 4 { return; }
    let w = u32::from(data[1]) * 16;
    let h = u32::from(data[2]) * 16;
    let q = u32::from(data[3]);
    let mut rest = &data[4..];
    if data[0] & 1 == 0 {
        let Ok(mut d) = VxdsVideoDecoder::new_boxed(w, h, q) else { return };
        let mut frame = vec![0u8; d.i420_frame_size()];
        while rest.len() >= 2 {
            let n = usize::from(u16::from_le_bytes([rest[0], rest[1]])).min(rest.len() - 2);
            let p = &rest[2..2 + n];
            rest = &rest[2 + n..];
            if let Ok(bits) = d.decode_frame_payload(p) {
                assert!(bits <= p.len() * 8 + 16);
            }
            d.write_i420(&mut frame).unwrap();
        }
    } else {
        let Ok(mut d) = VxgbVideoDecoder::new_boxed(w, h, q) else { return };
        let mut frame = vec![0u8; d.i420_frame_size()];
        let mut bgr = vec![0u16; 256 * 160];
        let mut rgb = vec![0u8; 256 * 160 * 3];
        let Ok(mut br) = VxgbBitReader::new(rest) else { return };
        for _ in 0..64 {
            if d.decode_frame(&mut br).is_err() { break; }
            d.write_i420(&mut frame).unwrap();
            let _ = d.to_bgr555_dithered(&mut bgr);
            let _ = d.to_rgb888(&mut rgb);
        }
        let _ = VxgbBitReader::from_bit_offset(rest, usize::from(data[0]) * 977);
    }
});
