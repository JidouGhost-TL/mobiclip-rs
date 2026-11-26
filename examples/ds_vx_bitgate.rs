//! Experiment: decode DS VX demo frames, compare consumed bits with the demo AVI bit lengths.
use mobiclip::v2::video::{VxVideoCore, VxgbBitReader};
type Ds = VxVideoCore<0xC000, 0x6000, 0xC71, 0x339, 0x3A8, 192, true>;
fn u16le(d: &[u8], o: usize) -> usize {
    u16::from_le_bytes([d[o], d[o + 1]]) as usize
}
fn u32le(d: &[u8], o: usize) -> usize {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as usize
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let vx = std::fs::read(&a[1]).unwrap();
    let avi = std::fs::read(&a[2]).unwrap();
    let end = avi.windows(4).position(|w| w == b"idx1").unwrap();
    let mut bits = vec![];
    let mut i = 0;
    while i + 8 < end {
        if &avi[i..i + 4] == b"00dc" {
            let n = u32le(&avi, i + 4);
            if n >= 4 {
                bits.push(u32le(&avi, i + 8));
            }
            i += 8 + n + (n & 1);
        } else {
            i += 1;
        }
    }
    let nf = u32le(&vx, 4);
    let w = u32le(&vx, 8) as u32;
    let h = u32le(&vx, 12) as u32;
    let q = u32le(&vx, 20) as u32;
    let mut dec = Box::new(Ds::new(w, h, q).unwrap());
    let mut o = 0x30;
    let (mut ok, mut bad) = (0, 0);
    for f in 0..nf {
        let n = u16le(&vx, o);
        let pay = &vx[o + 4..o + 2 + n];
        let mut br = VxgbBitReader::new(pay).unwrap();
        let r = dec.decode_frame(&mut br);
        let got = br.bit_offset();
        let want = bits.get(f).copied().unwrap_or(0);
        if r.is_ok() && got == want {
            ok += 1
        } else {
            if bad < 5 {
                println!("frame {f}: {r:?} got {got} want {want}");
            }
            bad += 1;
        }
        o += 2 + n;
    }
    println!(
        "{} {}x{} q={} frames {} avi {} ok {} bad {}",
        a[1],
        w,
        h,
        q,
        nf,
        bits.len(),
        ok,
        bad
    );
}
