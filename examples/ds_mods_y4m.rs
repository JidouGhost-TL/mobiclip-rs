//! Decode a DS libMobiclip (`MODS`) movie's video to YUV4MPEG2.
//!
//! `cargo run --release --example ds_mods_y4m -- <movie.mods> <out.y4m | -> [--raw] [--bits] [--keys]`
//!
//! `-` writes to stdout; `--raw` writes bare I420 frames; `--bits` prints each frame's video
//! length in bits to stderr; `--keys` decodes key frames only.
use mobiclip::ds::{y4m_header, ModsMovie, ModsVideoDecoder};
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return Err("usage: ds_mods_y4m <movie.mods> <out.y4m | -> [--raw] [--bits]".into());
    }
    let raw = a.iter().any(|x| x == "--raw");
    let bits = a.iter().any(|x| x == "--bits");
    let keys = a.iter().any(|x| x == "--keys");
    let data = std::fs::read(&a[1])?;
    let movie = ModsMovie::parse(&data)?;
    let h = movie.header;
    let mut dec = ModsVideoDecoder::for_tag(h.tag, h.width, h.height)?;
    let mut out: Box<dyn Write> = if a[2] == "-" {
        Box::new(std::io::BufWriter::new(std::io::stdout().lock()))
    } else {
        Box::new(std::io::BufWriter::new(std::fs::File::create(&a[2])?))
    };
    if !raw {
        let (num, den) = (u64::from(h.fps_8_24), 1u64 << 24);
        out.write_all(
            y4m_header(
                h.width,
                h.height,
                num as u32,
                den.min(u64::from(u32::MAX)) as u32,
            )
            .as_bytes(),
        )?;
    }
    let mut frame = vec![0u8; dec.i420_frame_size()];
    for f in movie.frames() {
        let f = f?;
        if keys && f.payload.get(1).is_some_and(|b| b & 0x80 == 0) {
            continue;
        }
        let n = dec
            .decode_frame_payload(f.payload)
            .map_err(|e| format!("frame {}: {e}", f.index))?;
        if bits {
            eprintln!("{} {}", f.index, n);
        }
        dec.write_i420(&mut frame)?;
        if !raw {
            out.write_all(b"FRAME\n")?;
        }
        out.write_all(&frame)?;
    }
    out.flush()?;
    Ok(())
}
