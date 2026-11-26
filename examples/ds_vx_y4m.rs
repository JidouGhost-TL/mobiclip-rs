//! Decode a DS libVX (`VXDS`) movie's video to YUV4MPEG2.
//!
//! `cargo run --release --example ds_vx_y4m -- <movie.vx> <out.y4m | -> [--raw]`
//!
//! `-` writes to stdout; `--raw` writes bare I420 frames without the Y4M framing.
use mobiclip::ds::{y4m_header, VxdsMovie, VxdsVideoDecoder};
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return Err("usage: ds_vx_y4m <movie.vx> <out.y4m | -> [--raw]".into());
    }
    let raw = a.iter().any(|x| x == "--raw");
    let data = std::fs::read(&a[1])?;
    let movie = VxdsMovie::parse(&data)?;
    let h = movie.header;
    let mut dec = VxdsVideoDecoder::new_boxed(h.width, h.height, h.quantizer)?;
    let mut out: Box<dyn Write> = if a[2] == "-" {
        Box::new(std::io::BufWriter::new(std::io::stdout().lock()))
    } else {
        Box::new(std::io::BufWriter::new(std::fs::File::create(&a[2])?))
    };
    if !raw {
        out.write_all(y4m_header(h.width, h.height, h.fps_16_16, 1 << 16).as_bytes())?;
    }
    let mut frame = vec![0u8; dec.i420_frame_size()];
    for f in movie.frames() {
        dec.decode_frame_payload(f?.payload)?;
        dec.write_i420(&mut frame)?;
        if !raw {
            out.write_all(b"FRAME\n")?;
        }
        out.write_all(&frame)?;
    }
    out.flush()?;
    Ok(())
}
