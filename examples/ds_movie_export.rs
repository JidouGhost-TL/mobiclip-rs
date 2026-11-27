//! Export a DS `VXDS` or `MODS` movie: the video as YUV4MPEG2 and each audio track as WAV.
//!
//! `cargo run --release --example ds_movie_export -- <movie> <out-prefix> [--pcm]`
//!
//! Writes `<out-prefix>.y4m` and `<out-prefix>.track<N>.wav` (16-bit mono). With `--pcm`
//! each track is also written as bare little-endian `i16` samples (`.track<N>.pcm16`).
use mobiclip::ds::MovieDecoder;
use std::io::Write;

fn wav(rate: u32, samples: &[i16]) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut w = Vec::with_capacity(44 + data as usize);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // mono
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        w.extend_from_slice(&s.to_le_bytes());
    }
    w
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return Err("usage: ds_movie_export <movie> <out-prefix> [--pcm]".into());
    }
    let pcm_too = a.iter().any(|x| x == "--pcm");
    let data = std::fs::read(&a[1])?;
    let mut movie = MovieDecoder::new(&data)?;
    let info = *movie.info();
    let mut y4m = std::io::BufWriter::new(std::fs::File::create(format!("{}.y4m", a[2]))?);
    y4m.write_all(movie.y4m_header().as_bytes())?;
    let mut frame = vec![0u8; movie.i420_frame_size()];
    let mut audio = vec![Vec::new(); info.audio_tracks as usize];
    while let Some(i) = movie
        .decode_next(&mut audio)
        .map_err(|e| format!("frame decode: {e}"))?
    {
        movie.write_i420(&mut frame)?;
        y4m.write_all(b"FRAME\n")?;
        y4m.write_all(&frame)
            .map_err(|e| format!("frame {i}: {e}"))?;
    }
    y4m.flush()?;
    for (t, s) in audio.iter().enumerate() {
        std::fs::write(format!("{}.track{t}.wav", a[2]), wav(info.audio_rate, s))?;
        if pcm_too {
            let b: Vec<u8> = s.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{}.track{t}.pcm16", a[2]), b)?;
        }
    }
    Ok(())
}
