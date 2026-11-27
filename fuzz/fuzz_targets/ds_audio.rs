#![no_main]
use libfuzzer_sys::fuzz_target;
use mobiclip::ds::*;
use mobiclip::v2::{StandardAudioCodebook, StandardAudioDecoder, STANDARD_AUDIO_CODEBOOK_SIZE};

fuzz_target!(|data: &[u8]| {
    let Some((&sel, rest)) = data.split_first() else { return };
    let mut out = [0i16; DS_SAMPLES_PER_PACKET];
    let _ = AudioCodec::from_id(u16::from(sel));
    match sel % 4 {
        0 => {
            if rest.len() < STANDARD_AUDIO_CODEBOOK_SIZE { let _ = StandardAudioCodebook::parse(rest); return; }
            let (cb, pk) = rest.split_at(STANDARD_AUDIO_CODEBOOK_SIZE);
            let Ok(cb) = StandardAudioCodebook::parse(cb) else { return };
            let mut d = StandardAudioDecoder::new(cb.clone());
            let mut f = [0i16; 128];
            let mut pos = 0;
            while pos < pk.len() {
                match d.decode_frame_i16(&pk[pos..], &mut f) { Ok(n) => { assert!(n > 0); pos += n } Err(_) => break }
            }
            let mut g = StandardAudioDecoder::new(cb.clone());
            let _ = g.decode_stream_i16(pk, 4096);
            let mut g = StandardAudioDecoder::new(cb.clone());
            let _ = g.decode_stream(pk, 4096);
            let mut buf = vec![0i16; 128 * 64];
            let mut g = StandardAudioDecoder::new(cb.clone());
            let _ = g.decode_stream_i16_into(pk, &mut buf);
            let mut buf8 = vec![0i8; 512 * 16];
            let mut g = StandardAudioDecoder::new(cb);
            let _ = g.decode_stream_into(pk, &mut buf8);
            let mut f8 = [0i8; 512];
            let mut pos = 0;
            g.reset();
            while pos < pk.len() {
                match g.decode_frame(&pk[pos..], &mut f8) { Ok(n) => pos += n, Err(_) => break }
            }
        }
        1 => {
            let mut d = FastAudioDecoder::new();
            for p in rest.chunks(FAST_AUDIO_PACKET_SIZE) { let _ = d.decode_packet(p, &mut out); }
            let mut d = FastAudioDecoder::new();
            let _ = d.decode_stream(rest);
        }
        2 => {
            let mut d = ImaAdpcmDecoder::new();
            let mut pos = 0;
            let mut key = true;
            while pos < rest.len() {
                key = !key || pos == 0;
                match d.decode_packet_with_header(&rest[pos..], key, &mut out) { Ok(n) => pos += n, Err(_) => break }
                let _ = (d.predictor(), d.step_index());
                key = rest[pos.min(rest.len() - 1)] & 1 == 1;
            }
            let _ = d.set_key_header(rest);
        }
        _ => {
            for p in rest.chunks(PCM_PACKET_SIZE) { let _ = decode_pcm_packet(p, &mut out); }
        }
    }
});
