#![no_main]
use libfuzzer_sys::fuzz_target;
use mobiclip::ds::*;

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 { return; }
    // trailing 8 bytes: parameters for split_* (video_bits, tracks, packets)
    let (body, p) = data.split_at(data.len() - 8);
    let vbits = u32::from_le_bytes([p[0], p[1], p[2], 0]) as usize;
    let tracks = u32::from(p[3]) | (u32::from(p[7]) << 24);
    let pk = u16::from_le_bytes([p[4], p[5]]);
    let _ = mods_is_key_frame(body);
    let _ = audio_start(vbits);
    let _ = split_vxds_audio(body, vbits, tracks, pk, |_, _| {});
    if let Ok(m) = VxdsMovie::parse(body) {
        let _ = m.header.fps();
        for f in m.frames().take(4096) {
            let Ok(f) = f else { break };
            let _ = split_vxds_audio(f.payload, vbits, m.header.audio_tracks, f.audio_packets, |_, _| {});
        }
        for i in 0..m.header.keyframe_count.min(64) { let _ = m.keyframe(i); }
        let _ = m.keyframe(u32::MAX);
        for t in 0..m.header.audio_tracks.min(8) { let _ = m.codebook(t); }
        let _ = m.codebook(u32::MAX);
    }
    {
        if let Ok(m) = ModsMovie::parse(body) {
            let _ = m.header.fps();
            let _ = m.header.data_offset();
            for f in m.frames().take(4096) {
                let Ok(f) = f else { break };
                let _ = split_mods_audio(&m.header, f.payload, vbits, f.audio_packets, |_, _| {});
            }
            for i in 0..m.header.keyframe_count.min(64) { let _ = m.keyframe(i); }
            let _ = m.keyframe(u32::MAX);
            for t in 0..u32::from(m.header.audio_tracks).min(8) { let _ = m.codebook(t); }
            let _ = m.codebook(u32::MAX);
        }
    }
    let _ = ModsHeader::parse(data);
    let _ = VxdsHeader::parse(data);
});
