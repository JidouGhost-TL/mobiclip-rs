//! Hostile-input regressions from the robustness review (fuzzing, 2026-11-27).
//!
//! Every input here is synthetic: a hand-written header or a minimised fuzz input. None of
//! them contains retail data.

use mobiclip::ds::{
    split_vxds_audio, ModsHeader, ModsVideoDecoder, MovieDecoder, VxdsVideoDecoder,
};
use mobiclip::Error;

fn mods_header(tag: &[u8; 2], frames: u32, width: u32, height: u32) -> Vec<u8> {
    let mut d = vec![0u8; 0x34];
    d[..4].copy_from_slice(b"MODS");
    d[4..6].copy_from_slice(tag);
    d[8..12].copy_from_slice(&frames.to_le_bytes());
    d[12..16].copy_from_slice(&width.to_le_bytes());
    d[16..20].copy_from_slice(&height.to_le_bytes());
    d
}

fn vxds_movie(width: u32, height: u32, q: u32, frames: u32, payloads: &[&[u8]]) -> Vec<u8> {
    let mut d = vec![0u8; 0x30];
    d[..4].copy_from_slice(b"VXDS");
    for (i, v) in [frames, width, height, 15 << 16, q].iter().enumerate() {
        d[4 + 4 * i..8 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    for p in payloads {
        d.extend(((p.len() + 2) as u16).to_le_bytes());
        d.extend(0u16.to_le_bytes());
        d.extend_from_slice(p);
    }
    d
}

/// R2: "MODS" plus one byte indexed `data[5]` and panicked (release builds too).
#[test]
fn five_byte_mods_is_an_error() {
    assert_eq!(
        ModsHeader::parse(b"MODSN").unwrap_err(),
        Error::UnexpectedEof
    );
    assert!(MovieDecoder::new(b"MODSN").is_err());
}

/// R1: the MODS height sized six frame buffers with no upper bound; a 52-byte header with
/// height 16,777,216 made `MovieDecoder::new` take 32 GiB.
#[test]
fn mods_height_is_bounded() {
    for h in [208, 4096, 65_536, 0x0100_0000, 0xFFFF_FFF0] {
        let d = mods_header(b"N3", 1, 256, h);
        assert!(
            matches!(MovieDecoder::new(&d), Err(Error::InvalidDimensions { .. })),
            "height {h}"
        );
        assert!(
            ModsVideoDecoder::for_tag(*b"N3", 256, h).is_err(),
            "height {h}"
        );
    }
    assert!(MovieDecoder::new(&mods_header(b"N3", 1, 256, 192)).is_ok());
}

/// Track cap: a 52-byte `MODS` header with 65,535 FastAudio tracks made `MovieDecoder::new`
/// build 65,535 decoders (retail movies carry at most 14).
#[test]
fn mods_track_count_is_bounded() {
    let with_tracks = |n: u16| {
        let mut d = mods_header(b"N3", 1, 256, 192);
        d[0x18..0x1a].copy_from_slice(&2u16.to_le_bytes());
        d[0x1a..0x1c].copy_from_slice(&n.to_le_bytes());
        d
    };
    for n in [17, 0xFFFF] {
        assert!(
            matches!(
                MovieDecoder::new(&with_tracks(n)),
                Err(Error::InvalidHeader(_))
            ),
            "{n} tracks"
        );
    }
    assert_eq!(
        MovieDecoder::new(&with_tracks(16))
            .unwrap()
            .info()
            .audio_tracks,
        16
    );
}

/// R4: `packets_per_track * tracks` overflowed `u32` (a panic in debug builds).
#[test]
fn vxds_audio_packet_count_overflow_is_an_error() {
    let payload = [0u8; 64];
    assert!(split_vxds_audio(&payload, 0, 0x1_0002, 0xFFFF, |_, _| {}).is_err());
}

/// One 256x16 VXDS intra frame (minimised fuzz input, 28 payload bytes) that decodes.
const PX_AT_FRAME: [u8; 28] = [
    0xbb, 0x70, 0x02, 0x62, 0x08, 0x00, 0x8b, 0x98, 0x33, 0x66, 0x8c, 0x19, 0x63, 0xc6, 0x98, 0x31,
    0x66, 0xcc, 0x19, 0x33, 0xc6, 0x8c, 0x31, 0x63, 0xcc, 0x98, 0x33, 0x66,
];

/// R8: after an error the decoder went on and returned frames decoded against state the
/// retail decoder would not have.
#[test]
fn movie_decoder_stops_after_an_error() {
    let d = vxds_movie(256, 16, 0, 2, &[&[0, 0], &PX_AT_FRAME]);
    let mut m = MovieDecoder::new(&d).unwrap();
    assert!(m.decode_next(&mut []).is_err());
    assert!(
        m.decode_next(&mut []).is_err(),
        "frame 1 must not decode after frame 0 failed"
    );
}

/// R9: a movie cut at a frame-record boundary ended with `Ok(None)` before the declared count.
#[test]
fn truncated_movie_is_an_error() {
    let d = vxds_movie(256, 16, 0, 3, &[&PX_AT_FRAME]);
    let mut m = MovieDecoder::new(&d).unwrap();
    assert_eq!(m.decode_next(&mut []), Ok(Some(0)));
    assert_eq!(m.decode_next(&mut []), Err(Error::UnexpectedEof));
}

/// R7 (policy decision pending): this frame's intra chroma prediction on row 0 reads the row
/// above the frame buffer (index -256). The VX core substitutes 0 and returns Ok; no retail
/// stream in the corpus does this (0 of 41 VXDS movies), so the retail output is unknown.
/// `Vx2` refuses the same situation ("vx2 reads before the frame buffer").
#[test]
#[ignore = "R7: decide whether VX refuses reads outside the frame, as Vx2 does"]
fn vx_read_outside_the_frame_is_refused() {
    let mut d = VxdsVideoDecoder::new_boxed(256, 16, 0).unwrap();
    assert!(d.decode_frame_payload(&PX_AT_FRAME).is_err());
}

/// One 96x48 `N3` intra frame (minimised fuzz input, 38 bytes) whose bilinear prediction
/// computes samples outside 0..=255; `pack4` lets them carry into the neighbouring pixels and
/// the frame decodes Ok. No retail stream in the corpus does this (0 of 36,560 frames from
/// 119 MODS movies).
const VX2_BILINEAR_FRAME: [u8; 38] = [
    0x81, 0xad, 0x28, 0x13, 0x0c, 0x30, 0x59, 0x70, 0xa4, 0x24, 0xa4, 0xa4, 0x6f, 0x8a, 0x9b, 0x23,
    0xa6, 0xc8, 0x10, 0xe2, 0x29, 0x6e, 0x29, 0x29, 0x46, 0x00, 0x37, 0xee, 0xa4, 0x24, 0xc2, 0xa4,
    0xfb, 0x9b, 0x28, 0x80, 0x00, 0xa1,
];

/// R7 (policy decision pending), the Vx2 half: settle with the retail decoder in the emulator
/// harness, then either keep the output as a golden or refuse.
#[test]
#[ignore = "R7: run VX2_BILINEAR_FRAME through the retail __Vx2Codec, then pin or refuse"]
fn vx2_bilinear_out_of_range_is_settled() {
    let mut d = ModsVideoDecoder::for_tag(*b"N3", 96, 48).unwrap();
    assert!(d.decode_frame_payload(&VX2_BILINEAR_FRAME).is_err());
}

/// R6: the output was sized from the header length (up to 2 GiB) before the payload was
/// checked.
#[test]
fn adpcm_vec_checks_the_payload_first() {
    assert!(mobiclip::decode_adpcm2_channel_vec(&[0, 0, 0, 0], u32::MAX).is_err());
}

/// R3: the VX frame ring (about 288 KiB for `VXDS`) was built on the stack and then moved into
/// a `Box`; `MovieDecoder::new` needed about 2 MiB of stack in debug builds and 320 KiB in
/// release. With `alloc` the ring is on the heap, so both fit a 256 KiB thread.
#[test]
fn vx_decoders_build_on_a_small_stack() {
    let d = vxds_movie(256, 192, 0, 1, &[&PX_AT_FRAME]);
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            let m = MovieDecoder::new(&d).unwrap();
            assert_eq!(m.info().height, 192);
            assert!(VxdsVideoDecoder::new_boxed(256, 192, 0).is_ok());
            assert!(mobiclip::VxgbVideoDecoder::new_boxed(256, 160, 32).is_ok());
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A synthetic 16x16 `N3` intra frame (random bytes) that decodes.
const VX2_OK_FRAME: [u8; 8] = [0xf1, 0xcf, 0x7e, 0x64, 0x09, 0x85, 0x42, 0x84];
/// A synthetic 16x16 `N3` intra frame (random bytes) whose reconstruction leaves the retail
/// clamp table.
const VX2_CLAMP_FRAME: [u8; 8] = [0x93, 0xf8, 0xf4, 0x71, 0x70, 0xd3, 0xb8, 0x9a];

fn mods_movie(payloads: &[&[u8]]) -> Vec<u8> {
    let mut d = mods_header(b"N3", payloads.len() as u32, 16, 16);
    for p in payloads {
        d.extend(0u16.to_le_bytes());
        d.extend(((p.len() / 4) as u16).to_le_bytes());
        d.extend_from_slice(p);
    }
    d
}

/// The clamp-table refusal is its own error and names the frame; the decoder is latched
/// after it and still shows the last good frame.
#[test]
fn clamp_refusal_names_the_frame_and_latches() {
    let d = mods_movie(&[&VX2_OK_FRAME, &VX2_CLAMP_FRAME, &VX2_OK_FRAME]);
    let mut m = MovieDecoder::new(&d).unwrap();
    let mut good = vec![0u8; m.i420_frame_size()];
    assert_eq!(m.decode_next(&mut []), Ok(Some(0)));
    m.write_i420(&mut good).unwrap();
    assert_eq!(
        m.decode_next(&mut []),
        Err(Error::OutsideRetailClampTable { frame: 1 })
    );
    assert!(matches!(
        m.decode_next(&mut []),
        Err(Error::CorruptedData(_))
    ));
    let mut after = vec![0u8; m.i420_frame_size()];
    m.write_i420(&mut after).unwrap();
    assert_eq!(after, good);

    let mut v = ModsVideoDecoder::from_header(&ModsHeader::parse(&d).unwrap()).unwrap();
    assert!(v.decode_frame_payload(&VX2_OK_FRAME).is_ok());
    assert!(v.decode_frame_payload(&VX2_OK_FRAME).is_ok());
    assert_eq!(
        v.decode_frame_payload(&VX2_CLAMP_FRAME),
        Err(Error::OutsideRetailClampTable { frame: 2 })
    );
}
