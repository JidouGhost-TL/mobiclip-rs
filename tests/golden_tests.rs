//! Byte-exact ARM7TDMI golden tests for `mobiclip`.
//!
//! Every fixture under `tests/golden/` was produced by executing the
//! real, unmodified ARM7TDMI decoder routines from retail Mobiclip GBA
//! v1 ROMs in an ARM emulator (Unicorn) on clean-room synthetic,
//! deterministic inputs. No retail audio or video frame data is used.
//! All comparisons are strict `assert_eq!` with zero tolerance.

use mobiclip::{
    apply_deblock, decode_adpcm2_channel, decode_frame, decode_iframe, MobiclipHeader,
    MobiclipVersion, DELTA_TABLE,
};

const W: u32 = 240;
const H: u32 = 160;

fn words_to_pixels(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn pixels_to_bytes(fb: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(fb.len() * 2);
    for &p in fb {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out
}

// =====================================================================
// Audio: 2-bit ADPCM (codec_id == 2)
// =====================================================================

fn audio_case(input: &[u8], expected: &[u8], label: &str) {
    let words = (input.len() - 4) / 4;
    let num_pcm16_bytes = (words * 32) as u32;
    let mut out = vec![0i8; expected.len()];
    let n = decode_adpcm2_channel(input, num_pcm16_bytes, &mut out).unwrap();
    assert_eq!(n, expected.len(), "{label} sample count");
    let got: Vec<u8> = out.iter().map(|&s| s as u8).collect();
    assert_eq!(got.as_slice(), expected, "{label} byte-exact mismatch");
}

#[test]
fn golden_audio_zero() {
    audio_case(
        include_bytes!("golden/audio_zero_in.bin"),
        include_bytes!("golden/audio_zero_out.bin"),
        "audio_zero",
    );
}

#[test]
fn golden_audio_maxcode() {
    audio_case(
        include_bytes!("golden/audio_maxcode_in.bin"),
        include_bytes!("golden/audio_maxcode_out.bin"),
        "audio_maxcode",
    );
}

#[test]
fn golden_audio_wrap88() {
    audio_case(
        include_bytes!("golden/audio_wrap88_in.bin"),
        include_bytes!("golden/audio_wrap88_out.bin"),
        "audio_wrap88",
    );
}

#[test]
fn golden_audio_wrap85() {
    audio_case(
        include_bytes!("golden/audio_wrap85_in.bin"),
        include_bytes!("golden/audio_wrap85_out.bin"),
        "audio_wrap85",
    );
}

#[test]
fn golden_audio_min84() {
    audio_case(
        include_bytes!("golden/audio_min84_in.bin"),
        include_bytes!("golden/audio_min84_out.bin"),
        "audio_min84",
    );
}

#[test]
fn golden_audio_ramp44() {
    audio_case(
        include_bytes!("golden/audio_ramp44_in.bin"),
        include_bytes!("golden/audio_ramp44_out.bin"),
        "audio_ramp44",
    );
}

#[test]
fn delta_table_wrapping_boundaries() {
    // step 32767: half 16383, step+half 49150 wraps to -16386 as i16.
    assert_eq!(DELTA_TABLE[88], [16383, -16386, -16383, 16386]);
    // step 22358 (index 84): step+half 33537 wraps to -31999.
    assert_eq!(DELTA_TABLE[84][1], -31999);
    assert_eq!(DELTA_TABLE[0], [3, 10, -3, -10]);
}

// =====================================================================
// Video: I-frame, deblock, P-frames, Type 2
// =====================================================================

#[test]
fn golden_iframe() {
    let input = include_bytes!("golden/iframe_in.bin");
    let expected = include_bytes!("golden/iframe_out.bin");
    let mut fb = vec![0u16; (W * H) as usize];
    decode_iframe(input, &mut fb, W, H).unwrap();
    assert_eq!(pixels_to_bytes(&fb).as_slice(), &expected[..]);
}

#[test]
fn golden_deblock() {
    let input = include_bytes!("golden/deblock_in.bin");
    let expected = include_bytes!("golden/deblock_out.bin");
    let mut fb = words_to_pixels(input);
    apply_deblock(&mut fb, W, H).unwrap();
    assert_eq!(pixels_to_bytes(&fb).as_slice(), &expected[..]);
}

fn pframe_case(input: &[u8], expected: &[u8], frame_type: u8, label: &str) {
    let prev = words_to_pixels(include_bytes!("golden/prev_reference.bin"));
    let mut dst = vec![0x7FFFu16; (W * H) as usize];
    decode_frame(frame_type, input, &prev, &mut dst, W, H).unwrap();
    assert_eq!(
        pixels_to_bytes(&dst).as_slice(),
        expected,
        "{label} byte-exact mismatch"
    );
}

#[test]
fn golden_pframe_skip() {
    pframe_case(
        include_bytes!("golden/pframe_skip_in.bin"),
        include_bytes!("golden/pframe_skip_out.bin"),
        1,
        "pframe_skip",
    );
}

#[test]
fn golden_pframe_mv() {
    pframe_case(
        include_bytes!("golden/pframe_mv_in.bin"),
        include_bytes!("golden/pframe_mv_out.bin"),
        1,
        "pframe_mv",
    );
}

#[test]
fn golden_pframe_mvres() {
    pframe_case(
        include_bytes!("golden/pframe_mvres_in.bin"),
        include_bytes!("golden/pframe_mvres_out.bin"),
        1,
        "pframe_mvres",
    );
}

#[test]
fn golden_pframe_solid() {
    pframe_case(
        include_bytes!("golden/pframe_solid_in.bin"),
        include_bytes!("golden/pframe_solid_out.bin"),
        1,
        "pframe_solid",
    );
}

#[test]
fn golden_pframe_hsplit() {
    pframe_case(
        include_bytes!("golden/pframe_hsplit_in.bin"),
        include_bytes!("golden/pframe_hsplit_out.bin"),
        1,
        "pframe_hsplit",
    );
}

#[test]
fn golden_pframe_vsplit() {
    pframe_case(
        include_bytes!("golden/pframe_vsplit_in.bin"),
        include_bytes!("golden/pframe_vsplit_out.bin"),
        1,
        "pframe_vsplit",
    );
}

#[test]
fn golden_pframe_leaf_literal() {
    pframe_case(
        include_bytes!("golden/pframe_leaf_literal_in.bin"),
        include_bytes!("golden/pframe_leaf_literal_out.bin"),
        1,
        "pframe_leaf_literal",
    );
}

#[test]
fn golden_pframe_leaf_solid() {
    pframe_case(
        include_bytes!("golden/pframe_leaf_solid_in.bin"),
        include_bytes!("golden/pframe_leaf_solid_out.bin"),
        1,
        "pframe_leaf_solid",
    );
}

#[test]
fn golden_pframe_leaf_mvres() {
    pframe_case(
        include_bytes!("golden/pframe_leaf_mvres_in.bin"),
        include_bytes!("golden/pframe_leaf_mvres_out.bin"),
        1,
        "pframe_leaf_mvres",
    );
}

#[test]
fn golden_type2_mvres() {
    pframe_case(
        include_bytes!("golden/type2_mvres_in.bin"),
        include_bytes!("golden/type2_mvres_out.bin"),
        2,
        "type2_mvres",
    );
}

// =====================================================================
// Container, version detection, colour conversion
// =====================================================================

#[test]
fn header_parse_and_validate() {
    let mut buf = vec![0u8; 32];
    buf[0..4].copy_from_slice(&240u32.to_le_bytes());
    buf[4..8].copy_from_slice(&160u32.to_le_bytes());
    buf[8..12].copy_from_slice(&15.0f32.to_bits().to_le_bytes());
    buf[12..16].copy_from_slice(&100u32.to_le_bytes());
    buf[16..20].copy_from_slice(&99u32.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..28].copy_from_slice(&21024u32.to_le_bytes());
    buf[28..32].copy_from_slice(&2u32.to_le_bytes());
    let header = MobiclipHeader::parse(&buf).unwrap();
    assert_eq!(header.width, 240);
    assert_eq!(header.fps(), 15.0);
    assert_eq!(header.audio_codec_id, 2);
}

#[test]
fn detect_rejects_random_data() {
    let data = vec![0u8; 4096];
    assert_eq!(MobiclipVersion::detect_from_bytes(&data), None);
    #[cfg(feature = "alloc")]
    assert!(mobiclip::scan_mobiclip_streams(&data).is_empty());
}

#[test]
fn bgr555_conversion() {
    let fb = [0x0000u16, 0x7FFF, 0x001F, 0x03E0, 0x7C00];
    let mut out = [0u8; 20];
    mobiclip::bgr555_to_rgba8888(&fb, &mut out).unwrap();
    assert_eq!(&out[0..4], &[0, 0, 0, 255]);
    assert_eq!(&out[4..8], &[248, 248, 248, 255]);
    assert_eq!(&out[8..12], &[248, 0, 0, 255]);
    assert_eq!(&out[12..16], &[0, 248, 0, 255]);
    assert_eq!(&out[16..20], &[0, 0, 248, 255]);
}

#[cfg(feature = "alloc")]
#[test]
fn synthetic_stream_scan_roundtrip() {
    // Build a minimal valid stream: 16x? Use 64x48, 2 video frames (I+P).
    let width = 64u32;
    let height = 48u32;
    let nvf = 2u32;
    let mut stream = Vec::new();
    stream.extend_from_slice(&width.to_le_bytes());
    stream.extend_from_slice(&height.to_le_bytes());
    stream.extend_from_slice(&12.0f32.to_bits().to_le_bytes());
    stream.extend_from_slice(&nvf.to_le_bytes());
    stream.extend_from_slice(&0u32.to_le_bytes()); // audio frames
    stream.extend_from_slice(&0u32.to_le_bytes()); // channels
    stream.extend_from_slice(&0u32.to_le_bytes()); // sample rate
    stream.extend_from_slice(&0u32.to_le_bytes()); // codec
    // video type table (4-byte padded size field includes both bytes)
    stream.extend_from_slice(&2u32.to_le_bytes());
    stream.extend_from_slice(&[0u8, 1u8]);
    // video size table: size field, data size, max + sizes
    let frame_sizes = [8u16, 4u16];
    let size_table_len = 2 + 2 * nvf;
    stream.extend_from_slice(&size_table_len.to_le_bytes());
    stream.extend_from_slice(&12u32.to_le_bytes());
    stream.extend_from_slice(&8u16.to_le_bytes());
    for s in frame_sizes {
        stream.extend_from_slice(&s.to_le_bytes());
    }
    stream.extend_from_slice(&[0u8; 12]);
    let infos = mobiclip::scan_mobiclip_streams(&stream);
    assert_eq!(infos.len(), 1);
    assert_eq!(infos[0].offset, 0);
    let view = mobiclip::MobiclipStreamView::parse_at(&stream, 0).unwrap();
    assert_eq!(view.video_frames().count(), 2);
    assert_eq!(view.video_frame_type(1).unwrap(), 1);
}
