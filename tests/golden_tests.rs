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

// =====================================================================
// Mobiclip GBA v2: ActImagine FastAudio (strict 0-tolerance ARM golden)
// =====================================================================

fn fastaudio_case(input: &[u8], expected: &[u8], label: &str) {
    let cb = mobiclip::StandardAudioCodebook::parse(include_bytes!("golden/fastaudio_synth_cb.bin"))
        .unwrap();
    let mut dec = mobiclip::StandardAudioDecoder::new(cb);
    let mut out = vec![0i8; expected.len()];
    let (consumed, written) = dec.decode_stream_into(input, &mut out).unwrap();
    assert_eq!(consumed, input.len(), "{label} consumed bytes");
    assert_eq!(written, expected.len(), "{label} sample count");
    let got: Vec<u8> = out.iter().map(|&s| s as u8).collect();
    assert_eq!(got.as_slice(), expected, "{label} byte-exact mismatch");
}

#[test]
fn golden_v2_fastaudio_keyframe_m0() {
    fastaudio_case(
        include_bytes!("golden/fastaudio_keyframe_m0_in.bin"),
        include_bytes!("golden/fastaudio_keyframe_m0_out.bin"),
        "fastaudio_keyframe_m0",
    );
}

#[test]
fn golden_v2_fastaudio_keyframe_m1() {
    fastaudio_case(
        include_bytes!("golden/fastaudio_keyframe_m1_in.bin"),
        include_bytes!("golden/fastaudio_keyframe_m1_out.bin"),
        "fastaudio_keyframe_m1",
    );
}

#[test]
fn golden_v2_fastaudio_keyframe_m2() {
    fastaudio_case(
        include_bytes!("golden/fastaudio_keyframe_m2_in.bin"),
        include_bytes!("golden/fastaudio_keyframe_m2_out.bin"),
        "fastaudio_keyframe_m2",
    );
}

#[test]
fn golden_v2_fastaudio_keyframe_m3() {
    fastaudio_case(
        include_bytes!("golden/fastaudio_keyframe_m3_in.bin"),
        include_bytes!("golden/fastaudio_keyframe_m3_out.bin"),
        "fastaudio_keyframe_m3",
    );
}

#[test]
fn golden_v2_fastaudio_seq_unvoiced() {
    fastaudio_case(
        include_bytes!("golden/fastaudio_seq_unvoiced_in.bin"),
        include_bytes!("golden/fastaudio_seq_unvoiced_out.bin"),
        "fastaudio_seq_unvoiced",
    );
}

#[test]
fn golden_v2_fastaudio_seq_pitched() {
    fastaudio_case(
        include_bytes!("golden/fastaudio_seq_pitched_in.bin"),
        include_bytes!("golden/fastaudio_seq_pitched_out.bin"),
        "fastaudio_seq_pitched",
    );
}

#[test]
fn golden_v2_fastaudio_seq_clamp() {
    fastaudio_case(
        include_bytes!("golden/fastaudio_seq_clamp_in.bin"),
        include_bytes!("golden/fastaudio_seq_clamp_out.bin"),
        "fastaudio_seq_clamp",
    );
}

// =====================================================================
// Mobiclip GBA v2: Matrix 64 MiB mapper, VXGB/VX++, SFCD, version detect
// =====================================================================

#[test]
fn v2_matrix_mapper_sector_transfer() {
    let mut rom = vec![0u8; 4096];
    for (i, b) in rom[1024..2048].iter_mut().enumerate() {
        *b = (i & 0xFF) as u8;
    }
    let mut mapper = mobiclip::GbaMatrixMapper::new(&rom);
    assert_eq!(
        mobiclip::GbaMatrixMapper::bus_addr_to_offset(0x0B35_122C),
        Some(0x0335_122C)
    );
    mapper.map_sectors(0x0800_0400, 0x0800_1800, 2).unwrap();
    assert_eq!(&mapper.window()[0x0800..0x0C00], &rom[1024..2048]);
}

#[test]
fn v2_vxgb_synthetic_container_and_audio() {
    let cb = include_bytes!("golden/fastaudio_synth_cb.bin");
    let pkt = include_bytes!("golden/fastaudio_keyframe_m3_in.bin");
    let expected = include_bytes!("golden/fastaudio_keyframe_m3_out.bin");

    // Build a minimal 512B-aligned VXGB stream: header(0x800) + video(0x200) + audio(cb + pkt) + chapters
    let aud_off = 0x0A00u32;
    let ch_off = aud_off + 0x0E00;
    let mut buf = vec![0u8; (ch_off as usize) + 16];
    buf[0..4].copy_from_slice(&mobiclip::v2::MAGIC_VXGB);
    buf[4..8].copy_from_slice(&120u32.to_le_bytes()); // num_frames
    buf[8..12].copy_from_slice(&240u32.to_le_bytes());
    buf[12..16].copy_from_slice(&160u32.to_le_bytes());
    buf[16..20].copy_from_slice(&12483u32.to_le_bytes());
    buf[24..28].copy_from_slice(&0x4000u32.to_le_bytes());
    buf[28..32].copy_from_slice(&aud_off.to_le_bytes());
    buf[32..36].copy_from_slice(&ch_off.to_le_bytes());

    let a_start = aud_off as usize;
    buf[a_start..a_start + cb.len()].copy_from_slice(cb);
    buf[a_start + cb.len()..a_start + cb.len() + pkt.len()].copy_from_slice(pkt);
    buf[ch_off as usize..ch_off as usize + 4].copy_from_slice(&2u32.to_le_bytes());
    buf[ch_off as usize + 4..ch_off as usize + 8].copy_from_slice(&0u32.to_le_bytes());
    buf[ch_off as usize + 8..ch_off as usize + 12].copy_from_slice(&60u32.to_le_bytes());

    let view = mobiclip::VxgbStreamView::parse_at(&buf, 0).unwrap();
    assert_eq!(view.header.width, 240);
    assert_eq!(view.header.audio_sample_rate, 12483);
    assert_eq!(view.chapter_count().unwrap(), 2);
    assert_eq!(view.chapter_start_frame(1).unwrap(), 60);

    let mut dec = view.standard_audio_decoder().unwrap();
    let mut pcm = [0i8; mobiclip::STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME];
    let used = dec.decode_frame(view.standard_audio_packets(), &mut pcm).unwrap();
    assert_eq!(used, 10);
    let got: Vec<u8> = pcm.iter().map(|&s| s as u8).collect();
    assert_eq!(got.as_slice(), &expected[..]);

    // Also verify native 128-sample i16 output (used directly on Nintendo DS VX/MODS)
    let mut dec16 = view.standard_audio_decoder().unwrap();
    let mut pcm16 = [0i16; mobiclip::STANDARD_AUDIO_INTERNAL_SAMPLES];
    let used16 = dec16
        .decode_frame_i16(view.standard_audio_packets(), &mut pcm16)
        .unwrap();
    assert_eq!(used16, 10);
    assert!(pcm16.iter().any(|&s| s != 0));
    #[cfg(feature = "alloc")]
    {
        let mut dec16_stream = view.standard_audio_decoder().unwrap();
        let streamed = dec16_stream
            .decode_stream_i16(view.standard_audio_packets(), 1)
            .unwrap();
        assert_eq!(streamed.as_slice(), &pcm16);
    }

    #[cfg(feature = "alloc")]
    {
        let found = mobiclip::scan_vxgb_streams(&buf);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].offset, 0);
    }
}

#[test]
fn v2_sfcd_synthetic_archive_and_detect() {
    let mut rom = vec![0u8; 256];
    let off = 0x20usize;
    rom[off..off + 4].copy_from_slice(&mobiclip::v2::MAGIC_SFCD);
    // dir_size = 32 -> data_base = off + 8 + 32 = 0x48
    rom[off + 4..off + 6].copy_from_slice(&32u16.to_le_bytes());
    rom[off + 8..off + 12].copy_from_slice(&1u32.to_le_bytes());
    // Entry 0: size=4, rel_off=0, name="movie_1.mmstr\0"
    rom[off + 12..off + 16].copy_from_slice(&4u32.to_le_bytes());
    rom[off + 16..off + 20].copy_from_slice(&0u32.to_le_bytes());
    rom[off + 20..off + 34].copy_from_slice(b"movie_1.mmstr\0");
    rom[0x48..0x4C].copy_from_slice(&[1, 2, 3, 4]);

    let arch = mobiclip::SfcdArchive::find_in_rom(&rom).unwrap();
    assert_eq!(arch.file_count(), 1);
    let entries: Vec<_> = arch.entries().map(Result::unwrap).collect();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "movie_1.mmstr");
    assert_eq!(entries[0].data, &[1, 2, 3, 4]);
    assert_eq!(
        MobiclipVersion::detect_from_bytes(&rom),
        Some(MobiclipVersion::GbaVideoMajescoV2)
    );
}

#[test]
fn version_detect_v2_and_majesco_v1_and_v1_video() {
    let mut v2 = vec![0u8; 512];
    v2[0..16].copy_from_slice(&mobiclip::version::SIG_V2_FASTAUDIO);
    v2[64..80].copy_from_slice(&mobiclip::version::SIG_V2_ELIAS);
    assert_eq!(MobiclipVersion::detect_from_bytes(&v2), Some(MobiclipVersion::GbaV2));
    assert!(MobiclipVersion::GbaV2.is_actimagine_mobiclip());

    let mut mj1 = vec![0u8; 512];
    mj1[0..12].copy_from_slice(b"StreamBase::");
    mj1[64..81].copy_from_slice(b"SoundPlayer_ADPCM");
    assert_eq!(
        MobiclipVersion::detect_from_bytes(&mj1),
        Some(MobiclipVersion::GbaVideoMajescoV1)
    );
    assert!(!MobiclipVersion::GbaVideoMajescoV1.is_actimagine_mobiclip());

    let mut v1v = vec![0u8; 512];
    v1v[100..112].copy_from_slice(&mobiclip::version::SIG_V1_VIDEO_BTC);
    assert_eq!(
        MobiclipVersion::detect_from_bytes(&v1v),
        Some(MobiclipVersion::GbaV1Video)
    );
    assert!(MobiclipVersion::GbaV1Video.is_actimagine_mobiclip());
}

#[test]
fn malformed_inputs_return_errors_without_panicking() {
    // AudioDecoderState::new clamps out-of-range step_idx safely.
    let mut st = mobiclip::AudioDecoderState::new(0, 255);
    assert_eq!(st.step_idx, 88);
    let _ = st.decode_sample(3);

    // Stereo PCM16 with truncated payload must return Err, not panic.
    let stereo_pcm = mobiclip::AudioDecoder::new(2, 0);
    let mut bad_frame = Vec::new();
    bad_frame.extend_from_slice(&1024u32.to_le_bytes()); // claims 1024 bytes
    bad_frame.extend_from_slice(&[0u8; 8]); // only 8 bytes present
    let mut out = [0i8; 512];
    assert!(stereo_pcm.decode_frame(&bad_frame, &mut out).is_err());

    // Stereo ADPCM with output buffer too small must return Err, not panic.
    let stereo_adpcm = mobiclip::AudioDecoder::new(2, 2);
    let mut adpcm_frame = Vec::new();
    adpcm_frame.extend_from_slice(&64u32.to_le_bytes()); // 32 bytes/ch -> 1 word/ch -> 32 stereo samples
    adpcm_frame.extend_from_slice(&[0u8; 16]); // 8 bytes per channel (4B hdr + 4B word)
    let mut tiny_out = [0i8; 4];
    assert!(stereo_adpcm.decode_frame(&adpcm_frame, &mut tiny_out).is_err());

    // Odd-width apply_deblock must return InvalidDimensions, not panic.
    let mut odd_fb = vec![0u16; 9 * 9];
    assert!(apply_deblock(&mut odd_fb, 9, 9).is_err());

    // VxgbHeader::validate must reject bad magic.
    let bad_vxgb = mobiclip::VxgbHeader {
        magic: *b"NOPE",
        num_frames: 10,
        width: 240,
        height: 160,
        audio_sample_rate: 12483,
        quant_param: 0,
        buffer_size: 0x4000,
        audio_offset: 0x0800,
        chapter_offset: 0x1800,
        sync_count: 0,
        seek_offset: 0,
        seek_count: 0,
    };
    assert!(bad_vxgb.validate().is_err());
}
