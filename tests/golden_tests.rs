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
    let cb =
        mobiclip::StandardAudioCodebook::parse(include_bytes!("golden/fastaudio_synth_cb.bin"))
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

    // Build a minimal 512B-aligned VXGB stream: header(0x38) + video + audio(cb + pkt) + chapters + seek
    let aud_off = 0x0A00u32;
    let ch_off = aud_off + 0x0E00;
    let seek_off = ch_off + 16;
    let mut buf = vec![0u8; (seek_off as usize) + 32];
    buf[0..4].copy_from_slice(&mobiclip::v2::MAGIC_VXGB);
    buf[4..8].copy_from_slice(&120u32.to_le_bytes()); // num_frames
    buf[8..12].copy_from_slice(&240u32.to_le_bytes());
    buf[12..16].copy_from_slice(&160u32.to_le_bytes());
    buf[16..20].copy_from_slice(&12483u32.to_le_bytes());
    buf[20..24].copy_from_slice(&32u32.to_le_bytes()); // quant_param
    buf[24..28].copy_from_slice(&0x4000u32.to_le_bytes());
    buf[28..32].copy_from_slice(&aud_off.to_le_bytes());
    buf[32..36].copy_from_slice(&ch_off.to_le_bytes());
    buf[40..44].copy_from_slice(&seek_off.to_le_bytes());
    buf[44..48].copy_from_slice(&2u32.to_le_bytes()); // seek_count
    buf[48..52].copy_from_slice(&0x93CAu32.to_le_bytes()); // meta_word_0
    buf[52..56].copy_from_slice(&0x8CF3u32.to_le_bytes()); // meta_word_1

    let a_start = aud_off as usize;
    buf[a_start..a_start + cb.len()].copy_from_slice(cb);
    buf[a_start + cb.len()..a_start + cb.len() + pkt.len()].copy_from_slice(pkt);
    buf[ch_off as usize..ch_off as usize + 4].copy_from_slice(&2u32.to_le_bytes());
    buf[ch_off as usize + 4..ch_off as usize + 8].copy_from_slice(&0u32.to_le_bytes());
    buf[ch_off as usize + 8..ch_off as usize + 12].copy_from_slice(&60u32.to_le_bytes());
    // Seek entry 0: frame 0, bit 0, audio 0x0C34
    let s0 = seek_off as usize;
    buf[s0..s0 + 4].copy_from_slice(&0u32.to_le_bytes());
    buf[s0 + 4..s0 + 8].copy_from_slice(&0u32.to_le_bytes());
    buf[s0 + 8..s0 + 12].copy_from_slice(&0x0C34u32.to_le_bytes());
    // Seek entry 1: frame 60, bit 0x1234, audio 0x0E00
    let s1 = s0 + 16;
    buf[s1..s1 + 4].copy_from_slice(&60u32.to_le_bytes());
    buf[s1 + 4..s1 + 8].copy_from_slice(&0x1234u32.to_le_bytes());
    buf[s1 + 8..s1 + 12].copy_from_slice(&0x0E00u32.to_le_bytes());

    let view = mobiclip::VxgbStreamView::parse_at(&buf, 0).unwrap();
    assert_eq!(view.header.width, 240);
    assert_eq!(view.header.audio_sample_rate, 12483);
    assert_eq!(view.header.meta_word_0, 0x93CA);
    assert_eq!(view.header.meta_word_1, 0x8CF3);
    assert_eq!(
        view.video_data().len(),
        (aud_off as usize) - mobiclip::v2::VXGB_VIDEO_DATA_OFFSET
    );
    assert_eq!(mobiclip::v2::VXGB_VIDEO_DATA_OFFSET, 0x0038);
    assert_eq!(view.chapter_count().unwrap(), 2);
    assert_eq!(view.chapter_start_frame(1).unwrap(), 60);
    assert_eq!(view.seek_entry(0).unwrap(), (0, 0, 0x0C34));
    assert_eq!(view.seek_entry(1).unwrap(), (60, 0x1234, 0x0E00));
    assert!(view.seek_entry(2).is_err());

    let mut dec = view.standard_audio_decoder().unwrap();
    let mut pcm = [0i8; mobiclip::STANDARD_AUDIO_GBA_SAMPLES_PER_FRAME];
    let used = dec
        .decode_frame(view.standard_audio_packets(), &mut pcm)
        .unwrap();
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
    assert_eq!(
        MobiclipVersion::detect_from_bytes(&v2),
        Some(MobiclipVersion::GbaV2)
    );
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
    assert!(stereo_adpcm
        .decode_frame(&adpcm_frame, &mut tiny_out)
        .is_err());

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
        meta_word_0: 0,
        meta_word_1: 0,
    };
    assert!(bad_vxgb.validate().is_err());

    // VxgbVideoDecoder must reject invalid dimensions / QP and malformed bitstreams without panicking.
    assert!(mobiclip::VxgbVideoDecoder::new(24, 16, 32).is_err());
    assert!(mobiclip::VxgbVideoDecoder::new(32, 16, 60).is_err());
    assert!(mobiclip::VxgbBitReader::new(&[0u8]).is_err());
    let mut br_zero = mobiclip::VxgbBitReader::new(&[0u8; 4]).unwrap();
    assert!(br_zero.read_ue().is_err());
}

// =====================================================================
// Mobiclip GBA v2: VXGB Video Decoder (clean-room synthetic bitstream)
// =====================================================================

struct VxgbBitWriter {
    words: Vec<u16>,
    cur: u16,
    bits: u8,
}

impl VxgbBitWriter {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            let bit = ((val >> i) & 1) as u16;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 16 {
                self.words.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code = val + 1;
        let k = 31 - code.leading_zeros() as u8;
        self.write_bits(0, k);
        self.write_bits(code, k + 1);
    }

    fn write_se(&mut self, val: i32) {
        let code: u32 = if val == 0 {
            1
        } else if val > 0 {
            (val as u32) * 2
        } else {
            ((-val) as u32) * 2 + 1
        };
        let k = 31 - code.leading_zeros() as u8;
        self.write_bits(0, k);
        self.write_bits(code, k + 1);
    }

    fn bit_len(&self) -> usize {
        self.words.len() * 16 + self.bits as usize
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 16 - self.bits;
            self.words.push(self.cur);
        }
        // Pad one trailing halfword so final prefetch stays within buffer.
        self.words.push(0);
        let mut out = Vec::with_capacity(self.words.len() * 2);
        for w in self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[test]
fn v2_vxgb_video_keyframe_pframe_cavlc_and_bgr555() {
    let mut bw = VxgbBitWriter::new();

    // --- Frame 0 (Keyframe, 32x16 = 2x1 macroblocks) ---
    // MB(0, 0): Mode 18 (Large-Block Intra + CAVLC residual)
    bw.write_ue(18);
    bw.write_ue(2); // Luma DC -> 0x80 at origin
    bw.write_ue(0); // Chroma DC -> (0x80, 0x80) at origin
                    // 8x8 sub-block (0,0): cbp_idx = 11 -> CBP_TABLE[11] = 31 (all 4 luma + chroma U/V)
    bw.write_ue(11);
    // Luma 4x4 TL (nc=0): VLC0 (tc=1, t1=1) = 0b01, tz=0 = 0b1 (DC at index 0), sign=0 (+1)
    bw.write_bits(0b01, 2);
    bw.write_bits(0b1, 1);
    bw.write_bits(0, 1);
    // Luma 4x4 TR (nc=1): VLC0 (tc=0, t1=0) = 0b1
    bw.write_bits(0b1, 1);
    // Luma 4x4 BL (nc=1): VLC0 (tc=1, t1=0) = 0b000101, tz=0 = 0b1 (DC at index 0), pfx=0 (1), sign=1 (-1)
    bw.write_bits(0b000101, 6);
    bw.write_bits(0b1, 1);
    bw.write_bits(0b11, 2);
    // Luma 4x4 BR (nc=1): VLC0 (tc=0, t1=0) = 0b1
    bw.write_bits(0b1, 1);
    // Chroma U (nc=0): VLC0 (tc=1, t1=1) = 0b01, tz=0 = 0b1, sign=0 (+1 at DC)
    bw.write_bits(0b01, 2);
    bw.write_bits(0b1, 1);
    bw.write_bits(0, 1);
    // Chroma V (nc=0): VLC0 (tc=1, t1=1) = 0b01, tz=0 = 0b1, sign=1 (-1 at DC)
    bw.write_bits(0b01, 2);
    bw.write_bits(0b1, 1);
    bw.write_bits(1, 1);
    // Remaining three 8x8 sub-blocks of MB(0,0): cbp_idx = 0 (cbp = 0)
    bw.write_ue(0);
    bw.write_ue(0);
    bw.write_ue(0);

    // MB(1, 0): Mode 7 (9-mode 4x4 Luma Intra, no residual)
    bw.write_ue(7);
    for _ in 0..16 {
        bw.write_bits(1, 1); // use MPM (= 2, DC)
    }
    bw.write_ue(1); // Chroma Horizontal

    let frame1_bit_off = bw.bit_len();

    // --- Frame 1 (P-frame, 32x16) ---
    // MB(0, 0): Mode 5 (Ref0 Abs-MV + DC offset: mv=(0,0), dY=+4 (+8), dU=+2 (+4), dV=-2 (-4))
    bw.write_ue(5);
    bw.write_se(0);
    bw.write_se(0);
    bw.write_se(4);
    bw.write_se(2);
    bw.write_se(-2);
    // MB(1, 0): Mode 1 (Horizontal split into two 16x8 blocks)
    bw.write_ue(1);
    bw.write_ue(0); // Top 16x8: Ref0 Predicted-MV (0, 0)
    bw.write_ue(4); // Bottom 16x8: Bilinear Corner-Residual Intra
    bw.write_se(2); // dY = +2 (+4)
    bw.write_se(0); // dU = 0
    bw.write_se(0); // dV = 0

    let stream = bw.finish();

    // Decode both frames sequentially
    let mut dec = mobiclip::VxgbVideoDecoder::new(32, 16, 32).unwrap();
    let mut br = mobiclip::VxgbBitReader::new(&stream).unwrap();

    dec.decode_frame(&mut br).unwrap();
    assert_eq!(br.bit_offset(), frame1_bit_off);

    // QP=32 -> q_shift=5, q_mod=2 -> q_scales[0] = 13 << 5 = 416
    // +1 -> (416 + 32) >> 6 = +7; -1 -> (-416 + 32) >> 6 = -6
    assert_eq!(dec.current_y()[0], 0x80 + 7);
    assert_eq!(dec.current_y()[4], 0x80);
    assert_eq!(dec.current_y()[4 * 256], 0x80 - 6);
    assert_eq!(dec.current_uv()[0], 0x80 + 7);
    assert_eq!(dec.current_uv()[1], 0x80 - 6);

    // Verify 2x2 ordered-dithered BGR555 conversion on Frame 0
    let mut bgr = [0u16; 32 * 16];
    dec.to_bgr555_dithered(&mut bgr).unwrap();
    // Pixel (0,0): y=135, u=+7, v=-6, dither=0 -> r=123>>3=15, g=138>>3=17, b=149>>3=18
    assert_eq!(bgr[0], (18 << 10) | (17 << 5) | 15);
    // Pixel (1,0): same y=135, u=+7, v=-6, dither=4 -> yd=131 -> r=119>>3=14, g=134>>3=16, b=145>>3=18
    assert_eq!(bgr[1], (18 << 10) | (16 << 5) | 14);
    assert_eq!(bgr[32], bgr[1]); // (0,1) also has dither=4
    assert_eq!(bgr[33], bgr[0]); // (1,1) also has dither=0

    // Decode Frame 1 and verify Ref0 Abs-MV + DC offset (+8 Y, +4 U, -4 V)
    dec.decode_frame(&mut br).unwrap();
    assert_eq!(dec.current_y()[0], 0x80 + 7 + 8);
    assert_eq!(dec.current_uv()[0], 0x80 + 7 + 4);
    assert_eq!(dec.current_uv()[1], 0x80 - 6 - 4);

    // Verify exact bit-offset seeking directly to Frame 1
    let mut br_seek = mobiclip::VxgbBitReader::from_bit_offset(&stream, frame1_bit_off).unwrap();
    assert_eq!(br_seek.bit_offset(), frame1_bit_off);
    assert_eq!(br_seek.read_ue().unwrap(), 5);
}
