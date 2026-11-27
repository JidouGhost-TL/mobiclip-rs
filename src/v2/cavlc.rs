//! Clean-room ITU-T H.264 / AVC CAVLC tables, 4×4 zigzag dequantizer, and
//! 2D integer IDCT for ActImagine Mobiclip GBA v2 (`VXGB`) video streams.
//!
//! All VLC tables (`Table 9-5` `coeff_token`, `Table 9-7`/`9-8` `total_zeros`,
//! and `Table 9-10` `run_before`) follow the public ITU-T Rec. H.264 / ISO/IEC
//! 14496-10 standard.

use crate::error::{Error, Result};
use crate::v2::video::VxgbBitReader;

/// Standard H.264 4×4 dequantization base matrix (`qp % 6` → 8 entries for
/// even/odd rows and columns).
pub const H264_QUANT_BASE: [[i32; 8]; 6] = [
    [10, 13, 10, 13, 13, 16, 13, 16],
    [11, 14, 11, 14, 14, 18, 14, 18],
    [13, 16, 13, 16, 16, 20, 16, 20],
    [14, 18, 14, 18, 18, 23, 18, 23],
    [16, 20, 16, 20, 20, 25, 20, 25],
    [18, 23, 18, 23, 23, 29, 23, 29],
];

/// 8×8 Coded Block Pattern (CBP) lookup table indexed by `read_ue()`.
///
/// Bits `0..=3` select the four 4×4 luma sub-blocks (TL, TR, BL, BR);
/// bit `4` selects the 4×4 chroma U and V residual blocks.
pub const CBP_TABLE: [u8; 32] = [
    0, 1, 2, 4, 8, 16, 3, 5, 10, 12, 15, 31, 7, 11, 13, 14, 6, 9, 19, 21, 26, 28, 17, 18, 20, 24,
    23, 27, 29, 30, 22, 25,
];

/// CAVLC level suffix-length increment thresholds.
pub const CAVLC_LEVEL_THRESH: [u32; 6] = [2, 5, 11, 23, 47, 32768];

/// Build the 8-entry 4×4 dequantization scale array for a given `quant_param`.
pub fn build_quant_scales(quant_param: u32) -> Result<[i32; 8]> {
    if quant_param > 51 {
        return Err(Error::InvalidHeader("vxgb quant_param out of range"));
    }
    let q_shift = quant_param / 6;
    let q_mod = (quant_param % 6) as usize;
    let base = H264_QUANT_BASE[q_mod];
    let mut scales = [0i32; 8];
    let mut i = 0;
    while i < 8 {
        scales[i] = base[i] << q_shift;
        i += 1;
    }
    Ok(scales)
}

#[derive(Clone, Copy)]
struct VlcEntry {
    code: u16,
    len: u8,
    val: u8,
}

const fn e(code: u16, len: u8, val: u8) -> VlcEntry {
    VlcEntry { code, len, val }
}

const fn ct(tc: u8, t1: u8, len: u8, code: u16) -> VlcEntry {
    VlcEntry {
        code,
        len,
        val: (tc << 2) | t1,
    }
}

/// ITU-T H.264 Table 9-5 (`coeff_token`) for `0 <= nC < 2` (VLC0).
/// Entries are ordered with short, frequent codes first.
const COEFF_TOKEN_VLC0: [VlcEntry; 62] = [
    ct(0, 0, 1, 0b1),
    ct(1, 1, 2, 0b01),
    ct(2, 2, 3, 0b001),
    ct(3, 3, 5, 0b00011),
    ct(1, 0, 6, 0b000101),
    ct(2, 1, 6, 0b000100),
    ct(4, 3, 6, 0b000011),
    ct(3, 2, 7, 0b0000101),
    ct(5, 3, 7, 0b0000100),
    ct(2, 0, 8, 0b00000111),
    ct(3, 1, 8, 0b00000110),
    ct(4, 2, 8, 0b00000101),
    ct(6, 3, 8, 0b00000100),
    ct(3, 0, 9, 0b000000111),
    ct(4, 1, 9, 0b000000110),
    ct(5, 2, 9, 0b000000101),
    ct(7, 3, 9, 0b000000100),
    ct(4, 0, 10, 0b0000000111),
    ct(5, 1, 10, 0b0000000110),
    ct(6, 2, 10, 0b0000000101),
    ct(8, 3, 10, 0b0000000100),
    ct(5, 0, 11, 0b00000000111),
    ct(6, 1, 11, 0b00000000110),
    ct(7, 2, 11, 0b00000000101),
    ct(9, 3, 11, 0b00000000100),
    ct(6, 0, 13, 0b0000000001111),
    ct(7, 1, 13, 0b0000000001110),
    ct(8, 2, 13, 0b0000000001101),
    ct(10, 3, 13, 0b0000000001100),
    ct(7, 0, 13, 0b0000000001011),
    ct(8, 1, 13, 0b0000000001010),
    ct(9, 2, 13, 0b0000000001001),
    ct(8, 0, 13, 0b0000000001000),
    ct(9, 0, 14, 0b00000000001111),
    ct(9, 1, 14, 0b00000000001110),
    ct(10, 2, 14, 0b00000000001101),
    ct(11, 3, 14, 0b00000000001100),
    ct(10, 0, 14, 0b00000000001011),
    ct(10, 1, 14, 0b00000000001010),
    ct(11, 2, 14, 0b00000000001001),
    ct(12, 3, 14, 0b00000000001000),
    ct(11, 0, 15, 0b000000000001111),
    ct(11, 1, 15, 0b000000000001110),
    ct(12, 2, 15, 0b000000000001101),
    ct(13, 3, 15, 0b000000000001100),
    ct(12, 0, 15, 0b000000000001011),
    ct(12, 1, 15, 0b000000000001010),
    ct(13, 2, 15, 0b000000000001001),
    ct(14, 3, 15, 0b000000000001000),
    ct(13, 0, 16, 0b0000000000001111),
    ct(14, 1, 16, 0b0000000000001110),
    ct(14, 2, 16, 0b0000000000001101),
    ct(15, 3, 16, 0b0000000000001100),
    ct(14, 0, 16, 0b0000000000001011),
    ct(15, 1, 16, 0b0000000000001010),
    ct(15, 2, 16, 0b0000000000001001),
    ct(16, 3, 16, 0b0000000000001000),
    ct(15, 0, 16, 0b0000000000000111),
    ct(16, 1, 16, 0b0000000000000110),
    ct(16, 2, 16, 0b0000000000000101),
    ct(16, 0, 16, 0b0000000000000100),
    ct(13, 1, 15, 0b000000000000001),
];

/// ITU-T H.264 Table 9-5 (`coeff_token`) for `2 <= nC < 4` (VLC1).
const COEFF_TOKEN_VLC1: [VlcEntry; 62] = [
    ct(0, 0, 2, 0b11),
    ct(1, 1, 2, 0b10),
    ct(2, 2, 3, 0b011),
    ct(3, 3, 4, 0b0101),
    ct(4, 3, 4, 0b0100),
    ct(2, 1, 5, 0b00111),
    ct(5, 3, 5, 0b00110),
    ct(1, 0, 6, 0b001011),
    ct(3, 1, 6, 0b001010),
    ct(3, 2, 6, 0b001001),
    ct(6, 3, 6, 0b001000),
    ct(2, 0, 6, 0b000111),
    ct(4, 1, 6, 0b000110),
    ct(4, 2, 6, 0b000101),
    ct(7, 3, 6, 0b000100),
    ct(3, 0, 7, 0b0000111),
    ct(5, 1, 7, 0b0000110),
    ct(5, 2, 7, 0b0000101),
    ct(8, 3, 7, 0b0000100),
    ct(4, 0, 8, 0b00000111),
    ct(6, 1, 8, 0b00000110),
    ct(6, 2, 8, 0b00000101),
    ct(5, 0, 8, 0b00000100),
    ct(6, 0, 9, 0b000000111),
    ct(7, 1, 9, 0b000000110),
    ct(7, 2, 9, 0b000000101),
    ct(9, 3, 9, 0b000000100),
    ct(7, 0, 11, 0b00000001111),
    ct(8, 1, 11, 0b00000001110),
    ct(8, 2, 11, 0b00000001101),
    ct(10, 3, 11, 0b00000001100),
    ct(8, 0, 11, 0b00000001011),
    ct(9, 1, 11, 0b00000001010),
    ct(9, 2, 11, 0b00000001001),
    ct(11, 3, 11, 0b00000001000),
    ct(9, 0, 12, 0b000000001111),
    ct(10, 1, 12, 0b000000001110),
    ct(10, 2, 12, 0b000000001101),
    ct(12, 3, 12, 0b000000001100),
    ct(10, 0, 12, 0b000000001011),
    ct(11, 1, 12, 0b000000001010),
    ct(11, 2, 12, 0b000000001001),
    ct(11, 0, 12, 0b000000001000),
    ct(12, 0, 13, 0b0000000001111),
    ct(12, 1, 13, 0b0000000001110),
    ct(12, 2, 13, 0b0000000001101),
    ct(13, 3, 13, 0b0000000001100),
    ct(13, 0, 13, 0b0000000001011),
    ct(13, 1, 13, 0b0000000001010),
    ct(13, 2, 13, 0b0000000001001),
    ct(14, 3, 13, 0b0000000001000),
    ct(14, 0, 13, 0b0000000000111),
    ct(14, 2, 13, 0b0000000000110),
    ct(15, 3, 13, 0b0000000000001),
    ct(14, 1, 14, 0b00000000001011),
    ct(15, 2, 14, 0b00000000001010),
    ct(15, 0, 14, 0b00000000001001),
    ct(15, 1, 14, 0b00000000001000),
    ct(16, 0, 14, 0b00000000000111),
    ct(16, 1, 14, 0b00000000000110),
    ct(16, 2, 14, 0b00000000000101),
    ct(16, 3, 14, 0b00000000000100),
];

/// ITU-T H.264 Table 9-5 (`coeff_token`) for `4 <= nC < 8` (VLC2).
const COEFF_TOKEN_VLC2: [VlcEntry; 62] = [
    ct(0, 0, 4, 0b1111),
    ct(1, 1, 4, 0b1110),
    ct(2, 2, 4, 0b1101),
    ct(3, 3, 4, 0b1100),
    ct(4, 3, 4, 0b1011),
    ct(5, 3, 4, 0b1010),
    ct(6, 3, 4, 0b1001),
    ct(7, 3, 4, 0b1000),
    ct(2, 1, 5, 0b01111),
    ct(3, 2, 5, 0b01110),
    ct(8, 3, 5, 0b01101),
    ct(3, 1, 5, 0b01100),
    ct(4, 2, 5, 0b01011),
    ct(4, 1, 5, 0b01010),
    ct(5, 2, 5, 0b01001),
    ct(5, 1, 5, 0b01000),
    ct(1, 0, 6, 0b001111),
    ct(6, 1, 6, 0b001110),
    ct(6, 2, 6, 0b001101),
    ct(9, 3, 6, 0b001100),
    ct(2, 0, 6, 0b001011),
    ct(7, 1, 6, 0b001010),
    ct(7, 2, 6, 0b001001),
    ct(3, 0, 6, 0b001000),
    ct(4, 0, 7, 0b0001111),
    ct(8, 1, 7, 0b0001110),
    ct(8, 2, 7, 0b0001101),
    ct(10, 3, 7, 0b0001100),
    ct(5, 0, 7, 0b0001011),
    ct(9, 2, 7, 0b0001010),
    ct(6, 0, 7, 0b0001001),
    ct(7, 0, 7, 0b0001000),
    ct(8, 0, 8, 0b00001111),
    ct(9, 1, 8, 0b00001110),
    ct(10, 2, 8, 0b00001101),
    ct(11, 3, 8, 0b00001100),
    ct(9, 0, 8, 0b00001011),
    ct(10, 1, 8, 0b00001010),
    ct(11, 2, 8, 0b00001001),
    ct(12, 3, 8, 0b00001000),
    ct(10, 0, 9, 0b000001111),
    ct(11, 1, 9, 0b000001110),
    ct(12, 2, 9, 0b000001101),
    ct(13, 3, 9, 0b000001100),
    ct(11, 0, 9, 0b000001011),
    ct(12, 1, 9, 0b000001010),
    ct(13, 2, 9, 0b000001001),
    ct(12, 0, 9, 0b000001000),
    ct(13, 1, 9, 0b000000111),
    ct(13, 0, 10, 0b0000001101),
    ct(14, 1, 10, 0b0000001100),
    ct(14, 2, 10, 0b0000001011),
    ct(14, 3, 10, 0b0000001010),
    ct(14, 0, 10, 0b0000001001),
    ct(15, 1, 10, 0b0000001000),
    ct(15, 2, 10, 0b0000000111),
    ct(15, 3, 10, 0b0000000110),
    ct(15, 0, 10, 0b0000000101),
    ct(16, 1, 10, 0b0000000100),
    ct(16, 2, 10, 0b0000000011),
    ct(16, 3, 10, 0b0000000010),
    ct(16, 0, 10, 0b0000000001),
];

/// ITU-T H.264 Tables 9-7 & 9-8 (`total_zeros` for 4×4 blocks, `total_coeff = 1..=15`).
const TOTAL_ZEROS_1: &[VlcEntry] = &[
    e(0b1, 1, 0),
    e(0b011, 3, 1),
    e(0b010, 3, 2),
    e(0b0011, 4, 3),
    e(0b0010, 4, 4),
    e(0b00011, 5, 5),
    e(0b00010, 5, 6),
    e(0b000011, 6, 7),
    e(0b000010, 6, 8),
    e(0b0000011, 7, 9),
    e(0b0000010, 7, 10),
    e(0b00000011, 8, 11),
    e(0b00000010, 8, 12),
    e(0b000000011, 9, 13),
    e(0b000000010, 9, 14),
    e(0b000000001, 9, 15),
];

const TOTAL_ZEROS_2: &[VlcEntry] = &[
    e(0b111, 3, 0),
    e(0b110, 3, 1),
    e(0b101, 3, 2),
    e(0b100, 3, 3),
    e(0b011, 3, 4),
    e(0b0101, 4, 5),
    e(0b0100, 4, 6),
    e(0b0011, 4, 7),
    e(0b0010, 4, 8),
    e(0b00011, 5, 9),
    e(0b00010, 5, 10),
    e(0b000011, 6, 11),
    e(0b000010, 6, 12),
    e(0b000001, 6, 13),
    e(0b000000, 6, 14),
];

const TOTAL_ZEROS_3: &[VlcEntry] = &[
    e(0b111, 3, 1),
    e(0b110, 3, 2),
    e(0b101, 3, 3),
    e(0b100, 3, 6),
    e(0b011, 3, 7),
    e(0b0101, 4, 0),
    e(0b0100, 4, 4),
    e(0b0011, 4, 5),
    e(0b0010, 4, 8),
    e(0b00011, 5, 9),
    e(0b00010, 5, 10),
    e(0b00001, 5, 12),
    e(0b000001, 6, 11),
    e(0b000000, 6, 13),
];

const TOTAL_ZEROS_4: &[VlcEntry] = &[
    e(0b111, 3, 1),
    e(0b110, 3, 4),
    e(0b101, 3, 5),
    e(0b100, 3, 6),
    e(0b011, 3, 8),
    e(0b0101, 4, 2),
    e(0b0100, 4, 3),
    e(0b0011, 4, 7),
    e(0b0010, 4, 9),
    e(0b00011, 5, 0),
    e(0b00010, 5, 10),
    e(0b00001, 5, 11),
    e(0b00000, 5, 12),
];

const TOTAL_ZEROS_5: &[VlcEntry] = &[
    e(0b111, 3, 3),
    e(0b110, 3, 4),
    e(0b101, 3, 5),
    e(0b100, 3, 6),
    e(0b011, 3, 7),
    e(0b0101, 4, 0),
    e(0b0100, 4, 1),
    e(0b0011, 4, 2),
    e(0b0010, 4, 8),
    e(0b0001, 4, 10),
    e(0b00001, 5, 9),
    e(0b00000, 5, 11),
];

const TOTAL_ZEROS_6: &[VlcEntry] = &[
    e(0b111, 3, 2),
    e(0b110, 3, 3),
    e(0b101, 3, 4),
    e(0b100, 3, 5),
    e(0b011, 3, 6),
    e(0b010, 3, 7),
    e(0b001, 3, 9),
    e(0b0001, 4, 8),
    e(0b00001, 5, 1),
    e(0b000001, 6, 0),
    e(0b000000, 6, 10),
];

const TOTAL_ZEROS_7: &[VlcEntry] = &[
    e(0b11, 2, 5),
    e(0b101, 3, 2),
    e(0b100, 3, 3),
    e(0b011, 3, 4),
    e(0b010, 3, 6),
    e(0b001, 3, 8),
    e(0b0001, 4, 7),
    e(0b00001, 5, 1),
    e(0b000001, 6, 0),
    e(0b000000, 6, 9),
];

const TOTAL_ZEROS_8: &[VlcEntry] = &[
    e(0b11, 2, 4),
    e(0b10, 2, 5),
    e(0b011, 3, 3),
    e(0b010, 3, 6),
    e(0b001, 3, 7),
    e(0b0001, 4, 1),
    e(0b00001, 5, 2),
    e(0b000001, 6, 0),
    e(0b000000, 6, 8),
];

const TOTAL_ZEROS_9: &[VlcEntry] = &[
    e(0b11, 2, 3),
    e(0b10, 2, 4),
    e(0b01, 2, 6),
    e(0b001, 3, 5),
    e(0b0001, 4, 2),
    e(0b00001, 5, 7),
    e(0b000001, 6, 0),
    e(0b000000, 6, 1),
];

const TOTAL_ZEROS_10: &[VlcEntry] = &[
    e(0b11, 2, 3),
    e(0b10, 2, 4),
    e(0b01, 2, 5),
    e(0b001, 3, 2),
    e(0b0001, 4, 6),
    e(0b00001, 5, 0),
    e(0b00000, 5, 1),
];

const TOTAL_ZEROS_11: &[VlcEntry] = &[
    e(0b1, 1, 4),
    e(0b011, 3, 5),
    e(0b010, 3, 3),
    e(0b001, 3, 2),
    e(0b0001, 4, 1),
    e(0b0000, 4, 0),
];

const TOTAL_ZEROS_12: &[VlcEntry] = &[
    e(0b1, 1, 3),
    e(0b01, 2, 2),
    e(0b001, 3, 4),
    e(0b0001, 4, 1),
    e(0b0000, 4, 0),
];

const TOTAL_ZEROS_13: &[VlcEntry] = &[e(0b1, 1, 2), e(0b01, 2, 3), e(0b001, 3, 1), e(0b000, 3, 0)];

const TOTAL_ZEROS_14: &[VlcEntry] = &[e(0b1, 1, 2), e(0b01, 2, 1), e(0b00, 2, 0)];

const TOTAL_ZEROS_15: &[VlcEntry] = &[e(0b1, 1, 1), e(0b0, 1, 0)];

const TOTAL_ZEROS_TABLES: [&[VlcEntry]; 15] = [
    TOTAL_ZEROS_1,
    TOTAL_ZEROS_2,
    TOTAL_ZEROS_3,
    TOTAL_ZEROS_4,
    TOTAL_ZEROS_5,
    TOTAL_ZEROS_6,
    TOTAL_ZEROS_7,
    TOTAL_ZEROS_8,
    TOTAL_ZEROS_9,
    TOTAL_ZEROS_10,
    TOTAL_ZEROS_11,
    TOTAL_ZEROS_12,
    TOTAL_ZEROS_13,
    TOTAL_ZEROS_14,
    TOTAL_ZEROS_15,
];

/// ITU-T H.264 Table 9-10 (`run_before` for `zeros_left = 1..=6`).
const RUN_BEFORE_1: &[VlcEntry] = &[e(0b1, 1, 0), e(0b0, 1, 1)];
const RUN_BEFORE_2: &[VlcEntry] = &[e(0b1, 1, 0), e(0b01, 2, 1), e(0b00, 2, 2)];
const RUN_BEFORE_3: &[VlcEntry] = &[e(0b11, 2, 0), e(0b10, 2, 1), e(0b01, 2, 2), e(0b00, 2, 3)];
const RUN_BEFORE_4: &[VlcEntry] = &[
    e(0b11, 2, 0),
    e(0b10, 2, 1),
    e(0b01, 2, 2),
    e(0b001, 3, 3),
    e(0b000, 3, 4),
];
const RUN_BEFORE_5: &[VlcEntry] = &[
    e(0b11, 2, 0),
    e(0b10, 2, 1),
    e(0b011, 3, 2),
    e(0b010, 3, 3),
    e(0b001, 3, 4),
    e(0b000, 3, 5),
];
const RUN_BEFORE_6: &[VlcEntry] = &[
    e(0b11, 2, 0),
    e(0b000, 3, 1),
    e(0b001, 3, 2),
    e(0b011, 3, 3),
    e(0b010, 3, 4),
    e(0b101, 3, 5),
    e(0b100, 3, 6),
];

const RUN_BEFORE_TABLES: [&[VlcEntry]; 6] = [
    RUN_BEFORE_1,
    RUN_BEFORE_2,
    RUN_BEFORE_3,
    RUN_BEFORE_4,
    RUN_BEFORE_5,
    RUN_BEFORE_6,
];

/// 9-bit first-level lookup for a prefix-free table: `len | val << 8` for codes of up to 9
/// bits, 0 where the code is longer (those fall back to the scan).
const fn lut9(table: &[VlcEntry]) -> [u16; 512] {
    let mut out = [0u16; 512];
    let mut i = 0;
    while i < table.len() {
        let en = table[i];
        if en.len <= 9 {
            let span = 1usize << (9 - en.len);
            let start = (en.code as usize) << (9 - en.len);
            let mut j = 0;
            while j < span {
                out[start + j] = en.len as u16 | ((en.val as u16) << 8);
                j += 1;
            }
        }
        i += 1;
    }
    out
}

#[inline]
fn match_vlc(
    br: &mut VxgbBitReader<'_>,
    lut: &[u16; 512],
    table: &[VlcEntry],
    err_msg: &'static str,
) -> Result<u8> {
    let hit = lut[br.peek_bits(9) as usize];
    if hit != 0 {
        br.skip_bits((hit & 0x1f) as u8)?;
        return Ok((hit >> 8) as u8);
    }
    let peek16 = br.peek_bits(16) as u16;
    for entry in table {
        if (peek16 >> (16 - entry.len)) == entry.code {
            br.skip_bits(entry.len)?;
            return Ok(entry.val);
        }
    }
    Err(Error::CorruptedData(err_msg))
}

static COEFF_TOKEN_LUT: [[u16; 512]; 3] = [
    lut9(&COEFF_TOKEN_VLC0),
    lut9(&COEFF_TOKEN_VLC1),
    lut9(&COEFF_TOKEN_VLC2),
];
static TOTAL_ZEROS_LUT: [[u16; 512]; 15] = {
    let mut o = [[0u16; 512]; 15];
    let mut i = 0;
    while i < 15 {
        o[i] = lut9(TOTAL_ZEROS_TABLES[i]);
        i += 1;
    }
    o
};
static RUN_BEFORE_LUT: [[u16; 512]; 6] = {
    let mut o = [[0u16; 512]; 6];
    let mut i = 0;
    while i < 6 {
        o[i] = lut9(RUN_BEFORE_TABLES[i]);
        i += 1;
    }
    o
};

/// Decode H.264 `coeff_token` (`Table 9-5`), returning `(total_coeff, trailing_ones)`.
pub fn decode_coeff_token(br: &mut VxgbBitReader<'_>, nc: u8) -> Result<(u8, u8)> {
    if nc >= 8 {
        let code = br.read_bits(6)? as u8;
        let t1 = code & 3;
        let tc = (code >> 2) + 1;
        if t1 > tc {
            return Ok((0, 0));
        }
        return Ok((tc, t1));
    }
    let (lut, table): (&[u16; 512], &[VlcEntry]) = match nc {
        0..=1 => (&COEFF_TOKEN_LUT[0], &COEFF_TOKEN_VLC0),
        2..=3 => (&COEFF_TOKEN_LUT[1], &COEFF_TOKEN_VLC1),
        _ => (&COEFF_TOKEN_LUT[2], &COEFF_TOKEN_VLC2),
    };
    let val = match_vlc(br, lut, table, "invalid cavlc coeff_token")?;
    Ok((val >> 2, val & 3))
}

/// Decode H.264 `total_zeros` (`Table 9-7`/`9-8`) for `1 <= total_coeff <= 15`.
pub fn decode_total_zeros(br: &mut VxgbBitReader<'_>, total_coeff: u8) -> Result<u8> {
    if !(1..=15).contains(&total_coeff) {
        return Err(Error::CorruptedData("invalid total_coeff for total_zeros"));
    }
    match_vlc(
        br,
        &TOTAL_ZEROS_LUT[(total_coeff - 1) as usize],
        TOTAL_ZEROS_TABLES[(total_coeff - 1) as usize],
        "invalid cavlc total_zeros",
    )
}

/// Decode H.264 `run_before` (`Table 9-10`) for `zeros_left >= 1`.
pub fn decode_run_before(br: &mut VxgbBitReader<'_>, zeros_left: u8) -> Result<u8> {
    if zeros_left == 0 {
        return Ok(0);
    }
    if zeros_left >= 7 {
        let peek16 = br.peek_bits(16) as u16;
        let lz = peek16.leading_zeros() as u8;
        if lz >= 15 {
            return Err(Error::CorruptedData("invalid cavlc run_before escape"));
        }
        let sb = lz + 1;
        if sb >= 4 {
            br.skip_bits(sb)?;
            return Ok(sb + 3);
        }
        let top3 = (peek16 >> 13) as u8;
        br.skip_bits(3)?;
        return Ok(7 - top3);
    }
    match_vlc(
        br,
        &RUN_BEFORE_LUT[(zeros_left - 1) as usize],
        RUN_BEFORE_TABLES[(zeros_left - 1) as usize],
        "invalid cavlc run_before",
    )
}

/// Decode one 4×4 CAVLC residual block in zigzag scan order into `coeffs`,
/// returning `total_coeff` (`0..=16`).
pub fn decode_cavlc_4x4(br: &mut VxgbBitReader<'_>, nc: u8, coeffs: &mut [i32; 16]) -> Result<u8> {
    *coeffs = [0; 16];
    let (tc, t1) = decode_coeff_token(br, nc)?;
    if tc == 0 {
        return Ok(0);
    }

    let mut write_idx: usize = 16;
    let tz = if tc == 16 {
        0
    } else {
        let z = decode_total_zeros(br, tc)?;
        let used = (tc as usize) + (z as usize);
        if used > 16 {
            return Err(Error::CorruptedData("cavlc total_coeff + total_zeros > 16"));
        }
        write_idx -= 16 - used;
        z
    };

    let mut suffix_len: u8 = 0;
    let mut rem_tc = tc;
    let mut rem_t1 = t1;
    let mut zeros_left = tz;

    loop {
        let level: i32 = if rem_t1 > 0 {
            rem_t1 -= 1;
            let sign = br.read_bits(1)?;
            if sign != 0 {
                -1
            } else {
                1
            }
        } else {
            let pfx = br.read_leading_zeros_then_one(15)?;
            if pfx == 15 {
                let raw = br.read_bits(12)?;
                let suf = raw >> 1;
                let sign = raw & 1;
                let mag = suf + (15u32 << suffix_len);
                if (suffix_len as usize) < 5 && mag > CAVLC_LEVEL_THRESH[suffix_len as usize] {
                    suffix_len += 1;
                }
                let v = (mag as i32) + 1;
                if sign != 0 {
                    -v
                } else {
                    v
                }
            } else {
                let raw = br.read_bits(suffix_len + 1)?;
                let suf = raw >> 1;
                let sign = raw & 1;
                let mag = suf + ((pfx as u32) << suffix_len);
                if (suffix_len as usize) < 5 && mag > CAVLC_LEVEL_THRESH[suffix_len as usize] {
                    suffix_len += 1;
                }
                let v = (mag as i32) + 1;
                if sign != 0 {
                    -v
                } else {
                    v
                }
            }
        };

        if write_idx == 0 {
            return Err(Error::CorruptedData("cavlc write_idx underflow"));
        }
        write_idx -= 1;
        coeffs[write_idx] = level;

        rem_tc -= 1;
        if rem_tc == 0 {
            break;
        }

        if zeros_left > 0 {
            let run = decode_run_before(br, zeros_left)?;
            if run > zeros_left || (run as usize) > write_idx {
                return Err(Error::CorruptedData("cavlc run_before overflow"));
            }
            zeros_left -= run;
            write_idx -= run as usize;
        }
    }

    Ok(tc)
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

/// Dequantize a 4×4 zigzag coefficient block, apply the H.264 2D integer IDCT,
/// and add the clamped residual into `plane` at `p_off` with horizontal pixel
/// stride `stride_x` (`1` for Y, `2` for interleaved U/V) and row stride `256`.
pub fn dequant_idct_4x4_add(
    coeffs: &[i32; 16],
    q_scales: &[i32; 8],
    plane: &mut [u8],
    p_off: usize,
    stride_x: usize,
) {
    let mut tmp = [0i32; 16];

    // Pass 1: 4 columns with zigzag unpack + dequantization
    const COL_MAP: [(usize, usize, usize, usize, usize, usize, usize); 4] = [
        (0, 2, 3, 9, 0, 4, 0),
        (1, 4, 8, 10, 1, 5, 1),
        (5, 7, 11, 14, 2, 6, 2),
        (6, 12, 13, 15, 3, 7, 3),
    ];

    for &(i0, i1, i2, i3, qei, qoi, col) in &COL_MAP {
        let qe = q_scales[qei];
        let qo = q_scales[qoi];
        let e0 = coeffs[i0] * qe;
        let e2 = coeffs[i2] * qe;
        let s0 = e0 + e2;
        let s1 = e0 - e2;
        let o1 = coeffs[i1] * qo;
        let o3 = coeffs[i3] * qo;
        let d0 = (o1 >> 1) - o3;
        let d1 = o1 + (o3 >> 1);
        tmp[col] = s0 + d1;
        tmp[4 + col] = s1 + d0;
        tmp[8 + col] = s1 - d0;
        tmp[12 + col] = s0 - d1;
    }

    // Pass 2: 4 rows + rounding shift `(x + 32) >> 6` + add to predicted pixels
    let mut fp = p_off;
    for row in 0..4 {
        let r0 = tmp[row * 4];
        let r1 = tmp[row * 4 + 1];
        let r2 = tmp[row * 4 + 2];
        let r3 = tmp[row * 4 + 3];
        let s0 = r0 + r2;
        let s1 = r0 - r2;
        let d0 = (r1 >> 1) - r3;
        let d1 = r1 + (r3 >> 1);
        let outs = [s0 + d1, s1 + d0, s1 - d0, s0 - d1];
        for (col, &out_val) in outs.iter().enumerate() {
            let idx = fp + col * stride_x;
            if let Some(px) = plane.get_mut(idx) {
                *px = clamp_u8((*px as i32) + ((out_val + 0x20) >> 6));
            }
        }
        fp += 0x100;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_prefix_free(table: &[VlcEntry], name: &str) {
        for (i, a) in table.iter().enumerate() {
            for (j, b) in table.iter().enumerate() {
                if i == j {
                    continue;
                }
                let min_len = a.len.min(b.len);
                let pa = a.code >> (a.len - min_len);
                let pb = b.code >> (b.len - min_len);
                assert_ne!(
                    pa, pb,
                    "{name}: code collision between entries {i} (val={}) and {j} (val={})",
                    a.val, b.val
                );
            }
        }
    }

    #[test]
    fn vlc_tables_are_prefix_free() {
        assert_prefix_free(&COEFF_TOKEN_VLC0, "COEFF_TOKEN_VLC0");
        assert_prefix_free(&COEFF_TOKEN_VLC1, "COEFF_TOKEN_VLC1");
        assert_prefix_free(&COEFF_TOKEN_VLC2, "COEFF_TOKEN_VLC2");
        for (i, t) in TOTAL_ZEROS_TABLES.iter().enumerate() {
            assert_prefix_free(t, "TOTAL_ZEROS");
            // Total zeros tables for tc=2..=15 are complete binary trees (Kraft sum == 1).
            let kraft: u32 = t.iter().map(|e| 1u32 << (9 - e.len)).sum();
            if i == 0 {
                assert_eq!(kraft, 511, "tc=1 leaves only all-zero 9-bit code unused");
            } else {
                assert_eq!(kraft, 512, "tc={} must be complete Huffman tree", i + 1);
            }
        }
        for (i, t) in RUN_BEFORE_TABLES.iter().enumerate() {
            assert_prefix_free(t, "RUN_BEFORE");
            let kraft: u32 = t.iter().map(|e| 1u32 << (3 - e.len)).sum();
            assert_eq!(kraft, 8, "run_before zeros_left={} must be complete", i + 1);
        }
    }
}
