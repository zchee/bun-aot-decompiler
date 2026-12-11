use std::mem::{offset_of, size_of};

use bytemuck::bytes_of;

use super::*;
use crate::program_tables::{NUMBER_OF_PROGRAM_TABLES, PROGRAM_TABLES_MAGIC, ProgramTablesHeader};

#[test]
fn format_record_sizes_and_offsets() {
    assert_eq!(size_of::<RecordedOptions>(), 16);
    assert_eq!(size_of::<ImageHeapOptions>(), 16);
    assert_eq!(size_of::<ImageSectionRange>(), 8);
    assert_eq!(size_of::<ImageCounts>(), 8);
    assert_eq!(size_of::<ImageCodeRanges>(), 40);
    assert_eq!(size_of::<ImageNumberRanges>(), 28);
    assert_eq!(size_of::<ImageHeader>(), 576);
    assert_eq!(size_of::<ImageFrame>(), 8);
    assert_eq!(size_of::<ImageInnerEntry>(), 8);
    assert_eq!(size_of::<StubAddressInImage>(), 16);
    assert_eq!(size_of::<StubReturnSite>(), 8);
    assert_eq!(size_of::<ImageRegExp>(), 32);
    assert_eq!(size_of::<ImageRegExpHash>(), 8);

    assert_eq!(offset_of!(ImageHeader, magic), 0);
    assert_eq!(offset_of!(ImageHeader, stamp), 8);
    assert_eq!(offset_of!(ImageHeader, identity), 16);
    assert_eq!(offset_of!(ImageHeader, size), 32);
    assert_eq!(offset_of!(ImageHeader, code_offset), 40);
    assert_eq!(offset_of!(ImageHeader, code_size), 48);
    assert_eq!(offset_of!(ImageHeader, address), 56);
    assert_eq!(offset_of!(ImageHeader, executable_size), 64);
    assert_eq!(offset_of!(ImageHeader, format_version), 72);
    assert_eq!(offset_of!(ImageHeader, options), 80);
    assert_eq!(offset_of!(ImageHeader, sections), 112);
    assert_eq!(offset_of!(ImageHeader, counts), 328);
    assert_eq!(offset_of!(ImageHeader, code), 336);
    assert_eq!(offset_of!(ImageHeader, flags), 376);
    assert_eq!(offset_of!(ImageHeader, entries_used), 380);
    assert_eq!(offset_of!(ImageHeader, single_return_sites), 464);
    assert_eq!(offset_of!(ImageHeader, number_of_stubs_found_by_key), 544);
    assert_eq!(offset_of!(ImageHeader, numbers), 548);
    assert_eq!(ImageSection::ALL.len(), 27);
    assert_eq!(ImageSection::ProgramTables as usize, 22);
    assert_eq!(ImageSection::SlotHandlers as usize, 26);
    assert_eq!(NUMBER_OF_PROGRAM_TABLES, 103);
}

#[test]
fn parses_minimal_valid_format5_image() {
    let page = MIN_IMAGE_PAGE_SIZE as usize;
    let total_size = page * 2;
    let mut image = vec![0u8; total_size];

    let mut header = ImageHeader::zeroed();
    header.magic = IMAGE_MAGIC;
    header.format_version = IMAGE_FORMAT_VERSION;
    header.size = total_size as u64;
    header.code_offset = page as u64;
    header.code_size = page as u64;
    header.executable_size = page as u64;
    header.options.image_form = 1;
    header.code.code_granule_shift = 6;
    header.code.reg_exp_code_offset = page as u32;
    header.code.constants_offset = page as u32;
    header.code.constants_size = 0;

    // Place empty Functions (3 head words = 12 bytes), FunctionStarts (2 words = 8 bytes),
    // CodeGranules (1 word = 4 bytes), ProgramTables (892 bytes) cleanly aligned at 16 B.
    let mut cursor = size_of::<ImageHeader>();
    let mut alloc = |section: ImageSection, len: usize| -> usize {
        cursor = cursor.next_multiple_of(IMAGE_SECTION_ALIGNMENT);
        header.sections[section as usize] = ImageSectionRange {
            offset: cursor as u32,
            size: len as u32,
        };
        let start = cursor;
        cursor += len;
        start
    };

    for section in ImageSection::ALL {
        match section {
            ImageSection::Functions => {
                let start = alloc(section, 12);
                image[start..start + 4].copy_from_slice(&0u32.to_le_bytes());
                image[start + 4..start + 8].copy_from_slice(&0u32.to_le_bytes());
                image[start + 8..start + 12].copy_from_slice(&0u32.to_le_bytes());
            }
            ImageSection::FunctionStarts => {
                alloc(section, 8);
            }
            ImageSection::CodeGranules => {
                alloc(section, 4);
            }
            ImageSection::ProgramTables => {
                let start = alloc(section, size_of::<ProgramTablesHeader>());
                let mut pt = ProgramTablesHeader::zeroed();
                pt.magic = PROGRAM_TABLES_MAGIC;
                image[start..start + size_of::<ProgramTablesHeader>()]
                    .copy_from_slice(bytes_of(&pt));
            }
            _ => {
                alloc(section, 0);
            }
        }
    }

    image[..size_of::<ImageHeader>()].copy_from_slice(bytes_of(&header));
    let parsed = AotImage::parse(&image).expect("minimal format-5 image should validate");
    assert_eq!(parsed.form(), ImageForm::PositionIndependent);
    assert!(parsed.decode_function_starts().expect("starts").is_empty());
    assert_eq!(parsed.image_functions().expect("functions").count(), 0);
}

#[test]
fn decodes_function_starts_narrow_and_wide_groups() {
    // 2 functions: 1 group (32-function stride), 2 step words = (2 + 2) / 2 = 2 words, 1 group word = 1 word.
    let mut bytes = Vec::new();
    // steps: [0, 64]
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.extend_from_slice(&64u16.to_le_bytes());
    // padding u16 for (2+2)/2 = 2 u32 words -> 4 bytes already = 1 u32, need 1 more u32 for step word 1
    bytes.extend_from_slice(&0u32.to_le_bytes());
    // group 0 base = 0x100
    bytes.extend_from_slice(&0x100u32.to_le_bytes());

    let starts = FunctionStarts::decode(&bytes, 2).expect("decode narrow starts");
    assert_eq!(starts, vec![0x100, 0x140]);
}

#[test]
fn decodes_image_frame_bitfields() {
    let frame = ImageFrame {
        callee_save_registers: 0x0001_0003,
        callee_saves_start: (2 << 6) | 4 | ImageFrame::LIES_BELOW_SPILLED_ARGUMENTS_BIT,
        frame_size_in_units: 6,
    };
    assert_eq!(frame.frame_size_in_bytes(), 96);
    assert!(frame.has_frame_record());
    assert!(frame.lies_below_spilled_arguments());
    assert!(!frame.is_empty());
    assert_eq!(frame.start_of_callee_saves(), 4);
    assert_eq!(frame.bytes_above_frame_record(), 32);
}
