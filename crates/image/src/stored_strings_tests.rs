use std::mem::{offset_of, size_of};

use bytemuck::bytes_of;

use super::*;
use crate::format::{
    IMAGE_FORMAT_VERSION, IMAGE_MAGIC, ImageHeader, ImageSectionRange, MIN_IMAGE_PAGE_SIZE,
};
use crate::program_tables::{PROGRAM_TABLES_MAGIC, ProgramTablesHeader};

#[test]
fn string_record_and_header_layouts_match_webkit() {
    assert_eq!(size_of::<ImageLongString>(), 8);
    assert_eq!(size_of::<ImageStringWord>(), 4);
    assert_eq!(size_of::<ImageStringRecord>(), 8);
    assert_eq!(size_of::<ImageStringHeader>(), 24);
    assert_eq!(offset_of!(ImageStringHeader, ref_count), 0);
    assert_eq!(offset_of!(ImageStringHeader, length), 4);
    assert_eq!(offset_of!(ImageStringHeader, characters), 8);
    assert_eq!(offset_of!(ImageStringHeader, hash_and_flags), 16);
    assert_eq!(offset_of!(ImageStringHeader, unused), 20);
}

#[test]
fn string_word_constructors_match_flags() {
    let id0 = ImageStringWord::of_identifier(0);
    assert!(id0.has_text());
    assert!(id0.has_header());
    assert_eq!(id0.number(), 0);
    assert_eq!(id0.bits, 0x1600_0000);

    let placed3 = ImageStringWord::of_placed_constant(3);
    assert!(placed3.has_text());
    assert!(!placed3.has_header());
    assert_eq!(placed3.number(), 3);
    assert_eq!(placed3.bits, 0xB800_0003);
}

#[test]
fn json_escaping_handles_control_latin1_and_utf16le() {
    let mut out = String::new();
    append_quoted_json_latin1(&mut out, b"a\"\\b\x08\t\n\x0c\r\x01\xe9");
    assert_eq!(out, r#""a\"\\b\b\t\n\f\r\u0001é""#);

    out.clear();
    let utf16_bytes: Vec<u8> = [0x0041u16, 0x000A, 0xD83D, 0xDE00, 0xDC00]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    append_quoted_json_utf16le(&mut out, &utf16_bytes);
    assert_eq!(out, "\"A\\n😀\\udc00\"");
}

fn build_synthetic_image(form: ImageForm) -> Vec<u8> {
    let mut buf = vec![0u8; MIN_IMAGE_PAGE_SIZE as usize * 2];
    let mut header = ImageHeader::zeroed();
    header.magic = IMAGE_MAGIC;
    header.format_version = IMAGE_FORMAT_VERSION;
    header.size = MIN_IMAGE_PAGE_SIZE * 2;
    header.code_offset = MIN_IMAGE_PAGE_SIZE;
    header.code_size = MIN_IMAGE_PAGE_SIZE;
    header.executable_size = MIN_IMAGE_PAGE_SIZE;
    header.address = if form == ImageForm::Absolute {
        0x10_0000
    } else {
        0
    };
    header.options.image_form = form as u8;
    header.code.reg_exp_code_offset = MIN_IMAGE_PAGE_SIZE as u32;
    header.code.constants_offset = MIN_IMAGE_PAGE_SIZE as u32;
    header.numbers.end_of_identifiers = 1;
    header.numbers.end_of_string_headers = 1;

    let mut cursor = size_of::<ImageHeader>();
    let mut text_section_offset = 0u64;

    for sec in ImageSection::ALL {
        cursor = cursor.next_multiple_of(16);
        let size = match sec {
            ImageSection::Functions => 12,
            ImageSection::FunctionStarts => 8,
            ImageSection::CodeGranules => 4,
            ImageSection::Text => 16,
            ImageSection::Identifiers => 4,
            ImageSection::StringHeaders => match form {
                ImageForm::PositionIndependent => SIZE_OF_IMAGE_STRING_RECORD,
                ImageForm::Absolute => SIZE_OF_IMAGE_STRING_HEADER,
            },
            ImageSection::ProgramTables => size_of::<ProgramTablesHeader>(),
            _ => 0,
        };

        match sec {
            ImageSection::Text => {
                text_section_offset = cursor as u64;
                buf[cursor..cursor + 5].copy_from_slice(b"hello");
            }
            ImageSection::StringHeaders => match form {
                ImageForm::PositionIndependent => {
                    let rec = ImageStringRecord {
                        range_or_index: 5,
                        hash_and_flags: IMAGE_STRING_HAS_TEXT_FLAG | IMAGE_STRING_IS_ATOM_FLAG | 42,
                    };
                    buf[cursor..cursor + size].copy_from_slice(bytes_of(&rec));
                }
                ImageForm::Absolute => {
                    let hdr = ImageStringHeader {
                        ref_count: 1,
                        length: 5,
                        characters: header.address + text_section_offset,
                        hash_and_flags: STRING_IMPL_FLAG_IS_8BIT | (42 << 8),
                        unused: 0,
                    };
                    buf[cursor..cursor + size].copy_from_slice(bytes_of(&hdr));
                }
            },
            ImageSection::ProgramTables => {
                let mut pt = ProgramTablesHeader::zeroed();
                pt.magic = PROGRAM_TABLES_MAGIC;
                buf[cursor..cursor + size].copy_from_slice(bytes_of(&pt));
            }
            _ => {}
        }

        header.sections[sec as usize] = ImageSectionRange {
            offset: cursor as u32,
            size: size as u32,
        };
        cursor += size;
    }

    buf[..size_of::<ImageHeader>()].copy_from_slice(bytes_of(&header));
    buf
}

#[test]
fn decodes_synthetic_pic_and_absolute_images_to_jsonl() {
    for form in [ImageForm::PositionIndependent, ImageForm::Absolute] {
        let buf = build_synthetic_image(form);
        let mut jsonl = Vec::new();
        let summary =
            write_all_stored_strings_jsonl(&buf, &mut jsonl).expect("valid synthetic image");
        assert_eq!(summary.image_count, 1);
        assert_eq!(summary.string_count, 1);
        let out = String::from_utf8(jsonl).expect("utf8 jsonl");
        assert!(out.contains("\"text\":\"hello\""));
        assert!(out.contains("\"isZero\":true"));
    }
}
