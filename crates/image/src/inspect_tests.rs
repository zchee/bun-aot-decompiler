use super::*;
use crate::format::{IMAGE_FORMAT_VERSION, IMAGE_MAGIC, ImageHeader, MIN_IMAGE_PAGE_SIZE};
use crate::program_tables::{PROGRAM_TABLES_MAGIC, ProgramTablesHeader};
use crate::standalone::{
    CompiledProgramRecord, GraphFlags, GraphOffsets, STANDALONE_TRAILER, StringPointer,
};
use bytemuck::{Zeroable as _, bytes_of};

fn make_minimal_elf_with_payload(payload: &[u8]) -> Vec<u8> {
    let shstrtab = b"\0.bun\0.shstrtab\0";
    let elf_hdr_size = 64usize;
    let payload_off = elf_hdr_size;
    let mut total_payload = Vec::with_capacity(8 + payload.len());
    total_payload.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    total_payload.extend_from_slice(payload);

    let shstrtab_off = payload_off + total_payload.len();
    let shdr_off = (shstrtab_off + shstrtab.len()).next_multiple_of(8);
    let mut out = vec![0u8; shdr_off + 3 * 64];

    // Elf64_Ehdr
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&(shdr_off as u64).to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&3u16.to_le_bytes());
    out[62..64].copy_from_slice(&2u16.to_le_bytes());

    out[payload_off..payload_off + total_payload.len()].copy_from_slice(&total_payload);
    out[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(shstrtab);

    // Section 1: .bun
    let s1 = shdr_off + 64;
    out[s1..s1 + 4].copy_from_slice(&1u32.to_le_bytes());
    out[s1 + 4..s1 + 8].copy_from_slice(&1u32.to_le_bytes());
    out[s1 + 24..s1 + 32].copy_from_slice(&(payload_off as u64).to_le_bytes());
    out[s1 + 32..s1 + 40].copy_from_slice(&(total_payload.len() as u64).to_le_bytes());

    // Section 2: .shstrtab
    let s2 = shdr_off + 128;
    out[s2..s2 + 4].copy_from_slice(&6u32.to_le_bytes());
    out[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes());
    out[s2 + 24..s2 + 32].copy_from_slice(&(shstrtab_off as u64).to_le_bytes());
    out[s2 + 32..s2 + 40].copy_from_slice(&(shstrtab.len() as u64).to_le_bytes());

    out
}

fn build_synthetic_format5_image() -> Vec<u8> {
    let img_len = (MIN_IMAGE_PAGE_SIZE as usize) * 2;
    let mut img = vec![0u8; img_len];
    let mut hdr = ImageHeader::zeroed();
    hdr.magic = IMAGE_MAGIC;
    hdr.stamp = 0x1122_3344_5566_7788;
    hdr.identity = [0xAB; 16];
    hdr.size = img_len as u64;
    hdr.code_offset = MIN_IMAGE_PAGE_SIZE;
    hdr.code_size = MIN_IMAGE_PAGE_SIZE;
    hdr.executable_size = MIN_IMAGE_PAGE_SIZE;
    hdr.format_version = IMAGE_FORMAT_VERSION;
    hdr.options.image_form = 1;
    hdr.code.reg_exp_code_offset = MIN_IMAGE_PAGE_SIZE as u32;
    hdr.code.constants_offset = MIN_IMAGE_PAGE_SIZE as u32;

    let mut cursor = size_of::<ImageHeader>();
    for sec in ImageSection::ALL {
        cursor = cursor.next_multiple_of(16);
        let size = match sec {
            ImageSection::Functions => 12,
            ImageSection::FunctionStarts => 8,
            ImageSection::CodeGranules => 4,
            ImageSection::ProgramTables => size_of::<ProgramTablesHeader>(),
            _ => 0,
        };
        if sec == ImageSection::ProgramTables {
            let mut pt = ProgramTablesHeader::zeroed();
            pt.magic = PROGRAM_TABLES_MAGIC;
            img[cursor..cursor + size].copy_from_slice(bytes_of(&pt));
        }
        hdr.sections[sec as usize] = crate::format::ImageSectionRange {
            offset: cursor as u32,
            size: size as u32,
        };
        cursor += size;
    }
    img[..size_of::<ImageHeader>()].copy_from_slice(bytes_of(&hdr));
    img
}

#[test]
fn inspect_bytes_parses_synthetic_elf_and_image() {
    let img = build_synthetic_format5_image();
    let mut payload = Vec::new();
    let img_offset = payload.len() as u32;
    payload.extend_from_slice(&img);
    let cp_offset = payload.len();
    let cp = CompiledProgramRecord {
        image: StringPointer {
            offset: img_offset,
            length: img.len() as u32,
        },
        entry_point_count: 0,
        flags: 0,
    };
    payload.extend_from_slice(bytes_of(&cp));
    let byte_count = payload.len() as u64;
    let offsets = GraphOffsets {
        byte_count,
        modules_ptr: StringPointer {
            offset: cp_offset as u32,
            length: 0,
        },
        entry_point_id: 0,
        compile_exec_argv_ptr: StringPointer {
            offset: 0,
            length: 0,
        },
        flags: GraphFlags::HAS_COMPILED_PROGRAM,
    };
    payload.extend_from_slice(bytes_of(&offsets));
    payload.extend_from_slice(STANDALONE_TRAILER);

    let elf = make_minimal_elf_with_payload(&payload);
    let report = inspect_bytes("synthetic.elf", &elf).expect("inspect succeeds");
    assert_eq!(report.format, ExecutableFormat::Elf);
    assert_eq!(report.architecture, TargetArchitecture::Aarch64);
    assert_eq!(report.images.len(), 1);
    assert_eq!(report.images[0].form, ImageForm::PositionIndependent);
    assert_eq!(report.images[0].program_tables.table_count, 103);
    assert_eq!(report.images[0].sections.len(), 27);
}
