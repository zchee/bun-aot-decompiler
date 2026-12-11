use super::*;

#[test]
fn rejects_unrecognized_magic() {
    assert!(matches!(
        CarrierInfo::parse(b""),
        Err(ImageError::UnrecognizedExecutable)
    ));
    assert!(matches!(
        CarrierInfo::parse(b"#!/bin/sh\n"),
        Err(ImageError::UnrecognizedExecutable)
    ));
}

#[test]
fn rejects_truncated_headers_for_all_formats() {
    assert!(matches!(
        CarrierInfo::parse(b"\x7fELF\x02\x01\x01\x00"),
        Err(ImageError::MalformedContainer(_))
    ));
    assert!(matches!(
        CarrierInfo::parse(&MH_MAGIC_64_LE),
        Err(ImageError::MalformedContainer(_))
    ));
    assert!(matches!(
        CarrierInfo::parse(b"MZ\x00\x00"),
        Err(ImageError::MalformedContainer(_))
    ));
}

#[test]
fn parses_minimal_pe64_with_bun_and_bunaot_sections() {
    // Build a minimal valid PE32+ binary with .bunaot and .bun sections.
    let e_lfanew = 0x80usize;
    let opt_size = 240usize; // IMAGE_OPTIONAL_HEADER64 standard size
    let sect_off = e_lfanew + 24 + opt_size;
    let sec0_off = 0x400usize;
    let bunaot_payload = *b"BUNAOTLO\x10\x00\x00\x00\x00\x00\x00\x00";
    let sec1_off = 0x600usize;
    let bun_inner = b"hello";
    let mut img = vec![0u8; sec1_off + 8 + bun_inner.len()];

    // DOS header: MZ + e_lfanew
    img[0..2].copy_from_slice(b"MZ");
    img[0x3c..0x40].copy_from_slice(&(e_lfanew as u32).to_le_bytes());

    // PE signature + COFF header (AMD64 = 0x8664, 2 sections)
    img[e_lfanew..e_lfanew + 4].copy_from_slice(b"PE\0\0");
    img[e_lfanew + 4..e_lfanew + 6].copy_from_slice(&0x8664u16.to_le_bytes());
    img[e_lfanew + 6..e_lfanew + 8].copy_from_slice(&2u16.to_le_bytes());
    img[e_lfanew + 20..e_lfanew + 22].copy_from_slice(&(opt_size as u16).to_le_bytes());

    // Optional header: PE32+ magic 0x20b, ImageBase, SectionAlignment, FileAlignment, SizeOfHeaders
    let opt = e_lfanew + 24;
    img[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes());
    img[opt + 24..opt + 32].copy_from_slice(&0x0001_4000_0000u64.to_le_bytes());
    img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    img[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
    img[opt + 60..opt + 64].copy_from_slice(&(sec0_off as u32).to_le_bytes());

    // Section 0: .bunaot
    let s0 = sect_off;
    img[s0..s0 + 8].copy_from_slice(b".bunaot\0");
    img[s0 + 8..s0 + 12].copy_from_slice(&(bunaot_payload.len() as u32).to_le_bytes());
    img[s0 + 12..s0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    img[s0 + 16..s0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    img[s0 + 20..s0 + 24].copy_from_slice(&(sec0_off as u32).to_le_bytes());
    img[sec0_off..sec0_off + bunaot_payload.len()].copy_from_slice(&bunaot_payload);

    // Section 1: .bun
    let s1 = sect_off + 40;
    img[s1..s1 + 8].copy_from_slice(b".bun\0\0\0\0");
    let bun_total = 8 + bun_inner.len();
    img[s1 + 8..s1 + 12].copy_from_slice(&(bun_total as u32).to_le_bytes());
    img[s1 + 12..s1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
    img[s1 + 16..s1 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    img[s1 + 20..s1 + 24].copy_from_slice(&(sec1_off as u32).to_le_bytes());
    img[sec1_off..sec1_off + 8].copy_from_slice(&(bun_inner.len() as u64).to_le_bytes());
    img[sec1_off + 8..sec1_off + bun_total].copy_from_slice(bun_inner);

    let info = CarrierInfo::parse(&img).expect("minimal PE should parse");
    assert_eq!(info.format, ExecutableFormat::Pe);
    assert_eq!(info.architecture, TargetArchitecture::X86_64);
    assert_eq!(info.payload.expect("payload").bytes, bun_inner);
    assert!(
        info.runtime_description
            .expect("rt desc")
            .left_out
            .is_some()
    );
}
