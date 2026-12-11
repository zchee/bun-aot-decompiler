use std::mem::{offset_of, size_of};

use bytemuck::bytes_of;

use super::*;

#[test]
fn runtime_description_record_sizes_and_offsets() {
    assert_eq!(size_of::<RuntimeDescriptionHeader>(), 32);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, magic), 0);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, size), 8);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, number_of_facts), 12);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, cpu_features), 16);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, architecture), 24);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, platform), 25);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, image_form), 26);
    assert_eq!(offset_of!(RuntimeDescriptionHeader, checks), 27);
    assert_eq!(
        offset_of!(RuntimeDescriptionHeader, image_format_version),
        28
    );

    assert_eq!(size_of::<HostDescriptionRaw>(), 56);
    assert_eq!(offset_of!(HostDescriptionRaw, revision), 16);
    assert_eq!(size_of::<BuiltinTableDescription>(), 24);
    assert_eq!(size_of::<LeftOutDescription>(), 16);
}

#[test]
fn parses_all_bunaot_records_with_redzone_padding() {
    let rt_header = RuntimeDescriptionHeader {
        magic: MAGIC_RUNTIME,
        size: 40,
        number_of_facts: 2,
        cpu_features: 63,
        architecture: 0,
        platform: 1,
        image_form: 1,
        checks: 0,
        image_format_version: 5,
    };
    let mut host = HostDescriptionRaw {
        kind: MAGIC_HOST,
        size: 56,
        reserved: 0,
        revision: [0; 40],
    };
    let rev = b"7b6f749949c66f0f94263f9987eefb2a784a7859";
    host.revision[..rev.len()].copy_from_slice(rev);
    let tb = BuiltinTableDescription {
        magic: MAGIC_BUILTIN_TABLE,
        size: 24,
        hash_of_builtin_tokens: 0xe18f_7589,
        hash_of_table: 0x5438_5478,
        hash_of_host_bindings: 0xd207_2c76,
    };
    let lo = LeftOutDescription {
        kind: MAGIC_LEFT_OUT,
        size: 16,
        left_out: 2,
    };

    let mut section = Vec::new();
    section.extend_from_slice(bytes_of(&rt_header));
    section.extend_from_slice(&1152u32.to_le_bytes());
    section.extend_from_slice(&576u32.to_le_bytes());
    section.extend_from_slice(&[0u8; 8]); // ASAN zero redzone
    section.extend_from_slice(bytes_of(&host));
    section.extend_from_slice(bytes_of(&tb));
    section.extend_from_slice(bytes_of(&lo));

    let parsed = RuntimeDescription::parse(&section).expect("valid runtime description");
    let engine = parsed.engine.expect("engine record");
    assert_eq!(engine.header, rt_header);
    assert_eq!(engine.facts, vec![1152, 576]);

    let host_parsed = parsed.host.expect("host record");
    assert_eq!(
        host_parsed.revision,
        "7b6f749949c66f0f94263f9987eefb2a784a7859"
    );

    assert_eq!(parsed.builtin_table, Some(tb));
    let left_out = parsed.left_out.expect("left out record");
    assert!(left_out.has_foreign_calls);
    assert!(!left_out.has_code_from_strings);
}

#[test]
fn rejects_truncated_or_inconsistent_records() {
    let mut bad = Vec::new();
    bad.extend_from_slice(&MAGIC_RUNTIME);
    bad.extend_from_slice(&8u32.to_le_bytes());
    assert!(RuntimeDescription::parse(&bad).is_err());

    let mut over = Vec::new();
    over.extend_from_slice(&MAGIC_BUILTIN_TABLE);
    over.extend_from_slice(&100u32.to_le_bytes());
    over.extend_from_slice(&[0u8; 16]);
    assert!(RuntimeDescription::parse(&over).is_err());
}
