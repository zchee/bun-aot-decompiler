use std::mem::{offset_of, size_of};

use bytemuck::bytes_of;

use super::*;

#[test]
fn standalone_record_sizes_and_offsets() {
    assert_eq!(size_of::<StringPointer>(), 8);
    assert_eq!(size_of::<GraphOffsets>(), 32);
    assert_eq!(offset_of!(GraphOffsets, byte_count), 0);
    assert_eq!(offset_of!(GraphOffsets, modules_ptr), 8);
    assert_eq!(offset_of!(GraphOffsets, entry_point_id), 16);
    assert_eq!(offset_of!(GraphOffsets, compile_exec_argv_ptr), 20);
    assert_eq!(offset_of!(GraphOffsets, flags), 28);

    assert_eq!(size_of::<CompiledModuleGraphFile>(), 52);
    assert_eq!(offset_of!(CompiledModuleGraphFile, encoding), 48);
    assert_eq!(offset_of!(CompiledModuleGraphFile, loader), 49);
    assert_eq!(offset_of!(CompiledModuleGraphFile, module_format), 50);
    assert_eq!(offset_of!(CompiledModuleGraphFile, side), 51);

    assert_eq!(size_of::<CompiledProgramRecord>(), 16);
    assert_eq!(size_of::<CompiledEntryPointRecord>(), 16);
}

#[test]
fn parses_synthetic_standalone_graph_with_compiled_program() {
    let mut payload = Vec::new();
    let argv = b"--smol --expose-gc";
    let argv_offset = payload.len() as u32;
    payload.extend_from_slice(argv);
    payload.push(0);

    let src_path = b"/$bunfs/root/app.js";
    let src_ptr = StringPointer {
        offset: payload.len() as u32,
        length: src_path.len() as u32,
    };
    payload.extend_from_slice(src_path);
    payload.push(0);

    let mod_path = b"app.js";
    let mod_ptr = StringPointer {
        offset: payload.len() as u32,
        length: mod_path.len() as u32,
    };
    payload.extend_from_slice(mod_path);
    payload.push(0);

    let image_ptr = StringPointer {
        offset: payload.len() as u32,
        length: 16,
    };
    payload.extend_from_slice(b"BUNAOT01\0\0\0\0\0\0\0\0");

    let mod_file = CompiledModuleGraphFile::default();
    let modules_offset = payload.len() as u32;
    payload.extend_from_slice(bytes_of(&mod_file));
    let modules_ptr = StringPointer {
        offset: modules_offset,
        length: size_of::<CompiledModuleGraphFile>() as u32,
    };

    // Optional record: HAS_STARTUP_MODULE_COUNT
    payload.extend_from_slice(&1u32.to_le_bytes());

    // Optional record: HAS_COMPILED_PROGRAM
    let prog = CompiledProgramRecord {
        image: image_ptr,
        entry_point_count: 1,
        flags: 0x05,
    };
    payload.extend_from_slice(bytes_of(&prog));
    let entry = CompiledEntryPointRecord {
        file_index: 0,
        module_id: 7,
        source_path: src_ptr,
    };
    payload.extend_from_slice(bytes_of(&entry));
    payload.extend_from_slice(&0u32.to_le_bytes()); // source_path_order
    payload.extend_from_slice(bytes_of(&mod_ptr));

    let offsets = GraphOffsets {
        byte_count: payload.len() as u64,
        modules_ptr,
        entry_point_id: 0,
        compile_exec_argv_ptr: StringPointer {
            offset: argv_offset,
            length: argv.len() as u32,
        },
        flags: GraphFlags::HAS_STARTUP_MODULE_COUNT | GraphFlags::HAS_COMPILED_PROGRAM,
    };
    payload.extend_from_slice(bytes_of(&offsets));
    payload.extend_from_slice(STANDALONE_TRAILER);

    let info = StandaloneGraphInfo::parse(&payload).expect("valid synthetic graph");
    assert_eq!(info.module_count, 1);
    assert_eq!(info.compile_exec_argv, "--smol --expose-gc");
    assert_eq!(info.startup_module_count, Some(1));
    let cp = info.compiled_program.expect("compiled program");
    assert_eq!(cp.image, image_ptr);
    assert_eq!(cp.entry_point_count, 1);
    assert_eq!(cp.entry_points[0].module_id, 7);
    assert_eq!(cp.entry_points[0].source_path, "/$bunfs/root/app.js");
    assert_eq!(cp.entry_points[0].module_path, "app.js");
}

#[test]
fn rejects_missing_trailer() {
    let buf = vec![0u8; 64];
    assert!(matches!(
        StandaloneGraphInfo::parse(&buf),
        Err(ImageError::MissingSection(_))
    ));
}
