use std::path::PathBuf;

use bun_aot_image::{AotImage, MappedExecutable, inspect_bytes};

use crate::ImageSymbols;

fn sample_release_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../out/gate/sample-aot-release")
}

#[test]
fn sample_aot_release_catalog_and_disasm_stats() {
    let path = sample_release_path();
    if !path.exists() {
        return;
    }
    let exe = MappedExecutable::open(&path).unwrap();
    let report = inspect_bytes(&path.display().to_string(), exe.bytes()).unwrap();
    let img_rep = report.images.first().expect("at least one BUNAOT01 image");
    let start = img_rep.file_offset as usize;
    let end = start + img_rep.size as usize;
    let image = AotImage::parse(&exe.bytes()[start..end]).unwrap();

    let symbols = ImageSymbols::load(&image, report.runtime_description.as_ref()).unwrap();
    assert_eq!(
        symbols.catalog().functions.len(),
        image.header().counts.functions as usize
    );

    let stats = symbols.compute_stats();
    assert_eq!(stats.total_functions, symbols.catalog().functions.len());
    assert!(stats.total_instructions > 0);
    if stats.direct_calls > 0 {
        assert!(stats.resolved_direct_calls > 0);
    }

    let disasms = symbols.disassemble_selected(None, 3).unwrap();
    assert!(!disasms.is_empty());
    let formatted = disasms[0].format_text();
    assert!(formatted.contains("; func[0]"));
}

#[test]
fn coded_text_resolution_concurrent_catalog_load_does_not_deadlock() {
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../out/corpus/train/07_async_generators/07_async_generators-aot"),
        sample_release_path(),
    ];
    for path in candidates {
        if !path.exists() {
            continue;
        }
        let exe = MappedExecutable::open(&path).unwrap();
        let report = inspect_bytes(&path.display().to_string(), exe.bytes()).unwrap();
        let img_rep = report.images.first().expect("at least one BUNAOT01 image");
        let start = img_rep.file_offset as usize;
        let end = start + img_rep.size as usize;
        let image = AotImage::parse(&exe.bytes()[start..end]).unwrap();
        for _ in 0..16 {
            let symbols = ImageSymbols::load(&image, report.runtime_description.as_ref()).unwrap();
            assert_eq!(
                symbols.catalog().functions.len(),
                image.header().counts.functions as usize
            );
        }
    }
}
