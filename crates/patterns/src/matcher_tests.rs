use std::path::Path;

use bun_aot_image::{AotImage, MappedExecutable, inspect_bytes};
use bun_aot_symbols::ImageSymbols;

use super::PatternEngine;

#[test]
fn scans_train_binary_without_panics_and_tracks_coverage() {
    let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../out/corpus/train/01_constants_arith/01_constants_arith-aot");
    if !bin_path.is_file() {
        return;
    }

    let mapped = MappedExecutable::open(&bin_path).expect("open binary");
    let report = inspect_bytes("01_constants_arith-aot", mapped.bytes()).expect("inspect");
    let img = report.images.first().expect("first image");
    let slice = &mapped.bytes()[img.file_offset as usize..(img.file_offset + img.size) as usize];
    let image = AotImage::parse(slice).expect("parse image");
    let symbols =
        ImageSymbols::load(&image, report.runtime_description.as_ref()).expect("load symbols");

    let engine = PatternEngine::new(&image, &symbols);
    let (reports, summary) = engine.match_all();
    assert_eq!(reports.len(), summary.total_functions);
    assert!(summary.total_instructions > 0);
    assert!(summary.covered_instructions > 0);
    assert!(summary.instruction_coverage_pct > 10.0);

    for fn_rep in &reports {
        for op in &fn_rep.ops {
            assert!(!op.byte_ranges.is_empty(), "matched op without byte ranges");
            assert!(!op.emitter_ref.is_empty(), "matched op without emitter_ref");
            for &(s, e) in &op.byte_ranges {
                assert!(s < e, "invalid span ({s}, {e}) in {}", op.pattern_id);
                assert!(e <= fn_rep.body_bytes, "span exceeds body_bytes");
            }
        }
    }
}
