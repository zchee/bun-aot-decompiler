use std::fs;
use std::path::PathBuf;

use super::pipeline::{DecompileOptions, decompile_executable};

fn temp_out_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bun_aot_lift_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[test]
fn decompiles_ledger_calc_into_chunks_modules_and_facts() {
    let exe = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../out/corpus/held_out/01_ledger_calc/01_ledger_calc-aot");
    if !exe.is_file() {
        return;
    }
    let out_dir = temp_out_dir("full");
    let mut opts = DecompileOptions::new(&out_dir);
    opts.chunk_size = 2;

    let report = decompile_executable(&exe, &opts).expect("decompile");
    assert_eq!(report.total_functions, 6);
    assert_eq!(report.chunks_written, 3);
    assert!(out_dir.join("chunks/chunk_0000.pseudo.js").is_file());
    assert!(out_dir.join("facts.jsonl").is_file());
    assert!(out_dir.join("manifest.json").is_file());

    let facts_lines = fs::read_to_string(out_dir.join("facts.jsonl")).expect("read facts");
    assert_eq!(facts_lines.lines().count(), 6);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn decompiles_single_selected_function() {
    let exe = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../out/corpus/held_out/01_ledger_calc/01_ledger_calc-aot");
    if !exe.is_file() {
        return;
    }
    let out_dir = temp_out_dir("single");
    let mut opts = DecompileOptions::new(&out_dir);
    opts.function_selector = Some("computeFee".to_string());

    let report = decompile_executable(&exe, &opts).expect("decompile single");
    assert!(!report.selected_outputs.is_empty());
    assert!(
        report
            .selected_outputs
            .iter()
            .any(|s| s.pseudo_js.contains("function computeFee("))
    );

    let _ = fs::remove_dir_all(&out_dir);
}
