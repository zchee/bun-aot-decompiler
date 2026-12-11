use std::path::PathBuf;

use super::eval::{eval_executable_against_source, eval_held_out_corpus, scan_js_source};

#[test]
fn scans_js_source_extracting_constants_calls_and_properties() {
    let src =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/held_out/01_ledger_calc.mjs");
    if !src.is_file() {
        return;
    }
    let facts = scan_js_source(&src).expect("scan mjs");
    assert!(facts.string_constants.contains(&"100".to_string()));
    assert!(facts.string_constants.contains(&"boolean".to_string()));
    assert!(facts.number_constants.contains(&12.5));
    assert!(facts.number_constants.contains(&500.0));
    assert!(facts.call_targets.contains(&"computeFee".to_string()));
    assert!(facts.call_targets.contains(&"normalizeSlot".to_string()));
    assert!(facts.properties_read.contains(&"length".to_string()));
    assert!(facts.properties_written.contains(&"first".to_string()));
}

#[test]
fn evaluates_held_out_corpus() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let exe = root.join("out/corpus/held_out/01_ledger_calc/01_ledger_calc-aot");
    let src = root.join("corpus/held_out/01_ledger_calc.mjs");
    if !exe.is_file() || !src.is_file() {
        return;
    }

    let single = eval_executable_against_source("01_ledger_calc", &exe, &src).expect("eval single");
    assert!(single.proven_coverage_pct > 30.0);
    assert!(single.constants.recall_pct > 0.0);

    let agg = eval_held_out_corpus(&root).expect("eval corpus");
    assert!(!agg.programs.is_empty());
    assert!(agg.proven_coverage_pct > 30.0);
}
