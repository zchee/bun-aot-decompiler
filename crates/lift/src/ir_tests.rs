use std::path::PathBuf;

use bun_aot_image::{AotImage, ImageSection, MappedExecutable, inspect_bytes};
use bun_aot_patterns::PatternEngine;
use bun_aot_symbols::ImageSymbols;

use super::cfg::{SideTablePrefixCodes, build_function_cfg};
use super::ir::*;

fn collect_unrecognized_count(stmts: &[IrStmt]) -> u64 {
    let mut count = 0u64;
    for stmt in stmts {
        match stmt {
            IrStmt::UnrecognizedAsm { lines, .. } => count += lines.len() as u64,
            IrStmt::If {
                then_body,
                else_body,
                ..
            } => {
                count += collect_unrecognized_count(then_body);
                count += collect_unrecognized_count(else_body);
            }
            IrStmt::While { body, .. } => {
                count += collect_unrecognized_count(body);
            }
            _ => {}
        }
    }
    count
}

fn has_if_stmt(stmts: &[IrStmt]) -> bool {
    stmts.iter().any(|s| match s {
        IrStmt::If { .. } => true,
        IrStmt::While { body, .. } => has_if_stmt(body),
        _ => false,
    })
}

#[test]
fn lifts_compute_fee_with_constants_if_else_and_unrecognized_asm() {
    let exe = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../out/corpus/held_out/01_ledger_calc/01_ledger_calc-aot");
    if !exe.is_file() {
        return;
    }
    let mapped = MappedExecutable::open(&exe).expect("open exe");
    let report = inspect_bytes(&exe.display().to_string(), mapped.bytes()).expect("inspect");
    let img_rep = &report.images[0];
    let start = img_rep.file_offset as usize;
    let end = start + img_rep.size as usize;
    let image = AotImage::parse(&mapped.bytes()[start..end]).expect("parse image");
    let symbols = ImageSymbols::load(&image, report.runtime_description.as_ref()).expect("symbols");
    let calls = symbols.call_resolver();
    let engine = PatternEngine::new(&image, &symbols);
    let codes = SideTablePrefixCodes::parse(image.section_bytes(ImageSection::SideTables));
    let layouts = LayoutCatalog::new(&image);

    let func = &symbols.catalog().functions[2]; // computeFee
    let match_rep = engine.match_function_index(func.index).expect("match");
    let cfg = build_function_cfg(&image, func, &match_rep, codes.as_ref()).expect("cfg");
    let lifted = lift_function(
        func,
        &cfg,
        &match_rep,
        &calls,
        symbols.constants(),
        symbols.text(),
        layouts,
    );

    assert_eq!(lifted.function_name, "computeFee");
    assert!(
        has_if_stmt(&lifted.body),
        "expected structured If in computeFee"
    );
    assert!(
        lifted.facts.number_constants.contains(&100.0),
        "expected 100.0 in {:?}",
        lifted.facts.number_constants
    );
    assert!(
        lifted.facts.number_constants.contains(&12.5),
        "expected 12.5 in {:?}",
        lifted.facts.number_constants
    );
    assert!(
        lifted.facts.number_constants.contains(&16.0),
        "expected 16.0 in {:?}",
        lifted.facts.number_constants
    );
    let unrec = collect_unrecognized_count(&lifted.body);
    assert_eq!(unrec, lifted.facts.unrecognized_instructions);
    assert!(
        unrec > 0,
        "expected verbatim UnrecognizedAsm for uncovered insns"
    );
    assert_eq!(
        lifted.facts.proven_instructions,
        cfg.covered_by_op.iter().filter(|c| c.is_some()).count() as u64
    );
    let scaffolding_count = cfg.scaffolding_insns.iter().filter(|&&s| s).count() as u64;
    assert_eq!(
        lifted.facts.proven_instructions + unrec + scaffolding_count,
        lifted.facts.total_instructions
    );
}

#[test]
fn lifts_update_route_properties_and_strings() {
    let exe = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../out/corpus/held_out/02_cache_router/02_cache_router-aot");
    if !exe.is_file() {
        return;
    }
    let mapped = MappedExecutable::open(&exe).expect("open exe");
    let report = inspect_bytes(&exe.display().to_string(), mapped.bytes()).expect("inspect");
    let img_rep = &report.images[0];
    let start = img_rep.file_offset as usize;
    let end = start + img_rep.size as usize;
    let image = AotImage::parse(&mapped.bytes()[start..end]).expect("parse image");
    let symbols = ImageSymbols::load(&image, report.runtime_description.as_ref()).expect("symbols");
    let calls = symbols.call_resolver();
    let engine = PatternEngine::new(&image, &symbols);
    let codes = SideTablePrefixCodes::parse(image.section_bytes(ImageSection::SideTables));
    let layouts = LayoutCatalog::new(&image);

    let func = &symbols.catalog().functions[0];
    let match_rep = engine.match_function_index(func.index).expect("match");
    let cfg = build_function_cfg(&image, func, &match_rep, codes.as_ref()).expect("cfg");
    let lifted = lift_function(
        func,
        &cfg,
        &match_rep,
        &calls,
        symbols.constants(),
        symbols.text(),
        layouts,
    );

    assert!(lifted.facts.string_constants.iter().any(|s| s == "ok"));
    assert!(lifted.facts.string_constants.iter().any(|s| s == "prom"));
    assert!(lifted.facts.string_constants.iter().any(|s| s == "status"));
    assert!(lifted.facts.string_constants.iter().any(|s| s == "health"));
    assert!(
        lifted
            .facts
            .call_edges
            .iter()
            .any(|e| e.target_name == "updateRoute")
    );
}
