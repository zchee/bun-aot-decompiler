//! CLI for scanning `BUNAOT01` binaries, inspecting `SharedCode` stubs, and evaluating corpus metrics.

use std::path::PathBuf;

use bun_aot_image::{AotImage, MappedExecutable, inspect_bytes};
use bun_aot_patterns::{PatternEngine, PatternError, evaluate_corpus};
use bun_aot_symbols::ImageSymbols;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "bun-aot-patterns",
    version,
    about = "Emitter-backed AOT machine-code pattern scanner and evaluator"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Scan an executable and print instruction coverage and matched IR operation breakdown.
    Scan {
        /// Path to compiled `bun --compile --aot` binary.
        path: PathBuf,
        /// Show top matched operations in the specified function index.
        #[arg(long)]
        function: Option<u32>,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Inspect recovered `SharedCode` stub entries (`StubAddresses`, `SlotHandlers`, `CalledByCode`).
    Stubs {
        /// Path to compiled `bun --compile --aot` binary.
        path: PathBuf,
        /// Show only stubs whose family contains this substring.
        #[arg(long)]
        filter: Option<String>,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Evaluate recall and precision against `testaot ranges` / `testaot emit` outputs.
    Eval {
        /// Corpus root (`out/corpus`) or single program output directory.
        corpus_root: PathBuf,
        /// Corpus split (`train`, `held_out`, or `all`).
        #[arg(long, default_value = "held_out")]
        split: String,
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Scan {
            path,
            function,
            json,
        } => {
            let mapped = MappedExecutable::open(&path)?;
            let label = path.display().to_string();
            let report = inspect_bytes(&label, mapped.bytes())?;
            let img_rep = report
                .images
                .first()
                .ok_or_else(|| PatternError::NoImages(label.clone()))?;
            let start = img_rep.file_offset as usize;
            let end = start + img_rep.size as usize;
            let image = AotImage::parse(&mapped.bytes()[start..end])?;
            let symbols = ImageSymbols::load(&image, report.runtime_description.as_ref())?;
            let engine = PatternEngine::new(&image, &symbols);

            if let Some(fn_idx) = function {
                let fn_rep = engine.match_function_index(fn_idx)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&fn_rep)?);
                } else {
                    println!(
                        "fn[{}] {} ({} B, {}/{} insns covered = {:.1}%)",
                        fn_rep.function_index,
                        fn_rep.function_name,
                        fn_rep.body_bytes,
                        fn_rep.covered_instructions,
                        fn_rep.total_instructions,
                        if fn_rep.total_instructions == 0 {
                            0.0
                        } else {
                            fn_rep.covered_instructions as f64 * 100.0
                                / fn_rep.total_instructions as f64
                        }
                    );
                    for op in &fn_rep.ops {
                        println!(
                            "  {:14} {:8} {:28} {:28} {:?} {:?}",
                            op.kind.name(),
                            op.form.name(),
                            op.pattern_id,
                            op.emitter_ref,
                            op.byte_ranges,
                            op.detail
                        );
                    }
                }
            } else {
                let (_reports, summary) = engine.match_all();
                if json {
                    println!("{}", serde_json::to_string_pretty(&summary)?);
                } else {
                    println!("Binary: {}", path.display());
                    println!("Functions scanned: {}", summary.total_functions);
                    println!(
                        "Instruction coverage: {} / {} ({:.2}%)",
                        summary.covered_instructions,
                        summary.total_instructions,
                        summary.instruction_coverage_pct
                    );
                    println!(
                        "Matched IR ops: {} ({} ms)",
                        summary.total_matched_ops, summary.elapsed_ms
                    );
                    println!(
                        "{:<16} {:>9} {:>8} {:>8} {:>8} {:>8}",
                        "IrOpKind", "Total", "Open", "Closed", "Runtime", "None"
                    );
                    for row in &summary.by_op_kind {
                        println!(
                            "{:<16} {:>9} {:>8} {:>8} {:>8} {:>8}",
                            row.kind, row.total, row.open, row.closed, row.runtime, row.none
                        );
                    }
                }
            }
        }
        Command::Stubs { path, filter, json } => {
            let mapped = MappedExecutable::open(&path)?;
            let label = path.display().to_string();
            let report = inspect_bytes(&label, mapped.bytes())?;
            let img_rep = report
                .images
                .first()
                .ok_or_else(|| PatternError::NoImages(label.clone()))?;
            let start = img_rep.file_offset as usize;
            let end = start + img_rep.size as usize;
            let image = AotImage::parse(&mapped.bytes()[start..end])?;
            let symbols = ImageSymbols::load(&image, report.runtime_description.as_ref())?;
            let engine = PatternEngine::new(&image, &symbols);
            let mut stubs: Vec<_> = engine.shared_stubs().iter().collect();
            stubs.sort_by_key(|s| s.shared_offset);
            if let Some(ref f) = filter {
                stubs.retain(|s| s.family.contains(f.as_str()));
            }
            if json {
                let serializable: Vec<_> = stubs
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "shared_offset": s.shared_offset,
                            "family": s.family,
                            "form": s.form,
                            "op_kind": s.op_kind.name(),
                            "speculation_form": s.speculation_form.name(),
                            "runtime_op": s.runtime_op,
                            "origin": format!("{:?}", s.origin),
                            "emitter_ref": s.emitter_ref,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&serializable)?);
            } else {
                println!(
                    "SharedCode stubs: {} entries (SharedCode size={} B, copies={})",
                    stubs.len(),
                    engine.shared_stubs().shared_code_size(),
                    engine.shared_stubs().copies().len()
                );
                println!(
                    "{:<10} {:<28} {:<12} {:<8} {:<16} EmitterRef",
                    "Offset", "Family", "IrOpKind", "Form", "Origin"
                );
                for s in stubs {
                    println!(
                        "{:#08x}  {:<28} {:<12} {:<8} {:<16?} {}",
                        s.shared_offset,
                        s.family,
                        s.op_kind.name(),
                        s.speculation_form.name(),
                        s.origin,
                        s.emitter_ref
                    );
                }
            }
        }
        Command::Eval {
            corpus_root,
            split,
            json,
        } => {
            let report = evaluate_corpus(&corpus_root, &split)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Split: {} | Matched units: {} / {} | Emit units checked: {}",
                    split, report.matched_units, report.total_units, report.emit_units_checked
                );
                println!(
                    "Core semantic Recall: {:.2}% | Precision: {:.2}%",
                    report.core_recall_pct, report.core_precision_pct
                );
                println!(
                    "All mapped ops Recall: {:.2}% | Precision: {:.2}%",
                    report.all_ops_recall_pct, report.all_ops_precision_pct
                );
                println!("\nPer-program:");
                println!(
                    "{:<38} {:>9} {:>8} {:>8} {:>9} {:>9} {:>8}",
                    "Program", "Units", "CoreGT", "CoreTP", "Recall%", "Prec%", "Cov%"
                );
                for p in &report.programs {
                    println!(
                        "{:<38} {:>4}/{:<4} {:>8} {:>8} {:>8.2}% {:>8.2}% {:>7.2}%",
                        p.name,
                        p.matched_units,
                        p.total_units,
                        p.core_gt,
                        p.core_tp,
                        p.core_recall_pct,
                        p.core_precision_pct,
                        p.instruction_coverage_pct
                    );
                }
                println!("\nPer-IrOpKind:");
                println!(
                    "{:<16} {:<5} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9}",
                    "IrOpKind", "Core", "GT", "Pred", "TP", "FP", "FN", "Recall%", "Prec%"
                );
                for k in &report.per_kind {
                    println!(
                        "{:<16} {:<5} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8.2}% {:>8.2}%",
                        k.kind,
                        if k.is_core_semantic { "yes" } else { "no" },
                        k.ground_truth,
                        k.predicted,
                        k.true_positives,
                        k.false_positives,
                        k.false_negatives,
                        k.recall_pct,
                        k.precision_pct
                    );
                }
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
