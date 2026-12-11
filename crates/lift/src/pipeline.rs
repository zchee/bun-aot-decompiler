//! Bounded-memory parallel decompilation pipeline writing chunked pseudo-JS,
//! per-module files, `facts.jsonl`, and `manifest.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use bun_aot_image::{AotImage, ImageSection, MappedExecutable, inspect_bytes};
use bun_aot_patterns::PatternEngine;
use bun_aot_symbols::ImageSymbols;
use rayon::prelude::*;
use serde::Serialize;

use crate::cfg::{SideTablePrefixCodes, build_function_cfg};
use crate::emit_js::{format_function_pseudo_js, write_function_pseudo_js};
use crate::error::LiftError;
use crate::ir::{LayoutCatalog, LiftedFunction, lift_function};

/// Default batch size for bounded-memory parallel decompilation.
pub const DEFAULT_CHUNK_SIZE: usize = 2048;

/// Options controlling [`decompile_executable`].
#[derive(Debug, Clone)]
pub struct DecompileOptions {
    /// Output directory (`chunks/`, `modules/`, `facts.jsonl`, `manifest.json`).
    pub out_dir: PathBuf,
    /// Optional function selector (`name`, `index`, or `0xaddr`).
    pub function_selector: Option<String>,
    /// Number of functions processed per parallel batch.
    pub chunk_size: usize,
    /// Whether to write per-module `.pseudo.js` files when module mappings exist.
    pub write_modules: bool,
}

impl DecompileOptions {
    /// Creates default options for writing decompiled output into `out_dir`.
    pub fn new(out_dir: impl Into<PathBuf>) -> Self {
        Self {
            out_dir: out_dir.into(),
            function_selector: None,
            chunk_size: DEFAULT_CHUNK_SIZE,
            write_modules: true,
        }
    }
}

/// Summary report written to `manifest.json` and returned by [`decompile_executable`].
#[derive(Debug, Clone, Serialize)]
pub struct DecompileReport {
    /// Input executable path.
    pub executable: String,
    /// Output directory path.
    pub out_dir: String,
    /// Number of `BUNAOT01` images processed.
    pub image_count: usize,
    /// Total functions decompiled.
    pub total_functions: usize,
    /// Total 4-byte instructions across decompiled functions.
    pub total_instructions: u64,
    /// Instructions covered by `MatchedOp` spans (`Proven`).
    pub proven_instructions: u64,
    /// Proven instruction coverage percentage (`0.0..=100.0`).
    pub proven_coverage_pct: f64,
    /// Total inferred control/naming constructs.
    pub inferred_constructs: usize,
    /// Total uncovered non-scaffolding instructions emitted as `UnrecognizedAsm`.
    pub unrecognized_instructions: u64,
    /// Number of chunk pseudo-JS files written.
    pub chunks_written: usize,
    /// Number of module pseudo-JS files written.
    pub modules_written: usize,
    /// Functions per second throughput.
    pub functions_per_sec: f64,
    /// Elapsed wall time in milliseconds.
    pub elapsed_ms: u64,
    /// Selected single-function pseudo-JS previews when `--function` is used.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub selected_outputs: Vec<SelectedFunctionOutput>,
}

/// Output metadata for one function selected via `--function`.
#[derive(Debug, Clone, Serialize)]
pub struct SelectedFunctionOutput {
    /// Function catalog index.
    pub function_index: u32,
    /// Function name.
    pub function_name: String,
    /// Written `.pseudo.js` file path.
    pub pseudo_js_path: String,
    /// Rendered pseudo-JS text.
    pub pseudo_js: String,
}

/// Decompiles `exe` into `options.out_dir` using bounded-memory parallel chunks.
pub fn decompile_executable(
    exe: &Path,
    options: &DecompileOptions,
) -> Result<DecompileReport, LiftError> {
    let t0 = Instant::now();
    let mapped = MappedExecutable::open(exe)?;
    let label = exe.display().to_string();
    let inspect = inspect_bytes(&label, mapped.bytes())?;
    if inspect.images.is_empty() {
        return Err(LiftError::NoImages(label));
    }

    fs::create_dir_all(&options.out_dir)?;

    let rt_desc = inspect.runtime_description.as_ref();
    let chunk_size = options.chunk_size.max(1);

    let mut total_functions = 0usize;
    let mut total_instructions = 0u64;
    let mut proven_instructions = 0u64;
    let mut inferred_constructs = 0usize;
    let mut unrecognized_instructions = 0u64;
    let mut chunks_written = 0usize;
    let mut modules_seen: BTreeSet<u32> = BTreeSet::new();
    let mut selected_outputs = Vec::new();

    if let Some(selector) = options.function_selector.as_deref() {
        let mut matched_any = false;
        let facts_file = File::create(options.out_dir.join("facts.jsonl"))?;
        let mut facts_writer = BufWriter::with_capacity(64 * 1024, facts_file);

        for (img_idx, img_rep) in inspect.images.iter().enumerate() {
            let start = img_rep.file_offset as usize;
            let end = start + img_rep.size as usize;
            let image = AotImage::parse(&mapped.bytes()[start..end])?;
            let symbols = ImageSymbols::load(&image, rt_desc)?;
            let indices = match symbols.catalog().find_by_selector(selector) {
                Ok(idxs) => idxs,
                Err(bun_aot_symbols::SymbolsError::FunctionNotFound(_))
                    if inspect.images.len() > 1 =>
                {
                    continue;
                }
                Err(e) => return Err(LiftError::Symbols(e)),
            };
            matched_any = true;

            let engine = PatternEngine::new(&image, &symbols);
            let calls = symbols.call_resolver();
            let codes = SideTablePrefixCodes::parse(image.section_bytes(ImageSection::SideTables));
            let layouts = LayoutCatalog::new(&image);

            let lifted: Vec<LiftedFunction> = indices
                .par_iter()
                .filter_map(|&idx| {
                    let func = symbols.catalog().functions.get(idx as usize)?;
                    let match_rep = engine.match_function_index(idx).ok()?;
                    let cfg = build_function_cfg(&image, func, &match_rep, codes.as_ref()).ok()?;
                    Some(lift_function(
                        func,
                        &cfg,
                        &match_rep,
                        &calls,
                        symbols.constants(),
                        symbols.text(),
                        layouts,
                    ))
                })
                .collect();

            for lf in lifted {
                total_functions += 1;
                total_instructions += lf.facts.total_instructions;
                proven_instructions += lf.facts.proven_instructions;
                inferred_constructs += lf.facts.inferred_constructs;
                unrecognized_instructions += lf.facts.unrecognized_instructions;

                serde_json::to_writer(&mut facts_writer, &lf.facts)?;
                facts_writer.write_all(b"\n")?;

                let file_name = if inspect.images.len() > 1 {
                    format!("img{img_idx}_function_{}.pseudo.js", lf.function_index)
                } else {
                    format!("function_{}.pseudo.js", lf.function_index)
                };
                let out_path = options.out_dir.join(&file_name);
                let pseudo_js = format_function_pseudo_js(&lf);
                fs::write(&out_path, &pseudo_js)?;
                selected_outputs.push(SelectedFunctionOutput {
                    function_index: lf.function_index,
                    function_name: lf.function_name.clone(),
                    pseudo_js_path: out_path.display().to_string(),
                    pseudo_js,
                });
            }
        }
        facts_writer.flush()?;
        if !matched_any {
            return Err(LiftError::Symbols(
                bun_aot_symbols::SymbolsError::FunctionNotFound(selector.to_string()),
            ));
        }
    } else {
        let chunks_dir = options.out_dir.join("chunks");
        fs::create_dir_all(&chunks_dir)?;
        let modules_dir = options.out_dir.join("modules");
        if options.write_modules {
            fs::create_dir_all(&modules_dir)?;
        }

        let facts_file = File::create(options.out_dir.join("facts.jsonl"))?;
        let mut facts_writer = BufWriter::with_capacity(512 * 1024, facts_file);

        for img_rep in &inspect.images {
            let start = img_rep.file_offset as usize;
            let end = start + img_rep.size as usize;
            let image = AotImage::parse(&mapped.bytes()[start..end])?;
            let symbols = ImageSymbols::load(&image, rt_desc)?;
            let engine = PatternEngine::new(&image, &symbols);
            let calls = symbols.call_resolver();
            let codes = SideTablePrefixCodes::parse(image.section_bytes(ImageSection::SideTables));
            let layouts = LayoutCatalog::new(&image);
            let catalog_funcs = &symbols.catalog().functions;

            struct RenderedFunc {
                module_id: Option<u32>,
                total_instructions: u64,
                proven_instructions: u64,
                inferred_constructs: usize,
                unrecognized_instructions: u64,
                pseudo_js_bytes: Vec<u8>,
                facts_json_line: String,
            }

            let sub_batch_size = chunk_size.clamp(1, 256);

            for chunk in catalog_funcs.chunks(chunk_size) {
                let chunk_path = chunks_dir.join(format!("chunk_{chunks_written:04}.pseudo.js"));
                let chunk_file = File::create(&chunk_path)?;
                let mut chunk_writer = BufWriter::with_capacity(256 * 1024, chunk_file);

                for sub in chunk.chunks(sub_batch_size) {
                    let rendered_batch: Vec<RenderedFunc> = sub
                        .par_iter()
                        .filter_map(|func| {
                            let match_rep = engine.match_function_index(func.index).ok()?;
                            let cfg = build_function_cfg(&image, func, &match_rep, codes.as_ref())
                                .ok()?;
                            let lf = lift_function(
                                func,
                                &cfg,
                                &match_rep,
                                &calls,
                                symbols.constants(),
                                symbols.text(),
                                layouts,
                            );
                            let mut pseudo_js_bytes = Vec::with_capacity(512);
                            let _ = write_function_pseudo_js(&mut pseudo_js_bytes, &lf);
                            let facts_json_line = serde_json::to_string(&lf.facts).ok()?;
                            Some(RenderedFunc {
                                module_id: lf.module_id,
                                total_instructions: lf.facts.total_instructions,
                                proven_instructions: lf.facts.proven_instructions,
                                inferred_constructs: lf.facts.inferred_constructs,
                                unrecognized_instructions: lf.facts.unrecognized_instructions,
                                pseudo_js_bytes,
                                facts_json_line,
                            })
                        })
                        .collect();

                    let mut by_module: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
                    for (pos, rf) in rendered_batch.iter().enumerate() {
                        total_functions += 1;
                        total_instructions += rf.total_instructions;
                        proven_instructions += rf.proven_instructions;
                        inferred_constructs += rf.inferred_constructs;
                        unrecognized_instructions += rf.unrecognized_instructions;

                        chunk_writer.write_all(&rf.pseudo_js_bytes)?;
                        facts_writer.write_all(rf.facts_json_line.as_bytes())?;
                        facts_writer.write_all(b"\n")?;

                        if options.write_modules
                            && let Some(mod_id) = rf.module_id
                        {
                            by_module.entry(mod_id).or_default().push(pos);
                        }
                    }

                    if options.write_modules {
                        for (mod_id, positions) in by_module {
                            let mod_path = modules_dir.join(format!("mod_{mod_id:04}.pseudo.js"));
                            let is_new = modules_seen.insert(mod_id);
                            let file = OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(&mod_path)?;
                            let mut mod_writer = BufWriter::with_capacity(64 * 1024, file);
                            if is_new
                                && let Some(mod_info) =
                                    symbols.catalog().modules.get(mod_id as usize)
                                && let Some(path) = &mod_info.display_path
                            {
                                writeln!(mod_writer, "// Module [{mod_id}]: {path}")?;
                                writeln!(mod_writer)?;
                            }
                            for pos in positions {
                                mod_writer.write_all(&rendered_batch[pos].pseudo_js_bytes)?;
                            }
                            mod_writer.flush()?;
                        }
                    }
                }
                chunk_writer.flush()?;
                chunks_written += 1;
            }
        }
        facts_writer.flush()?;
    }

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let proven_coverage_pct = if total_instructions == 0 {
        0.0
    } else {
        (proven_instructions as f64) * 100.0 / (total_instructions as f64)
    };
    let functions_per_sec = if elapsed_ms == 0 {
        total_functions as f64
    } else {
        (total_functions as f64) * 1000.0 / (elapsed_ms as f64)
    };

    let report = DecompileReport {
        executable: label,
        out_dir: options.out_dir.display().to_string(),
        image_count: inspect.images.len(),
        total_functions,
        total_instructions,
        proven_instructions,
        proven_coverage_pct,
        inferred_constructs,
        unrecognized_instructions,
        chunks_written,
        modules_written: modules_seen.len(),
        functions_per_sec,
        elapsed_ms,
        selected_outputs,
    };

    let manifest_file = File::create(options.out_dir.join("manifest.json"))?;
    let mut manifest_writer = BufWriter::new(manifest_file);
    serde_json::to_writer_pretty(&mut manifest_writer, &report)?;
    manifest_writer.write_all(b"\n")?;
    manifest_writer.flush()?;

    Ok(report)
}
