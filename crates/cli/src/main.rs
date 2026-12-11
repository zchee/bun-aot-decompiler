//! CLI entrypoint (`bun-aot-decompile`) for inspecting format-5 Bun AOT executables and
//! generating shell completions.

use std::fs::File;
use std::io::{self, BufWriter, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use bun_aot_image::{
    InspectReport, MappedExecutable, StoredStringsSummary, inspect_bytes,
    write_all_stored_strings_jsonl,
};
use clap::{CommandFactory, Parser, Subcommand};
use clap_complete::Shell;
use indicatif::ProgressBar;

/// Command-line interface for `bun-aot-decompile`.
#[derive(Debug, Parser)]
#[command(
    name = "bun-aot-decompile",
    version,
    about = "Inspect and decode format-5 Bun AOT standalone executables"
)]
pub struct Cli {
    /// Subcommand to run.
    #[command(subcommand)]
    pub command: Command,
}

/// Top-level CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Inspect an executable's container, standalone graph, runtime description, and BUNAOT01 images.
    Inspect {
        /// Path to the Mach-O, ELF, or PE compiled Bun executable.
        exe: PathBuf,
        /// Emit the full inspection report as JSON on stdout.
        #[arg(long)]
        json: bool,
        /// Dump all stored strings and uncovered runs in AOTStoredStrings JSONL parity format.
        #[arg(long, value_name = "PATH")]
        emit_stored_strings_jsonl: Option<PathBuf>,
    },
    /// Generate shell completion scripts.
    Completions {
        /// Target shell (`zsh`, `bash`, `fish`, `powershell`, `elvish`).
        shell: Shell,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    run(cli)
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Inspect {
            exe,
            json,
            emit_stored_strings_jsonl,
        } => run_inspect(&exe, json, emit_stored_strings_jsonl.as_deref()),
        Command::Completions { shell } => {
            let mut cmd = Cli::command();
            clap_complete::generate(shell, &mut cmd, "bun-aot-decompile", &mut io::stdout());
            Ok(())
        }
    }
}

fn run_inspect(exe: &Path, json: bool, jsonl_path: Option<&Path>) -> Result<()> {
    let mapped = MappedExecutable::open(exe)
        .with_context(|| format!("failed to open and map {}", exe.display()))?;

    let strings_summary = if let Some(out_path) = jsonl_path {
        let spinner = ProgressBar::new_spinner();
        spinner.set_message(format!("Decoding stored strings from {}...", exe.display()));
        let out_file = File::create(out_path)
            .with_context(|| format!("failed to create {}", out_path.display()))?;
        let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
        let summary = write_all_stored_strings_jsonl(mapped.bytes(), &mut writer)
            .with_context(|| format!("failed to decode stored strings from {}", exe.display()))?;
        writer
            .flush()
            .with_context(|| format!("failed to flush {}", out_path.display()))?;
        spinner.finish_and_clear();
        Some(summary)
    } else {
        None
    };

    let label = exe.display().to_string();
    let report = inspect_bytes(&label, mapped.bytes())
        .with_context(|| format!("failed to inspect {}", exe.display()))?;

    if json {
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(&mut stdout, &report)?;
        writeln!(stdout)?;
    } else {
        let mut stdout = io::stdout().lock();
        print_human_report(&mut stdout, &report, strings_summary.as_ref(), jsonl_path)?;
    }

    Ok(())
}

fn print_human_report(
    out: &mut dyn io::Write,
    report: &InspectReport,
    strings_summary: Option<&StoredStringsSummary>,
    jsonl_path: Option<&std::path::Path>,
) -> io::Result<()> {
    writeln!(out, "Executable: {}", report.path)?;
    writeln!(
        out,
        "Container:  {:?} / {:?} ({} bytes)",
        report.format, report.architecture, report.file_size
    )?;
    if let (Some(off), Some(len)) = (report.payload_file_offset, report.payload_size) {
        writeln!(out, "Payload:    offset={off:#x} size={len}")?;
    }
    if let (Some(off), Some(len)) = (
        report.runtime_description_offset,
        report.runtime_description_size,
    ) {
        writeln!(out, "BunAOT RT:  offset={off:#x} size={len}")?;
    }
    if let Some(rt) = &report.runtime_description {
        if let Some(engine) = &rt.engine {
            writeln!(
                out,
                "Engine:     format={} arch={} platform={} form={} facts={}",
                engine.header.image_format_version,
                engine.header.architecture,
                engine.header.platform,
                engine.header.image_form,
                engine.header.number_of_facts
            )?;
        }
        if let Some(host) = &rt.host {
            writeln!(out, "Host Rev:   {}", host.revision)?;
        }
        if let Some(tb) = &rt.builtin_table {
            writeln!(
                out,
                "Builtins:   tokens={:#010x} table={:#010x} host={:#010x}",
                tb.hash_of_builtin_tokens, tb.hash_of_table, tb.hash_of_host_bindings
            )?;
        }
        if let Some(lo) = &rt.left_out {
            writeln!(
                out,
                "LeftOut:    foreign_calls={} code_from_strings={}",
                lo.has_foreign_calls, lo.has_code_from_strings
            )?;
        }
    }
    if let Some(graph) = &report.standalone_graph {
        writeln!(
            out,
            "Graph:      modules={} entry_point={} flags={:#010x} ({})",
            graph.module_count,
            graph.entry_point_id,
            graph.flags,
            graph.flag_names.join(", ")
        )?;
        if !graph.compile_exec_argv.is_empty() {
            writeln!(out, "ExecArgv:   {}", graph.compile_exec_argv)?;
        }
        if let Some(prog) = &graph.compiled_program {
            writeln!(
                out,
                "Compiled:   image=+{:#x} len={} entry_points={} flags={:#010x}",
                prog.image.offset, prog.image.length, prog.entry_point_count, prog.flags
            )?;
        }
    }

    writeln!(out, "Images:     {}", report.images.len())?;
    for (idx, img) in report.images.iter().enumerate() {
        writeln!(
            out,
            "  Image #{idx}: offset={:#x} size={} format={} form={:?} stamp={} id={}",
            img.file_offset, img.size, img.format_version, img.form, img.stamp, img.identity
        )?;
        writeln!(
            out,
            "    Code:     offset={:#x} size={} exec={} constants={} method_table={}",
            img.code_offset,
            img.code_size,
            img.executable_size,
            img.constant_pool_size,
            img.method_table_size
        )?;
        writeln!(
            out,
            "    Counts:   functions={} starts={} frames={} frame_map_words={} stubs={} stub_returns={}",
            img.counts.functions,
            img.function_starts_count,
            img.frames_count,
            img.frame_maps_words,
            img.stub_addresses_count,
            img.stub_return_sites_count
        )?;
        writeln!(
            out,
            "    Strings:  identifiers={} headers={} words={} coded={} placed_consts={}",
            img.numbers.end_of_identifiers,
            img.numbers.end_of_string_headers,
            img.numbers.number_of_string_words,
            img.numbers.number_of_coded_texts,
            img.numbers.number_of_placed_constants
        )?;
        writeln!(
            out,
            "    Tables:   magic={:#010x} total={} non_empty={} shapes={} closure_cells={}",
            img.program_tables.magic,
            img.program_tables.table_count,
            img.program_tables.non_empty_tables.len(),
            img.program_tables.number_of_shapes,
            img.program_tables.number_of_closure_cells
        )?;
    }

    if let (Some(summary), Some(path)) = (strings_summary, jsonl_path) {
        writeln!(
            out,
            "JSONL:      wrote {} strings ({} uncovered, {} non-zero) across {} images to {}",
            summary.string_count,
            summary.uncovered_count,
            summary.non_zero_uncovered_count,
            summary.image_count,
            path.display()
        )?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "cli_tests.rs"]
mod tests;
