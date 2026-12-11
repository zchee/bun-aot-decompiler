# bun-aot-decompiler

`bun-aot-decompile` is a Rust command-line tool for analyzing and decompiling executables produced with `bun build --compile --aot`. It parses format-5 `BUNAOT01` images embedded in Mach-O, ELF, and PE carriers, resolves function metadata, constant pools, strings, identifiers, stub targets, and runtime operations, and lifts AArch64 machine code into readable pseudo-JavaScript backed by emitter-level pattern tables.

## Installation and Usage

Build with Rust 1.100.1 (`rust-toolchain.toml`):

```zsh
cargo build --release -p bun-aot-cli
```

Subcommands:

```zsh
bun-aot-decompile inspect <executable> [--json] [--emit-stored-strings-jsonl <path>]
bun-aot-decompile completions <shell>
```

Shell completions:

```zsh
# zsh
eval "$(bun-aot-decompile completions zsh)"

# bash
eval "$(bun-aot-decompile completions bash)"

# fish
bun-aot-decompile completions fish | source
```

## Scope and Layout

- `crates/image` — Memory-mapped Mach-O, ELF, and PE container extraction, standalone graph parsing, format-5 `ImageHeader` (27 sections), `ProgramTables` (`CYPD`, 103 tables), `BUNAOT*` runtime descriptions, and full `ImageText` / `CodedTexts` string decoding.
- `crates/cli` — `bun-aot-decompile` binary entrypoint (`clap` derive + `clap_complete`).
- `docs/provenance.md` — Pinned upstream commits (`oven-sh/WebKit` and `oven-sh/bun`), local reference compiler build commands, format-5 binary layout specifications, wall-clock timings, and format-5 verification measurements.
- `out/` (gitignored) — Local upstream checkouts, compiled ground-truth samples, and verification outputs.

## Constraints

This repository is strictly for static analysis research and compiler tooling development. Compiled artifacts and decompiled outputs remain outside version control under `out/`.
