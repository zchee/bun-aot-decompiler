# bun-aot-decompiler

`bun-aot-decompiler` is a Rust command-line tool for analyzing and decompiling executables produced with `bun build --compile --aot`. It parses format-5 `BUNAOT01` images embedded in Mach-O, ELF, and PE carriers, resolves function metadata, constant pools, strings, identifiers, stub targets, and runtime operations, and lifts AArch64 machine code into readable pseudo-JavaScript backed by emitter-level pattern tables.

## Installation and Usage

Build with Rust 1.100.1 (`rust-toolchain.toml`):

```zsh
cargo build --release -p bun-aot-cli
```

Subcommands:

```zsh
bun-aot-decompiler inspect <executable> [--json] [--emit-stored-strings-jsonl <path>]
bun-aot-decompiler disasm <executable> [--function <name|index|addr>] [--stats] [--json]
bun-aot-decompiler decompile <executable> --out <dir> [--function <name|index|addr>] [--eval-source <path>] [--json]
bun-aot-decompiler completions <shell>
```

Shell completions:

```zsh
# zsh
eval "$(bun-aot-decompiler completions zsh)"

# bash
eval "$(bun-aot-decompiler completions bash)"

# fish
bun-aot-decompiler completions fish | source
```

## Scope and Layout

- `crates/image` — Memory-mapped Mach-O, ELF, and PE container extraction, standalone graph parsing, format-5 `ImageHeader` (27 sections), `ProgramTables` (`CYPD`, 103 tables), `BUNAOT*` runtime descriptions, and full `ImageText` / `CodedTexts` string decoding.
- `crates/symbols` — Parallel `FunctionCatalog` construction, constant-pool and immediate `JSValue`/string/identifier/site-distance resolution, `BUNAOTRT` runtime entries, `StubFamily` / host builtin resolution, and `yaxpeax-arm` AArch64 disassembly (`disasm`).
- `crates/patterns` — Emitter-backed AArch64 machine-code pattern table keyed by WebKit AOT `IrOpKind`, plus held-out corpus evaluation (`bun-aot-patterns`).
- `crates/lift` — Structured per-function CFG and value/property/call IR recovery with explicit `proven` vs `inferred` vs verbatim `UnrecognizedAsm` emission (`decompile`).
- `crates/cli` — `bun-aot-decompiler` binary entrypoint (`clap` derive + `clap_complete`).
- `corpus/` — Reference corpus programs (`train` and `held_out` suites plus upstream `test/aot` fixtures) and manifest builder.
- `docs/provenance.md` — Pinned upstream commits (`oven-sh/WebKit` and `oven-sh/bun`), local reference compiler build commands, format-5 binary layout specifications, wall-clock timings, and ground-truth evaluation measurements.
- `out/` (gitignored) — Local upstream checkouts, compiled ground-truth samples, and verification outputs.

## Performance and Scaling

Input binaries are memory-mapped read-only via `memmap2` without copying full images or sections. Per-function decoding, pattern matching, CFG lifting, and pseudo-JavaScript formatting run lock-free across `rayon` workers with bounded-batch streaming `BufWriter` chunk flushes, yielding `O(F * log F + S)` one-time table initialization and `O(F * I_bar)` total lifting work (`O(F * I_bar / P)` wall time across `P` cores) with `O(F_meta + P * I_max)` bounded peak RSS.

## Constraints

This repository is strictly for static analysis research and compiler tooling development. Compiled artifacts and decompiled outputs remain outside version control under `out/`.
