# bun-aot-decompiler

`bun-aot-decompile` is a Rust command-line tool for analyzing and decompiling executables produced with `bun build --compile --aot`. It parses format-5 `BUNAOT01` images embedded in Mach-O, ELF, and PE carriers, resolves function metadata, constant pools, strings, identifiers, stub targets, and runtime operations, and lifts AArch64 machine code into readable pseudo-JavaScript backed by emitter-level pattern tables.

## Scope and Layout

- `docs/provenance.md` — Pinned upstream commits (`oven-sh/WebKit` and `oven-sh/bun`), local reference compiler build commands, wall-clock timings, and format-5 string verification measurements.
- `out/` (gitignored) — Local upstream checkouts, compiled ground-truth samples, and JSONL verification outputs.

## Constraints

This repository is strictly for static analysis research and compiler tooling development. Compiled artifacts and decompiled outputs remain outside version control under `out/`.
