#!/usr/bin/env python3
"""Compile the ground-truth corpus and capture testaot IR/range/emit artifacts."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUN_BIN = ROOT / "out" / "vendor" / "bun" / "build" / "release-local" / "bun"
TESTAOT_BIN = ROOT / "out" / "vendor" / "bun" / "build" / "release-local" / "testaot"
UPSTREAM_AOT_ROOT = ROOT / "out" / "vendor" / "bun" / "test" / "aot"
OUT_CORPUS = ROOT / "out" / "corpus"

UPSTREAM_TRAIN = [
    UPSTREAM_AOT_ROOT / "audit-and-executable" / "cast-whose-result-is-not-used.ts",
    UPSTREAM_AOT_ROOT / "audit-and-executable" / "object-entering-a-record-typed-parameter.ts",
    UPSTREAM_AOT_ROOT / "builtins" / "differential" / "rejected-argument-fields-nobody-reads.ts",
]

UPSTREAM_HELD_OUT = [
    UPSTREAM_AOT_ROOT / "audit-and-executable" / "primitive-cast-to-a-record-type.ts",
    UPSTREAM_AOT_ROOT / "audit-and-executable" / "results-of-calls-in-tail-position.ts",
    UPSTREAM_AOT_ROOT / "fixtures" / "objects-with-a-field-left-empty.ts",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_capture(cmd: list[str], out_path: Path | None = None) -> tuple[int, float, str]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - t0
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(proc.stdout)
        if proc.stderr:
            out_path.with_suffix(out_path.suffix + ".err").write_text(proc.stderr)
    return proc.returncode, elapsed, proc.stderr


def compile_and_capture(split: str, name: str, entry: Path) -> dict[str, object]:
    out_dir = OUT_CORPUS / split / name
    out_dir.mkdir(parents=True, exist_ok=True)
    exe_path = out_dir / f"{name}-aot"
    ir_path = out_dir / f"{name}.ir"

    start_ts = utc_now()
    rc_build, build_sec, build_err = run_capture(
        [
            str(BUN_BIN),
            "build",
            "--compile",
            "--aot",
            str(entry),
            "--outfile",
            str(exe_path),
            f"--aot-out={ir_path}",
        ]
    )
    if rc_build != 0:
        raise RuntimeError(f"bun build failed for {entry}: {build_err}")

    rc_units, _, units_err = run_capture(
        [str(TESTAOT_BIN), "units-with-code", str(ir_path)],
        out_dir / "units.txt",
    )
    if rc_units != 0:
        raise RuntimeError(f"testaot units-with-code failed for {ir_path}: {units_err}")

    rc_ranges, ranges_sec, ranges_err = run_capture(
        [str(TESTAOT_BIN), "ranges", str(ir_path), "report=Flow"],
        out_dir / "ranges.txt",
    )
    if rc_ranges != 0:
        raise RuntimeError(f"testaot ranges failed for {ir_path}: {ranges_err}")

    rc_emit, emit_sec, emit_err = run_capture(
        [str(TESTAOT_BIN), "emit", str(ir_path)],
        out_dir / "emit.txt",
    )
    if rc_emit != 0:
        raise RuntimeError(f"testaot emit failed for {ir_path}: {emit_err}")

    rc_alloc, _, alloc_err = run_capture(
        [str(TESTAOT_BIN), "allocate", str(ir_path)],
        out_dir / "allocate.txt",
    )
    if rc_alloc != 0:
        raise RuntimeError(f"testaot allocate failed for {ir_path}: {alloc_err}")

    rc_bytes, _, bytes_err = run_capture(
        [str(TESTAOT_BIN), "bytes", str(ir_path)],
        out_dir / "bytes.txt",
    )
    if rc_bytes != 0:
        raise RuntimeError(f"testaot bytes failed for {ir_path}: {bytes_err}")

    end_ts = utc_now()
    return {
        "split": split,
        "name": name,
        "entry": str(entry.relative_to(ROOT)),
        "exe": str(exe_path.relative_to(ROOT)),
        "ir": str(ir_path.relative_to(ROOT)),
        "start_utc": start_ts,
        "end_utc": end_ts,
        "build_sec": round(build_sec, 3),
        "ranges_sec": round(ranges_sec, 3),
        "emit_sec": round(emit_sec, 3),
    }


def main() -> None:
    if not BUN_BIN.exists():
        raise SystemExit(f"missing bun binary: {BUN_BIN}")
    if not TESTAOT_BIN.exists():
        raise SystemExit(f"missing testaot binary: {TESTAOT_BIN}")

    overall_start = utc_now()
    t0 = time.monotonic()
    manifest: list[dict[str, object]] = []

    for p in sorted((ROOT / "corpus" / "train").glob("*.mjs")):
        manifest.append(compile_and_capture("train", p.stem, p))

    for p in sorted((ROOT / "corpus" / "held_out").glob("*.mjs")):
        manifest.append(compile_and_capture("held_out", p.stem, p))

    for split, paths in [("upstream_train", UPSTREAM_TRAIN), ("upstream_held_out", UPSTREAM_HELD_OUT)]:
        src_copy_dir = OUT_CORPUS / split / "_sources"
        src_copy_dir.mkdir(parents=True, exist_ok=True)
        for src in paths:
            if not src.exists():
                raise SystemExit(f"missing upstream test file: {src}")
            dst = src_copy_dir / src.name
            shutil.copy2(src, dst)
            manifest.append(compile_and_capture(split, src.stem, dst))

    overall_end = utc_now()
    total_sec = round(time.monotonic() - t0, 3)
    summary = {
        "start_utc": overall_start,
        "end_utc": overall_end,
        "total_wall_sec": total_sec,
        "programs": manifest,
    }
    (OUT_CORPUS / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"START={overall_start} END={overall_end} WALL_SEC={total_sec} PROGRAMS={len(manifest)}")


if __name__ == "__main__":
    main()
