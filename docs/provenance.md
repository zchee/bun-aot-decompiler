# Reference Compiler Provenance and Format-5 Verification

Every claim below is labeled as `[read in source: <repo>@<commit> <path>:<line>]`, `[measured on binary: <command>]`, or `[inferred: <rationale>]`. All timestamps and wall-clock durations were captured in UTC via `date -u` in the same command invocation.

## Host Environment

Measured on the local build machine before compiling:

- OS / Kernel: Darwin 27.3.0 (`macOS 27.3`, `BuildVersion 26C5056a`, `RELEASE_ARM64_T6031`) `[measured on binary: uname -a && sw_vers]`
- CPU / Memory: 16 cores, 128 GiB RAM (`hw.ncpu=16`, `hw.memsize=137438953472`) `[measured on binary: sysctl -n hw.ncpu hw.memsize]`
- Compilers & Build Tools:
  - Homebrew Clang `23.1.7` (`arm64-apple-darwin27.3.0`) `[measured on binary: /opt/homebrew/opt/llvm@23/bin/clang --version]`
  - Xcode `27.3` (`Build version 27C5035i`), SDK `/Applications/Xcode-beta.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk` `[measured on binary: xcodebuild -version && xcrun --show-sdk-path]`
  - Bun `1.4.5+826ef2a6f` (`/opt/local/var/bun/bin/bun`) `[measured on binary: /opt/local/var/bun/bin/bun --revision]`
  - CMake `4.5.1` `[measured on binary: /opt/homebrew/bin/cmake --version]`
  - Rust: Bun build uses its pinned `rust-toolchain.toml` channel `nightly-2026-11-14` `[read in source: oven-sh/bun@7b6f749949 rust-toolchain.toml:2]`; host default `rustc 1.102.0-nightly (3839a756d 2026-12-08)` and `stable` `rustc 1.100.1 (20ddd0171 2026-11-25)` `[measured on binary: rustc --version && rustc +stable -Vv]`

## Pinned Upstream Sources

### `oven-sh/WebKit`

- Clone URL: `https://github.com/oven-sh/WebKit.git` (full history, `git rev-parse --is-shallow-repository` returned `false`) `[measured on binary: git -C out/vendor/WebKit rev-parse --is-shallow-repository]`
- Clone command & timing:
  ```zsh
  start_ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ"); start_ep=$(date +%s)
  git clone https://github.com/oven-sh/WebKit.git /Users/zchee/src/github.com/zchee/bun-aot-decompiler/out/vendor/WebKit
  rc=$?; end_ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ"); end_ep=$(date +%s)
  printf "START=%s END=%s WALL_SECONDS=%d EXIT=%d\n" "$start_ts" "$end_ts" "$((end_ep - start_ep))" "$rc"
  ```
  - `START=2026-12-11T00:13:03Z` `END=2026-12-11T00:35:13Z` `WALL_SECONDS=1330` `EXIT=0`
- Checked-out commit (`acc4eda23f9e8ce51e633a33bf63168c8c9027a8^`):
  - SHA: `dc3a5b4749b39ac2fce71e122719c504b017550e` (identical to `WEBKIT_VERSION` in the pinned Bun commit below)
  - Date: `2026-12-07T21:40:09+09:00`
  - Merge PR: `oven-sh/WebKit#1133` (allocation-sinking merges)
- Format-5 version boundaries verified in history:
  - Format 4 -> 5: `c495a7e0e4e6ebc599b6022541ba57537be345a3` (`2026-11-13T18:36:30-08:00`, `AOT: the text of functions stored as it is, super reads of namespaces, generators that a loop closes (#1047)`) `[read in source: oven-sh/WebKit@c495a7e0e4 Source/JavaScriptCore/aot/image/AOTImageFormat.h:41]`
  - Format 5 at pinned checkout: `imageFormatVersion == 5`, `sizeof(ImageHeader) == 576`, `sizeof(ProgramTables) == 892`, `numberOfSections == 27`, `numberOfProgramTables == 103` `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/image/AOTImageFormat.h:41,122-156,215-247; Source/JavaScriptCore/aot/image/AOTStoredStrings.cpp:261; Source/JavaScriptCore/aot/object/AOTProgramTables.h:154-193]`
  - Format 5 -> 6: `acc4eda23f9e8ce51e633a33bf63168c8c9027a8` (`2026-12-07T17:06:46-08:00`, `AOT: fixes for executables compiled from typed source (#1135)`), which added a 28th section (`ImageSection::InlinedStrings`), increased `sizeof(ImageHeader)` from `576` to `584`, and raised `imageFormatVersion` to `6` `[read in source: oven-sh/WebKit@acc4eda23f Source/JavaScriptCore/aot/image/AOTImageFormat.h:41,150,157,248]`

### `oven-sh/bun`

- Clone source: local full-history clone (`git rev-parse --is-shallow-repository` returned `false`) `[measured on binary: git -C out/vendor/bun rev-parse --is-shallow-repository]`
- Clone & checkout timing:
  - `CLONE_START=2026-12-11T00:13:02Z` `CLONE_END=2026-12-11T00:13:12Z` `WALL_SECONDS=10` `EXIT=0`
- Checked-out commit (latest commit strictly before `2026-12-08T00:00:00Z` pinning a format-5 WebKit commit):
  - SHA: `7b6f749949c66f0f94263f9987eefb2a784a7859`
  - Date: `2026-12-07T23:24:58Z` (`2026-12-07T15:24:58-08:00`)
  - Subject: `Bun.Archive: zip follow-ups, drop checks that are not atomic (#50142)`
  - Pinned WebKit: `export const WEBKIT_VERSION = "dc3a5b4749b39ac2fce71e122719c504b017550e";` `[read in source: oven-sh/bun@7b6f749949 scripts/build/deps/webkit.ts:9]`
  - Boundary note: `e46ecd67eb1ec9a85a82aeaee9612f365afcad67` (`2026-12-08T05:53:14Z`, `#49934`) bumped `WEBKIT_VERSION` directly from `dc3a5b4749b39ac2fce71e122719c504b017550e` to `acc4eda23f9e8ce51e633a33bf63168c8c9027a8` (format 6). Commits between `7b6f749949` and `e46ecd67eb` landed after `2026-12-08T00:00:00Z`, ending at `408c1ad5bd58c4841623d33bbffe136686fc6846` (`2026-12-08T04:59:10Z`).
- Dependency install:
  - Command: `bun install` in `out/vendor/bun`
  - `START=2026-12-11T00:13:17Z` `END=2026-12-11T00:13:18Z` `WALL_SECONDS=1` `EXIT=0`

## Reference Compiler Builds

### Build Environment Adjustment

The initial `testaot` build attempt (`START=2026-12-11T00:37:09Z END=2026-12-11T00:37:30Z WALL_SECONDS=21 EXIT=134`) aborted because `/opt/homebrew/bin/ccache` failed dynamic loading (`dyld: Library not loaded: /opt/homebrew/opt/hiredis/lib/libhiredis.1.4.0.dylib`). Also `CI=1` was unset (`env -u CI`) so `scripts/build.ts` would not enter Buildkite CI mode `[read in source: oven-sh/bun@7b6f749949 scripts/build.ts:117]`.

To keep all other Homebrew tools while avoiding the broken `ccache` binary, a scratch directory containing symlinks to `/opt/homebrew/bin/*` excluding `ccache` replaced `/opt/homebrew/bin` in `PATH` (`CLEAN_PATH`).

### `testaot` Build

- Command:
  ```zsh
  env -u CI PATH="$CLEAN_PATH" BUN_WEBKIT_PATH=/Users/zchee/src/github.com/zchee/bun-aot-decompiler/out/vendor/WebKit \
    bun run build:local --target=testaot
  ```
- Timing: `START=2026-12-11T00:38:14Z` `END=2026-12-11T00:41:28Z` `WALL_SECONDS=194` `EXIT=0`
- Output: `out/vendor/bun/build/debug-local/testaot`
- Verification (`out/vendor/bun/build/debug-local/testaot list image-format`): reported `1152` runtime facts including `imageFormatVersion == 5` (via `BUNAOTRT`), `fact 27 the number of sections of an image`, `fact 576 sizeof(ImageHeader)`, `fact 892 sizeof(ProgramTables)`, `fact 16384 imagePageSize`, and all 27 section names (`Functions` through `SlotHandlers`) `[measured on binary: out/vendor/bun/build/debug-local/testaot list image-format]`.

### `bun-debug` Build

- Command (reusing `build/debug-local` WebKit objects):
  ```zsh
  env -u CI PATH="$CLEAN_PATH" BUN_WEBKIT_PATH=/Users/zchee/src/github.com/zchee/bun-aot-decompiler/out/vendor/WebKit \
    bun run build:local
  ```
- Timing: `START=2026-12-11T00:41:33Z` `END=2026-12-11T00:43:56Z` `WALL_SECONDS=143` `EXIT=0`
- Output: `out/vendor/bun/build/debug-local/bun-debug`
- Revision check: `1.4.6-debug+7b6f74994` `[measured on binary: out/vendor/bun/build/debug-local/bun-debug --revision]`

### `release-local` Reference Builds (`checks = 0`)

- `testaot` build (`env -u CI PATH="$CLEAN_PATH" BUN_WEBKIT_PATH=.../out/vendor/WebKit bun run build:release:local --target=testaot`):
  - `START=2026-12-11T01:05:17Z` `END=2026-12-11T01:09:46Z` `WALL_SECONDS=269` `EXIT=0`
  - Output: `out/vendor/bun/build/release-local/testaot`
- `bun` build (`env -u CI PATH="$CLEAN_PATH" BUN_WEBKIT_PATH=.../out/vendor/WebKit bun run build:release:local`):
  - `START=2026-12-11T01:09:54Z` `END=2026-12-11T01:14:39Z` `WALL_SECONDS=285` `EXIT=0`
  - Output: `out/vendor/bun/build/release-local/bun` (`1.4.6-canary.1+7b6f74994`)
- Release sample (`out/vendor/bun/build/release-local/bun build --compile --aot out/gate/sample.js --outfile out/gate/sample-aot-release --aot-out=out/gate/sample.ir`): `START=2026-12-11T01:14:51Z END=2026-12-11T01:14:51Z WALL_SECONDS=0 EXIT=0` (`standard:world:126`, `BUNAOT01` @ `143130624`, `formatVersion = 5`, `6,541` JSONL stored-string lines).

## Format-5 Binary Layout Specifications

- **`ImageHeader` sections**: At `dc3a5b47`, `FOR_EACH_AOT_IMAGE_SECTION` defines **27** `SectionRange` entries (`0..26`, `ProgramTables = 22`, `SlotHandlers = 26`) spanning header bytes `+112..+328`. Offset `+328` begins `ImageCounts counts` (`uint32_t functions`, `uint32_t maxRegExpOutputSize`), not a 28th section `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/image/AOTImageFormat.h:122-173,230,247]`. The 28th section (`ImageSection::InlinedStrings`) was introduced in format 6 (`acc4eda2`), growing `ImageHeader` from `576` to `584` bytes `[read in source: oven-sh/WebKit@acc4eda23f Source/JavaScriptCore/aot/image/AOTImageFormat.h:150,157,248]`.
- **`RecordedOptions` (`+80`, 16 bytes)**: `admittedCode` is a single `uint8_t` at `+92`, and `imageForm` (`0 = Absolute`, `1 = PositionIndependent`) is a single `uint8_t` at `+93` `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/support/AOTCompileOptions.h:71-81]`.
- **`BUNAOTTB` & `BUNAOTRT` (`__TEXT,__bun_aot`)**:
  - `BUNAOTTB` (24 bytes: `magic`, `size`, `hashOfBuiltinTokens`, `hashOfTable`, `hashOfHostBindings`) measures `0x713a592c / 0xde8d02ff / 0x405578ee` on `sample-aot` (`debug-local`) and `0x713a592c / 0xde8d02ff / 0x559a5da6` on `sample-aot-release` (`release-local`) `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/image/AOTRuntimeDescription.h:40-49]`, `[measured on binary: bun-aot-decompiler inspect out/gate/sample-aot{,-release} --json]`.
  - `BUNAOTRT` (4,640 bytes: 32-byte header + `1,152 * uint32_t` facts) matches across `1,102` of `1,152` facts between `debug-local` (`checks = 3`) and `release-local` (`checks = 0`), with the `50` differing facts being C++ struct offsets shifted under `ASSERT_ENABLED=1` and AddressSanitizer `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/image/AOTRuntimeDescription.h:20-38]`, `[measured on binary: bun-aot-decompiler inspect out/gate/sample-aot{,-release} --json]`.
- **Site-cache `x9` distance & host built-in indirection**:
  - Property site stubs (`ReadAtSite*`, `PutById*`, `CallMethodAtSite`) receive `x9 = offsetOfIndicesOfSiteAnswers + 2 * site_index` (`uint16_t` stride), from which `ConstantResolver::resolve_site_distance` subtracts `InstanceLayout::image_names_of_sites_by_distance` before dividing by 2 `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/runtime/AOTInstanceLayout.h:104-105; Source/JavaScriptCore/aot/stubs/AOTStubsPropertySiteCaches.cpp:786-808]`.
  - Host built-ins load via `Instance::builtins.hostValues` indexing `ProgramTableIndex::builtinCells` (`(kind << 24) | builtin_id`) `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/runtime/AOTInstanceLayout.h]`.

## Ground-Truth Compilation and Format-5 Verification

### Sample Ground-Truth Executable (`out/gate/sample-aot`)

- Source (`out/gate/sample.js`):
  ```js
  function greet(who, count) {
    const mode = process.env.BUN_AOT_SAMPLE_MODE ?? "standard";
    return `${mode}:${who}:${count * 42}`;
  }
  console.log(greet("world", 3));
  ```
- Compile command:
  ```zsh
  out/vendor/bun/build/debug-local/bun-debug build --compile --aot \
    out/gate/sample.js --outfile out/gate/sample-aot
  ```
  - `START=2026-12-11T00:44:12Z` `END=2026-12-11T00:44:20Z` `WALL_SECONDS=8` `EXIT=0`
- Runtime verification:
  - `out/gate/sample-aot` -> `standard:world:126`
  - `BUN_AOT_SAMPLE_MODE=custom out/gate/sample-aot` -> `custom:world:126`
- Header check (`BUNAOT01`):
  - Two `BUNAOT01` byte occurrences in `sample-aot`: `[767665536, 970424320]`; the first is inside the binary's own code and fails header validation, while `970424320` validates in both `test/aot/cli/compiled-image.ts` (`findImage = 970424320`) and direct struct inspection (`size=507904`, `codeOffset=262144`, `executableSize=245760`, `formatVersion=5`, `omitsFunctionSource=0`, `admittedCode=0`, `imageForm=1`, `flags=0x8000180000001040`) `[measured on binary: python3 / bun-debug test/aot/cli/compiled-image.ts]`.
- `--aot-stored-strings-json` parity on `sample-aot`:
  - `START=2026-12-11T00:44:21Z` `END=2026-12-11T00:44:22Z` `WALL_SECONDS=1` `EXIT=0`
  - Decoded `6,521` string records (`6,516` in `Text`, `1` in `coded text`, `4` in `quoted text`), including `"BUN_AOT_SAMPLE_MODE"`, `"standard"`, and `"process.env.BUN_AOT_SAMPLE_MODE"`. `15` zero-byte uncovered runs in `Text` (`isZero: true`, confirming `VerdictOnStoredStrings::NothingLiesBesideStrings`) and `1` non-zero uncovered prefix-code metadata run in `coded text` (`length=1125`) `[read in source: oven-sh/WebKit@dc3a5b4749 Source/JavaScriptCore/aot/image/AOTStoredStrings.cpp:255-258,296,344; AOTCodedTexts.h:20-55]`.
  - `bun-aot-decompiler inspect out/gate/sample-aot --emit-stored-strings-jsonl` matches `--aot-stored-strings-json` 100% verbatim across all records.

## Corpus Compilation and Pattern Matcher Verification

- Ground-truth corpus (`18` programs across `train`, `held_out`, `upstream_train`, and `upstream_held_out`) built into `out/corpus/` with `out/vendor/bun/build/release-local/{bun,testaot}` via `corpus/build_corpus.py` (`START=2026-12-11T16:42:52Z END=2026-12-11T16:43:02Z WALL_SEC=10.841`), retaining `.mjs`/`.ts` source, `--aot-out` IR, `testaot units-with-code`, `testaot ranges report=Flow`, `testaot emit`, `testaot allocate`, `testaot bytes`, and compiled `*-aot` executables together.
- Held-out evaluation (`EVAL_START=2026-12-11T16:43:43Z EVAL_END=2026-12-11T16:43:43Z EXIT=0`) `[measured on binary: bun-aot-patterns eval out/corpus --split held_out]`:
  - Matched `516 / 516` units (`725` emit units checked) across 8 held-out programs.
  - Aggregate Core semantic ops: **Recall `63.40%`**, **Precision `46.83%`** (all mapped ops: **Recall `65.30%`**, **Precision `46.43%`**).
  - Selected per-`IrOpKind` rates against `testaot` ground truth: `Construct` `100.00%` R / `62.07%` P, `NewDictionary` `100.00%` R / `100.00%` P, `ElemDelete` `100.00%` R / `100.00%` P, `GlobalSet` `100.00%` R / `97.92%` P, `NewArray` `99.54%` R / `49.32%` P, `Builtin` `99.01%` R / `50.25%` P, `NewClass` `95.24%` R / `100.00%` P, `Await` `94.44%` R / `73.91%` P, `String` `89.61%` R / `60.21%` P, `NewClosure` `86.92%` R / `58.85%` P, `Return` `84.61%` R / `95.32%` P, `NewObject` `82.59%` R / `68.27%` P, `GlobalGet` `80.97%` R / `85.33%` P, `ElemGet` `78.77%` R / `44.85%` P, `PropGet` `75.83%` R / `56.14%` P, `Strcat` `75.67%` R / `52.30%` P, `Call` `74.53%` R / `48.20%` P.

## Lifter and Pseudo-JavaScript Verification

- Held-out source evaluation (`2026-12-11T16:43:43Z`, `598` functions, `42,384 / 90,007` proven instructions = **`47.09%`** aggregate instruction coverage) `[measured on binary: bun-aot-decompiler decompile --eval-source ...]`:
  - `held_out/01_ledger_calc`: `6` program fns, `42.06%` proven insns (`225/535`), Strings `2/4` (`50.0%`/`100.0%`), Numbers `13/18`, Calls `2/8` (`25.0%`/`40.0%`), PropR `2/5` (`40.0%`/`100.0%`), PropW `2/2` (`100.0%`/`100.0%`).
  - `held_out/02_cache_router`: `544` fns (`6` program fns), `47.12%` proven insns (`40,684/86,339`), Strings `12/12` (`100.0%`/`100.0%`), Numbers `4/7`, Calls `3/10` (`30.0%`/`75.0%`), PropR `1/8` (`12.5%`/`100.0%`), PropW `9/11` (`81.8%`/`69.2%`).
  - `held_out/03_pipeline_builder`: `21` fns (`20` program fns), `53.95%` proven insns (`321/595`), Strings `5/7` (`71.4%`/`100.0%`), Numbers `5/6`, Calls `5/10` (`50.0%`/`71.4%`), PropR `1/11` (`9.1%`/`100.0%`), PropW `2/4` (`50.0%`/`50.0%`).
  - `held_out/04_parser_formatter`: `10` fns (`6` program fns), `43.02%` proven insns (`465/1,081`), Strings `10/18` (`55.6%`/`83.3%`), Numbers `6/6`, Calls `3/14` (`21.4%`/`75.0%`), PropR `0/12`, PropW `2/2` (`100.0%`/`50.0%`).
  - `held_out/05_async_stream`: `17` fns (`8` program fns), `47.29%` proven insns (`689/1,457`), Strings `4/4` (`100.0%`/`100.0%`), Numbers `4/4`, Calls `3/10` (`30.0%`/`60.0%`), PropR `2/7` (`28.6%`/`25.0%`), PropW `2/2` (`100.0%`/`66.7%`).
  - Aggregate across all 5 programs: Strings `33/45` (**`73.33%` R / `94.29%` P**), Numbers `32/41` (**`78.05%` R / `51.61%` P**), Constants `65/86` (**`75.58%` R / `67.01%` P**), Call edges `16/52` (**`30.77%` R / `64.00%` P**), Prop reads `6/43` (**`13.95%` R / `50.00%` P**), Prop writes `17/21` (**`80.95%` R / `65.38%` P**), Total props `23/64` (**`35.94%` R / `60.53%` P**).
- Scaling characteristics:
  - Asymptotic cost for `F` functions, `I = sum I_f` instructions, `S` shared-table bytes, and `P` Rayon cores: `O(F * log F + S)` one-time symbol/stub setup plus strictly local `O(I_f)` per-function CFG/IR lifting and 256-function streaming chunk writes -> **`O(F * I_bar)` total work**, **`O(F * I_bar / P)` wall time**, and **`O(F_meta + P * I_max)` peak RSS**.
