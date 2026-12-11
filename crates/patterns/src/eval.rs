//! Ground-truth evaluation of [`crate::matcher`] against `testaot ranges` and `testaot emit`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use bun_aot_image::{AotImage, MappedExecutable, inspect_bytes};
use bun_aot_symbols::{CatalogFunction, ImageSymbols};
use serde::Serialize;

use crate::error::PatternError;
use crate::ir_ops::IrOpKind;
use crate::matcher::PatternEngine;

/// Unit byte size parsed from `testaot units`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestaotUnitSize {
    /// Raw unit name (`f0:Body`, `f84:CoroutineBody`, etc.).
    pub unit_key: String,
    /// Numeric function ID (`0`, `84`, ...).
    pub function_id: u32,
    /// Role suffix (`Body`, `CoroutineBody`, `GenericCallEntry`).
    pub role: String,
    /// Code size in bytes reported by `testaot`.
    pub byte_size: u32,
}

/// One deduplicated ground-truth operation parsed from `testaot ranges report=Flow`.
#[derive(Debug, Clone)]
pub struct GroundTruthOp {
    /// Mapped semantic IR kind (`None` when scaffolding/backend-only).
    pub kind: Option<IrOpKind>,
    /// Raw WebKit IR opcode string from `ranges.txt`.
    pub raw_op: String,
    /// Optional IR value identifier (`v12`), used to deduplicate folded slow paths.
    pub value_id: Option<u32>,
    /// Merged `[start, end)` byte intervals within the unit.
    pub byte_ranges: Vec<(u32, u32)>,
}

/// All parsed ranges for a single compiled unit in `ranges.txt`.
#[derive(Debug, Clone)]
pub struct UnitGroundTruth {
    /// Unit key (`f12:Body`).
    pub unit_key: String,
    /// Numeric function ID.
    pub function_id: u32,
    /// Role suffix (`Body`, `CoroutineBody`, etc.).
    pub role: String,
    /// Deduplicated ground-truth operations in order of first appearance.
    pub ops: Vec<GroundTruthOp>,
}

/// Parsed summary for one unit in `testaot emit`.
#[derive(Debug, Clone)]
pub struct EmitUnitSummary {
    /// Unit key (`f12:Body`).
    pub unit_key: String,
    /// Number of B3 basic blocks (`#N:`).
    pub block_count: usize,
    /// Count of B3 instructions carrying `origin = N`.
    pub origin_op_count: usize,
    /// Distinct non-zero IR origin indices observed in `emit.txt`.
    pub distinct_origins: usize,
}

/// Evaluation metrics for one [`IrOpKind`].
#[derive(Debug, Clone, Serialize)]
pub struct OpKindMetrics {
    /// Canonical [`IrOpKind`] name.
    pub kind: &'static str,
    /// Whether this op carries primary JS semantics.
    pub is_core_semantic: bool,
    /// Ground-truth count in matched units.
    pub ground_truth: usize,
    /// Predicted count in matched units.
    pub predicted: usize,
    /// True positives matched by same kind and overlapping byte range.
    pub true_positives: usize,
    /// False positives (`predicted - true_positives`).
    pub false_positives: usize,
    /// False negatives (`ground_truth - true_positives`).
    pub false_negatives: usize,
    /// Recall percentage (`0.0..=100.0`).
    pub recall_pct: f64,
    /// Precision percentage (`0.0..=100.0`).
    pub precision_pct: f64,
}

/// Aggregate evaluation report across one or more corpus programs.
#[derive(Debug, Clone, Serialize)]
pub struct CorpusEvalReport {
    /// Programs included in this evaluation.
    pub programs: Vec<ProgramEvalSummary>,
    /// Number of units matched between `testaot` outputs and cataloged image functions.
    pub matched_units: usize,
    /// Total `testaot` semantic units found across all programs.
    pub total_units: usize,
    /// Total units observed in `emit.txt` cross-check.
    pub emit_units_checked: usize,
    /// Overall semantic recall percentage across all mapped IR ops (`is_core_semantic()`).
    pub core_recall_pct: f64,
    /// Overall semantic precision percentage across all mapped IR ops (`is_core_semantic()`).
    pub core_precision_pct: f64,
    /// Overall recall percentage across all mapped ops (including control/frame/poll/barrier).
    pub all_ops_recall_pct: f64,
    /// Overall precision percentage across all mapped ops.
    pub all_ops_precision_pct: f64,
    /// Per-`IrOpKind` metrics table.
    pub per_kind: Vec<OpKindMetrics>,
}

/// Per-program evaluation summary.
#[derive(Debug, Clone, Serialize)]
pub struct ProgramEvalSummary {
    /// Program directory name (`01_constants_arith`, `01_ledger_calc`, etc.).
    pub name: String,
    /// Matched `Body` / `CoroutineBody` units.
    pub matched_units: usize,
    /// Total `Body` / `CoroutineBody` units in `ranges.txt`.
    pub total_units: usize,
    /// Core semantic true positives.
    pub core_tp: usize,
    /// Core semantic ground truth total.
    pub core_gt: usize,
    /// Core semantic predicted total.
    pub core_pred: usize,
    /// Core semantic recall %.
    pub core_recall_pct: f64,
    /// Core semantic precision %.
    pub core_precision_pct: f64,
    /// Instruction coverage % in the compiled binary.
    pub instruction_coverage_pct: f64,
}

/// Maps a WebKit AOT IR opcode name (from `testaot ranges`) to [`IrOpKind`].
///
/// Returns `None` for backend scaffolding (`Move`, `Materialize`, `Reload`, `Save`, `Box`,
/// `Unbox`, `Other`, `CheckProof`, etc.) so evaluation separates IR operations from lowering glue.
pub fn map_webkit_op_to_ir(raw_op: &str) -> Option<IrOpKind> {
    match raw_op {
        "String" | "OpenString" => Some(IrOpKind::String),
        "Integer" => Some(IrOpKind::Integer),
        "Double" => Some(IrOpKind::Double),
        "Boolean" => Some(IrOpKind::Boolean),
        "Null" => Some(IrOpKind::Null),
        "Undefined" => Some(IrOpKind::Undefined),
        "KeyConstant"
        | "Data"
        | "LinkTimeConstant"
        | "NativeBinding"
        | "SharedRegExpLiteral"
        | "CollectionTable" => Some(IrOpKind::Constant),
        "Builtin" | "GetBuiltinValue" | "GetWatchedBuiltinValue" | "InitializeBuiltin" => {
            Some(IrOpKind::Builtin)
        }
        "PropGet"
        | "GetSlot"
        | "GetSlotOrUndefined"
        | "GetArrayLength"
        | "GetStringLength"
        | "GetTypedArrayLength"
        | "GetInternalField"
        | "GetOwnProperty"
        | "GetSuperBase"
        | "GetClassPrototype"
        | "GetConstructPrototype"
        | "GetArrayStorage"
        | "GetTypedArrayVector" => Some(IrOpKind::PropGet),
        "PropSet"
        | "PropDefine"
        | "PutSlot"
        | "PutSlotOrAdd"
        | "PutInternalField"
        | "DefineOwnProperty"
        | "DefineMethod"
        | "DefineAccessors"
        | "DefineSetter"
        | "DefineGetter"
        | "SetLiteralPrototype"
        | "SetFunctionName"
        | "SetArrayLength"
        | "CopyDataProperties"
        | "CopyObject"
        | "PrivateDefine"
        | "PrivateSet" => Some(IrOpKind::PropSet),
        "PropHas"
        | "PropHasOwn"
        | "IsSlotFilled"
        | "HasInPrototypeChain"
        | "HasNoExtraProperties"
        | "AreHeldFieldsFilled" => Some(IrOpKind::PropHas),
        "PropDelete" => Some(IrOpKind::PropDelete),
        "ElemGet"
        | "GetArrayElement"
        | "GetTypedArrayElement"
        | "GetOwnContiguousIndex"
        | "GetContiguousIndex"
        | "GetDoubleIndex"
        | "GetStringCodeUnit"
        | "GetByValWithThis" => Some(IrOpKind::ElemGet),
        "ElemSet"
        | "ElemDefine"
        | "PutArrayElement"
        | "PutTypedArrayElement"
        | "PutOwnContiguousIndex"
        | "PutContiguousIndex"
        | "PutDoubleIndex"
        | "TryPutIndex"
        | "TryPutByValDirect"
        | "TryPutElements"
        | "AppendElement"
        | "AppendElements"
        | "AppendIterable"
        | "TryCopyFilledElements"
        | "CopyElements" => Some(IrOpKind::ElemSet),
        "ElemHas" | "HasArrayElement" | "HasContiguousIndex" | "HasArrayStorage"
        | "IsElementPresent" => Some(IrOpKind::ElemHas),
        "ElemDelete" => Some(IrOpKind::ElemDelete),
        "Call" | "CallDirect" | "CallResolved" | "CallList" | "ResolveCallTarget" => {
            Some(IrOpKind::Call)
        }
        "Construct" | "ConstructList" | "SuperConstruct" => Some(IrOpKind::Construct),
        "CallBuiltin" | "CallInline" | "End:TryCallInline" => Some(IrOpKind::CallBuiltin),
        "End:ReturnCall" | "ReturnCall" => Some(IrOpKind::TailCall),
        "NewObject"
        | "NewRegExp"
        | "NewPromise"
        | "CreatePromise"
        | "NewGenerator"
        | "NewGeneratorOfLibrary"
        | "NewAsyncGenerator"
        | "NewSetFromData"
        | "NewArgumentList"
        | "EmptyArgumentList" => Some(IrOpKind::NewObject),
        "NewDictionary" => Some(IrOpKind::NewDictionary),
        "NewArray" | "NewContiguousArray" | "NewArrayLike" | "NewArrayOfGiven" | "CreateRest"
        | "ArraySpeciesCreate" => Some(IrOpKind::NewArray),
        "NewClosure" => Some(IrOpKind::NewClosure),
        "NewClass" | "NewClassToken" => Some(IrOpKind::NewClass),
        "GetGlobalBinding" | "GetModuleVariable" | "RequireModule" => Some(IrOpKind::GlobalGet),
        "SetGlobalBinding" | "PutModuleVariable" => Some(IrOpKind::GlobalSet),
        "GetEnvironmentField" | "GetCapture" | "GetHeapFrameWord" | "GetArgument" => {
            Some(IrOpKind::CaptureGet)
        }
        "PutEnvironmentField" | "PutHeapFrameWord" => Some(IrOpKind::CaptureSet),
        "Add" | "Sub" | "Mul" | "Div" | "Mod" | "Pow" | "Negate" | "Increment" | "Decrement" => {
            Some(IrOpKind::Arith)
        }
        "BitAnd" | "BitOr" | "BitXor" | "LShift" | "RShift" | "URShift" | "BitNot" => {
            Some(IrOpKind::Bitwise)
        }
        "Less"
        | "LessEq"
        | "Greater"
        | "GreaterEq"
        | "Eq"
        | "StrictEq"
        | "ValueEqualsLiteral"
        | "StringRangeEqualsLiteral"
        | "StringStartsWithLiteral"
        | "StringEndsWithLiteral"
        | "StringIndexOfLiteral"
        | "StringLastIndexOfLiteral"
        | "StringIndexOfCharacter"
        | "RegExpMatchLiteral"
        | "RegExpMatchLiteralInParts"
        | "BoundsOfRegExpMatch"
        | "HasKeyOrder" => Some(IrOpKind::Compare),
        "TypeTest"
        | "ShapeTest"
        | "InstanceOf"
        | "TypeOf"
        | "IsPristine"
        | "IsPristineArray"
        | "HasLayoutPrototype"
        | "HasJSType"
        | "IsNotFrozen"
        | "IsConstructor"
        | "RequireObject"
        | "RequireObjectCoercible"
        | "CheckInitialized"
        | "CheckEvaluation"
        | "IsCollectionIteratorClosedMark"
        | "IsGeneratorSuspendedAtStart"
        | "IsUnmodifiedGenerator"
        | "IsUnmodifiedAsyncGenerator" => Some(IrOpKind::TypeTest),
        "ToBoolean"
        | "LogicalNot"
        | "ToNumber"
        | "ToNumeric"
        | "ToString"
        | "ToPropertyKey"
        | "ToLength"
        | "ToInt32"
        | "ToUint32"
        | "ToIntegerOrInfinity"
        | "ToObject"
        | "NumberToInteger"
        | "IntegerToNumber"
        | "WidenInteger"
        | "NarrowInteger"
        | "IntegerBound"
        | "NumberOrNaN"
        | "Substring"
        | "StringRange"
        | "FlattenString"
        | "TryResolveRope" => Some(IrOpKind::Convert),
        "Strcat"
        | "StackStringBuilderBegin"
        | "StackStringBuilderCursor"
        | "StackStringBuilderFinish"
        | "StackStringBuilderAppendString"
        | "StackStringBuilderAppendStringOrNullish"
        | "StackStringBuilderAppendConstant"
        | "StackStringBuilderAppendCodeUnit"
        | "StackStringBuilderAppendValue"
        | "StackStringBuilderAppendStringRange" => Some(IrOpKind::Strcat),
        "Await" | "AwaitBySavingFrame" | "AwaitCallBySavingFrame" => Some(IrOpKind::Await),
        "Yield"
        | "YieldBySavingFrame"
        | "StepGenerator"
        | "ResumeGenerator"
        | "AsyncGeneratorYield"
        | "StepAsyncGenerator"
        | "CreateAsyncFromSyncIterator"
        | "MapNext"
        | "ForInOpenCountingNames"
        | "ForInStep"
        | "NextSetElement"
        | "DestructureIterable"
        | "StepMatchIterator"
        | "ReadsIteratorOfListUnseen"
        | "CollectionIteratorClosedMark"
        | "GetCollectionIteratorTable"
        | "PutCollectionIteratorTable"
        | "SetNext"
        | "ResolvePromise"
        | "RejectPromise"
        | "FulfillFreshPromise"
        | "PromiseAllOfElements" => Some(IrOpKind::Yield),
        "End:Branch" | "End:Switch" | "End:SwitchString" => Some(IrOpKind::Branch),
        "End:Jump" => Some(IrOpKind::Jump),
        "End:Return" | "ReturnAsyncResult" => Some(IrOpKind::Return),
        "End:Throw" | "End:Rethrow" | "ThrowNewError" | "NewRuntimeError" | "ThrowNotIterable" => {
            Some(IrOpKind::Throw)
        }
        "FrameSetup" => Some(IrOpKind::FrameSetup),
        "FrameTeardown" => Some(IrOpKind::FrameTeardown),
        "LoopHint" | "PollAtPrologue" => Some(IrOpKind::Poll),
        "WriteBarrier" | "RememberElement" => Some(IrOpKind::WriteBarrier),
        _ => None,
    }
}

fn parse_unit_header(unit_key: &str) -> Option<(u32, String)> {
    let trimmed = unit_key.trim();
    let rest = trimmed.strip_prefix('f')?;
    let (id_str, role) = rest.split_once(':')?;
    let function_id = id_str.parse::<u32>().ok()?;
    Some((function_id, role.to_string()))
}

/// Parses `testaot units` output into unit sizes.
pub fn parse_units_txt(content: &str) -> Vec<TestaotUnitSize> {
    let mut out = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("unit ") else {
            continue;
        };
        let parts: Vec<&str> = rest.split_whitespace().collect();
        if parts.len() < 3 || parts[2] != "bytes" {
            continue;
        }
        let unit_key = parts[0].to_string();
        let Some((function_id, role)) = parse_unit_header(&unit_key) else {
            continue;
        };
        if let Ok(byte_size) = parts[1].parse::<u32>() {
            out.push(TestaotUnitSize {
                unit_key,
                function_id,
                role,
                byte_size,
            });
        }
    }
    out
}

/// Parses `testaot ranges report=Flow` output, deduplicating folded fast/slow paths by `(op, vN)`.
pub fn parse_ranges_txt(content: &str) -> Vec<UnitGroundTruth> {
    let mut units: Vec<UnitGroundTruth> = Vec::new();
    let mut current: Option<UnitGroundTruth> = None;
    let mut by_val: HashMap<(String, u32), usize> = HashMap::new();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("unit ") {
            if let Some(prev) = current.take() {
                units.push(prev);
            }
            by_val.clear();
            let unit_key = rest.split_whitespace().next().unwrap_or("").to_string();
            if let Some((function_id, role)) = parse_unit_header(&unit_key) {
                current = Some(UnitGroundTruth {
                    unit_key,
                    function_id,
                    role,
                    ops: Vec::new(),
                });
            }
            continue;
        }

        let Some(unit) = current.as_mut() else {
            continue;
        };
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let (Ok(begin), Ok(end)) = (parts[0].parse::<u32>(), parts[1].parse::<u32>()) else {
            continue;
        };
        if end <= begin {
            continue;
        }

        let raw_op = if parts[3] == "End" && parts.len() >= 5 {
            format!("End:{}", parts[4])
        } else {
            parts[3].to_string()
        };

        let value_id = parts
            .get(4)
            .and_then(|tok| tok.strip_prefix('v'))
            .and_then(|digits| digits.parse::<u32>().ok());

        if let Some(vid) = value_id {
            if let Some(&idx) = by_val.get(&(raw_op.clone(), vid)) {
                unit.ops[idx].byte_ranges.push((begin, end));
                continue;
            }
            let idx = unit.ops.len();
            by_val.insert((raw_op.clone(), vid), idx);
            unit.ops.push(GroundTruthOp {
                kind: map_webkit_op_to_ir(&raw_op),
                raw_op,
                value_id: Some(vid),
                byte_ranges: vec![(begin, end)],
            });
        } else {
            // Merge immediately adjacent FrameSetup/FrameTeardown spans when consecutive.
            if (raw_op == "FrameSetup" || raw_op == "FrameTeardown")
                && let Some(last) = unit.ops.last_mut()
                && last.raw_op == raw_op
                && last
                    .byte_ranges
                    .last()
                    .is_some_and(|&(_, prev_end)| prev_end == begin)
                && let Some((_, prev_end)) = last.byte_ranges.last_mut()
            {
                *prev_end = end;
                continue;
            }
            unit.ops.push(GroundTruthOp {
                kind: map_webkit_op_to_ir(&raw_op),
                raw_op,
                value_id: None,
                byte_ranges: vec![(begin, end)],
            });
        }
    }

    if let Some(last) = current.take() {
        units.push(last);
    }
    units
}

/// Parses `testaot emit` output into per-unit basic block and `origin = N` operation summaries.
pub fn parse_emit_txt(content: &str) -> Vec<EmitUnitSummary> {
    let mut units = Vec::new();
    let mut current_key: Option<String> = None;
    let mut block_count = 0usize;
    let mut origin_op_count = 0usize;
    let mut origins: HashMap<u32, usize> = HashMap::new();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("unit ") {
            if let Some(unit_key) = current_key.take() {
                units.push(EmitUnitSummary {
                    unit_key,
                    block_count,
                    origin_op_count,
                    distinct_origins: origins.len(),
                });
            }
            current_key = Some(rest.split_whitespace().next().unwrap_or("").to_string());
            block_count = 0;
            origin_op_count = 0;
            origins.clear();
            continue;
        }
        if current_key.is_none() {
            continue;
        }
        if line.starts_with('#') && line.contains(':') {
            block_count += 1;
        } else if let Some((_, tail)) = line.split_once("origin = ") {
            let num_str: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(origin_id) = num_str.parse::<u32>() {
                origin_op_count += 1;
                *origins.entry(origin_id).or_default() += 1;
            }
        }
    }

    if let Some(unit_key) = current_key.take() {
        units.push(EmitUnitSummary {
            unit_key,
            block_count,
            origin_op_count,
            distinct_origins: origins.len(),
        });
    }
    units
}

fn ranges_overlap(a: &[(u32, u32)], b: &[(u32, u32)], tol: u32) -> bool {
    a.iter().any(|&(as_, ae)| {
        b.iter()
            .any(|&(bs, be)| as_.saturating_sub(tol) < be && bs.saturating_sub(tol) < ae)
    })
}

fn pair_unit_to_catalog<'a>(
    unit: &UnitGroundTruth,
    unit_sizes: &HashMap<String, u32>,
    by_root: &HashMap<u32, Vec<&'a CatalogFunction>>,
    by_source: &HashMap<u32, Vec<&'a CatalogFunction>>,
    used_indices: &mut std::collections::HashSet<u32>,
) -> Option<&'a CatalogFunction> {
    if unit.role == "GenericCallEntry" {
        return None;
    }
    let expected_size = unit_sizes.get(&unit.unit_key).copied();
    let size_of = |f: &&CatalogFunction| f.code_end.saturating_sub(f.code_start);

    // `Body` units carry `root_function == function_id`; `CoroutineBody`, `SlowBody`, and
    // `ParameterGuard` units carry distinct `root_function` IDs under `source_function == function_id`.
    let primary = if unit.role == "Body" {
        by_root.get(&unit.function_id)
    } else {
        by_source.get(&unit.function_id)
    };
    let candidates = primary.or_else(|| by_source.get(&unit.function_id))?;

    if let Some(sz) = expected_size
        && let Some(exact) = candidates
            .iter()
            .find(|f| !used_indices.contains(&f.index) && size_of(f) == sz)
    {
        used_indices.insert(exact.index);
        return Some(exact);
    }

    if unit.role == "CoroutineBody"
        && let Some(coro) = candidates
            .iter()
            .filter(|f| {
                !used_indices.contains(&f.index)
                    && (f.kind.is_async || f.kind.is_generator || size_of(f) > 64)
                    && expected_size.is_none_or(|sz| size_of(f).abs_diff(sz) <= 128)
            })
            .min_by_key(|f| expected_size.map_or(0, |sz| size_of(f).abs_diff(sz)))
    {
        used_indices.insert(coro.index);
        return Some(coro);
    }

    if let Some(closest) = candidates
        .iter()
        .filter(|f| {
            !used_indices.contains(&f.index)
                && size_of(f) > 16
                && expected_size.is_none_or(|sz| size_of(f).abs_diff(sz) <= 64)
        })
        .min_by_key(|f| expected_size.map_or(0, |sz| size_of(f).abs_diff(sz)))
    {
        used_indices.insert(closest.index);
        return Some(closest);
    }

    if unit.role == "Body"
        && let Some(first_body) = candidates
            .iter()
            .find(|f| !used_indices.contains(&f.index) && size_of(f) > 16)
    {
        used_indices.insert(first_body.index);
        return Some(first_body);
    }

    None
}

#[derive(Default, Clone, Copy)]
struct KindTallies {
    gt: usize,
    pred: usize,
    tp: usize,
}

fn evaluate_unit_ops(
    gt_ops: &[GroundTruthOp],
    pred_ops: &[crate::ir_ops::MatchedOp],
    tol: u32,
    tallies: &mut HashMap<IrOpKind, KindTallies>,
) {
    let mut gt_by_kind: HashMap<IrOpKind, Vec<&[(u32, u32)]>> = HashMap::new();
    for g in gt_ops {
        if let Some(kind) = g.kind {
            gt_by_kind.entry(kind).or_default().push(&g.byte_ranges);
        }
    }

    let mut pred_by_kind: HashMap<IrOpKind, Vec<&[(u32, u32)]>> = HashMap::new();
    for p in pred_ops {
        pred_by_kind.entry(p.kind).or_default().push(&p.byte_ranges);
    }

    for kind in IrOpKind::ALL {
        let g_list = gt_by_kind.get(&kind).map(Vec::as_slice).unwrap_or(&[]);
        let p_list = pred_by_kind.get(&kind).map(Vec::as_slice).unwrap_or(&[]);
        if g_list.is_empty() && p_list.is_empty() {
            continue;
        }
        let mut matched_pred = vec![false; p_list.len()];
        let mut matched_gt = vec![false; g_list.len()];
        let mut tp = 0usize;
        for (gi, g_spans) in g_list.iter().enumerate() {
            if let Some((pi, _)) = p_list
                .iter()
                .enumerate()
                .find(|&(pi, p_spans)| !matched_pred[pi] && ranges_overlap(g_spans, p_spans, 0))
            {
                matched_pred[pi] = true;
                matched_gt[gi] = true;
                tp += 1;
            }
        }
        if tol > 0 {
            for (gi, g_spans) in g_list.iter().enumerate() {
                if matched_gt[gi] {
                    continue;
                }
                if let Some((pi, _)) = p_list.iter().enumerate().find(|&(pi, p_spans)| {
                    !matched_pred[pi] && ranges_overlap(g_spans, p_spans, tol)
                }) {
                    matched_pred[pi] = true;
                    tp += 1;
                }
            }
        }
        let entry = tallies.entry(kind).or_default();
        entry.gt += g_list.len();
        entry.pred += p_list.len();
        entry.tp += tp;
    }
}

/// Discovers compiled corpus program directories under `root` matching `split`
/// (`"train"`, `"held_out"`, or `"all"`).
pub fn discover_corpus_programs(
    root: &Path,
    split: &str,
) -> Result<Vec<(String, PathBuf)>, PatternError> {
    let manifest_path = root.join("manifest.json");
    if manifest_path.is_file() {
        let raw = std::fs::read_to_string(&manifest_path)?;
        let parsed: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| PatternError::InvalidGroundTruth {
                path: manifest_path.display().to_string(),
                detail: format!("invalid manifest.json: {e}"),
            })?;
        if let Some(items) = parsed.get("programs").and_then(|v| v.as_array()) {
            let mut dirs = Vec::new();
            for item in items {
                let Some(group) = item.get("group").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(out_dir) = item.get("out_dir").and_then(|v| v.as_str()) else {
                    continue;
                };
                let include = match split {
                    "train" => group == "train" || group == "upstream_train",
                    "held_out" | "held-out" => group == "held_out" || group == "upstream_held_out",
                    "all" => true,
                    other => group == other,
                };
                if include {
                    let p = PathBuf::from(out_dir);
                    let resolved = if p.is_absolute() {
                        p
                    } else {
                        root.join(group).join(name)
                    };
                    dirs.push((format!("{group}/{name}"), resolved));
                }
            }
            if !dirs.is_empty() {
                return Ok(dirs);
            }
        }
    }

    // Fallback directory walk if a program directory itself was passed.
    if root.join("ranges.txt").is_file() {
        let name = root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("program")
            .to_string();
        return Ok(vec![(name, root.to_path_buf())]);
    }

    let mut dirs = Vec::new();
    let groups: &[&str] = match split {
        "train" => &["train", "upstream_train"],
        "held_out" | "held-out" => &["held_out", "upstream_held_out"],
        _ => &["train", "upstream_train", "held_out", "upstream_held_out"],
    };
    for group in groups {
        let gdir = root.join(group);
        if !gdir.is_dir() {
            continue;
        }
        let mut entries: Vec<_> = std::fs::read_dir(&gdir)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.join("ranges.txt").is_file())
            .collect();
        entries.sort();
        for p in entries {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();
            dirs.push((format!("{group}/{name}"), p));
        }
    }
    Ok(dirs)
}

fn find_program_binary(dir: &Path) -> Result<PathBuf, PatternError> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with("-aot") {
            return Ok(path);
        }
    }
    Err(PatternError::InvalidGroundTruth {
        path: dir.display().to_string(),
        detail: "no *-aot executable found".to_string(),
    })
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64 * 100.0) / (den as f64)
    }
}

/// Evaluates [`PatternEngine`] against `testaot` outputs across all selected corpus programs.
pub fn evaluate_corpus(root: &Path, split: &str) -> Result<CorpusEvalReport, PatternError> {
    let program_dirs = discover_corpus_programs(root, split)?;
    if program_dirs.is_empty() {
        return Err(PatternError::InvalidGroundTruth {
            path: root.display().to_string(),
            detail: format!("no corpus programs found for split '{split}'"),
        });
    }

    let mut global_tallies: HashMap<IrOpKind, KindTallies> = HashMap::new();
    let mut programs = Vec::with_capacity(program_dirs.len());
    let mut total_matched_units = 0usize;
    let mut total_units = 0usize;
    let mut emit_units_checked = 0usize;

    for (prog_name, dir) in program_dirs {
        let exe_path = find_program_binary(&dir)?;
        let ranges_txt = std::fs::read_to_string(dir.join("ranges.txt"))?;
        let units_txt = std::fs::read_to_string(dir.join("units.txt"))?;
        let emit_txt = std::fs::read_to_string(dir.join("emit.txt")).unwrap_or_default();

        let unit_sizes_vec = parse_units_txt(&units_txt);
        let unit_sizes: HashMap<String, u32> = unit_sizes_vec
            .into_iter()
            .map(|u| (u.unit_key, u.byte_size))
            .collect();
        let gt_units = parse_ranges_txt(&ranges_txt);
        let emit_summaries = parse_emit_txt(&emit_txt);
        emit_units_checked += emit_summaries.len();

        let mapped = MappedExecutable::open(&exe_path)?;
        let label = exe_path.display().to_string();
        let inspected = inspect_bytes(&label, mapped.bytes())?;
        let first_img = inspected
            .images
            .first()
            .ok_or_else(|| PatternError::NoImages(label.clone()))?;
        let start = first_img.file_offset as usize;
        let end = start + first_img.size as usize;
        let image = AotImage::parse(&mapped.bytes()[start..end])?;
        let symbols = ImageSymbols::load(&image, inspected.runtime_description.as_ref())?;
        let engine = PatternEngine::new(&image, &symbols);
        let (reports, summary) = engine.match_all();

        let report_by_fn: HashMap<u32, &crate::ir_ops::FunctionMatchReport> =
            reports.iter().map(|r| (r.function_index, r)).collect();
        let mut by_root: HashMap<u32, Vec<&CatalogFunction>> = HashMap::new();
        let mut by_source: HashMap<u32, Vec<&CatalogFunction>> = HashMap::new();
        for func in &symbols.catalog().functions {
            by_root.entry(func.root_function).or_default().push(func);
            by_source
                .entry(func.source_function)
                .or_default()
                .push(func);
        }

        let mut prog_tallies: HashMap<IrOpKind, KindTallies> = HashMap::new();
        let mut used_indices = std::collections::HashSet::new();
        let mut prog_matched = 0usize;
        let mut prog_total = 0usize;

        for unit in &gt_units {
            if unit.role == "GenericCallEntry" {
                continue;
            }
            prog_total += 1;
            let Some(cat_fn) =
                pair_unit_to_catalog(unit, &unit_sizes, &by_root, &by_source, &mut used_indices)
            else {
                continue;
            };
            let Some(pred_report) = report_by_fn.get(&cat_fn.index) else {
                continue;
            };
            prog_matched += 1;
            let exe_sz = cat_fn.code_end.saturating_sub(cat_fn.code_start);
            let tol = unit_sizes
                .get(&unit.unit_key)
                .map_or(0, |&gt_sz| exe_sz.abs_diff(gt_sz).min(24));
            evaluate_unit_ops(&unit.ops, &pred_report.ops, tol, &mut prog_tallies);
        }

        let mut core_tp = 0usize;
        let mut core_gt = 0usize;
        let mut core_pred = 0usize;
        for (kind, t) in &prog_tallies {
            let g = global_tallies.entry(*kind).or_default();
            g.gt += t.gt;
            g.pred += t.pred;
            g.tp += t.tp;
            if kind.is_core_semantic() {
                core_tp += t.tp;
                core_gt += t.gt;
                core_pred += t.pred;
            }
        }

        total_matched_units += prog_matched;
        total_units += prog_total;

        programs.push(ProgramEvalSummary {
            name: prog_name,
            matched_units: prog_matched,
            total_units: prog_total,
            core_tp,
            core_gt,
            core_pred,
            core_recall_pct: pct(core_tp, core_gt),
            core_precision_pct: pct(core_tp, core_pred),
            instruction_coverage_pct: summary.instruction_coverage_pct,
        });
    }

    let mut per_kind = Vec::new();
    let mut all_tp = 0usize;
    let mut all_gt = 0usize;
    let mut all_pred = 0usize;
    let mut core_tp = 0usize;
    let mut core_gt = 0usize;
    let mut core_pred = 0usize;

    let sorted: BTreeMap<IrOpKind, KindTallies> = global_tallies.into_iter().collect();
    for (kind, t) in sorted {
        if t.gt == 0 && t.pred == 0 {
            continue;
        }
        all_tp += t.tp;
        all_gt += t.gt;
        all_pred += t.pred;
        if kind.is_core_semantic() {
            core_tp += t.tp;
            core_gt += t.gt;
            core_pred += t.pred;
        }
        per_kind.push(OpKindMetrics {
            kind: kind.name(),
            is_core_semantic: kind.is_core_semantic(),
            ground_truth: t.gt,
            predicted: t.pred,
            true_positives: t.tp,
            false_positives: t.pred.saturating_sub(t.tp),
            false_negatives: t.gt.saturating_sub(t.tp),
            recall_pct: pct(t.tp, t.gt),
            precision_pct: pct(t.tp, t.pred),
        });
    }

    Ok(CorpusEvalReport {
        programs,
        matched_units: total_matched_units,
        total_units,
        emit_units_checked,
        core_recall_pct: pct(core_tp, core_gt),
        core_precision_pct: pct(core_precision_pct_num(core_tp), core_pred),
        all_ops_recall_pct: pct(all_tp, all_gt),
        all_ops_precision_pct: pct(all_tp, all_pred),
        per_kind,
    })
}

fn core_precision_pct_num(tp: usize) -> usize {
    tp
}
