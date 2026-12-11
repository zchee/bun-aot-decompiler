//! Parallel ARM64 machine-code pattern matcher producing deduplicated IR operations per function.

use std::collections::HashMap;
use std::time::Instant;

use bun_aot_image::AotImage;
use bun_aot_symbols::{
    CallResolver, CallTargetKind, CallerRegHints, CatalogFunction, ConstantResolver,
    FunctionCatalog, ImageSymbols, ImageTextResolver, runtime_entries,
};
use rayon::prelude::*;
use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::{InstDecoder, Instruction, Opcode, Operand, ShiftStyle, SizeCode};

use crate::error::PatternError;
use crate::ir_ops::{
    FunctionMatchReport, ImageMatchSummary, IrOpKind, MatchedOp, OpDetail, OpKindSummary,
    SpeculationForm,
};
use crate::shared_stubs::{SharedStubTable, map_runtime_op_to_ir};

/// Loaded image analysis context for fast parallel pattern matching.
pub struct PatternEngine<'a> {
    image: &'a AotImage<'a>,
    symbols: &'a ImageSymbols<'a>,
    calls: CallResolver<'a>,
    shared_stubs: SharedStubTable,
}

impl<'a> PatternEngine<'a> {
    /// Builds a [`PatternEngine`] for `image` and its loaded `symbols`.
    pub fn new(image: &'a AotImage<'a>, symbols: &'a ImageSymbols<'a>) -> Self {
        let calls = symbols.call_resolver();
        let shared_stubs = SharedStubTable::build(
            image,
            symbols.catalog(),
            symbols.constants(),
            symbols.text(),
            &calls,
        );
        Self {
            image,
            symbols,
            calls,
            shared_stubs,
        }
    }

    /// Returns the indexed `SharedCode` stub table.
    pub fn shared_stubs(&self) -> &SharedStubTable {
        &self.shared_stubs
    }

    /// Returns the underlying symbol catalog.
    pub fn catalog(&self) -> &FunctionCatalog {
        self.symbols.catalog()
    }

    /// Matches patterns in one cataloged function by index.
    pub fn match_function_index(&self, index: u32) -> Result<FunctionMatchReport, PatternError> {
        let func = self
            .symbols
            .catalog()
            .functions
            .get(index as usize)
            .ok_or_else(|| {
                PatternError::Symbols(bun_aot_symbols::SymbolsError::FunctionNotFound(
                    index.to_string(),
                ))
            })?;
        match_function(
            self.image,
            func,
            &self.calls,
            self.symbols.constants(),
            self.symbols.text(),
            &self.shared_stubs,
        )
    }

    /// Matches patterns across all functions in the image in parallel using `rayon`.
    pub fn match_all(&self) -> (Vec<FunctionMatchReport>, ImageMatchSummary) {
        let t0 = Instant::now();
        let reports: Vec<FunctionMatchReport> = self
            .symbols
            .catalog()
            .functions
            .par_iter()
            .filter_map(|func| {
                match_function(
                    self.image,
                    func,
                    &self.calls,
                    self.symbols.constants(),
                    self.symbols.text(),
                    &self.shared_stubs,
                )
                .ok()
            })
            .collect();

        let summary = summarize_reports(&reports, t0.elapsed().as_millis() as u64);
        (reports, summary)
    }

    /// Computes aggregate instruction coverage and op breakdown in parallel without retaining per-function vectors.
    pub fn compute_summary(&self) -> ImageMatchSummary {
        let t0 = Instant::now();
        let (_, summary) = self.match_all();
        let mut s = summary;
        s.elapsed_ms = t0.elapsed().as_millis() as u64;
        s
    }
}

/// Summarizes a slice of per-function reports into [`ImageMatchSummary`].
pub fn summarize_reports(reports: &[FunctionMatchReport], elapsed_ms: u64) -> ImageMatchSummary {
    let mut total_instructions = 0u64;
    let mut covered_instructions = 0u64;
    let mut total_matched_ops = 0usize;
    // [total, open, closed, runtime, none] per IrOpKind index.
    let mut counts = [[0usize; 5]; IrOpKind::ALL.len()];

    for rep in reports {
        total_instructions += rep.total_instructions;
        covered_instructions += rep.covered_instructions;
        total_matched_ops += rep.ops.len();
        for op in &rep.ops {
            let idx = IrOpKind::ALL
                .iter()
                .position(|&k| k == op.kind)
                .unwrap_or(0);
            counts[idx][0] += 1;
            match op.form {
                SpeculationForm::Open => counts[idx][1] += 1,
                SpeculationForm::Closed => counts[idx][2] += 1,
                SpeculationForm::Runtime => counts[idx][3] += 1,
                SpeculationForm::None => counts[idx][4] += 1,
            }
        }
    }

    let by_op_kind = IrOpKind::ALL
        .iter()
        .enumerate()
        .filter(|&(i, _)| counts[i][0] > 0)
        .map(|(i, &kind)| OpKindSummary {
            kind: kind.name(),
            total: counts[i][0],
            open: counts[i][1],
            closed: counts[i][2],
            runtime: counts[i][3],
            none: counts[i][4],
        })
        .collect();

    let pct = if total_instructions == 0 {
        0.0
    } else {
        (covered_instructions as f64) * 100.0 / (total_instructions as f64)
    };

    ImageMatchSummary {
        total_functions: reports.len(),
        total_instructions,
        covered_instructions,
        instruction_coverage_pct: pct,
        total_matched_ops,
        by_op_kind,
        elapsed_ms,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct RegState {
    imm: Option<u64>,
    x26_off: Option<i64>,
    x26_start_off: Option<u32>,
    is_rt_table: bool,
    rt_entry_off: Option<u32>,
    is_builtins_table: bool,
    is_single_char_strings: bool,
    is_closure_cells: bool,
    is_closure_ptr: bool,
    is_env_ptr: bool,
    is_structure_base: bool,
    is_typed_array_vector: bool,
    is_butterfly_of: Option<u16>,
    is_cell_type_byte: bool,
    is_indexing_type_byte: bool,
    is_structure_word: bool,
    pc_addr: Option<i64>,
}

type InlineBuiltinMatch = (usize, Option<(u32, u32)>, MatchedOp);

struct DecodedInsn {
    func_off: u32,
    code_off: u32,
    raw: u32,
    insn: Instruction,
}

/// Scans a single compiled function and emits ordered, deduplicated [`MatchedOp`] entries.
pub fn match_function(
    image: &AotImage<'_>,
    func: &CatalogFunction,
    calls: &CallResolver<'_>,
    constants: &ConstantResolver<'_>,
    text: &ImageTextResolver<'_>,
    shared_stubs: &SharedStubTable,
) -> Result<FunctionMatchReport, PatternError> {
    let code = image.code_bytes();
    let start = func.code_start as usize;
    let end = func.code_end as usize;
    if start > end || end > code.len() {
        return Err(PatternError::CodeRangeOutOfBounds {
            start: func.code_start,
            end: func.code_end,
            code_len: code.len(),
        });
    }

    let body_bytes = (end - start) as u32;
    let decoder = InstDecoder::default();
    let mut insns = Vec::with_capacity((end - start) / 4);
    let mut pc = start;
    while pc + 4 <= end {
        let raw = u32::from_le_bytes([code[pc], code[pc + 1], code[pc + 2], code[pc + 3]]);
        let mut insn = Instruction::default();
        let _ = decoder.decode_into(&mut insn, &mut U8Reader::new(&code[pc..pc + 4]));
        insns.push(DecodedInsn {
            func_off: (pc - start) as u32,
            code_off: pc as u32,
            raw,
            insn,
        });
        pc += 4;
    }

    let total_instructions = insns.len() as u64;
    if insns.is_empty() {
        return Ok(FunctionMatchReport {
            function_index: func.index,
            root_function: func.root_function,
            function_name: func.name.clone(),
            body_bytes,
            total_instructions: 0,
            covered_instructions: 0,
            ops: Vec::new(),
        });
    }

    // Collect local branch targets to reset intra-block register state at block boundaries,
    // and identify rare-path blocks placed after the primary `RET`.
    let mut local_targets = Vec::new();
    let mut first_ret_idx: Option<usize> = None;
    for (idx, di) in insns.iter().enumerate() {
        if matches!(di.insn.opcode, Opcode::RET) && first_ret_idx.is_none() {
            first_ret_idx = Some(idx);
        }
        if let Some(target_func_off) = branch_target_func_off(di, func.code_start, func.code_end) {
            local_targets.push(target_func_off);
        }
    }
    local_targets.sort_unstable();
    local_targets.dedup();

    // Map rare block start func_off -> (end_func_off, contains_fill_builtin, contains_write_barrier, contains_stop)
    let rare_blocks = analyze_rare_blocks(&insns, first_ret_idx, func, calls, shared_stubs);

    let mut consumed = vec![false; insns.len()];
    let mut ops: Vec<MatchedOp> = Vec::new();
    let mut regs = [RegState::default(); 31];
    let rt_ptr_off = constants.layout().runtime_table_offset;
    let layout = constants.layout();

    // At entry, `x10` holds `calleeGPR` (the closure cell) for capture loads before prologue.
    regs[10].is_closure_ptr = true;

    let mut i = 0usize;
    while i < insns.len() {
        if consumed[i] {
            i += 1;
            continue;
        }
        let di = &insns[i];
        if local_targets.binary_search(&di.func_off).is_ok() {
            regs = [RegState::default(); 31];
        }

        // Skip trailing `udf #0x0` padding / unreachable marker after `StopAtNativeResult` / `Throw`.
        if di.raw == 0 {
            consumed[i] = true;
            i += 1;
            continue;
        }

        // 1. FrameSetup prologue (at function entry or coroutine resume entrypoints).
        if let Some((end_idx, op)) = try_match_frame_setup(&insns, i, func, &rare_blocks) {
            consumed[i..end_idx].fill(true);
            ops.push(op);
            i = end_idx;
            continue;
        }

        // 2. FrameTeardown + optional `ret`.
        if let Some((end_idx, teardown_op, ret_op)) = try_match_frame_teardown(&insns, i) {
            consumed[i..end_idx].fill(true);
            ops.push(teardown_op);
            if let Some(r) = ret_op {
                ops.push(r);
            }
            regs = [RegState::default(); 31];
            i = end_idx;
            continue;
        }

        // 3. Standalone `RET`.
        if matches!(di.insn.opcode, Opcode::RET) {
            consumed[i] = true;
            ops.push(MatchedOp {
                kind: IrOpKind::Return,
                form: SpeculationForm::None,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::None,
                pattern_id: "control.return.arm64",
                emitter_ref: "AOTCallReturns.cpp:399",
            });
            regs = [RegState::default(); 31];
            i += 1;
            continue;
        }

        // 4. Inline `GetBuiltinValue`:
        //    ldr xB, [x26, #builtins] ; mov xI, #id ; ldr xR, [xB, xI, lsl #3] ; cbz xR, rare(FillBuiltinValue)
        if let Some((end_idx, rare_span, builtin_op)) =
            try_match_inline_builtin(&insns, i, &regs, layout, constants, &rare_blocks)
        {
            consumed[i..end_idx].fill(true);
            if let Some((rs, re)) = rare_span {
                mark_range_consumed(&insns, &mut consumed, rs, re);
            }
            ops.push(builtin_op);
            i = end_idx;
            continue;
        }

        // 5. Inline `TypeTest`: `and xT, xV, #0xfffffffffffffff7 ; cmp xT, #2` (null | undefined).
        if i + 1 < insns.len() && is_and_not8(&di.insn) && is_cmp_imm(&insns[i + 1].insn, 2) {
            let mut end_idx = i + 2;
            let mut rare_span = None;
            if end_idx < insns.len()
                && let Some(t) =
                    branch_target_func_off(&insns[end_idx], func.code_start, func.code_end)
            {
                if let Some(rb) = rare_blocks.get(&t)
                    && rb.is_pure_trap
                {
                    rare_span = Some((rb.start_off, rb.end_off));
                }
                if is_cond_branch(&insns[end_idx].insn) {
                    end_idx += 1;
                }
            }
            consumed[i..end_idx].fill(true);
            let mut byte_ranges = vec![(di.func_off, insns[end_idx - 1].func_off + 4)];
            if let Some((rs, re)) = rare_span {
                mark_range_consumed(&insns, &mut consumed, rs, re);
                byte_ranges.push((rs, re));
            }
            ops.push(MatchedOp {
                kind: IrOpKind::TypeTest,
                form: SpeculationForm::Open,
                byte_ranges,
                detail: OpDetail::TypeGuard {
                    tested: "NullOrUndefined".to_string(),
                },
                pattern_id: "op.typetest.open",
                emitter_ref: "AOTTypeTestEmitter.cpp:74",
            });
            i = end_idx;
            continue;
        }

        // 5b. Inline StackCheck (`ldur xT, [x26, #24..56]; cmp sp, xT; b.lo rare`) -> `Poll`.
        if let Some((base, disp)) = mem_base_disp_of_load(&di.insn)
            && base == 26
            && (24..56).contains(&disp)
            && i + 2 < insns.len()
            && matches!(insns[i + 1].insn.opcode, Opcode::SUBS)
            && matches!(insns[i + 1].insn.operands[0], Operand::Register(_, 31))
            && is_cond_branch(&insns[i + 2].insn)
        {
            let mut end_idx = i + 3;
            let mut rare_span = None;
            if let Some(t) = branch_target_func_off(&insns[i + 2], func.code_start, func.code_end)
                && let Some(rb) = rare_blocks.get(&t)
            {
                rare_span = Some((rb.start_off, rb.end_off));
                mark_range_consumed(&insns, &mut consumed, rb.start_off, rb.end_off);
            }
            if end_idx > insns.len() {
                end_idx = insns.len();
            }
            consumed[i..end_idx].fill(true);
            let mut byte_ranges = vec![(di.func_off, insns[end_idx - 1].func_off + 4)];
            if let Some(rs) = rare_span {
                byte_ranges.push(rs);
            }
            ops.push(MatchedOp {
                kind: IrOpKind::Poll,
                form: SpeculationForm::Open,
                byte_ranges,
                detail: OpDetail::None,
                pattern_id: "hint.poll.open",
                emitter_ref: "AOTHintEmitter.cpp:38",
            });
            i = end_idx;
            continue;
        }

        // 5c. Inline `ElemGet` / `ElemSet` butterfly pattern:
        //     `ldur wL, [xBuf, #-8]` (+ optional `ldp`) -> bounds check (`cmp`+`b.hs`/`cbz`) -> element load/store on `xBuf`.
        if let Some((end_idx, elem_op)) =
            try_match_open_elem_access(&insns, i, &regs, &rare_blocks, func)
        {
            consumed[i..end_idx].fill(true);
            for &(rs, re) in elem_op.byte_ranges.iter().skip(1) {
                mark_range_consumed(&insns, &mut consumed, rs, re);
            }
            ops.push(elem_op);
            i = end_idx;
            continue;
        }

        // 6. Inline `WriteBarrier`: `ldr xT, [x26, #128]` / `ldurb wT, [x26, #60]` (+ cell header load + cmp + branch -> rare barrier/fence).
        // Fold barrier bytes into the immediately preceding store/allocation if adjacent, instead of emitting a standalone `WriteBarrier`.
        if let Some((base, disp)) = mem_base_disp_of_load(&di.insn)
            && base == 26
            && (disp == 128 || disp == 60 || disp == 56)
        {
            let mut end_idx = i + 1;
            let mut rare_span = None;
            for (look, look_di) in insns
                .iter()
                .enumerate()
                .take(insns.len().min(i + 7))
                .skip(i + 1)
            {
                if let Some(t) = branch_target_func_off(look_di, func.code_start, func.code_end)
                    && let Some(rb) = rare_blocks.get(&t)
                    && (rb.is_write_barrier || rb.is_fence || disp == 128 || disp == 60)
                {
                    end_idx = look + 1;
                    rare_span = Some((rb.start_off, rb.end_off));
                    break;
                }
            }
            consumed[i..end_idx].fill(true);
            if let Some((rs, re)) = rare_span {
                mark_range_consumed(&insns, &mut consumed, rs, re);
            }
            if let Some(last) = ops.last_mut()
                && matches!(
                    last.kind,
                    IrOpKind::PropSet
                        | IrOpKind::ElemSet
                        | IrOpKind::CaptureSet
                        | IrOpKind::NewObject
                        | IrOpKind::NewClosure
                        | IrOpKind::NewArray
                        | IrOpKind::NewClass
                )
                && di.func_off.saturating_sub(last.byte_ranges[0].1) <= 12
            {
                last.byte_ranges[0].1 = insns[end_idx - 1].func_off + 4;
                if let Some(rs) = rare_span {
                    last.byte_ranges.push(rs);
                }
            }
            i = end_idx;
            continue;
        }

        // 7. Inline `Poll`: `ldur xzr, [x26, #poll_off]`.
        if matches!(di.insn.opcode, Opcode::LDR | Opcode::LDUR)
            && reg_index(&di.insn.operands[0]) == Some(31)
            && let Some((base, _)) = mem_base_disp(&di.insn.operands[1])
            && base == 26
        {
            consumed[i] = true;
            ops.push(MatchedOp {
                kind: IrOpKind::Poll,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::None,
                pattern_id: "hint.poll.open",
                emitter_ref: "AOTHintEmitter.cpp:38",
            });
            i += 1;
            continue;
        }

        // 8. `BL` direct call (function, stub, or runtime op).
        if matches!(di.insn.opcode, Opcode::BL)
            && let Operand::PCOffset(delta) = di.insn.operands[0]
            && let Some(target_abs) = (di.code_off as i64).checked_add(delta)
            && target_abs >= 0
        {
            let target_u32 = target_abs as u32;
            let hints = make_hints(&regs);
            let op_opt = classify_bl_call(
                di,
                target_u32,
                &hints,
                &regs,
                calls,
                constants,
                text,
                shared_stubs,
            );
            consumed[i] = true;

            let mut next_idx = i + 1;
            if let Some(op) = op_opt {
                if let OpDetail::StringValue { .. } = &op.detail
                    && op.pattern_id == "const.string.closed"
                    && shared_stubs
                        .get_by_abs(target_u32)
                        .is_some_and(|s| s.family == "CreateConstantAtSite")
                    && next_idx < insns.len()
                {
                    consumed[next_idx] = true;
                    next_idx += 1;
                }
                // Collapse `SwitchString` (`operationAOTStringSwitchCase` + cascading `cmp w0, #k; b.eq`) into ONE `Branch`.
                if let OpDetail::RuntimeOp { name } = &op.detail
                    && name.starts_with("operationAOTStringSwitchCase")
                {
                    let mut op = op;
                    op.kind = IrOpKind::Branch;
                    op.pattern_id = "control.branch.arm64";
                    let mut end_off = op.byte_ranges[0].1;
                    while next_idx + 1 < insns.len()
                        && matches!(insns[next_idx].insn.opcode, Opcode::SUBS)
                        && matches!(insns[next_idx].insn.operands[0], Operand::Register(_, 31))
                        && is_cond_branch(&insns[next_idx + 1].insn)
                    {
                        consumed[next_idx] = true;
                        consumed[next_idx + 1] = true;
                        end_off = insns[next_idx + 1].func_off + 4;
                        next_idx += 2;
                    }
                    op.byte_ranges[0].1 = end_off;
                    ops.push(op);
                    regs[0..=18].fill(RegState::default());
                    i = next_idx;
                    continue;
                }
                // Fold stub `WriteBarrier` / `RememberElement` into the preceding store/alloc instead of emitting standalone `WriteBarrier`.
                if op.kind == IrOpKind::WriteBarrier {
                    if let Some(last) = ops.last_mut()
                        && matches!(
                            last.kind,
                            IrOpKind::PropSet
                                | IrOpKind::ElemSet
                                | IrOpKind::CaptureSet
                                | IrOpKind::NewObject
                                | IrOpKind::NewClosure
                                | IrOpKind::NewArray
                                | IrOpKind::NewClass
                        )
                        && di.func_off.saturating_sub(last.byte_ranges[0].1) <= 12
                    {
                        last.byte_ranges[0].1 = di.func_off + 4;
                    }
                    regs[0..=18].fill(RegState::default());
                    i = next_idx;
                    continue;
                }
                // Fold preceding `BuiltinCell` into immediately following `CallBuiltin`.
                if op.kind == IrOpKind::CallBuiltin
                    && let Some(prev) = ops.last()
                    && prev.kind == IrOpKind::Builtin
                    && prev.form == SpeculationForm::Closed
                    && di.func_off.saturating_sub(prev.byte_ranges[0].0) <= 44
                {
                    let prev_op = ops.pop();
                    if let Some(p) = prev_op {
                        let mut merged = op;
                        merged.byte_ranges[0].0 = p.byte_ranges[0].0;
                        ops.push(merged);
                        regs[0..=18].fill(RegState::default());
                        i = next_idx;
                        continue;
                    }
                }
                // Fold `AllocateCell` + trailing field initialization (`stur ..., [x0, #8..]`) into `NewObject`,
                // stopping before closures/control flow. (Promotes to `NewClosure` below when closure tables appear.)
                let has_closure_table_init = op.kind == IrOpKind::NewObject
                    && insns[next_idx..insns.len().min(next_idx + 14)]
                        .iter()
                        .any(|n| {
                            mem_base_disp_of_load(&n.insn)
                                .is_some_and(|(b, d)| b == 26 && (0x2600..0x2800).contains(&d))
                        });
                if has_closure_table_init {
                    let mut op = op;
                    op.kind = IrOpKind::NewClosure;
                    op.form = SpeculationForm::Open;
                    op.pattern_id = "alloc.closure.closed";
                    op.emitter_ref = "AOTConstantEmitterClosures.cpp:329";
                    while next_idx < insns.len() && next_idx < i + 16 {
                        let cur = &insns[next_idx].insn;
                        let is_init = match cur.opcode {
                            Opcode::STP | Opcode::STUR | Opcode::STR => {
                                mem_base_disp(if matches!(cur.opcode, Opcode::STP) {
                                    &cur.operands[2]
                                } else {
                                    &cur.operands[1]
                                })
                                .is_some_and(|(b, _)| b != 31 && b != 29)
                            }
                            Opcode::LDR | Opcode::LDUR => {
                                mem_base_disp(&cur.operands[1]).is_some_and(|(b, d)| {
                                    b == 26
                                        || ((b as usize) < 31 && regs[b as usize].is_closure_ptr)
                                        || (0x2600..0x2800).contains(&d)
                                }) || mem_base_reg(&cur.operands[1]).is_some()
                            }
                            Opcode::MOVZ | Opcode::MOVK | Opcode::ORR => true,
                            _ => false,
                        };
                        if !is_init {
                            break;
                        }
                        consumed[next_idx] = true;
                        op.byte_ranges[0].1 = insns[next_idx].func_off + 4;
                        next_idx += 1;
                    }
                    ops.push(op);
                    regs[0..=18].fill(RegState::default());
                    i = next_idx;
                    continue;
                }
                if op.kind == IrOpKind::NewObject {
                    let mut op = op;
                    while next_idx < insns.len() && next_idx < i + 7 {
                        let cur = &insns[next_idx].insn;
                        let is_obj_init = match cur.opcode {
                            Opcode::STUR | Opcode::STR | Opcode::STP => {
                                let mem = if matches!(cur.opcode, Opcode::STP) {
                                    &cur.operands[2]
                                } else {
                                    &cur.operands[1]
                                };
                                mem_base_disp(mem).is_some_and(|(b, d)| b == 0 && d >= 8)
                            }
                            Opcode::MOVZ | Opcode::MOVK => true,
                            _ => false,
                        };
                        if !is_obj_init {
                            break;
                        }
                        consumed[next_idx] = true;
                        op.byte_ranges[0].1 = insns[next_idx].func_off + 4;
                        next_idx += 1;
                    }
                    ops.push(op);
                    regs[0..=18].fill(RegState::default());
                    i = next_idx;
                    continue;
                }
                ops.push(op);
            }
            // If an emitted op is immediately followed by a conditional branch to a rare block
            // whose first/only semantic stub shares the same `IrOpKind` (e.g. `Builtin`, `NewArray`,
            // `NewObject`, `PropGet`, `String`), fold that rare fallback into the op instead of
            // double-counting it when scanning post-RET rare blocks.
            if next_idx < insns.len()
                && is_cond_branch(&insns[next_idx].insn)
                && let Some(t) =
                    branch_target_func_off(&insns[next_idx], func.code_start, func.code_end)
                && let Some(rb) = rare_blocks.get(&t)
                && let Some(last) = ops.last_mut()
                && rb.same_kind_fallback(last.kind)
            {
                consumed[next_idx] = true;
                mark_range_consumed(&insns, &mut consumed, rb.start_off, rb.end_off);
                last.byte_ranges.push((rb.start_off, rb.end_off));
                next_idx += 1;
            }
            regs[0..=18].fill(RegState::default());
            i = next_idx;
            continue;
        }

        // 9. Unconditional `B`: either external tail call / throw or internal jump.
        if matches!(di.insn.opcode, Opcode::B)
            && let Operand::PCOffset(delta) = di.insn.operands[0]
            && let Some(target_abs) = (di.code_off as i64).checked_add(delta)
            && target_abs >= 0
        {
            let target_u32 = target_abs as u32;
            consumed[i] = true;
            if target_u32 < func.code_start || target_u32 >= func.code_end {
                let hints = make_hints(&regs);
                if let Some(op) = classify_tail_branch(di, target_u32, &hints, calls, shared_stubs)
                {
                    ops.push(op);
                }
            } else {
                // Skip internal diamond `b` over a short else-skip when preceded immediately by a stub/const.
                let target_func_off = target_u32 - func.code_start;
                if target_func_off > di.func_off && target_func_off - di.func_off <= 12 {
                    // Short diamond merge jump.
                } else {
                    ops.push(MatchedOp {
                        kind: IrOpKind::Jump,
                        form: SpeculationForm::None,
                        byte_ranges: vec![(di.func_off, di.func_off + 4)],
                        detail: OpDetail::None,
                        pattern_id: "control.jump.arm64",
                        emitter_ref: "AOTControlEmitter.h:26",
                    });
                }
            }
            regs = [RegState::default(); 31];
            i += 1;
            continue;
        }

        // 10. Indirect `BLR` / `BR` through `Instance.runtimeTable`.
        if matches!(di.insn.opcode, Opcode::BLR | Opcode::BR)
            && let Some(r) = reg_index(&di.insn.operands[0])
            && (r as usize) < 31
        {
            let st = regs[r as usize];
            if let Some(entry_off) = st.rt_entry_off
                && let Some(entry) = runtime_entries::entry_by_table_offset(entry_off)
            {
                let (kind, form) = map_runtime_op_to_ir(entry.name)
                    .unwrap_or((IrOpKind::Call, SpeculationForm::Runtime));
                consumed[i] = true;
                ops.push(MatchedOp {
                    kind,
                    form,
                    byte_ranges: vec![(di.func_off, di.func_off + 4)],
                    detail: OpDetail::RuntimeOp {
                        name: entry.name.to_string(),
                    },
                    pattern_id: "call.runtime",
                    emitter_ref: "AOTRuntimeCallEmitter.cpp:151",
                });
                if matches!(di.insn.opcode, Opcode::BLR) {
                    regs[0..=18].fill(RegState::default());
                } else {
                    regs = [RegState::default(); 31];
                }
                i += 1;
                continue;
            }
        }

        // 11. Track register state & match single-instruction / small-sequence inline patterns.
        let step_op = step_and_match_inline(
            &insns,
            i,
            &mut regs,
            &mut consumed,
            &rare_blocks,
            func,
            constants,
            text,
            rt_ptr_off,
        );
        if let Some(op) = step_op {
            ops.push(op);
        }
        i += 1;
    }

    let covered_instructions = consumed.iter().filter(|&&c| c).count() as u64;

    Ok(FunctionMatchReport {
        function_index: func.index,
        root_function: func.root_function,
        function_name: func.name.clone(),
        body_bytes,
        total_instructions,
        covered_instructions,
        ops,
    })
}

#[derive(Debug, Clone, Copy)]
struct RareBlockInfo {
    start_off: u32,
    end_off: u32,
    is_fill_builtin: bool,
    is_write_barrier: bool,
    is_fence: bool,
    is_pure_trap: bool,
    dominant_op: Option<IrOpKind>,
}

impl RareBlockInfo {
    fn same_kind_fallback(self, kind: IrOpKind) -> bool {
        self.dominant_op == Some(kind) || (kind == IrOpKind::Builtin && self.is_fill_builtin)
    }
}

fn analyze_rare_blocks(
    insns: &[DecodedInsn],
    first_ret_idx: Option<usize>,
    func: &CatalogFunction,
    calls: &CallResolver<'_>,
    shared_stubs: &SharedStubTable,
) -> HashMap<u32, RareBlockInfo> {
    let mut map = HashMap::new();
    let Some(ret_idx) = first_ret_idx else {
        return map;
    };
    let tail_start_idx = ret_idx + 1;
    if tail_start_idx >= insns.len() {
        return map;
    }

    // Collect branch targets into the post-RET region.
    let tail_start_off = insns[tail_start_idx].func_off;
    let mut entries: Vec<u32> = Vec::new();
    for di in insns {
        if let Some(t) = branch_target_func_off(di, func.code_start, func.code_end)
            && t >= tail_start_off
        {
            entries.push(t);
        }
    }
    entries.sort_unstable();
    entries.dedup();

    for (idx, &start_off) in entries.iter().enumerate() {
        let end_off = entries
            .get(idx + 1)
            .copied()
            .unwrap_or(func.code_end - func.code_start);
        let mut is_fill_builtin = false;
        let mut is_write_barrier = false;
        let mut is_fence = false;
        let mut is_pure_trap = true;
        let mut dominant_op: Option<IrOpKind> = None;

        for di in insns
            .iter()
            .filter(|d| d.func_off >= start_off && d.func_off < end_off)
        {
            if matches!(di.insn.opcode, Opcode::DMB(_)) {
                is_fence = true;
            }
            if matches!(di.insn.opcode, Opcode::BL | Opcode::B)
                && let Operand::PCOffset(delta) = di.insn.operands[0]
                && let Some(t) = (di.code_off as i64).checked_add(delta)
                && t >= 0
            {
                let t_u32 = t as u32;
                if let Some(stub) = shared_stubs.get_by_abs(t_u32) {
                    if stub.family == "WriteBarrier" || stub.family == "RememberElement" {
                        is_write_barrier = true;
                    }
                    if stub.op_kind == IrOpKind::Builtin
                        || stub.runtime_op == Some("operationAOTFillBuiltinValue")
                        || stub.runtime_op == Some("operationAOTFillWatchedBuiltinValue")
                    {
                        is_fill_builtin = true;
                    }
                    if dominant_op.is_none() && stub.op_kind != IrOpKind::Throw {
                        dominant_op = Some(stub.op_kind);
                    }
                    if !matches!(
                        stub.runtime_op,
                        Some(
                            "operationAOTStopAtNativeResult"
                                | "operationAOTThrow"
                                | "operationAOTThrowAtSite"
                        )
                    ) && stub.op_kind != IrOpKind::Throw
                    {
                        is_pure_trap = false;
                    }
                } else {
                    let res = calls.resolve_target(t_u32, None);
                    if let CallTargetKind::RuntimeOperation { name, .. } = &res.kind {
                        if name == "operationAOTFillBuiltinValue"
                            || name == "operationAOTFillWatchedBuiltinValue"
                        {
                            is_fill_builtin = true;
                        }
                        if name == "operationAOTBarrierSlow" {
                            is_write_barrier = true;
                        }
                        if dominant_op.is_none()
                            && !name.contains("Stop")
                            && !name.contains("Throw")
                            && let Some((k, _)) = map_runtime_op_to_ir(name)
                        {
                            dominant_op = Some(k);
                        }
                        if !name.contains("Stop") && !name.contains("Throw") {
                            is_pure_trap = false;
                        }
                    } else if t_u32 < func.code_start || t_u32 >= func.code_end {
                        is_pure_trap = false;
                    }
                }
            }
        }

        map.insert(
            start_off,
            RareBlockInfo {
                start_off,
                end_off,
                is_fill_builtin,
                is_write_barrier,
                is_fence,
                is_pure_trap,
                dominant_op,
            },
        );
    }
    map
}

fn mark_range_consumed(insns: &[DecodedInsn], consumed: &mut [bool], start_off: u32, end_off: u32) {
    for (idx, di) in insns.iter().enumerate() {
        if di.func_off >= start_off && di.func_off < end_off {
            consumed[idx] = true;
        }
    }
}

fn try_match_frame_setup(
    insns: &[DecodedInsn],
    idx: usize,
    func: &CatalogFunction,
    rare_blocks: &HashMap<u32, RareBlockInfo>,
) -> Option<(usize, MatchedOp)> {
    let mut cur = idx;
    if matches!(insns[cur].insn.opcode, Opcode::HINT) {
        cur += 1;
        if cur >= insns.len() {
            return None;
        }
    }
    // `stp x29, x30, [sp, #-imm]!`
    if !matches!(insns[cur].insn.opcode, Opcode::STP) {
        return None;
    }
    let (r0, r1) = (
        reg_index(&insns[cur].insn.operands[0]),
        reg_index(&insns[cur].insn.operands[1]),
    );
    if r0 != Some(29) || r1 != Some(30) {
        return None;
    }
    cur += 1;
    // `mov x29, sp` (`add x29, sp, #0`)
    if cur < insns.len()
        && matches!(insns[cur].insn.opcode, Opcode::ADD)
        && reg_index(&insns[cur].insn.operands[0]) == Some(29)
        && reg_index(&insns[cur].insn.operands[1]) == Some(31)
    {
        cur += 1;
    }
    // Optional `sub sp, sp, #imm`
    if cur < insns.len()
        && matches!(insns[cur].insn.opcode, Opcode::SUB)
        && reg_index(&insns[cur].insn.operands[0]) == Some(31)
        && reg_index(&insns[cur].insn.operands[1]) == Some(31)
    {
        cur += 1;
    }
    // Optional callee-save stores (`stp`/`stur`/`str` to `[sp, ...]` or `[x29, ...]`)
    while cur < insns.len() {
        let op = insns[cur].insn.opcode;
        if !matches!(op, Opcode::STP | Opcode::STUR | Opcode::STR) {
            break;
        }
        let mem_op = if matches!(op, Opcode::STP) {
            &insns[cur].insn.operands[2]
        } else {
            &insns[cur].insn.operands[1]
        };
        if let Some((base, _)) = mem_base_disp(mem_op)
            && (base == 31 || base == 29)
        {
            cur += 1;
            continue;
        }
        break;
    }
    // Optional prologue stack limit check: `ldur x17, [x26, #24..56]; cmp sp, x17; b.lo rare`.
    let mut byte_ranges = vec![];
    if cur + 2 < insns.len()
        && let Some((base, disp)) = mem_base_disp_of_load(&insns[cur].insn)
        && base == 26
        && (24..56).contains(&disp)
        && matches!(insns[cur + 1].insn.opcode, Opcode::SUBS)
        && matches!(insns[cur + 1].insn.operands[0], Operand::Register(_, 31))
        && is_cond_branch(&insns[cur + 2].insn)
    {
        if let Some(t) = branch_target_func_off(&insns[cur + 2], func.code_start, func.code_end)
            && let Some(rb) = rare_blocks.get(&t)
        {
            byte_ranges.push((rb.start_off, rb.end_off));
        }
        cur += 3;
    }

    let start_off = insns[idx].func_off;
    let end_off = insns[cur - 1].func_off + 4;
    byte_ranges.insert(0, (start_off, end_off));
    Some((
        cur,
        MatchedOp {
            kind: IrOpKind::FrameSetup,
            form: SpeculationForm::None,
            byte_ranges,
            detail: OpDetail::None,
            pattern_id: "frame.setup.arm64",
            emitter_ref: "AOTMachineFrameEmissionARM64.cpp:84",
        },
    ))
}

fn try_match_open_elem_access(
    insns: &[DecodedInsn],
    idx: usize,
    regs: &[RegState; 31],
    rare_blocks: &HashMap<u32, RareBlockInfo>,
    func: &CatalogFunction,
) -> Option<(usize, MatchedOp)> {
    // Pattern A: `ldp wLen, wCap, [xBuf, #-8]` + `cmp wLen, wCap` + `... stur wLen', [xBuf, #-8]` (inline Array.push `CallBuiltin`).
    let di = &insns[idx];
    if matches!(di.insn.opcode, Opcode::LDP)
        && let Some((base, disp)) = mem_base_disp(&di.insn.operands[2])
        && disp == -8
        && (base as usize) < 31
        && regs[base as usize].is_butterfly_of.is_some()
    {
        for (look, look_di) in insns
            .iter()
            .enumerate()
            .take(insns.len().min(idx + 32))
            .skip(idx + 3)
        {
            if matches!(look_di.insn.opcode, Opcode::STUR | Opcode::STR)
                && mem_base_disp(&look_di.insn.operands[1]) == Some((base, -8))
            {
                return Some((
                    look + 1,
                    MatchedOp {
                        kind: IrOpKind::CallBuiltin,
                        form: SpeculationForm::Open,
                        byte_ranges: vec![(di.func_off, look_di.func_off + 4)],
                        detail: OpDetail::BuiltinName {
                            name: "ArrayPrototypePush".to_string(),
                        },
                        pattern_id: "call.builtin.closed",
                        emitter_ref: "AOTArrayStorageBuiltinEmitter.cpp:33",
                    },
                ));
            }
        }
    }

    // Pattern B: `ldur wLen, [xBuf, #-8]` (or `ldp`) on a butterfly followed within 14 insns
    // by a bounds comparison (`cmp`) OR length-zero check (`cbz wLen`) + element load/store on `xBuf`.
    let (base, disp) = match di.insn.opcode {
        Opcode::LDP => mem_base_disp(&di.insn.operands[2])?,
        _ => mem_base_disp_of_load(&di.insn)?,
    };
    if disp != -8 || (base as usize) >= 31 || regs[base as usize].is_butterfly_of.is_none() {
        return None;
    }
    let len_reg = reg_index(&di.insn.operands[0]);
    let buf_reg = base;
    let mut saw_bounds_guard = false;
    let mut end_idx = None;
    let mut is_write = false;
    let mut rare_span = None;

    for (look, cur) in insns
        .iter()
        .enumerate()
        .take(insns.len().min(idx + 14))
        .skip(idx + 1)
    {
        if matches!(cur.insn.opcode, Opcode::SUBS)
            && matches!(cur.insn.operands[0], Operand::Register(_, 31))
        {
            saw_bounds_guard = true;
            continue;
        }
        if matches!(cur.insn.opcode, Opcode::CBZ | Opcode::CBNZ)
            && reg_index(&cur.insn.operands[0]) == len_reg
        {
            saw_bounds_guard = true;
            if let Some(t) = branch_target_func_off(cur, func.code_start, func.code_end)
                && let Some(rb) = rare_blocks.get(&t)
            {
                rare_span = Some((rb.start_off, rb.end_off));
            }
            continue;
        }
        if is_cond_branch(&cur.insn) {
            if let Some(t) = branch_target_func_off(cur, func.code_start, func.code_end)
                && let Some(rb) = rare_blocks.get(&t)
            {
                rare_span = Some((rb.start_off, rb.end_off));
            }
            continue;
        }
        if matches!(
            cur.insn.opcode,
            Opcode::LDR | Opcode::LDUR | Opcode::LDRB | Opcode::LDURB | Opcode::LDRSW
        ) {
            let matches_buf = mem_base_reg(&cur.insn.operands[1])
                .is_some_and(|(b, _)| b == buf_reg)
                || mem_base_disp(&cur.insn.operands[1])
                    .is_some_and(|(b, d)| b == buf_reg && d >= 0);
            if matches_buf && saw_bounds_guard {
                end_idx = Some(look + 1);
                is_write = false;
                break;
            }
        }
        if matches!(
            cur.insn.opcode,
            Opcode::STR | Opcode::STUR | Opcode::STRB | Opcode::STURB
        ) {
            let matches_buf = mem_base_reg(&cur.insn.operands[1])
                .is_some_and(|(b, _)| b == buf_reg)
                || mem_base_disp(&cur.insn.operands[1])
                    .is_some_and(|(b, d)| b == buf_reg && d >= 0);
            if matches_buf && saw_bounds_guard {
                end_idx = Some(look + 1);
                is_write = true;
                break;
            }
        }
    }

    let end = end_idx?;
    let mut byte_ranges = vec![(di.func_off, insns[end - 1].func_off + 4)];
    if let Some(rs) = rare_span {
        byte_ranges.push(rs);
    }
    Some((
        end,
        MatchedOp {
            kind: if is_write {
                IrOpKind::ElemSet
            } else {
                IrOpKind::ElemGet
            },
            form: SpeculationForm::Open,
            byte_ranges,
            detail: OpDetail::None,
            pattern_id: if is_write {
                "access.elem_set.open"
            } else {
                "access.elem_get.open"
            },
            emitter_ref: if is_write {
                "AOTElementAccessEmitterStores.cpp:366"
            } else {
                "AOTElementAccessEmitter.cpp:695"
            },
        },
    ))
}

fn try_match_frame_teardown(
    insns: &[DecodedInsn],
    idx: usize,
) -> Option<(usize, MatchedOp, Option<MatchedOp>)> {
    let mut cur = idx;
    // Skip ahead if we see callee-save restores followed immediately by `ldp x29, x30, [sp], ...`.
    let mut restore_end = cur;
    while restore_end < insns.len() && restore_end < idx + 12 {
        let op = insns[restore_end].insn.opcode;
        if matches!(op, Opcode::LDP)
            && reg_index(&insns[restore_end].insn.operands[0]) == Some(29)
            && reg_index(&insns[restore_end].insn.operands[1]) == Some(30)
        {
            // Found `ldp x29, x30, [sp], #16`.
            cur = restore_end + 1;
            let teardown = MatchedOp {
                kind: IrOpKind::FrameTeardown,
                form: SpeculationForm::None,
                byte_ranges: vec![(insns[idx].func_off, insns[cur - 1].func_off + 4)],
                detail: OpDetail::None,
                pattern_id: "frame.teardown.arm64",
                emitter_ref: "AOTMachineFrameEmissionARM64.cpp:155",
            };
            let ret_op = if cur < insns.len() && matches!(insns[cur].insn.opcode, Opcode::RET) {
                let r = MatchedOp {
                    kind: IrOpKind::Return,
                    form: SpeculationForm::None,
                    byte_ranges: vec![(insns[cur].func_off, insns[cur].func_off + 4)],
                    detail: OpDetail::None,
                    pattern_id: "control.return.arm64",
                    emitter_ref: "AOTCallReturns.cpp:399",
                };
                cur += 1;
                Some(r)
            } else {
                None
            };
            return Some((cur, teardown, ret_op));
        }
        let is_restore = match op {
            Opcode::LDP | Opcode::LDUR | Opcode::LDR => {
                let mem_op = if matches!(op, Opcode::LDP) {
                    &insns[restore_end].insn.operands[2]
                } else {
                    &insns[restore_end].insn.operands[1]
                };
                mem_base_disp(mem_op).is_some_and(|(b, _)| b == 31 || b == 29)
            }
            Opcode::ADD => {
                reg_index(&insns[restore_end].insn.operands[0]) == Some(31)
                    && reg_index(&insns[restore_end].insn.operands[1]) == Some(29)
            }
            _ => false,
        };
        if !is_restore {
            break;
        }
        restore_end += 1;
    }
    None
}

fn try_match_inline_builtin(
    insns: &[DecodedInsn],
    idx: usize,
    regs: &[RegState; 31],
    layout: &bun_aot_symbols::InstanceLayoutInfo,
    constants: &ConstantResolver<'_>,
    rare_blocks: &HashMap<u32, RareBlockInfo>,
) -> Option<InlineBuiltinMatch> {
    // Match: `ldr xB, [x26, #builtins..]` (or `prefix.builtinCells`) followed within 5 insns by `ldr xR, [xB, xI, lsl #3]` + `cbz xR, slow`.
    let di = &insns[idx];
    let (base, disp) = mem_base_disp_of_load(&di.insn)?;
    if base != 26
        || (disp != layout.prefix_builtin_cells
            && (disp < layout.builtins_offset || disp >= layout.builtin_bindings_offset))
    {
        return None;
    }
    let table_reg = reg_index(&di.insn.operands[0])?;

    let mut local_imms = [None; 31];
    for (r, st) in regs.iter().enumerate() {
        local_imms[r] = st.imm;
    }

    for k in (idx + 1)..insns.len().min(idx + 6) {
        let cur = &insns[k].insn;
        match cur.opcode {
            Opcode::MOVZ => {
                if let Some((rd, v)) = decode_movz(cur)
                    && (rd as usize) < 31
                {
                    local_imms[rd as usize] = Some(v);
                }
            }
            Opcode::MOVK => {
                if let Some((rd, s, imm16)) = decode_movk(cur)
                    && (rd as usize) < 31
                    && let Some(prev) = local_imms[rd as usize]
                {
                    local_imms[rd as usize] =
                        Some((prev & !(0xffffu64 << s)) | ((imm16 as u64) << s));
                }
            }
            Opcode::LDR => {
                if let Some((b, idx_reg)) = mem_base_reg(&cur.operands[1])
                    && b == table_reg
                {
                    let mut end_idx = k + 1;
                    let mut rare_span = None;
                    if end_idx < insns.len()
                        && matches!(insns[end_idx].insn.opcode, Opcode::CBZ)
                        && let Operand::PCOffset(delta) = insns[end_idx].insn.operands[1]
                        && let Some(t) = (insns[end_idx].code_off as i64).checked_add(delta)
                    {
                        let t_func = (t as u32).saturating_sub(insns[0].code_off);
                        if let Some(rb) = rare_blocks.get(&t_func)
                            && rb.is_fill_builtin
                        {
                            rare_span = Some((rb.start_off, rb.end_off));
                        }
                        end_idx += 1;
                    }
                    let mut byte_ranges = vec![(di.func_off, insns[end_idx - 1].func_off + 4)];
                    if let Some((rs, re)) = rare_span {
                        byte_ranges.push((rs, re));
                    }
                    let detail = if let Some(cell_num) = local_imms
                        .get(idx_reg as usize)
                        .copied()
                        .flatten()
                        .and_then(|v| u32::try_from(v).ok())
                        && let Some((_kind, builtin_id, opt_name)) =
                            constants.resolve_builtin_cell_number(cell_num)
                    {
                        OpDetail::BuiltinName {
                            name: opt_name
                                .map(ToString::to_string)
                                .unwrap_or_else(|| format!("host_builtin#{builtin_id}")),
                        }
                    } else {
                        OpDetail::None
                    };
                    return Some((
                        end_idx,
                        rare_span,
                        MatchedOp {
                            kind: IrOpKind::Builtin,
                            form: SpeculationForm::Open,
                            byte_ranges,
                            detail,
                            pattern_id: "const.builtin.open",
                            emitter_ref: "AOTConstantEmitter.cpp:122",
                        },
                    ));
                }
            }
            _ => {}
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn classify_bl_call(
    di: &DecodedInsn,
    target_u32: u32,
    hints: &CallerRegHints,
    regs: &[RegState; 31],
    calls: &CallResolver<'_>,
    constants: &ConstantResolver<'_>,
    text: &ImageTextResolver<'_>,
    shared_stubs: &SharedStubTable,
) -> Option<MatchedOp> {
    let span = vec![(di.func_off, di.func_off + 4)];
    let resolved = calls.resolve_target(target_u32, Some(hints));

    // Prefer `SharedStubTable` when it identified a specific speculative/cataloged stub
    // (`StubAddresses` or specific `BodyFingerprint` family, NOT dynamic `CallOperation` thunks),
    // before falling back to `CallResolver`'s transitive `RuntimeOperation`.
    let stub_info = shared_stubs.get_by_abs(target_u32).or_else(|| {
        resolved
            .hops
            .last()
            .and_then(|&hop| shared_stubs.get_by_abs(hop))
    });
    if let Some(stub) = stub_info
        && stub.origin != crate::shared_stubs::SharedStubOrigin::RuntimeEntryCall
        && !stub.takes_entry_in_x9
        && !stub.takes_entry_in_x10
        && !matches!(
            stub.family,
            "CallOperation" | "CallOperationPreservingRegisters" | "RuntimeDispatch"
        )
    {
        if stub.family == "BoxNumber" {
            return None;
        }
        if stub.runtime_op.is_some_and(|r| {
            r.starts_with("operationAOTEnterBodyThatRunsOnce")
                || r.starts_with("operationAOTKeepPointer")
                || r.starts_with("operationAOTStopAtNativeResult")
        }) {
            return None;
        }
        return Some(matched_from_shared_stub(
            span, target_u32, stub, regs, constants, text,
        ));
    }

    match &resolved.kind {
        CallTargetKind::Function {
            function_index,
            name,
            is_construct_entrypoint,
            ..
        } => {
            return Some(MatchedOp {
                kind: if *is_construct_entrypoint {
                    IrOpKind::Construct
                } else {
                    IrOpKind::Call
                },
                form: SpeculationForm::Open,
                byte_ranges: span,
                detail: OpDetail::FunctionTarget {
                    name: name.clone(),
                    function_index: Some(*function_index),
                },
                pattern_id: if *is_construct_entrypoint {
                    "call.construct.open"
                } else {
                    "call.direct.open"
                },
                emitter_ref: "AOTCallEmitterDirect.cpp:165",
            });
        }
        CallTargetKind::InnerEntry {
            function_index,
            name,
            ..
        } => {
            return Some(MatchedOp {
                kind: IrOpKind::Call,
                form: SpeculationForm::Open,
                byte_ranges: span,
                detail: OpDetail::FunctionTarget {
                    name: name.clone(),
                    function_index: Some(*function_index),
                },
                pattern_id: "call.direct.open",
                emitter_ref: "AOTCallEmitterDirect.cpp:165",
            });
        }
        CallTargetKind::RuntimeOperation { name, .. } => {
            if name.starts_with("operationAOTEnterBodyThatRunsOnce")
                || name.starts_with("operationAOTKeepPointer")
                || name.starts_with("operationAOTStopAtNativeResult")
            {
                return None;
            }
            if name == "operationAOTFillBuiltinValue"
                || name == "operationAOTFillWatchedBuiltinValue"
            {
                let encoded_opt = regs[10]
                    .imm
                    .or(regs[0].imm)
                    .or(regs[1].imm)
                    .and_then(|v| u32::try_from(v).ok());
                let detail = if let Some(encoded) = encoded_opt {
                    let (_kind, builtin_id, opt_name) =
                        constants.resolve_encoded_builtin_key(encoded);
                    OpDetail::BuiltinName {
                        name: opt_name
                            .map(ToString::to_string)
                            .unwrap_or_else(|| format!("host_builtin#{builtin_id}")),
                    }
                } else {
                    OpDetail::RuntimeOp { name: name.clone() }
                };
                return Some(MatchedOp {
                    kind: IrOpKind::Builtin,
                    form: SpeculationForm::Runtime,
                    byte_ranges: span,
                    detail,
                    pattern_id: "const.builtin.runtime",
                    emitter_ref: "AOTBuiltinCallEmitter.cpp:492",
                });
            }
            let (kind, form) =
                map_runtime_op_to_ir(name).unwrap_or((IrOpKind::Call, SpeculationForm::Runtime));
            return Some(MatchedOp {
                kind,
                form,
                byte_ranges: span,
                detail: OpDetail::RuntimeOp { name: name.clone() },
                pattern_id: "call.runtime",
                emitter_ref: "AOTStubsOperations.cpp:104",
            });
        }
        _ => {}
    }

    if let Some(stub) = stub_info {
        if stub.family == "BoxNumber" {
            return None;
        }
        if stub.runtime_op.is_some_and(|r| {
            r.starts_with("operationAOTEnterBodyThatRunsOnce")
                || r.starts_with("operationAOTStopAtNativeResult")
        }) {
            return None;
        }
        return Some(matched_from_shared_stub(
            span, target_u32, stub, regs, constants, text,
        ));
    }

    // Fallback for unresolved stub call.
    Some(MatchedOp {
        kind: IrOpKind::Call,
        form: SpeculationForm::Closed,
        byte_ranges: span,
        detail: OpDetail::None,
        pattern_id: "call.value.closed",
        emitter_ref: "AOTStubsCalls.cpp:498",
    })
}

fn matched_from_shared_stub(
    span: Vec<(u32, u32)>,
    _target_u32: u32,
    stub: &crate::shared_stubs::SharedStubInfo,
    regs: &[RegState; 31],
    constants: &ConstantResolver<'_>,
    text: &ImageTextResolver<'_>,
) -> MatchedOp {
    // If `CallOperation` / `CallOperationPreservingRegisters` takes dynamic entry in `x9`/`x10`:
    if stub.takes_entry_in_x9 || stub.takes_entry_in_x10 {
        let entry_reg = if stub.takes_entry_in_x10 { 10 } else { 9 };
        if let Some(off) = regs[entry_reg].imm.and_then(|v| u32::try_from(v).ok())
            && let Some(entry) = runtime_entries::entry_by_table_offset(off)
        {
            let (kind, form) = map_runtime_op_to_ir(entry.name)
                .unwrap_or((IrOpKind::Call, SpeculationForm::Runtime));
            return MatchedOp {
                kind,
                form,
                byte_ranges: span,
                detail: OpDetail::RuntimeOp {
                    name: entry.name.to_string(),
                },
                pattern_id: "call.runtime",
                emitter_ref: stub.emitter_ref,
            };
        }
    }

    let mut detail = OpDetail::None;
    if let Some(rt) = stub.runtime_op {
        detail = OpDetail::RuntimeOp {
            name: rt.to_string(),
        };
    }
    if stub.op_kind == IrOpKind::String {
        for &r in &[0usize, 12, 9, 1] {
            if let Some(str_idx) = regs[r].imm.and_then(|v| u32::try_from(v).ok())
                && let Some(s) = text.resolve_string_constant(str_idx)
            {
                detail = OpDetail::StringValue { value: s };
                break;
            }
        }
    } else if stub.takes_site_in_x9 {
        let candidate = regs[9].imm.map(|v| (v as u32) as i64).or(regs[9].x26_off);
        if let Some(raw_x9) = candidate
            && let Some((_site_idx, prop)) = constants.resolve_site_distance(raw_x9, text)
        {
            detail = OpDetail::PropertyKey { key: prop };
        }
    } else if stub.op_kind == IrOpKind::Builtin
        && let Some(cell_or_id) = regs[9].imm.and_then(|v| u32::try_from(v).ok())
    {
        if let Some((_kind, builtin_id, opt_name)) =
            constants.resolve_builtin_cell_number(cell_or_id)
        {
            detail = OpDetail::BuiltinName {
                name: opt_name
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("host_builtin#{builtin_id}")),
            };
        } else if let Some(name) = constants.resolve_builtin(cell_or_id) {
            detail = OpDetail::BuiltinName {
                name: name.to_string(),
            };
        }
    }

    let pattern_id = match (stub.op_kind, stub.speculation_form) {
        (IrOpKind::String, SpeculationForm::Closed) => "const.string.closed",
        (IrOpKind::Builtin, SpeculationForm::Closed) => "const.builtin.closed",
        (IrOpKind::PropGet, SpeculationForm::Closed) => "access.prop_get.closed_stub",
        (IrOpKind::PropSet, SpeculationForm::Closed) => "access.prop_set.closed_stub",
        (IrOpKind::PropHas, SpeculationForm::Closed) => "access.prop_has.closed",
        (IrOpKind::PropDelete, SpeculationForm::Closed) => "access.prop_delete.closed",
        (IrOpKind::ElemGet, SpeculationForm::Closed) => "access.elem_get.closed",
        (IrOpKind::ElemSet, SpeculationForm::Closed) => "access.elem_set.closed",
        (IrOpKind::ElemHas, SpeculationForm::Closed) => "access.elem_has.closed",
        (IrOpKind::Call, SpeculationForm::Closed) => "call.value.closed",
        (IrOpKind::CallBuiltin, SpeculationForm::Closed) => "call.builtin.closed",
        (IrOpKind::Construct, SpeculationForm::Closed) => "call.construct.closed",
        (IrOpKind::NewObject, SpeculationForm::Closed) => "alloc.object.closed",
        (IrOpKind::NewArray, SpeculationForm::Closed) => "alloc.array.closed",
        (IrOpKind::NewClosure, SpeculationForm::Closed) => "alloc.closure.closed",
        (IrOpKind::NewClass, _) => "alloc.class.runtime",
        (IrOpKind::NewDictionary, _) => "alloc.dictionary.closed",
        (IrOpKind::GlobalGet, _) => "binding.global_get.closed",
        (IrOpKind::GlobalSet, _) => "binding.global_set.closed",
        (IrOpKind::Arith, _) => "op.arith.closed",
        (IrOpKind::Bitwise, _) => "op.bitwise.closed",
        (IrOpKind::Compare, _) => "op.compare.closed",
        (IrOpKind::TypeTest, _) => "op.typetest.runtime",
        (IrOpKind::Convert, _) => "op.convert.closed",
        (IrOpKind::Strcat, _) => "op.strcat.closed",
        (IrOpKind::Await, _) => "coroutine.await.closed",
        (IrOpKind::Yield, _) => "coroutine.yield.closed",
        (IrOpKind::Throw, _) => "control.throw.runtime",
        (IrOpKind::Poll, _) => "hint.poll.open",
        (IrOpKind::WriteBarrier, _) => "barrier.write.closed",
        _ => "call.runtime",
    };

    MatchedOp {
        kind: stub.op_kind,
        form: stub.speculation_form,
        byte_ranges: span,
        detail,
        pattern_id,
        emitter_ref: stub.emitter_ref,
    }
}

fn classify_tail_branch(
    di: &DecodedInsn,
    target_u32: u32,
    hints: &CallerRegHints,
    calls: &CallResolver<'_>,
    shared_stubs: &SharedStubTable,
) -> Option<MatchedOp> {
    let span = vec![(di.func_off, di.func_off + 4)];
    let resolved = calls.resolve_target(target_u32, Some(hints));

    if let Some(stub) = shared_stubs.get_by_abs(target_u32)
        && stub.origin != crate::shared_stubs::SharedStubOrigin::RuntimeEntryCall
    {
        if stub.family == "BoxNumber" {
            return None;
        }
        if stub.op_kind == IrOpKind::Throw {
            return Some(MatchedOp {
                kind: IrOpKind::Throw,
                form: SpeculationForm::Runtime,
                byte_ranges: span,
                detail: OpDetail::None,
                pattern_id: "control.throw.runtime",
                emitter_ref: stub.emitter_ref,
            });
        }
        if stub.family == "TailCallOperation" {
            return Some(MatchedOp {
                kind: IrOpKind::TailCall,
                form: stub.speculation_form,
                byte_ranges: span,
                detail: OpDetail::None,
                pattern_id: "call.tail.closed",
                emitter_ref: stub.emitter_ref,
            });
        }
        let pat = match stub.op_kind {
            IrOpKind::Call => "call.value.closed",
            IrOpKind::Construct => "call.construct.closed",
            IrOpKind::CallBuiltin => "call.builtin.closed",
            _ => "call.runtime",
        };
        return Some(MatchedOp {
            kind: stub.op_kind,
            form: stub.speculation_form,
            byte_ranges: span,
            detail: stub
                .runtime_op
                .map(|r| OpDetail::RuntimeOp {
                    name: r.to_string(),
                })
                .unwrap_or(OpDetail::None),
            pattern_id: pat,
            emitter_ref: stub.emitter_ref,
        });
    }

    match &resolved.kind {
        CallTargetKind::RuntimeOperation { name, .. } => {
            if name.contains("Throw") || name.contains("Stop") {
                return Some(MatchedOp {
                    kind: IrOpKind::Throw,
                    form: SpeculationForm::Runtime,
                    byte_ranges: span,
                    detail: OpDetail::RuntimeOp { name: name.clone() },
                    pattern_id: "control.throw.runtime",
                    emitter_ref: "AOTExceptionEmitter.cpp:396",
                });
            }
            if let Some((kind, form)) = map_runtime_op_to_ir(name) {
                return Some(MatchedOp {
                    kind,
                    form,
                    byte_ranges: span,
                    detail: OpDetail::RuntimeOp { name: name.clone() },
                    pattern_id: "call.runtime",
                    emitter_ref: "AOTStubsOperations.cpp:104",
                });
            }
            return None;
        }
        CallTargetKind::Function {
            function_index,
            name,
            ..
        } => {
            return Some(MatchedOp {
                kind: IrOpKind::TailCall,
                form: SpeculationForm::Open,
                byte_ranges: span,
                detail: OpDetail::FunctionTarget {
                    name: name.clone(),
                    function_index: Some(*function_index),
                },
                pattern_id: "call.tail.closed",
                emitter_ref: "AOTCallEmitter.cpp:162",
            });
        }
        _ => {}
    }

    if let Some(stub) = shared_stubs.get_by_abs(target_u32) {
        if stub.op_kind == IrOpKind::Throw {
            return Some(MatchedOp {
                kind: IrOpKind::Throw,
                form: SpeculationForm::Runtime,
                byte_ranges: span,
                detail: OpDetail::None,
                pattern_id: "control.throw.runtime",
                emitter_ref: stub.emitter_ref,
            });
        }
        if stub.family == "TailCallOperation" {
            return Some(MatchedOp {
                kind: IrOpKind::TailCall,
                form: stub.speculation_form,
                byte_ranges: span,
                detail: OpDetail::None,
                pattern_id: "call.tail.closed",
                emitter_ref: stub.emitter_ref,
            });
        }
        return Some(MatchedOp {
            kind: stub.op_kind,
            form: stub.speculation_form,
            byte_ranges: span,
            detail: OpDetail::None,
            pattern_id: "call.runtime",
            emitter_ref: stub.emitter_ref,
        });
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn step_and_match_inline(
    insns: &[DecodedInsn],
    idx: usize,
    regs: &mut [RegState; 31],
    consumed: &mut [bool],
    rare_blocks: &HashMap<u32, RareBlockInfo>,
    func: &CatalogFunction,
    constants: &ConstantResolver<'_>,
    text: &ImageTextResolver<'_>,
    rt_ptr_off: i64,
) -> Option<MatchedOp> {
    let di = &insns[idx];
    let insn = &di.insn;
    let layout = constants.layout();

    match insn.opcode {
        Opcode::MOVZ => {
            if let Some((rd, val)) = decode_movz(insn)
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState {
                    imm: Some(val),
                    ..Default::default()
                };
                if matches!(insn.operands[0], Operand::Register(SizeCode::X, _))
                    && matches!(val, 0x0a | 0x02 | 0x06 | 0x07)
                {
                    consumed[idx] = true;
                }
            }
            None
        }
        Opcode::MOVN => {
            if let Some((rd, val)) = decode_movn(insn)
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState {
                    imm: Some(val),
                    ..Default::default()
                };
            }
            None
        }
        Opcode::MOVK => {
            if let Some((rd, shift, imm16)) = decode_movk(insn)
                && (rd as usize) < 31
                && let Some(prev) = regs[rd as usize].imm
            {
                let next = (prev & !(0xffffu64 << shift)) | ((imm16 as u64) << shift);
                regs[rd as usize].imm = Some(next);
                if shift == 48 {
                    let top = next >> 48;
                    if top == 0xfffe || (0x0002..=0xfffc).contains(&top) {
                        consumed[idx] = true;
                    }
                }
            }
            None
        }
        Opcode::ADR | Opcode::ADRP => {
            if let (Some(rd), Operand::PCOffset(delta)) =
                (reg_index(&insn.operands[0]), &insn.operands[1])
                && (rd as usize) < 31
            {
                let base = if matches!(insn.opcode, Opcode::ADRP) {
                    ((di.code_off as i64) & !0xfff).checked_add(*delta)
                } else {
                    (di.code_off as i64).checked_add(*delta)
                };
                regs[rd as usize] = RegState {
                    pc_addr: base,
                    ..Default::default()
                };
            }
            None
        }
        Opcode::ADD | Opcode::ADDS | Opcode::SUB | Opcode::SUBS => {
            let is_sub = matches!(insn.opcode, Opcode::SUB | Opcode::SUBS);
            let rd = reg_index(&insn.operands[0])?;
            let rn = reg_index(&insn.operands[1]);
            let rm = any_reg_index(&insn.operands[2]);
            let imm = imm_operand(&insn.operands[2]);

            // `SUBS xzr/wzr, rn, op` == `CMP`, `ADDS xzr/wzr, rn, op` == `CMN`.
            if rd == 31
                && matches!(insn.opcode, Opcode::SUBS | Opcode::ADDS)
                && matches!(insn.operands[0], Operand::Register(_, 31))
            {
                // 0. Stack-limit check (`cmp sp, xT`) or `Unbox` `cmp xV, x27` -> `add xV, xV, x27; fmov`.
                if rn == Some(31) || rm == Some(31) {
                    consumed[idx] = true;
                    consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                    return None;
                }
                if is_sxtw_compare(&insn.operands[2]) {
                    consumed[idx] = true;
                    consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                    return None;
                }
                // 1. `cmp xV, x27` -> `Unbox` / `CheckProof` (`None`), or `TypeTest` (`IsNumber`) when non-trap slow path.
                if rn == Some(27) || rm == Some(27) {
                    consumed[idx] = true;
                    let is_unbox_or_trap =
                        insns[idx + 1..insns.len().min(idx + 8)].iter().any(|n| {
                            (matches!(n.insn.opcode, Opcode::ADD)
                                && (reg_index(&n.insn.operands[1]) == Some(27)
                                    || any_reg_index(&n.insn.operands[2]) == Some(27)))
                                || matches!(n.insn.opcode, Opcode::SCVTF | Opcode::UCVTF)
                        }) || insns.get(idx + 1).is_some_and(|br| {
                            is_cond_branch(&br.insn)
                                && branch_target_func_off(br, func.code_start, func.code_end)
                                    .is_some_and(|t| {
                                        rare_blocks.get(&t).is_some_and(|rb| rb.is_pure_trap)
                                    })
                        });
                    if is_unbox_or_trap {
                        consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                        return None;
                    }
                    let mut spans = vec![(di.func_off, di.func_off + 4)];
                    if let Some((b_end, rare_span)) =
                        consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed)
                    {
                        spans[0].1 = b_end;
                        if let Some(rs) = rare_span {
                            spans.push(rs);
                        }
                    }
                    return Some(MatchedOp {
                        kind: IrOpKind::TypeTest,
                        form: SpeculationForm::Open,
                        byte_ranges: spans,
                        detail: OpDetail::TypeGuard {
                            tested: "IsNumber".to_string(),
                        },
                        pattern_id: "op.typetest.open",
                        emitter_ref: "AOTTypeTestEmitter.cpp:121",
                    });
                }
                // 2. `cmp wT, #imm` on a loaded `JSType`/`IndexingType`/`StructureID` register -> `TypeTest`
                //    (unless it immediately follows a `CallBuiltin` return check trapping at `StopAtNativeResult`).
                if let Some(rn_idx) = rn
                    && (rn_idx as usize) < 31
                    && (regs[rn_idx as usize].is_cell_type_byte
                        || regs[rn_idx as usize].is_indexing_type_byte
                        || regs[rn_idx as usize].is_structure_word)
                {
                    consumed[idx] = true;
                    let after_bl = insns[idx.saturating_sub(7)..idx]
                        .iter()
                        .any(|n| matches!(n.insn.opcode, Opcode::BL | Opcode::BLR));
                    let hits_pure_trap = after_bl
                        && imm == Some(2)
                        && insns.get(idx + 1).is_some_and(|br| {
                            is_cond_branch(&br.insn)
                                && branch_target_func_off(br, func.code_start, func.code_end)
                                    .is_some_and(|t| {
                                        rare_blocks.get(&t).is_some_and(|rb| rb.is_pure_trap)
                                    })
                        });
                    if hits_pure_trap {
                        consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                        return None;
                    }
                    let mut spans = vec![(di.func_off, di.func_off + 4)];
                    if let Some((b_end, rare_span)) =
                        consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed)
                    {
                        spans[0].1 = b_end;
                        if let Some(rs) = rare_span {
                            spans.push(rs);
                        }
                    }
                    return Some(MatchedOp {
                        kind: IrOpKind::TypeTest,
                        form: SpeculationForm::Open,
                        byte_ranges: spans,
                        detail: OpDetail::TypeGuard {
                            tested: "ShapeOrCellType".to_string(),
                        },
                        pattern_id: "op.typetest.open",
                        emitter_ref: "AOTTypeTestEmitter.cpp:121",
                    });
                }
                // 3. `cmp xzr, xR, lsr #31; b.ne ...` (`Box` Int32 range check) or `cmn wT, #imm; b.ne` (sentinel guard).
                if (rn == Some(31) && is_sub)
                    || (!is_sub
                        && matches!(insns.get(idx + 1).map(|d| &d.insn), Some(b) if is_cond_branch(b)))
                {
                    consumed[idx] = true;
                    consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                    return None;
                }
                // 4. `cmp` followed by a conditional branch to a pure-trap rare block (CheckProof / Unreachable).
                if let Some(br) = insns.get(idx + 1)
                    && is_cond_branch(&br.insn)
                    && let Some(t) = branch_target_func_off(br, func.code_start, func.code_end)
                    && rare_blocks.get(&t).is_some_and(|rb| rb.is_pure_trap)
                {
                    consumed[idx] = true;
                    consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                    return None;
                }
                // 5. `Switch` cascade (`cmp wR, #k; b.eq; cmp wR, #k2; b.eq...`) -> ONE `Branch`.
                if rn.is_some()
                    && imm.is_some()
                    && let Some(br1) = insns.get(idx + 1)
                    && is_cond_branch(&br1.insn)
                    && let Some(cmp2) = insns.get(idx + 2)
                    && matches!(cmp2.insn.opcode, Opcode::SUBS)
                    && matches!(cmp2.insn.operands[0], Operand::Register(_, 31))
                    && reg_index(&cmp2.insn.operands[1]) == rn
                    && imm_operand(&cmp2.insn.operands[2]).is_some()
                    && insns.get(idx + 3).is_some_and(|b| is_cond_branch(&b.insn))
                {
                    let mut end_idx = idx + 2;
                    while end_idx + 1 < insns.len()
                        && matches!(insns[end_idx].insn.opcode, Opcode::SUBS)
                        && matches!(insns[end_idx].insn.operands[0], Operand::Register(_, 31))
                        && reg_index(&insns[end_idx].insn.operands[1]) == rn
                        && is_cond_branch(&insns[end_idx + 1].insn)
                    {
                        end_idx += 2;
                    }
                    consumed[idx..end_idx].fill(true);
                    return Some(MatchedOp {
                        kind: IrOpKind::Branch,
                        form: SpeculationForm::Open,
                        byte_ranges: vec![(di.func_off, insns[end_idx - 1].func_off + 4)],
                        detail: OpDetail::None,
                        pattern_id: "control.branch.arm64",
                        emitter_ref: "AOTControlEmitter.h:27",
                    });
                }
                // 6. `cmp` followed by `cset` (`CSINC xD, xzr, xzr, cond`) OR non-rare `Bcc` (JS Compare).
                consumed[idx] = true;
                let mut end_off = di.func_off + 4;
                if let Some(next_di) = insns.get(idx + 1) {
                    if matches!(next_di.insn.opcode, Opcode::CSINC)
                        && matches!(next_di.insn.operands[1], Operand::Register(_, 31))
                        && matches!(next_di.insn.operands[2], Operand::Register(_, 31))
                    {
                        consumed[idx + 1] = true;
                        end_off = next_di.func_off + 4;
                        if let Some(cset_rd) = reg_index(&next_di.insn.operands[0])
                            && (cset_rd as usize) < 31
                        {
                            regs[cset_rd as usize] = RegState::default();
                        }
                    } else if is_cond_branch(&next_di.insn) {
                        consumed[idx + 1] = true;
                        end_off = next_di.func_off + 4;
                    }
                }
                return Some(MatchedOp {
                    kind: IrOpKind::Compare,
                    form: SpeculationForm::Open,
                    byte_ranges: vec![(di.func_off, end_off)],
                    detail: OpDetail::CompareOp {
                        op: (if is_sub { "Compare" } else { "Cmn" }).to_string(),
                    },
                    pattern_id: "op.compare.open",
                    emitter_ref: "AOTOperatorEmitterComparisons.cpp:133",
                });
            }
            if (rd as usize) >= 31 {
                return None;
            }

            // `x27` (`numberTagRegister`) boxes/unboxes integers/doubles -> `Box`/`Unbox`/`Integer` scaffolding.
            if rn == Some(27) || rm == Some(27) {
                regs[rd as usize] = RegState::default();
                consumed[idx] = true;
                return None;
            }

            // Preserve `is_cell_type_byte` / `is_indexing_type_byte` across range subtract (`sub wT, wType, #first`).
            if is_sub
                && imm.is_some()
                && let Some(rn_idx) = rn
                && (rn_idx as usize) < 31
                && (regs[rn_idx as usize].is_cell_type_byte
                    || regs[rn_idx as usize].is_indexing_type_byte)
                && matches!(
                    insns.get(idx + 1).map(|n| n.insn.opcode),
                    Some(Opcode::SUBS)
                )
            {
                regs[rd as usize] = regs[rn_idx as usize];
                consumed[idx] = true;
                return None;
            }

            // Handle `x26` address arithmetic (statics / siteCaches / etc.) without emitting `Arith`.
            if let (Some(rn_val), Some(imm_val)) = (rn, imm) {
                let simm = if is_sub {
                    -(imm_val as i64)
                } else {
                    imm_val as i64
                };
                if rn_val == 26 {
                    regs[rd as usize] = RegState {
                        x26_off: Some(simm),
                        x26_start_off: Some(di.func_off),
                        ..Default::default()
                    };
                    return None;
                }
                if (rn_val as usize) < 31 {
                    let base = regs[rn_val as usize];
                    if let Some(xo) = base.x26_off {
                        regs[rd as usize] = RegState {
                            x26_off: Some(xo.wrapping_add(simm)),
                            x26_start_off: base.x26_start_off.or(Some(di.func_off)),
                            ..Default::default()
                        };
                        return None;
                    }
                    if let Some(p) = base.pc_addr {
                        regs[rd as usize] = RegState {
                            pc_addr: Some(p.wrapping_add(simm)),
                            ..Default::default()
                        };
                        return None;
                    }
                }
            }
            // Skip SP / FP / LinkRegister frame arithmetic.
            if rd == 31 || rd == 29 || rn == Some(31) || rn == Some(29) {
                regs[rd as usize] = RegState::default();
                return None;
            }

            regs[rd as usize] = RegState::default();
            consumed[idx] = true;
            Some(MatchedOp {
                kind: IrOpKind::Arith,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::ArithOp {
                    op: (if is_sub { "Sub" } else { "Add" }).to_string(),
                },
                pattern_id: "op.arith.open",
                emitter_ref: "AOTOperatorEmitterArithmetic.cpp:117",
            })
        }
        Opcode::MUL
        | Opcode::SMULL
        | Opcode::UMULL
        | Opcode::SDIV
        | Opcode::UDIV
        | Opcode::MSUB
        | Opcode::FADD
        | Opcode::FSUB
        | Opcode::FMUL
        | Opcode::FDIV
        | Opcode::FNEG => {
            if let Some(rd) = reg_index(&insn.operands[0])
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState::default();
            }
            consumed[idx] = true;
            let op_name = match insn.opcode {
                Opcode::MUL | Opcode::SMULL | Opcode::UMULL | Opcode::FMUL => "Mul",
                Opcode::SDIV | Opcode::UDIV | Opcode::FDIV => "Div",
                Opcode::FADD => "Add",
                Opcode::FSUB => "Sub",
                Opcode::FNEG => "Negate",
                _ => "Arith",
            };
            Some(MatchedOp {
                kind: IrOpKind::Arith,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::ArithOp {
                    op: op_name.to_string(),
                },
                pattern_id: "op.arith.open",
                emitter_ref: "AOTOperatorEmitterArithmetic.cpp:117",
            })
        }
        Opcode::ORR
        | Opcode::AND
        | Opcode::ANDS
        | Opcode::EOR
        | Opcode::LSLV
        | Opcode::LSRV
        | Opcode::ASRV
        | Opcode::ORN
        | Opcode::EON => {
            if let Some(rd) = reg_index(&insn.operands[0]) {
                // `ANDS xzr/wzr, xV, ...` == `tst xV, ...`
                if rd == 31
                    && matches!(insn.opcode, Opcode::ANDS)
                    && matches!(insn.operands[0], Operand::Register(_, 31))
                {
                    consumed[idx] = true;
                    let op2_reg = any_reg_index(&insn.operands[2]);
                    let op1_reg = reg_index(&insn.operands[1]);
                    let imm2 = imm_operand(&insn.operands[2]);
                    let is_cell_tst = op2_reg == Some(28)
                        || op1_reg == Some(28)
                        || imm2 == Some(0xfffe_0000_0000_0000);
                    let is_type_tst = op1_reg.is_some_and(|r| {
                        (r as usize) < 31
                            && (regs[r as usize].is_cell_type_byte
                                || regs[r as usize].is_indexing_type_byte
                                || regs[r as usize].is_structure_word)
                    });
                    if is_cell_tst || is_type_tst {
                        let is_unbox_seq = imm2 == Some(0xfffe_0000_0000_0000)
                            && insns[idx + 1..insns.len().min(idx + 5)].iter().any(|n| {
                                matches!(n.insn.opcode, Opcode::ADD)
                                    && (reg_index(&n.insn.operands[1]) == Some(27)
                                        || any_reg_index(&n.insn.operands[2]) == Some(27))
                            });
                        // If `tst xV, x28` is immediately followed by `[xV, #5]/#4/#0` cell-type check,
                        // consume `tst` + guard branch so the compound `TypeTest` emits ONE op, not two.
                        let is_cell_header_follows = op2_reg == Some(28)
                            && op1_reg.is_some()
                            && insns[idx + 1..insns.len().min(idx + 6)].iter().any(|n| {
                                mem_base_disp_of_load(&n.insn).is_some_and(|(b, d)| {
                                    Some(b) == op1_reg && matches!(d, 0 | 4 | 5)
                                })
                            });
                        if is_unbox_seq || is_cell_header_follows {
                            consume_trailing_guard_branch(
                                insns,
                                idx + 1,
                                func,
                                rare_blocks,
                                consumed,
                            );
                            return None;
                        }
                        let mut spans = vec![(di.func_off, di.func_off + 4)];
                        if let Some((b_end, rare_span)) = consume_trailing_guard_branch(
                            insns,
                            idx + 1,
                            func,
                            rare_blocks,
                            consumed,
                        ) {
                            spans[0].1 = b_end;
                            if let Some(rs) = rare_span {
                                spans.push(rs);
                            }
                        }
                        return Some(MatchedOp {
                            kind: IrOpKind::TypeTest,
                            form: SpeculationForm::Open,
                            byte_ranges: spans,
                            detail: OpDetail::TypeGuard {
                                tested: if is_cell_tst {
                                    "IsCell".to_string()
                                } else {
                                    "ShapeOrCellType".to_string()
                                },
                            },
                            pattern_id: "op.typetest.open",
                            emitter_ref: "AOTTypeTestEmitter.cpp:240",
                        });
                    }
                    if let Some(br) = insns.get(idx + 1)
                        && is_cond_branch(&br.insn)
                        && let Some(t) = branch_target_func_off(br, func.code_start, func.code_end)
                        && rare_blocks.contains_key(&t)
                    {
                        consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                        return None;
                    }
                    let mut end_off = di.func_off + 4;
                    if let Some(br) = insns.get(idx + 1)
                        && is_cond_branch(&br.insn)
                    {
                        consumed[idx + 1] = true;
                        end_off = br.func_off + 4;
                    }
                    return Some(MatchedOp {
                        kind: IrOpKind::Compare,
                        form: SpeculationForm::Open,
                        byte_ranges: vec![(di.func_off, end_off)],
                        detail: OpDetail::CompareOp {
                            op: "Test".to_string(),
                        },
                        pattern_id: "op.compare.open",
                        emitter_ref: "AOTOperatorEmitterComparisons.cpp:133",
                    });
                }

                if (rd as usize) < 31 {
                    // `mov rd, rm` (`orr rd, xzr, rm`): propagate register state.
                    if matches!(insn.opcode, Opcode::ORR)
                        && reg_index(&insn.operands[1]) == Some(31)
                    {
                        if let Some(rm) = reg_index(&insn.operands[2])
                            && (rm as usize) < 31
                        {
                            if rm == 28
                                && matches!(insn.operands[0], Operand::Register(SizeCode::X, _))
                            {
                                regs[rd as usize] = RegState::default();
                                consumed[idx] = true;
                                return None;
                            }
                            regs[rd as usize] = regs[rm as usize];
                        } else {
                            regs[rd as usize] = RegState::default();
                        }
                        return None;
                    }
                    // `and wK, wK, #0x1ff0` (`propertyCaches` hash-probe mask): fold probe -> load/store as `PropGet`/`ElemSet`.
                    if matches!(insn.opcode, Opcode::AND)
                        && imm_operand(&insn.operands[2]) == Some(0x1ff0)
                        && let Some(matched) =
                            try_match_property_cache_probe(insns, idx, func, rare_blocks, consumed)
                    {
                        regs[rd as usize] = RegState::default();
                        return Some(matched);
                    }
                    // `and wT, wType, #mask` on indexing/cell type byte: keep flag and suppress `Bitwise`.
                    if matches!(insn.opcode, Opcode::AND)
                        && let Some(rn) = reg_index(&insn.operands[1])
                        && (rn as usize) < 31
                        && (regs[rn as usize].is_indexing_type_byte
                            || regs[rn as usize].is_cell_type_byte)
                    {
                        regs[rd as usize] = regs[rn as usize];
                        consumed[idx] = true;
                        return None;
                    }
                    // Suppress internal packing / decoding / tagging (`StubKey` in `x9`, `structureIDBase`, `x27`/`x28` tag masks).
                    let op1 = reg_index(&insn.operands[1]);
                    let op2 = any_reg_index(&insn.operands[2]);
                    let is_internal_mask = rd == 9
                        || op1 == Some(27)
                        || op1 == Some(28)
                        || op1 == Some(31)
                        || op2 == Some(27)
                        || op2 == Some(28)
                        || op1.is_some_and(|r| {
                            (r as usize) < 31 && regs[r as usize].is_structure_base
                        })
                        || op2.is_some_and(|r| {
                            (r as usize) < 31 && regs[r as usize].is_structure_base
                        })
                        || imm_operand(&insn.operands[2]).is_some_and(|v| {
                            v == 0xfffe_0000_0000_0000
                                || v == 0xffff_ffff_ffff_fff7
                                || v == 0x0002_0000_0000_0000
                        });
                    if is_internal_mask {
                        regs[rd as usize] = RegState::default();
                        consumed[idx] = true;
                        return None;
                    }
                    regs[rd as usize] = RegState::default();
                }
            }
            consumed[idx] = true;
            let op_name = match insn.opcode {
                Opcode::AND | Opcode::ANDS => "BitAnd",
                Opcode::ORR | Opcode::ORN => "BitOr",
                Opcode::EOR | Opcode::EON => "BitXor",
                Opcode::LSLV => "LShift",
                Opcode::LSRV => "URShift",
                Opcode::ASRV => "RShift",
                _ => "Bitwise",
            };
            Some(MatchedOp {
                kind: IrOpKind::Bitwise,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::ArithOp {
                    op: op_name.to_string(),
                },
                pattern_id: "op.bitwise.open",
                emitter_ref: "AOTOperatorEmitterBitwise.cpp:44",
            })
        }
        Opcode::FABS
        | Opcode::FSQRT
        | Opcode::FRINTN
        | Opcode::FRINTP
        | Opcode::FRINTM
        | Opcode::FRINTZ
        | Opcode::FRINTA
        | Opcode::FMAX
        | Opcode::FMIN => {
            if let Some(rd) = reg_index(&insn.operands[0])
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState::default();
            }
            let (name, eref) = match insn.opcode {
                Opcode::FABS => ("MathAbs", "AOTMathBuiltinEmitter.cpp:98"),
                Opcode::FSQRT => ("MathSqrt", "AOTMathBuiltinEmitter.cpp:123"),
                Opcode::FMAX => ("MathMax", "AOTMathBuiltinEmitter.cpp:252"),
                Opcode::FMIN => ("MathMin", "AOTMathBuiltinEmitter.cpp:252"),
                _ => ("MathFloor", "AOTMathBuiltinEmitter.cpp:78"),
            };
            consumed[idx] = true;
            Some(MatchedOp {
                kind: IrOpKind::CallBuiltin,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::BuiltinName {
                    name: name.to_string(),
                },
                pattern_id: "call.builtin.inline",
                emitter_ref: eref,
            })
        }
        Opcode::FJCVTZS => {
            if let Some(rd) = reg_index(&insn.operands[0])
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState::default();
            }
            // Collapse `fjcvtzs` + `csinv`/`fcvtzs`/`cmp`/`cset`/`tst`/`b.cc` into ONE `Convert`.
            let mut end_idx = idx + 1;
            for look in (idx + 1)..insns.len().min(idx + 9) {
                match insns[look].insn.opcode {
                    Opcode::CSINV | Opcode::FCVTZS | Opcode::CSINC => {
                        end_idx = look + 1;
                    }
                    Opcode::SUBS | Opcode::ANDS
                        if matches!(insns[look].insn.operands[0], Operand::Register(_, 31)) =>
                    {
                        end_idx = look + 1;
                    }
                    _ if is_cond_branch(&insns[look].insn) => {
                        end_idx = look + 1;
                        if let Some(t) =
                            branch_target_func_off(&insns[look], func.code_start, func.code_end)
                            && let Some(rb) = rare_blocks.get(&t)
                            && rb.is_pure_trap
                        {
                            mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
                        }
                        break;
                    }
                    _ => break,
                }
            }
            consumed[idx..end_idx].fill(true);
            Some(MatchedOp {
                kind: IrOpKind::Convert,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, insns[end_idx - 1].func_off + 4)],
                detail: OpDetail::None,
                pattern_id: "op.convert.open",
                emitter_ref: "AOTConversionEmitter.cpp:173",
            })
        }
        Opcode::SCVTF
        | Opcode::UCVTF
        | Opcode::FCVTZS
        | Opcode::FCVTZU
        | Opcode::SBFM
        | Opcode::UBFM
        | Opcode::EXTR => {
            if let Some(rd) = reg_index(&insn.operands[0])
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState::default();
            }
            consumed[idx] = true;
            Some(MatchedOp {
                kind: IrOpKind::Convert,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::None,
                pattern_id: "op.convert.open",
                emitter_ref: "AOTConversionEmitter.cpp:173",
            })
        }
        Opcode::FCMP | Opcode::FCMPE => {
            // Self-compare `fcmp dN, dN` is an internal NaN check inside `Unbox`/`NumberToInteger`.
            if insn.operands[0] == insn.operands[1] {
                consumed[idx] = true;
                consume_trailing_guard_branch(insns, idx + 1, func, rare_blocks, consumed);
                return None;
            }
            consumed[idx] = true;
            let mut end_off = di.func_off + 4;
            if let Some(next_di) = insns.get(idx + 1)
                && ((matches!(next_di.insn.opcode, Opcode::CSINC)
                    && matches!(next_di.insn.operands[1], Operand::Register(_, 31))
                    && matches!(next_di.insn.operands[2], Operand::Register(_, 31)))
                    || is_cond_branch(&next_di.insn))
            {
                consumed[idx + 1] = true;
                end_off = next_di.func_off + 4;
            }
            Some(MatchedOp {
                kind: IrOpKind::Compare,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, end_off)],
                detail: OpDetail::CompareOp {
                    op: "FloatCompare".to_string(),
                },
                pattern_id: "op.compare.open",
                emitter_ref: "AOTOperatorEmitterComparisons.cpp:133",
            })
        }
        Opcode::LDR
        | Opcode::LDUR
        | Opcode::LDRB
        | Opcode::LDRH
        | Opcode::LDRSW
        | Opcode::LDRSH
        | Opcode::LDRSB
        | Opcode::LDURB
        | Opcode::LDURH => {
            let rd = reg_index(&insn.operands[0]);
            // PC-relative constant pool load.
            if let Operand::PCOffset(delta) = insn.operands[1]
                && let Some(target) = (di.code_off as i64).checked_add(delta)
                && target >= 0
                && constants.is_in_constant_pool(target as u32)
            {
                if let Some(rd) = rd
                    && (rd as usize) < 31
                {
                    regs[rd as usize] = RegState::default();
                }
                consumed[idx] = true;
                let (is_simd, _) = load_reg_width(&insn.operands[0]);
                if is_simd {
                    return None;
                }
                let detail = constants
                    .describe_literal_load(target as u32, is_simd, 64)
                    .map(|s| OpDetail::NumberValue { value: s })
                    .unwrap_or(OpDetail::None);
                return Some(MatchedOp {
                    kind: IrOpKind::Constant,
                    form: SpeculationForm::Open,
                    byte_ranges: vec![(di.func_off, di.func_off + 4)],
                    detail,
                    pattern_id: "const.key.closed",
                    emitter_ref: "AOTConstantEmitter.cpp:111",
                });
            }

            if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                let mut total_x26: Option<(i64, u32)> = None;
                if base == 26 {
                    total_x26 = Some((disp, di.func_off));
                } else if (base as usize) < 31 {
                    let st = regs[base as usize];
                    if st.is_rt_table {
                        if let Some(rd) = rd
                            && (rd as usize) < 31
                            && let Ok(off) = u32::try_from(disp)
                        {
                            regs[rd as usize] = RegState {
                                rt_entry_off: Some(off),
                                ..Default::default()
                            };
                        }
                        return None;
                    }
                    if let Some(xo) = st.x26_off {
                        total_x26 = Some((
                            xo.wrapping_add(disp),
                            st.x26_start_off.unwrap_or(di.func_off),
                        ));
                    }
                    if let Some(p) = st.pc_addr
                        && let Ok(addr) = u32::try_from(p.wrapping_add(disp))
                        && constants.is_in_constant_pool(addr)
                    {
                        if let Some(rd) = rd
                            && (rd as usize) < 31
                        {
                            regs[rd as usize] = RegState::default();
                        }
                        consumed[idx] = true;
                        let (is_simd, _) = load_reg_width(&insn.operands[0]);
                        if is_simd {
                            return None;
                        }
                        return Some(MatchedOp {
                            kind: IrOpKind::Constant,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::None,
                            pattern_id: "const.key.closed",
                            emitter_ref: "AOTConstantEmitter.cpp:111",
                        });
                    }
                }

                if let Some((x26_off, start_off)) = total_x26 {
                    if let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize] = RegState::default();
                        if x26_off == rt_ptr_off {
                            regs[rd as usize].is_rt_table = true;
                            return None;
                        }
                        if x26_off >= layout.builtins_offset
                            && x26_off < layout.builtin_bindings_offset
                        {
                            regs[rd as usize].is_builtins_table = true;
                            return None;
                        }
                        if x26_off == 0x58 {
                            regs[rd as usize].is_single_char_strings = true;
                            return None;
                        }
                        if x26_off == -16 {
                            regs[rd as usize].is_structure_base = true;
                            consumed[idx] = true;
                            return None;
                        }
                        if x26_off == 0x50 {
                            regs[rd as usize].is_closure_cells = true;
                            return None;
                        }
                    }

                    // `builtinCell[N]` load (`InitializeBuiltin` / `GetBuiltinValue` direct slot).
                    if constants
                        .describe_instance_offset(x26_off, text)
                        .is_some_and(|d| d.starts_with("builtinCell"))
                    {
                        let mut end_idx = idx + 1;
                        let mut rare_span = None;
                        if end_idx < insns.len()
                            && matches!(insns[end_idx].insn.opcode, Opcode::CBZ)
                            && let Some(t) = branch_target_func_off(
                                &insns[end_idx],
                                func.code_start,
                                func.code_end,
                            )
                            && let Some(rb) = rare_blocks.get(&t)
                        {
                            mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
                            rare_span = Some((rb.start_off, rb.end_off));
                            end_idx += 1;
                        }
                        consumed[idx..end_idx].fill(true);
                        let mut byte_ranges = vec![(start_off, insns[end_idx - 1].func_off + 4)];
                        if let Some(rs) = rare_span {
                            byte_ranges.push(rs);
                        }
                        let detail = constants
                            .describe_instance_offset(x26_off, text)
                            .map(|name| OpDetail::BuiltinName { name })
                            .unwrap_or(OpDetail::None);
                        return Some(MatchedOp {
                            kind: IrOpKind::Builtin,
                            form: SpeculationForm::Open,
                            byte_ranges,
                            detail,
                            pattern_id: "const.builtin.open",
                            emitter_ref: "AOTConstantEmitter.cpp:122",
                        });
                    }

                    // Module static variable read (`GetModuleVariable` / `RequireModule`)
                    if layout.statics_start < layout.statics_end
                        && x26_off >= layout.statics_start
                        && x26_off < layout.statics_end
                    {
                        let mut end_idx = idx + 1;
                        let mut rare_span = None;
                        if end_idx < insns.len()
                            && matches!(insns[end_idx].insn.opcode, Opcode::CBZ)
                            && let Some(t) = branch_target_func_off(
                                &insns[end_idx],
                                func.code_start,
                                func.code_end,
                            )
                            && let Some(rb) = rare_blocks.get(&t)
                        {
                            mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
                            rare_span = Some((rb.start_off, rb.end_off));
                            end_idx += 1;
                        }
                        consumed[idx..end_idx].fill(true);
                        let mut byte_ranges = vec![(start_off, insns[end_idx - 1].func_off + 4)];
                        if let Some(rs) = rare_span {
                            byte_ranges.push(rs);
                        }
                        let rel = x26_off - layout.statics_start;
                        return Some(MatchedOp {
                            kind: IrOpKind::GlobalGet,
                            form: SpeculationForm::Open,
                            byte_ranges,
                            detail: OpDetail::BindingSlot {
                                slot: format!("static+{rel:#x}"),
                            },
                            pattern_id: "binding.global_get.open",
                            emitter_ref: "AOTBindingEmitter.cpp:74",
                        });
                    }

                    // SiteCache / SiteAnswers read (`PropGet`)
                    if (x26_off >= layout.site_caches_start && x26_off < layout.site_caches_end)
                        || (x26_off >= layout.site_answer_indices_start
                            && x26_off < layout.site_answer_indices_end)
                    {
                        consumed[idx] = true;
                        let key = constants
                            .resolve_site_distance(x26_off, text)
                            .map(|(_, prop)| prop)
                            .unwrap_or_else(|| format!("site+{x26_off:#x}"));
                        return Some(MatchedOp {
                            kind: IrOpKind::PropGet,
                            form: SpeculationForm::Closed,
                            byte_ranges: vec![(start_off, di.func_off + 4)],
                            detail: OpDetail::PropertyKey { key },
                            pattern_id: "access.prop_get.closed_inline_site",
                            emitter_ref: "AOTAccessEmitter.cpp:225",
                        });
                    }

                    // StringCell read (`String`)
                    if x26_off >= layout.string_cells_start && x26_off < layout.string_cells_end {
                        consumed[idx] = true;
                        let str_idx = ((x26_off - layout.string_cells_start) / 4) as u32;
                        let detail = text
                            .resolve_string_constant(str_idx)
                            .map(|s| OpDetail::StringValue { value: s })
                            .unwrap_or(OpDetail::None);
                        return Some(MatchedOp {
                            kind: IrOpKind::String,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(start_off, di.func_off + 4)],
                            detail,
                            pattern_id: "const.string.closed",
                            emitter_ref: "AOTConstantEmitter.cpp:114",
                        });
                    }

                    return None;
                }

                // Non-x26, non-stack loads: check JSCell type/structure guards vs Butterfly vs Slot/Array reads.
                if base != 31 && base != 29 {
                    let base_st = if (base as usize) < 31 {
                        regs[base as usize]
                    } else {
                        RegState::default()
                    };
                    if let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize] = RegState::default();
                    }
                    // `ldur xR, [xSingleCharStrings, #imm]` -> `String`.
                    if base_st.is_single_char_strings {
                        consumed[idx] = true;
                        return Some(MatchedOp {
                            kind: IrOpKind::String,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::None,
                            pattern_id: "const.string.closed",
                            emitter_ref: "AOTConstantEmitter.cpp:114",
                        });
                    }
                    // `ldur xEnv, [x10, #capture_off]` (`calleeGPR` closure capture read of environment ptr).
                    if base_st.is_closure_ptr && disp >= 16 {
                        if let Some(rd) = rd
                            && (rd as usize) < 31
                        {
                            regs[rd as usize].is_env_ptr = true;
                        }
                        consumed[idx] = true;
                        return None;
                    }
                    // `ldur xV, [xEnv, #8..]` (`GetEnvironmentField`).
                    if base_st.is_env_ptr && disp >= 8 {
                        consumed[idx] = true;
                        return Some(MatchedOp {
                            kind: IrOpKind::CaptureGet,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::BindingSlot {
                                slot: format!("env+{disp:#x}"),
                            },
                            pattern_id: "binding.capture_get.open",
                            emitter_ref: "AOTBindingEmitter.cpp:170",
                        });
                    }
                    // `ldursb wT, [xCallee, #0xf]; cmp wT, #0x40; b.lt <slow>` -> inline `CallValue` fast callable check.
                    if disp == 15
                        && matches!(insn.opcode, Opcode::LDURSB | Opcode::LDRSB)
                        && insns.get(idx + 1).is_some_and(|n| {
                            matches!(n.insn.opcode, Opcode::SUBS)
                                && imm_operand(&n.insn.operands[2]) == Some(0x40)
                        })
                    {
                        consumed[idx] = true;
                        consumed[idx + 1] = true;
                        consume_trailing_guard_branch(insns, idx + 2, func, rare_blocks, consumed);
                        return None;
                    }
                    // TypedArray element read (`[xVec, #imm]` on tracked vector).
                    if base_st.is_typed_array_vector && disp >= 0 {
                        consumed[idx] = true;
                        return Some(MatchedOp {
                            kind: IrOpKind::ElemGet,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::None,
                            pattern_id: "access.elem_get.open",
                            emitter_ref: "AOTElementAccessEmitterTypedArrays.cpp:83",
                        });
                    }
                    // `ldur xVec, [xTA, #0x10]` (`JSArrayBufferView_vector`) when preceded by TypedArray length/mode check.
                    if disp == 0x10
                        && matches!(insn.opcode, Opcode::LDR | Opcode::LDUR)
                        && matches!(insn.operands[0], Operand::Register(SizeCode::X, _))
                        && insns[idx.saturating_sub(8)..idx].iter().any(|p| {
                            mem_base_disp_of_load(&p.insn)
                                .is_some_and(|(b, d)| b == base && (d == 0x18 || d == 0x28))
                        })
                        && let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize].is_typed_array_vector = true;
                        consumed[idx] = true;
                        return Some(MatchedOp {
                            kind: IrOpKind::PropGet,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::PropertyKey {
                                key: "vector".to_string(),
                            },
                            pattern_id: "access.prop_get.open_slot",
                            emitter_ref: "AOTElementAccessEmitterTypedArrays.cpp:71",
                        });
                    }
                    // `ldurb wT, [xCell, #5]` (`JSCell::typeInfoTypeOffset == 5`) -> record state for compound `TypeTest`.
                    if disp == 5
                        && matches!(insn.opcode, Opcode::LDURB | Opcode::LDRB)
                        && let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize].is_cell_type_byte = true;
                        consumed[idx] = true;
                        // If immediately followed by `tbz`/`tbnz` or `cmp`/`tst` + branch, let that emit ONE `TypeTest`.
                        let has_followup =
                            insns[idx + 1..insns.len().min(idx + 5)].iter().any(|n| {
                                matches!(
                                    n.insn.opcode,
                                    Opcode::SUBS | Opcode::ANDS | Opcode::TBZ | Opcode::TBNZ
                                )
                            });
                        if has_followup {
                            return None;
                        }
                        return Some(MatchedOp {
                            kind: IrOpKind::TypeTest,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::TypeGuard {
                                tested: "CellType".to_string(),
                            },
                            pattern_id: "op.typetest.open",
                            emitter_ref: "AOTTypeTestEmitter.cpp:240",
                        });
                    }
                    // `ldurb wT, [xCell, #4]` (`indexingTypeAndMisc`) or `ldur wS, [xCell, #0]` (`structureID`).
                    if ((disp == 4 && matches!(insn.opcode, Opcode::LDURB | Opcode::LDRB))
                        || (disp == 0
                            && matches!(insn.operands[0], Operand::Register(SizeCode::W, _))))
                        && let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        if disp == 4 {
                            regs[rd as usize].is_indexing_type_byte = true;
                        } else {
                            regs[rd as usize].is_structure_word = true;
                        }
                        consumed[idx] = true;
                        return None;
                    }
                    // `ldur wL, [xButterfly, #-8]` (`Butterfly::offsetOfPublicLength == -8`).
                    if disp == -8
                        && (base as usize) < 31
                        && regs[base as usize].is_butterfly_of.is_some()
                    {
                        consumed[idx] = true;
                        return Some(MatchedOp {
                            kind: IrOpKind::PropGet,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::PropertyKey {
                                key: "length".to_string(),
                            },
                            pattern_id: "access.prop_get.open_length",
                            emitter_ref: "AOTElementAccessEmitter.cpp:168",
                        });
                    }
                    // `ldr xBuf, [xObj, #8]` (`JSObject::butterflyOffset() == 8`).
                    if disp == 8
                        && matches!(insn.opcode, Opcode::LDR | Opcode::LDUR)
                        && let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize].is_butterfly_of = Some(base);
                        return None;
                    }
                    // Inline slot read (`GetSlot`, 64-bit `[xObj, #16..]` or negative butterfly offset).
                    if (disp >= 16 || disp <= -16)
                        && matches!(insn.opcode, Opcode::LDR | Opcode::LDUR)
                        && matches!(insn.operands[0], Operand::Register(SizeCode::X, _))
                    {
                        consumed[idx] = true;
                        return Some(MatchedOp {
                            kind: IrOpKind::PropGet,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(di.func_off, di.func_off + 4)],
                            detail: OpDetail::None,
                            pattern_id: "access.prop_get.open_slot",
                            emitter_ref: "AOTSlotAccessEmitter.cpp:106",
                        });
                    }
                }
            } else if let Some((base, idx_reg)) = mem_base_reg(&insn.operands[1]) {
                if (base as usize) < 31 && regs[base as usize].is_closure_cells {
                    // Singleton closure table lookup: `ldr w1, [xCells, xIdx, lsl #2]; cbz; add; add x1, x25, ...`.
                    let mut end_idx = idx + 1;
                    let mut rare_span = None;
                    for look in (idx + 1)..insns.len().min(idx + 6) {
                        if is_cond_branch(&insns[look].insn) {
                            if let Some(t) =
                                branch_target_func_off(&insns[look], func.code_start, func.code_end)
                                && let Some(rb) = rare_blocks.get(&t)
                            {
                                mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
                                rare_span = Some((rb.start_off, rb.end_off));
                            }
                            end_idx = look + 1;
                        } else if matches!(insns[look].insn.opcode, Opcode::ADD) {
                            end_idx = look + 1;
                        } else {
                            break;
                        }
                    }
                    consumed[idx..end_idx].fill(true);
                    if let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize] = RegState::default();
                    }
                    let mut byte_ranges = vec![(di.func_off, insns[end_idx - 1].func_off + 4)];
                    if let Some(rs) = rare_span {
                        byte_ranges.push(rs);
                    }
                    return Some(MatchedOp {
                        kind: IrOpKind::NewClosure,
                        form: SpeculationForm::Open,
                        byte_ranges,
                        detail: OpDetail::AllocShape {
                            shape: "SingletonClosure".to_string(),
                        },
                        pattern_id: "alloc.closure.closed",
                        emitter_ref: "AOTConstantEmitterClosures.cpp:137",
                    });
                }
                if (base as usize) < 31 && regs[base as usize].is_rt_table {
                    if let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize] = RegState::default();
                        if let Some(off) = regs
                            .get(idx_reg as usize)
                            .and_then(|s| s.imm)
                            .and_then(|v| u32::try_from(v).ok())
                        {
                            regs[rd as usize].rt_entry_off = Some(off);
                        }
                    }
                    return None;
                }
                if base != 26 && base != 31 && base != 29 {
                    let base_st = if (base as usize) < 31 {
                        regs[base as usize]
                    } else {
                        RegState::default()
                    };
                    if let Some(rd) = rd
                        && (rd as usize) < 31
                    {
                        regs[rd as usize] = RegState::default();
                    }
                    consumed[idx] = true;
                    return Some(MatchedOp {
                        kind: IrOpKind::ElemGet,
                        form: SpeculationForm::Open,
                        byte_ranges: vec![(di.func_off, di.func_off + 4)],
                        detail: OpDetail::None,
                        pattern_id: "access.elem_get.open",
                        emitter_ref: if base_st.is_typed_array_vector {
                            "AOTElementAccessEmitterTypedArrays.cpp:83"
                        } else {
                            "AOTElementAccessEmitter.cpp:695"
                        },
                    });
                }
            }

            if let Some(rd) = rd
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState::default();
            }
            None
        }
        Opcode::STR
        | Opcode::STUR
        | Opcode::STRB
        | Opcode::STRH
        | Opcode::STURB
        | Opcode::STURH => {
            if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                if base == 31 || base == 29 {
                    return None;
                }
                let total_x26 = if base == 26 {
                    Some((disp, di.func_off))
                } else if (base as usize) < 31 {
                    regs[base as usize].x26_off.map(|xo| {
                        (
                            xo.wrapping_add(disp),
                            regs[base as usize].x26_start_off.unwrap_or(di.func_off),
                        )
                    })
                } else {
                    None
                };
                if let Some((x26_off, start_off)) = total_x26 {
                    if layout.statics_start < layout.statics_end
                        && x26_off >= layout.statics_start
                        && x26_off < layout.statics_end
                    {
                        consumed[idx] = true;
                        let mut end_off = di.func_off + 4;
                        // Fold trailing card-mark `strb` into the same `PutModuleVariable` op.
                        for k in (idx + 1)..insns.len().min(idx + 5) {
                            if matches!(insns[k].insn.opcode, Opcode::STRB | Opcode::STURB) {
                                for c in &mut consumed[(idx + 1)..=k] {
                                    *c = true;
                                }
                                end_off = insns[k].func_off + 4;
                                break;
                            }
                        }
                        let rel = x26_off - layout.statics_start;
                        return Some(MatchedOp {
                            kind: IrOpKind::GlobalSet,
                            form: SpeculationForm::Open,
                            byte_ranges: vec![(start_off, end_off)],
                            detail: OpDetail::BindingSlot {
                                slot: format!("static+{rel:#x}"),
                            },
                            pattern_id: "binding.global_set.open",
                            emitter_ref: "AOTBindingEmitter.cpp:119",
                        });
                    }
                    return None;
                }
                if (base as usize) < 31 && regs[base as usize].is_env_ptr && disp >= 8 {
                    consumed[idx] = true;
                    return Some(MatchedOp {
                        kind: IrOpKind::CaptureSet,
                        form: SpeculationForm::Open,
                        byte_ranges: vec![(di.func_off, di.func_off + 4)],
                        detail: OpDetail::BindingSlot {
                            slot: format!("env+{disp:#x}"),
                        },
                        pattern_id: "binding.capture_set.open",
                        emitter_ref: "AOTBindingEmitter.cpp:192",
                    });
                }
                if (base as usize) < 31 && regs[base as usize].is_typed_array_vector && disp >= 0 {
                    consumed[idx] = true;
                    return Some(MatchedOp {
                        kind: IrOpKind::ElemSet,
                        form: SpeculationForm::Open,
                        byte_ranges: vec![(di.func_off, di.func_off + 4)],
                        detail: OpDetail::None,
                        pattern_id: "access.elem_set.open",
                        emitter_ref: "AOTElementAccessEmitterTypedArrays.cpp:83",
                    });
                }
                if (disp >= 16 || disp <= -16)
                    && matches!(insn.opcode, Opcode::STR | Opcode::STUR)
                    && matches!(insn.operands[0], Operand::Register(SizeCode::X, _))
                {
                    consumed[idx] = true;
                    return Some(MatchedOp {
                        kind: IrOpKind::PropSet,
                        form: SpeculationForm::Open,
                        byte_ranges: vec![(di.func_off, di.func_off + 4)],
                        detail: OpDetail::None,
                        pattern_id: "access.prop_set.open_slot",
                        emitter_ref: "AOTSlotAccessEmitter.cpp:106",
                    });
                }
            } else if let Some((base, _)) = mem_base_reg(&insn.operands[1])
                && base != 26
                && base != 31
                && base != 29
            {
                consumed[idx] = true;
                return Some(MatchedOp {
                    kind: IrOpKind::ElemSet,
                    form: SpeculationForm::Open,
                    byte_ranges: vec![(di.func_off, di.func_off + 4)],
                    detail: OpDetail::None,
                    pattern_id: "access.elem_set.open",
                    emitter_ref: "AOTElementAccessEmitterStores.cpp:366",
                });
            }
            None
        }
        Opcode::Bcc(_) | Opcode::CBZ | Opcode::CBNZ | Opcode::TBZ | Opcode::TBNZ => {
            if let Some(t) = branch_target_func_off(di, func.code_start, func.code_end) {
                if let Some(rb) = rare_blocks.get(&t) {
                    consumed[idx] = true;
                    if rb.is_pure_trap {
                        mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
                    }
                    return None;
                }
                // Short forward value-selection diamond (inside Box/Unbox/ternary/either):
                if t > di.func_off && t - di.func_off <= 20 {
                    consumed[idx] = true;
                    return None;
                }
            }
            if matches!(insn.opcode, Opcode::TBZ | Opcode::TBNZ)
                && let Some(rt) = reg_index(&insn.operands[0])
                && (rt as usize) < 31
                && (regs[rt as usize].is_indexing_type_byte || regs[rt as usize].is_cell_type_byte)
            {
                consumed[idx] = true;
                return Some(MatchedOp {
                    kind: IrOpKind::TypeTest,
                    form: SpeculationForm::Open,
                    byte_ranges: vec![(di.func_off, di.func_off + 4)],
                    detail: OpDetail::TypeGuard {
                        tested: "ArrayOrCellType".to_string(),
                    },
                    pattern_id: "op.typetest.open",
                    emitter_ref: "AOTTypeTestEmitter.cpp:121",
                });
            }
            consumed[idx] = true;
            Some(MatchedOp {
                kind: IrOpKind::Branch,
                form: SpeculationForm::None,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::None,
                pattern_id: "control.branch.arm64",
                emitter_ref: "AOTControlEmitter.h:27",
            })
        }
        Opcode::BRK => {
            consumed[idx] = true;
            Some(MatchedOp {
                kind: IrOpKind::Throw,
                form: SpeculationForm::Open,
                byte_ranges: vec![(di.func_off, di.func_off + 4)],
                detail: OpDetail::None,
                pattern_id: "control.throw.inline",
                emitter_ref: "AOTThrowEmitter.cpp:209",
            })
        }
        _ => {
            if let Some(rd) = reg_index(&insn.operands[0])
                && (rd as usize) < 31
            {
                regs[rd as usize] = RegState::default();
            }
            None
        }
    }
}

fn try_match_property_cache_probe(
    insns: &[DecodedInsn],
    idx: usize,
    func: &CatalogFunction,
    rare_blocks: &HashMap<u32, RareBlockInfo>,
    consumed: &mut [bool],
) -> Option<MatchedOp> {
    // Open `propertyCaches` lookup/transition probe:
    // `and wK, wK, #0x1ff0` -> `add xT, x26, xK` -> `ldr` cache -> `str`/`ldr` slot + optional barrier.
    let di = &insns[idx];
    let mut end_idx = None;
    let mut saw_x26_add = false;
    let mut saw_store = false;
    let mut saw_indexed_store = false;
    let mut rare_span = None;

    for look in (idx + 1)..insns.len().min(idx + 34) {
        let cur = &insns[look];
        if matches!(cur.insn.opcode, Opcode::ADD) && reg_index(&cur.insn.operands[1]) == Some(26) {
            saw_x26_add = true;
        }
        if matches!(cur.insn.opcode, Opcode::STR | Opcode::STUR) {
            if let Some((b, _)) = mem_base_reg(&cur.insn.operands[1])
                && b != 31
                && b != 29
                && b != 26
            {
                saw_store = true;
                saw_indexed_store = true;
                end_idx = Some(look + 1);
            } else if let Some((b, d)) = mem_base_disp(&cur.insn.operands[1])
                && b != 31
                && b != 29
                && b != 26
                && d >= 16
            {
                saw_store = true;
                end_idx = Some(look + 1);
            }
        }
        if saw_store
            && let Some((b, d)) = mem_base_disp_of_load(&cur.insn)
            && b == 26
            && d == 128
            && look + 3 < insns.len()
            && is_cond_branch(&insns[look + 3].insn)
        {
            if let Some(t) =
                branch_target_func_off(&insns[look + 3], func.code_start, func.code_end)
                && let Some(rb) = rare_blocks.get(&t)
            {
                rare_span = Some((rb.start_off, rb.end_off));
                mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
            }
            end_idx = Some(look + 4);
            break;
        }
        if is_cond_branch(&cur.insn)
            && let Some(t) = branch_target_func_off(cur, func.code_start, func.code_end)
            && let Some(rb) = rare_blocks.get(&t)
        {
            rare_span = Some((rb.start_off, rb.end_off));
            mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
        }
    }

    if !saw_x26_add || !saw_store {
        return None;
    }
    let end = end_idx?;
    consumed[idx..end].fill(true);
    let mut byte_ranges = vec![(di.func_off, insns[end - 1].func_off + 4)];
    if let Some(rs) = rare_span {
        byte_ranges.push(rs);
    }
    Some(MatchedOp {
        kind: if saw_indexed_store {
            IrOpKind::ElemSet
        } else {
            IrOpKind::PropSet
        },
        form: SpeculationForm::Open,
        byte_ranges,
        detail: OpDetail::None,
        pattern_id: if saw_indexed_store {
            "access.elem_set.open"
        } else {
            "access.prop_set.open_slot"
        },
        emitter_ref: "AOTAccessEmitter.cpp:892",
    })
}

fn consume_trailing_guard_branch(
    insns: &[DecodedInsn],
    branch_idx: usize,
    func: &CatalogFunction,
    rare_blocks: &HashMap<u32, RareBlockInfo>,
    consumed: &mut [bool],
) -> Option<(u32, Option<(u32, u32)>)> {
    let br = insns.get(branch_idx)?;
    if !is_cond_branch(&br.insn) {
        return None;
    }
    consumed[branch_idx] = true;
    let mut rare_span = None;
    if let Some(t) = branch_target_func_off(br, func.code_start, func.code_end)
        && let Some(rb) = rare_blocks.get(&t)
        && rb.is_pure_trap
    {
        mark_range_consumed(insns, consumed, rb.start_off, rb.end_off);
        rare_span = Some((rb.start_off, rb.end_off));
    }
    Some((br.func_off + 4, rare_span))
}

fn make_hints(regs: &[RegState; 31]) -> CallerRegHints {
    let mut imms = [None; 31];
    for (i, r) in regs.iter().enumerate() {
        imms[i] = r.imm;
    }
    CallerRegHints { imms }
}

fn branch_target_func_off(di: &DecodedInsn, func_start: u32, func_end: u32) -> Option<u32> {
    let delta = match di.insn.opcode {
        Opcode::B | Opcode::Bcc(_) => match di.insn.operands[0] {
            Operand::PCOffset(d) => Some(d),
            _ => None,
        },
        Opcode::CBZ | Opcode::CBNZ => match di.insn.operands[1] {
            Operand::PCOffset(d) => Some(d),
            _ => None,
        },
        Opcode::TBZ | Opcode::TBNZ => match di.insn.operands[2] {
            Operand::PCOffset(d) => Some(d),
            _ => None,
        },
        _ => None,
    }?;
    let target = (di.code_off as i64).checked_add(delta)?;
    if target >= func_start as i64 && target < func_end as i64 {
        Some((target as u32) - func_start)
    } else {
        None
    }
}

fn is_and_not8(insn: &Instruction) -> bool {
    matches!(insn.opcode, Opcode::AND)
        && imm_operand(&insn.operands[2]) == Some(0xffff_ffff_ffff_fff7)
}

fn is_cmp_imm(insn: &Instruction, val: u64) -> bool {
    matches!(insn.opcode, Opcode::SUBS)
        && matches!(insn.operands[0], Operand::Register(_, 31))
        && imm_operand(&insn.operands[2]) == Some(val)
}

fn is_cond_branch(insn: &Instruction) -> bool {
    matches!(
        insn.opcode,
        Opcode::Bcc(_) | Opcode::CBZ | Opcode::CBNZ | Opcode::TBZ | Opcode::TBNZ
    )
}

fn mem_base_disp_of_load(insn: &Instruction) -> Option<(u16, i64)> {
    if !matches!(
        insn.opcode,
        Opcode::LDR | Opcode::LDUR | Opcode::LDRB | Opcode::LDURB | Opcode::LDRH | Opcode::LDRSW
    ) {
        return None;
    }
    mem_base_disp(&insn.operands[1])
}

fn load_reg_width(op: &Operand) -> (bool, u8) {
    match *op {
        Operand::Register(sz, _) | Operand::RegisterOrSP(sz, _) => (
            false,
            match sz {
                SizeCode::W => 32,
                SizeCode::X => 64,
            },
        ),
        Operand::SIMDRegister(sz, _) => {
            let bits = match format!("{sz:?}").as_str() {
                "S" => 32,
                "D" => 64,
                "Q" => 128,
                _ => 64,
            };
            (true, bits)
        }
        _ => (false, 64),
    }
}

fn reg_index(op: &Operand) -> Option<u16> {
    match *op {
        Operand::Register(_, r)
        | Operand::RegisterOrSP(_, r)
        | Operand::RegShift(ShiftStyle::LSL, 0, _, r) => Some(r),
        _ => None,
    }
}

fn any_reg_index(op: &Operand) -> Option<u16> {
    match *op {
        Operand::Register(_, r) | Operand::RegisterOrSP(_, r) | Operand::RegShift(_, _, _, r) => {
            Some(r)
        }
        _ => None,
    }
}

fn is_sxtw_compare(op: &Operand) -> bool {
    matches!(
        *op,
        Operand::RegShift(ShiftStyle::SXTW | ShiftStyle::UXTW, _, _, _)
    )
}

fn imm_operand(op: &Operand) -> Option<u64> {
    match *op {
        Operand::Immediate(v) => Some(v as u64),
        Operand::Imm64(v) => Some(v),
        Operand::Imm16(v) => Some(v as u64),
        Operand::ImmShift(imm, shift) | Operand::ImmShiftMSL(imm, shift) => {
            Some((imm as u64) << shift)
        }
        _ => None,
    }
}

fn mem_base_disp(op: &Operand) -> Option<(u16, i64)> {
    match *op {
        Operand::RegPreIndex(base, disp, _) | Operand::RegPostIndex(base, disp) => {
            Some((base, disp as i64))
        }
        _ => None,
    }
}

fn mem_base_reg(op: &Operand) -> Option<(u16, u16)> {
    match *op {
        Operand::RegRegOffset(base, idx, _, _, _) | Operand::RegPostIndexReg(base, idx) => {
            Some((base, idx))
        }
        _ => None,
    }
}

fn decode_movz(insn: &Instruction) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let val = imm_operand(&insn.operands[1])?;
    Some((
        rd,
        match sz {
            SizeCode::W => (val as u32) as u64,
            SizeCode::X => val,
        },
    ))
}

fn decode_movn(insn: &Instruction) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let raw = imm_operand(&insn.operands[1])?;
    let val = match sz {
        SizeCode::W => (!raw as u32) as u64,
        SizeCode::X => !raw,
    };
    Some((rd, val))
}

fn decode_movk(insn: &Instruction) -> Option<(u16, u8, u16)> {
    let Operand::Register(_, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    match insn.operands[1] {
        Operand::ImmShift(imm, shift) => Some((rd, shift, imm)),
        _ => None,
    }
}
