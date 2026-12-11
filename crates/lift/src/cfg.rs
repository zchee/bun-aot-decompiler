//! Per-function ARM64 basic-block CFG construction, `SideTables` catch-handler decoding,
//! and fast-path/rare-path diamond folding.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use bun_aot_image::{AotImage, ImageSection};
use bun_aot_patterns::{FunctionMatchReport, IrOpKind, MatchedOp};
use bun_aot_symbols::CatalogFunction;
use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::{InstDecoder, Instruction, Opcode, Operand};

use crate::error::LiftError;

const SIDE_TABLE_BYTE_COUNT: usize = 38;
const SIDE_TABLE_PLACES_SIZE: usize = (SIDE_TABLE_BYTE_COUNT + 1) * 4;
const PREFIX_MAX_LENGTH: u32 = 15;

const FLAG_HAS_HANDLERS: u8 = 1 << 1;
const FLAG_HAS_FRAME_MAPS: u8 = 1 << 2;
const FLAG_HAS_CALL_SITES: u8 = 1 << 3;
const FLAG_HAS_CONSTRUCTED_CALLEES: u8 = 1 << 7;

/// Decoded ARM64 instruction inside a function CFG.
#[derive(Debug, Clone)]
pub struct DecodedCfgInsn {
    /// Byte offset relative to `func.code_start`.
    pub func_off: u32,
    /// Byte offset relative to image code section start.
    pub code_off: u32,
    /// Raw little-endian 32-bit instruction word.
    pub raw: u32,
    /// Decoded `yaxpeax_arm` instruction.
    pub insn: Instruction,
}

/// Basic-block terminator classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    /// Block falls through linearly to `next_off`.
    Fallthrough {
        /// Fallthrough byte offset relative to `func.code_start`.
        next_off: u32,
    },
    /// Unconditional internal jump (`B`).
    Jump {
        /// Target byte offset relative to `func.code_start`.
        target_off: u32,
    },
    /// External tail branch (`B` outside the function body).
    ExternalTail {
        /// Target offset relative to image code section start.
        target_code_off: u32,
        /// Matching `MatchedOp` index if recognized as a tail call or throw.
        op_idx: Option<usize>,
    },
    /// Conditional branch (`B.<cond>`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`).
    CondBranch {
        /// Branch condition description (e.g. `"eq"`, `"ne"`, `"cbz x0"`).
        cond: String,
        /// Branch-taken offset relative to `func.code_start`.
        true_target: u32,
        /// Fallthrough offset relative to `func.code_start`.
        false_target: u32,
    },
    /// Function return (`RET`).
    Return,
    /// Indirect branch (`BR xN`).
    IndirectBranch {
        /// Target register index (`0..30`).
        reg: u16,
    },
    /// Trap or padding end (`BRK` or `UDF #0`).
    Trap,
}

/// Reason a fast-path/rare-path diamond was folded out of the main CFG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiamondReason {
    /// Folded via multi-interval `MatchedOp::byte_ranges`.
    MatchedOpSpan,
    /// Conditional branch into an out-of-line rare block that tail-jumps back to fallthrough.
    OutOfLineRare,
    /// Conditional branch into an out-of-line pure trap/throw guard block.
    TrapGuard,
}

/// Record of a folded fast-path/rare-path diamond.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedDiamond {
    /// Block ID containing the guard conditional branch.
    pub branch_block_id: usize,
    /// Block ID of the folded rare slow-path block.
    pub rare_block_id: usize,
    /// Merge offset in the main path when the rare block jumps back.
    pub merge_off: Option<u32>,
    /// Index of the associated `MatchedOp` in `FunctionMatchReport::ops`, if any.
    pub attached_op_idx: Option<usize>,
    /// Classification of why this diamond was folded.
    pub reason: DiamondReason,
}

/// Exception catch-handler entry recovered from `ImageSection::SideTables`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatchHandlerSite {
    /// Catch-handler entry byte offset relative to `func.code_start`.
    pub target_off: u32,
    /// Raw 2-bit `HandlerType` discriminant (`0` = Catch, `1` = Finally, `2` = SynthesizedCatch).
    pub handler_type: u8,
}

/// One basic block in a function's control-flow graph.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    /// Zero-based block ID in ascending `start_off` order.
    pub id: usize,
    /// Inclusive start byte offset relative to `func.code_start`.
    pub start_off: u32,
    /// Exclusive end byte offset relative to `func.code_start`.
    pub end_off: u32,
    /// Range of indices into `FunctionCfg::insns`.
    pub insn_indices: Range<usize>,
    /// Indices into `FunctionMatchReport::ops` whose primary span starts in this block.
    pub op_indices: Vec<usize>,
    /// Block terminator.
    pub terminator: Terminator,
    /// Successor block IDs after rare-diamond folding.
    pub successors: Vec<usize>,
    /// Raw successor block IDs prior to diamond folding.
    pub raw_successors: Vec<usize>,
    /// True if `start_off` is an exception catch handler entry from `SideTables`.
    pub is_catch_handler: bool,
    /// True if this block was folded into a main-path op as a rare slow path.
    pub is_folded_rare: bool,
    /// Index of the owning `MatchedOp` when `is_folded_rare` is true.
    pub folded_into_op: Option<usize>,
}

/// Pre-parsed prefix code tables for decoding `ImageSection::SideTables`.
#[derive(Debug, Clone)]
pub struct SideTablePrefixCodes {
    places: [PrefixCodeView; SIDE_TABLE_BYTE_COUNT],
}

#[derive(Debug, Clone, Copy)]
struct PrefixCodeView {
    short_words_offset: usize,
    shift: u32,
    short_code_bits: u32,
}

impl SideTablePrefixCodes {
    /// Parses prefix code descriptors from `ImageSection::SideTables`, if present.
    pub fn parse(section: &[u8]) -> Option<Self> {
        if section.len() < SIDE_TABLE_PLACES_SIZE {
            return None;
        }
        let mut places = Vec::with_capacity(SIDE_TABLE_BYTE_COUNT);
        for i in 0..SIDE_TABLE_BYTE_COUNT {
            let place = read_u32_le(section, i * 4)?;
            let short_words_offset = (place >> 6) as usize;
            let shift = place & 63;
            let short_code_bits = 64 - shift;
            if short_code_bits > PREFIX_MAX_LENGTH || short_words_offset >= section.len() {
                return None;
            }
            places.push(PrefixCodeView {
                short_words_offset,
                shift,
                short_code_bits,
            });
        }
        let places: [PrefixCodeView; SIDE_TABLE_BYTE_COUNT] = places.try_into().ok()?;
        Some(Self { places })
    }
}

/// Complete per-function control-flow graph with folded speculative diamonds.
#[derive(Debug, Clone)]
pub struct FunctionCfg {
    /// Function catalog index.
    pub function_index: u32,
    /// Total function body bytes.
    pub body_bytes: u32,
    /// Decoded instructions in ascending `func_off` order.
    pub insns: Vec<DecodedCfgInsn>,
    /// Basic blocks in ascending `start_off` order.
    pub blocks: Vec<BasicBlock>,
    /// Catch-handler targets decoded from `SideTables`.
    pub catch_handlers: Vec<CatchHandlerSite>,
    /// Folded fast-path/rare-path diamonds.
    pub folded_diamonds: Vec<FoldedDiamond>,
    /// For each instruction index, the index of the covering `MatchedOp` (if any).
    pub covered_by_op: Vec<Option<usize>>,
    /// For each instruction index, true if it is consumed prologue/epilogue/padding/diamond scaffolding.
    pub scaffolding_insns: Vec<bool>,
}

impl FunctionCfg {
    /// Looks up the basic block ID starting at `func_off`.
    pub fn block_at_offset(&self, func_off: u32) -> Option<usize> {
        self.blocks
            .binary_search_by_key(&func_off, |b| b.start_off)
            .ok()
    }
}

/// Builds a [`FunctionCfg`] for `func` using `match_report` and optional `side_table_codes`.
pub fn build_function_cfg(
    image: &AotImage<'_>,
    func: &CatalogFunction,
    match_report: &FunctionMatchReport,
    side_table_codes: Option<&SideTablePrefixCodes>,
) -> Result<FunctionCfg, LiftError> {
    let code = image.code_bytes();
    let start = func.code_start as usize;
    let end = func.code_end as usize;
    if start > end || end > code.len() {
        return Err(LiftError::CodeRangeOutOfBounds {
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
        insns.push(DecodedCfgInsn {
            func_off: (pc - start) as u32,
            code_off: pc as u32,
            raw,
            insn,
        });
        pc += 4;
    }

    let catch_handlers = decode_catch_handlers(image, func, body_bytes, side_table_codes);
    build_cfg_from_insns(
        func.index,
        func.code_start,
        func.code_end,
        body_bytes,
        insns,
        &match_report.ops,
        catch_handlers,
    )
}

/// Builds a [`FunctionCfg`] directly from decoded instructions and matched operations.
pub(crate) fn build_cfg_from_insns(
    function_index: u32,
    code_start: u32,
    code_end: u32,
    body_bytes: u32,
    insns: Vec<DecodedCfgInsn>,
    ops: &[MatchedOp],
    catch_handlers: Vec<CatchHandlerSite>,
) -> Result<FunctionCfg, LiftError> {
    if insns.is_empty() {
        return Ok(FunctionCfg {
            function_index,
            body_bytes,
            insns,
            blocks: Vec::new(),
            catch_handlers,
            folded_diamonds: Vec::new(),
            covered_by_op: Vec::new(),
            scaffolding_insns: Vec::new(),
        });
    }

    // 1. Mark instructions covered by any `MatchedOp` byte span, plus `udf #0` padding.
    let mut covered_by_op = vec![None; insns.len()];
    let mut scaffolding_insns = vec![false; insns.len()];
    for (op_idx, op) in ops.iter().enumerate() {
        for &(s, e) in &op.byte_ranges {
            let start_idx = insns.partition_point(|d| d.func_off < s);
            let mut idx = start_idx;
            while idx < insns.len() && insns[idx].func_off < e {
                if covered_by_op[idx].is_none() {
                    covered_by_op[idx] = Some(op_idx);
                }
                idx += 1;
            }
        }
    }
    for (idx, di) in insns.iter().enumerate() {
        if di.raw == 0 {
            scaffolding_insns[idx] = true;
        }
    }

    // 2. Collect basic block leader offsets.
    let mut leaders = BTreeSet::new();
    leaders.insert(0u32);
    for ch in &catch_handlers {
        if ch.target_off < body_bytes && ch.target_off % 4 == 0 {
            leaders.insert(ch.target_off);
        }
    }
    let catch_set: BTreeSet<u32> = catch_handlers.iter().map(|c| c.target_off).collect();

    for (idx, di) in insns.iter().enumerate() {
        if is_block_terminator(&di.insn, di.raw) {
            if let Some(target_off) = branch_target_func_off(di, code_start, code_end) {
                leaders.insert(target_off);
            }
            if let Some(next_di) = insns.get(idx + 1) {
                leaders.insert(next_di.func_off);
            }
        }
    }

    // 3. Build basic blocks from sorted leader offsets.
    let leader_vec: Vec<u32> = leaders.into_iter().collect();
    let mut blocks = Vec::with_capacity(leader_vec.len());
    let mut off_to_block: HashMap<u32, usize> = HashMap::with_capacity(leader_vec.len());

    for (block_id, &start_off) in leader_vec.iter().enumerate() {
        let next_leader_off = leader_vec.get(block_id + 1).copied().unwrap_or(body_bytes);
        let start_idx = insns.partition_point(|d| d.func_off < start_off);
        let end_idx = insns.partition_point(|d| d.func_off < next_leader_off);
        let end_off = if end_idx > start_idx {
            insns[end_idx - 1].func_off + 4
        } else {
            next_leader_off
        };
        off_to_block.insert(start_off, block_id);

        let terminator = if end_idx > start_idx {
            classify_terminator(
                &insns[end_idx - 1],
                code_start,
                code_end,
                next_leader_off,
                body_bytes,
                &covered_by_op,
                end_idx - 1,
                ops,
            )
        } else {
            Terminator::Trap
        };

        blocks.push(BasicBlock {
            id: block_id,
            start_off,
            end_off,
            insn_indices: start_idx..end_idx,
            op_indices: Vec::new(),
            terminator,
            successors: Vec::new(),
            raw_successors: Vec::new(),
            is_catch_handler: catch_set.contains(&start_off),
            is_folded_rare: false,
            folded_into_op: None,
        });
    }

    // Attach each MatchedOp to the block containing its primary span start.
    for (op_idx, op) in ops.iter().enumerate() {
        if let Some(&(start, _)) = op.byte_ranges.first() {
            let b_idx = blocks
                .partition_point(|b| b.start_off <= start)
                .saturating_sub(1);
            if b_idx < blocks.len() {
                blocks[b_idx].op_indices.push(op_idx);
            }
        }
    }

    // Populate raw_successors.
    for b in &mut blocks {
        match b.terminator {
            Terminator::Fallthrough { next_off }
            | Terminator::Jump {
                target_off: next_off,
            } => {
                if let Some(&succ) = off_to_block.get(&next_off) {
                    b.raw_successors.push(succ);
                }
            }
            Terminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                if let Some(&f_succ) = off_to_block.get(&false_target) {
                    b.raw_successors.push(f_succ);
                }
                if let Some(&t_succ) = off_to_block.get(&true_target)
                    && !b.raw_successors.contains(&t_succ)
                {
                    b.raw_successors.push(t_succ);
                }
            }
            Terminator::ExternalTail { .. }
            | Terminator::Return
            | Terminator::IndirectBranch { .. }
            | Terminator::Trap => {}
        }
        b.successors = b.raw_successors.clone();
    }

    // 4. Fold speculative fast-path / rare-path diamonds.
    let first_ret_off = insns
        .iter()
        .find(|d| matches!(d.insn.opcode, Opcode::RET))
        .map(|d| d.func_off);

    let mut folded_diamonds = Vec::new();

    // Pass A: Fold blocks covered by secondary intervals `op.byte_ranges[1..]`.
    for (op_idx, op) in ops.iter().enumerate() {
        for &(rs, re) in op.byte_ranges.iter().skip(1) {
            for b in &mut blocks {
                if b.start_off >= rs && b.end_off <= re {
                    b.is_folded_rare = true;
                    b.folded_into_op = Some(op_idx);
                }
            }
        }
    }

    // Pass B: Fold CFG-level out-of-line rare diamonds and remove rare edges from guard branches.
    let block_count = blocks.len();
    for b_id in 0..block_count {
        let Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } = blocks[b_id].terminator
        else {
            continue;
        };
        let Some(&t_id) = off_to_block.get(&true_target) else {
            continue;
        };
        let Some(&f_id) = off_to_block.get(&false_target) else {
            continue;
        };
        if t_id == f_id || t_id == b_id {
            continue;
        }

        // Case 1: Already marked folded via MatchedOp::byte_ranges[1..].
        if blocks[t_id].is_folded_rare {
            let op_idx = blocks[t_id].folded_into_op;
            let merge_off = rare_block_merge_off(&blocks[t_id]);
            folded_diamonds.push(FoldedDiamond {
                branch_block_id: b_id,
                rare_block_id: t_id,
                merge_off,
                attached_op_idx: op_idx,
                reason: DiamondReason::MatchedOpSpan,
            });
            mark_diamond_scaffolding(
                &insns,
                &blocks[b_id],
                &blocks[t_id],
                &covered_by_op,
                &mut scaffolding_insns,
            );
            blocks[b_id].successors = vec![f_id];
            continue;
        }

        // Case 2: Out-of-line post-RET (or forward out-of-line) rare block that either
        // tail-jumps back to `false_target` or is a pure trap/throw guard.
        let is_post_ret = first_ret_off.is_some_and(|ret_off| blocks[t_id].start_off > ret_off);
        let rare_jumps_to_fallthrough = matches!(
            blocks[t_id].terminator,
            Terminator::Jump { target_off } if target_off == false_target
        );
        let rare_is_trap_or_throw = is_rare_trap_block(&blocks[t_id], &insns, ops);
        let rare_has_dmb = blocks[t_id]
            .insn_indices
            .clone()
            .any(|idx| matches!(insns[idx].insn.opcode, Opcode::DMB(_)));
        let rare_jumps_back_into_main = matches!(
            blocks[t_id].terminator,
            Terminator::Jump { target_off } if is_post_ret && target_off < blocks[t_id].start_off
        );
        let rare_subregion_returns_to_main = is_post_ret
            && post_ret_region_returns_to_main(&blocks, t_id, first_ret_off, false_target);

        if (is_post_ret
            && (rare_jumps_to_fallthrough
                || rare_jumps_back_into_main
                || rare_has_dmb
                || rare_subregion_returns_to_main))
            || rare_is_trap_or_throw
        {
            let attached_op = blocks[b_id].op_indices.last().copied();
            let merge_off = rare_block_merge_off(&blocks[t_id]).or(Some(false_target));
            let reason = if rare_is_trap_or_throw {
                DiamondReason::TrapGuard
            } else {
                DiamondReason::OutOfLineRare
            };
            let rare_group = collect_post_ret_rare_group(&blocks, t_id, first_ret_off);
            for &rid in &rare_group {
                blocks[rid].is_folded_rare = true;
                blocks[rid].folded_into_op = attached_op;
                mark_diamond_scaffolding(
                    &insns,
                    &blocks[b_id],
                    &blocks[rid],
                    &covered_by_op,
                    &mut scaffolding_insns,
                );
            }
            folded_diamonds.push(FoldedDiamond {
                branch_block_id: b_id,
                rare_block_id: t_id,
                merge_off,
                attached_op_idx: attached_op,
                reason,
            });
            blocks[b_id].successors = vec![f_id];
        }
    }

    // Also mark trailing `B` / `DMB` inside any block already marked `is_folded_rare` by MatchedOpSpan.
    for b in &blocks {
        if b.is_folded_rare {
            for idx in b.insn_indices.clone() {
                if covered_by_op[idx].is_none()
                    && matches!(insns[idx].insn.opcode, Opcode::B | Opcode::DMB(_))
                {
                    scaffolding_insns[idx] = true;
                }
            }
        }
    }

    Ok(FunctionCfg {
        function_index,
        body_bytes,
        insns,
        blocks,
        catch_handlers,
        folded_diamonds,
        covered_by_op,
        scaffolding_insns,
    })
}

fn rare_block_merge_off(block: &BasicBlock) -> Option<u32> {
    match block.terminator {
        Terminator::Jump { target_off } => Some(target_off),
        Terminator::Fallthrough { next_off } => Some(next_off),
        _ => None,
    }
}

fn post_ret_region_returns_to_main(
    blocks: &[BasicBlock],
    start_id: usize,
    first_ret_off: Option<u32>,
    false_target: u32,
) -> bool {
    let Some(ret_off) = first_ret_off else {
        return false;
    };
    let mut stack = vec![start_id];
    let mut seen = Vec::new();
    let mut saw_return_to_main = false;
    while let Some(cur) = stack.pop() {
        if seen.contains(&cur) || seen.len() >= 6 {
            return false;
        }
        seen.push(cur);
        for &succ in &blocks[cur].raw_successors {
            let s_off = blocks[succ].start_off;
            if s_off <= ret_off {
                if s_off >= false_target && s_off <= false_target.saturating_add(16) {
                    saw_return_to_main = true;
                } else {
                    return false;
                }
            } else {
                stack.push(succ);
            }
        }
    }
    saw_return_to_main
}

fn collect_post_ret_rare_group(
    blocks: &[BasicBlock],
    start_id: usize,
    first_ret_off: Option<u32>,
) -> Vec<usize> {
    let Some(ret_off) = first_ret_off else {
        return vec![start_id];
    };
    let mut stack = vec![start_id];
    let mut seen = Vec::new();
    while let Some(cur) = stack.pop() {
        if blocks[cur].start_off <= ret_off || seen.contains(&cur) || seen.len() >= 8 {
            continue;
        }
        seen.push(cur);
        for &succ in &blocks[cur].raw_successors {
            if blocks[succ].start_off > ret_off {
                stack.push(succ);
            }
        }
    }
    if seen.is_empty() {
        vec![start_id]
    } else {
        seen
    }
}

fn is_rare_trap_block(block: &BasicBlock, insns: &[DecodedCfgInsn], ops: &[MatchedOp]) -> bool {
    let has_only_throw_or_trap_ops = block
        .op_indices
        .iter()
        .all(|&idx| matches!(ops[idx].kind, IrOpKind::Throw));
    if !has_only_throw_or_trap_ops {
        return false;
    }
    match block.terminator {
        Terminator::Trap => true,
        Terminator::ExternalTail {
            op_idx: Some(idx), ..
        } => matches!(ops[idx].kind, IrOpKind::Throw),
        Terminator::Fallthrough { .. } => block
            .insn_indices
            .clone()
            .any(|idx| matches!(insns[idx].insn.opcode, Opcode::BRK) || insns[idx].raw == 0),
        _ => false,
    }
}

fn mark_diamond_scaffolding(
    insns: &[DecodedCfgInsn],
    branch_block: &BasicBlock,
    rare_block: &BasicBlock,
    covered_by_op: &[Option<usize>],
    scaffolding_insns: &mut [bool],
) {
    if let Some(last_idx) = branch_block.insn_indices.clone().last()
        && covered_by_op[last_idx].is_none()
        && is_cond_branch(&insns[last_idx].insn)
    {
        scaffolding_insns[last_idx] = true;
    }
    for idx in rare_block.insn_indices.clone() {
        if covered_by_op[idx].is_none()
            && matches!(insns[idx].insn.opcode, Opcode::B | Opcode::DMB(_))
        {
            scaffolding_insns[idx] = true;
        }
    }
}

fn is_block_terminator(insn: &Instruction, raw: u32) -> bool {
    raw == 0
        || matches!(
            insn.opcode,
            Opcode::B
                | Opcode::Bcc(_)
                | Opcode::CBZ
                | Opcode::CBNZ
                | Opcode::TBZ
                | Opcode::TBNZ
                | Opcode::RET
                | Opcode::BR
                | Opcode::BRK
        )
}

fn is_cond_branch(insn: &Instruction) -> bool {
    matches!(
        insn.opcode,
        Opcode::Bcc(_) | Opcode::CBZ | Opcode::CBNZ | Opcode::TBZ | Opcode::TBNZ
    )
}

fn branch_target_func_off(di: &DecodedCfgInsn, func_start: u32, func_end: u32) -> Option<u32> {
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

fn external_branch_target_code_off(
    di: &DecodedCfgInsn,
    func_start: u32,
    func_end: u32,
) -> Option<u32> {
    let Operand::PCOffset(delta) = di.insn.operands[0] else {
        return None;
    };
    let target = (di.code_off as i64).checked_add(delta)?;
    if target >= 0 && (target < func_start as i64 || target >= func_end as i64) {
        u32::try_from(target).ok()
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_terminator(
    last: &DecodedCfgInsn,
    code_start: u32,
    code_end: u32,
    next_leader_off: u32,
    body_bytes: u32,
    covered_by_op: &[Option<usize>],
    last_idx: usize,
    _ops: &[MatchedOp],
) -> Terminator {
    if last.raw == 0 || matches!(last.insn.opcode, Opcode::BRK) {
        return Terminator::Trap;
    }
    match last.insn.opcode {
        Opcode::RET => Terminator::Return,
        Opcode::BR => {
            let reg = match last.insn.operands[0] {
                Operand::Register(_, r) | Operand::RegisterOrSP(_, r) => r,
                _ => 31,
            };
            Terminator::IndirectBranch { reg }
        }
        Opcode::B => {
            if let Some(target_off) = branch_target_func_off(last, code_start, code_end) {
                Terminator::Jump { target_off }
            } else if let Some(target_code_off) =
                external_branch_target_code_off(last, code_start, code_end)
            {
                Terminator::ExternalTail {
                    target_code_off,
                    op_idx: covered_by_op[last_idx],
                }
            } else {
                Terminator::Trap
            }
        }
        Opcode::Bcc(cc) => {
            let cond = format!("{}", Operand::ConditionCode(cc));
            if let Some(true_target) = branch_target_func_off(last, code_start, code_end) {
                Terminator::CondBranch {
                    cond,
                    true_target,
                    false_target: next_leader_off.min(body_bytes),
                }
            } else if next_leader_off < body_bytes {
                Terminator::Fallthrough {
                    next_off: next_leader_off,
                }
            } else {
                Terminator::Trap
            }
        }
        Opcode::CBZ | Opcode::CBNZ => {
            let op_name = if matches!(last.insn.opcode, Opcode::CBZ) {
                "cbz"
            } else {
                "cbnz"
            };
            let cond = format!("{op_name} {}", last.insn.operands[0]);
            if let Some(true_target) = branch_target_func_off(last, code_start, code_end) {
                Terminator::CondBranch {
                    cond,
                    true_target,
                    false_target: next_leader_off.min(body_bytes),
                }
            } else if next_leader_off < body_bytes {
                Terminator::Fallthrough {
                    next_off: next_leader_off,
                }
            } else {
                Terminator::Trap
            }
        }
        Opcode::TBZ | Opcode::TBNZ => {
            let op_name = if matches!(last.insn.opcode, Opcode::TBZ) {
                "tbz"
            } else {
                "tbnz"
            };
            let cond = format!(
                "{op_name} {}, {}",
                last.insn.operands[0], last.insn.operands[1]
            );
            if let Some(true_target) = branch_target_func_off(last, code_start, code_end) {
                Terminator::CondBranch {
                    cond,
                    true_target,
                    false_target: next_leader_off.min(body_bytes),
                }
            } else if next_leader_off < body_bytes {
                Terminator::Fallthrough {
                    next_off: next_leader_off,
                }
            } else {
                Terminator::Trap
            }
        }
        _ => {
            if next_leader_off < body_bytes {
                Terminator::Fallthrough {
                    next_off: next_leader_off,
                }
            } else {
                Terminator::Trap
            }
        }
    }
}

fn decode_catch_handlers(
    image: &AotImage<'_>,
    func: &CatalogFunction,
    body_bytes: u32,
    side_table_codes: Option<&SideTablePrefixCodes>,
) -> Vec<CatchHandlerSite> {
    let Some(codes) = side_table_codes else {
        return Vec::new();
    };
    let Ok(image_functions) = image.image_functions() else {
        return Vec::new();
    };
    let Ok(side_table_offset) = image_functions.side_table_of(func.index as usize) else {
        return Vec::new();
    };
    let section = image.section_bytes(ImageSection::SideTables);
    let mut reader = SideTableReader::new(section, codes, side_table_offset as usize);
    let Some(flags_byte) = reader.next(0) else {
        return Vec::new();
    };
    if (flags_byte & FLAG_HAS_HANDLERS) == 0 || (flags_byte & FLAG_HAS_CALL_SITES) == 0 {
        return Vec::new();
    }
    let Some(mut changes) = reader.next_varint(1, 37) else {
        return Vec::new();
    };
    if changes > 0 {
        let mut kind = 2usize;
        while changes > 0 {
            changes -= 1;
            if reader.next(kind).is_none() {
                return Vec::new();
            }
            kind = 3usize;
        }
        if reader.next_varint(4, 37).is_none() {
            return Vec::new();
        }
    }
    if (flags_byte & FLAG_HAS_FRAME_MAPS) != 0
        && (reader.next_varint(5, 6).is_none() || reader.next_varint(7, 37).is_none())
    {
        return Vec::new();
    }
    if (flags_byte & FLAG_HAS_CONSTRUCTED_CALLEES) != 0 {
        let Some(sz) = reader.next_varint(37, 37) else {
            return Vec::new();
        };
        for _ in 0..sz {
            if reader.next(13).is_none() {
                return Vec::new();
            }
        }
    }
    let Some(bits) = reader.next_varint(14, 15) else {
        return Vec::new();
    };
    let has_inline_frames = (bits & 1) != 0;
    let has_prologue_checks = (bits & 2) != 0;
    if has_prologue_checks {
        let Some(count) = reader.next_varint(16, 37) else {
            return Vec::new();
        };
        for _ in 0..count {
            if reader.next_varint(17, 18).is_none() || reader.next_varint(19, 37).is_none() {
                return Vec::new();
            }
        }
    }
    if reader.next_varint(20, 37).is_none() {
        return Vec::new();
    }
    if has_inline_frames && reader.next_varint(21, 37).is_none() {
        return Vec::new();
    }
    let byte_cursor = reader.align_to_byte();
    let Some((handlers_size, after_size)) = read_plain_varint(section, byte_cursor) else {
        return Vec::new();
    };
    let handlers_end = after_size.saturating_add(handlers_size as usize);
    if handlers_end > section.len() {
        return Vec::new();
    }
    let mut h_reader = SideTableReader::new(section, codes, after_size);
    let Some(rows) = h_reader.next_varint(8, 37) else {
        return Vec::new();
    };
    let mut target: i64 = 0;
    let mut out = Vec::new();
    for _ in 0..rows.min(1024) {
        if h_reader.next_varint(9, 37).is_none() || h_reader.next_varint(10, 37).is_none() {
            break;
        }
        let Some(packed_target) = h_reader.next_varint(11, 12) else {
            break;
        };
        let handler_type = (packed_target & 0x3) as u8;
        let zz = packed_target >> 2;
        let delta = ((zz >> 1) as i64) ^ (-((zz & 1) as i64));
        target = target.wrapping_add(delta);
        if let Ok(off) = u32::try_from(target)
            && off < body_bytes
            && off % 4 == 0
            && !out.iter().any(|s: &CatchHandlerSite| s.target_off == off)
        {
            out.push(CatchHandlerSite {
                target_off: off,
                handler_type,
            });
        }
    }
    out
}

struct SideTableReader<'a> {
    section: &'a [u8],
    codes: &'a SideTablePrefixCodes,
    cursor: usize,
    bits: u64,
    number_of_bits: u32,
}

impl<'a> SideTableReader<'a> {
    fn new(section: &'a [u8], codes: &'a SideTablePrefixCodes, start_offset: usize) -> Self {
        Self {
            section,
            codes,
            cursor: start_offset.min(section.len()),
            bits: 0,
            number_of_bits: 0,
        }
    }

    fn fill(&mut self) {
        let rem = self.section.len().saturating_sub(self.cursor);
        let next = if rem >= 4 {
            let b = &self.section[self.cursor..self.cursor + 4];
            self.cursor += 4;
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            let mut val = u32::MAX;
            for (i, &byte) in self.section[self.cursor..].iter().enumerate() {
                val ^= (!byte as u32) << (24 - i * 8);
            }
            self.cursor = self.section.len();
            val
        };
        self.bits |= (next as u64) << (32 - self.number_of_bits);
        self.number_of_bits += 32;
    }

    fn next(&mut self, kind: usize) -> Option<u8> {
        if self.number_of_bits < PREFIX_MAX_LENGTH {
            self.fill();
        }
        let code = self.codes.places.get(kind)?;
        let sw_idx = (self.bits >> code.shift) as usize;
        let short_word = read_u16_le(self.section, code.short_words_offset + sw_idx * 2)?;
        let mut length = (short_word >> 8) as u32;
        let mut byte = (short_word & 0xff) as u8;
        if length == 0 {
            let (long_len, long_byte) = self.find_long_word(code)?;
            length = long_len;
            byte = long_byte;
        }
        self.bits <<= length;
        self.number_of_bits = self.number_of_bits.saturating_sub(length);
        Some(byte)
    }

    fn find_long_word(&self, code: &PrefixCodeView) -> Option<(u32, u8)> {
        let end_of_short = code.short_words_offset + (2usize << code.short_code_bits);
        let mut first_word = read_u16_le(self.section, end_of_short)? as u32;
        let short_words = read_u16_le(self.section, end_of_short + 2)? as usize;
        let numbers_offset = end_of_short + 4;
        let bytes_start = numbers_offset + PREFIX_MAX_LENGTH as usize + short_words;
        let mut bytes_cursor = bytes_start;
        let next_bits = (self.bits >> (64 - PREFIX_MAX_LENGTH)) as u32;
        for length in (code.short_code_bits + 1)..=PREFIX_MAX_LENGTH {
            let word = next_bits >> (PREFIX_MAX_LENGTH - length);
            let number = *self.section.get(numbers_offset + length as usize - 1)? as u32;
            let diff = word.wrapping_sub(first_word);
            if diff < number {
                let byte = *self.section.get(bytes_cursor + diff as usize)?;
                return Some((length, byte));
            }
            bytes_cursor += number as usize;
            first_word = (first_word + number) << 1;
        }
        None
    }

    fn next_varint(&mut self, first_kind: usize, cont_kind: usize) -> Option<u64> {
        let mut byte = self.next(first_kind)?;
        let mut value = (byte & 0x7f) as u64;
        let mut shift = 7u32;
        while (byte & 0x80) != 0 && shift < 64 {
            byte = self.next(cont_kind)?;
            value |= ((byte & 0x7f) as u64) << shift;
            shift += 7;
        }
        Some(value)
    }

    fn align_to_byte(&self) -> usize {
        let unread_bytes = (self.number_of_bits / 8) as usize;
        self.cursor.saturating_sub(unread_bytes)
    }
}

fn read_plain_varint(bytes: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut value = 0u64;
    let mut cursor = start;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(cursor)?;
        cursor += 1;
        value |= ((byte & 0x7f) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Some((value, cursor));
        }
    }
    None
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let s = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let s = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
