//! AArch64 disassembly, intra-block register tracking, annotations, and parallel stats.

use std::fmt::Write as _;
use std::time::Instant;

use bun_aot_image::AotImage;
use rayon::prelude::*;
use serde::Serialize;
use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::{InstDecoder, Instruction, Opcode, Operand, SizeCode};

use crate::calls::{
    CallResolver, CallTargetKind, CallerRegHints, decode_movk, decode_movn, decode_movz,
    decode_orr_mov, imm_operand, mem_base_disp, mem_base_reg, reg_index,
};
use crate::catalog::{CatalogFunction, FunctionCatalog};
use crate::constants::{ConstantResolver, decode_jsvalue};
use crate::error::SymbolsError;
use crate::runtime_entries;
use crate::text::{ImageTextResolver, read_u32_le};

/// Disassembled and annotated instruction inside an AOT function.
#[derive(Debug, Clone, Serialize)]
pub struct DisassembledInstruction {
    /// Byte offset from the start of the image code section.
    pub code_offset: u32,
    /// Byte offset relative to the enclosing function's `code_start`.
    pub func_offset: u32,
    /// Raw little-endian 32-bit instruction word.
    pub raw_word: u32,
    /// Formatted AArch64 mnemonic and operands.
    pub text: String,
    /// Resolved semantic annotations attached to this instruction.
    pub annotations: Vec<String>,
    /// True if this instruction is a `BL` or external `B` direct call/tail-call.
    pub is_direct_call: bool,
    /// True if `is_direct_call` resolved to a known target.
    pub is_resolved_direct_call: bool,
}

/// Complete disassembly output for one function.
#[derive(Debug, Clone, Serialize)]
pub struct DisassembledFunction {
    /// Catalog metadata for the function.
    pub function: CatalogFunction,
    /// Decoded instructions covering `[code_start, code_end)`.
    pub instructions: Vec<DisassembledInstruction>,
}

impl DisassembledFunction {
    /// Formats this function as annotated assembly lines.
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let f = &self.function;
        let _ = writeln!(
            out,
            "; func[{}] {} (root={}, src={}, range={:#x}..{:#x}, frame={}B, fp={})",
            f.index,
            f.name,
            f.root_function,
            f.source_function,
            f.code_start,
            f.code_end,
            f.frame.frame_size_bytes,
            f.frame.has_frame_record
        );
        if let Some(path) = &f.module_path {
            let _ = writeln!(out, "; module[{}]: {path}", f.module_id.unwrap_or(0));
        }
        for insn in &self.instructions {
            let _ = write!(
                out,
                "  +{:#06x}: {:08x}  {:<36}",
                insn.func_offset, insn.raw_word, insn.text
            );
            if !insn.annotations.is_empty() {
                let _ = write!(out, " ; {}", insn.annotations.join(" | "));
            }
            out.push('\n');
        }
        out
    }
}

/// Aggregate disassembly and resolution statistics across all functions in an image.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DisassemblyStats {
    /// Total cataloged functions (`counts.functions`).
    pub total_functions: usize,
    /// Functions with a non-synthetic recovered name.
    pub named_functions: usize,
    /// Total decoded 4-byte instructions across all function bodies.
    pub total_instructions: u64,
    /// Direct calls (`BL` plus external unconditional `B`).
    pub direct_calls: u64,
    /// Direct calls resolved to a target (function, inner entry, stub key, runtime op, special region, or shared-code stub).
    pub resolved_direct_calls: u64,
    /// Percentage (`0.0..=100.0`) of direct calls resolved.
    pub resolved_direct_call_pct: f64,
    /// Direct calls resolved to an exact semantic name (excluding generic unnamed shared-code stubs).
    pub semantic_direct_calls: u64,
    /// Percentage (`0.0..=100.0`) of direct calls resolved semantically.
    pub semantic_direct_call_pct: f64,
    /// Indirect calls/branches (`BLR` / `BR`) resolved through tracked `runtimeTable` or `ADRP+ADD` loads.
    pub resolved_indirect_calls: u64,
    /// Resolved constant-pool, `JSValue`, and `stringCell` annotations.
    pub constant_annotations: u64,
    /// Resolved property/site-cache/global-binding annotations.
    pub property_annotations: u64,
    /// Total `x26` (`instanceGPR`) memory/address annotations.
    pub instance_annotations: u64,
    /// Wall-clock milliseconds spent computing stats across all functions.
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct RegTrack {
    imm: Option<u64>,
    pc_addr: Option<i64>,
    x26_off: Option<i64>,
    is_rt_table: bool,
    rt_entry_off: Option<u32>,
}

struct BlockTracker {
    regs: [RegTrack; 31],
}

impl BlockTracker {
    fn new() -> Self {
        Self {
            regs: [RegTrack::default(); 31],
        }
    }

    fn reset(&mut self) {
        self.regs = [RegTrack::default(); 31];
    }

    fn clear_reg(&mut self, reg: u16) {
        if (reg as usize) < 31 {
            self.regs[reg as usize] = RegTrack::default();
        }
    }

    fn caller_hints(&self) -> CallerRegHints {
        let mut imms = [None; 31];
        for (i, r) in self.regs.iter().enumerate() {
            imms[i] = r.imm;
        }
        CallerRegHints { imms }
    }
}

/// Disassembles a single cataloged function with full annotations.
pub fn disassemble_function(
    image: &AotImage<'_>,
    func: &CatalogFunction,
    calls: &CallResolver<'_>,
    constants: &ConstantResolver<'_>,
    text_resolver: &ImageTextResolver<'_>,
) -> Result<DisassembledFunction, SymbolsError> {
    let code = image.code_bytes();
    let start = func.code_start as usize;
    let end = func.code_end as usize;
    if start > end || end > code.len() {
        return Err(SymbolsError::CodeRangeOutOfBounds {
            start: func.code_start,
            end: func.code_end,
            code_len: code.len(),
        });
    }

    let decoder = InstDecoder::default();
    let mut local_targets = collect_local_branch_targets(code, func.code_start, func.code_end);
    local_targets.sort_unstable();
    local_targets.dedup();

    let mut tracker = BlockTracker::new();
    let mut insns = Vec::with_capacity((end - start) / 4);
    let mut pc = start;
    while pc + 4 <= end {
        let pc_u32 = pc as u32;
        if local_targets.binary_search(&pc_u32).is_ok() {
            tracker.reset();
        }
        let raw_word = read_u32_le(code, pc).unwrap_or(0);
        let mut decoded = Instruction::default();
        let text = if decoder
            .decode_into(&mut decoded, &mut U8Reader::new(&code[pc..pc + 4]))
            .is_ok()
        {
            format!("{decoded}")
        } else {
            format!(".word {raw_word:#010x}")
        };

        let step = step_instruction(
            pc_u32,
            func,
            &decoded,
            &mut tracker,
            calls,
            constants,
            text_resolver,
            true,
        );

        insns.push(DisassembledInstruction {
            code_offset: pc_u32,
            func_offset: pc_u32 - func.code_start,
            raw_word,
            text,
            annotations: step.annotations,
            is_direct_call: step.is_direct_call,
            is_resolved_direct_call: step.is_resolved_direct_call,
        });
        pc += 4;
    }

    Ok(DisassembledFunction {
        function: func.clone(),
        instructions: insns,
    })
}

/// Computes parallel disassembly & resolution statistics across all functions in `catalog`.
pub fn compute_stats(
    image: &AotImage<'_>,
    catalog: &FunctionCatalog,
    calls: &CallResolver<'_>,
    constants: &ConstantResolver<'_>,
    text_resolver: &ImageTextResolver<'_>,
) -> DisassemblyStats {
    let t0 = Instant::now();
    let code = image.code_bytes();

    #[derive(Default)]
    struct LocalAgg {
        total_instructions: u64,
        direct_calls: u64,
        resolved_direct_calls: u64,
        semantic_direct_calls: u64,
        resolved_indirect_calls: u64,
        constant_annotations: u64,
        property_annotations: u64,
        instance_annotations: u64,
    }

    let named_functions = catalog
        .functions
        .par_iter()
        .filter(|f| f.has_explicit_name)
        .count();

    let agg = catalog
        .functions
        .par_iter()
        .fold(LocalAgg::default, |mut acc, func| {
            let start = func.code_start as usize;
            let end = (func.code_end as usize).min(code.len());
            if start >= end {
                return acc;
            }
            let decoder = InstDecoder::default();
            let mut local_targets = collect_local_branch_targets(code, func.code_start, end as u32);
            local_targets.sort_unstable();
            local_targets.dedup();

            let mut tracker = BlockTracker::new();
            let mut pc = start;
            while pc + 4 <= end {
                let pc_u32 = pc as u32;
                if local_targets.binary_search(&pc_u32).is_ok() {
                    tracker.reset();
                }
                let mut decoded = Instruction::default();
                if decoder
                    .decode_into(&mut decoded, &mut U8Reader::new(&code[pc..pc + 4]))
                    .is_ok()
                {
                    let step = step_instruction(
                        pc_u32,
                        func,
                        &decoded,
                        &mut tracker,
                        calls,
                        constants,
                        text_resolver,
                        false,
                    );
                    acc.total_instructions += 1;
                    if step.is_direct_call {
                        acc.direct_calls += 1;
                        if step.is_resolved_direct_call {
                            acc.resolved_direct_calls += 1;
                        }
                        if step.is_semantic_direct_call {
                            acc.semantic_direct_calls += 1;
                        }
                    }
                    acc.resolved_indirect_calls += step.resolved_indirect_calls;
                    acc.constant_annotations += step.constant_hits;
                    acc.property_annotations += step.property_hits;
                    acc.instance_annotations += step.instance_hits;
                }
                pc += 4;
            }
            acc
        })
        .reduce(LocalAgg::default, |mut a, b| {
            a.total_instructions += b.total_instructions;
            a.direct_calls += b.direct_calls;
            a.resolved_direct_calls += b.resolved_direct_calls;
            a.semantic_direct_calls += b.semantic_direct_calls;
            a.resolved_indirect_calls += b.resolved_indirect_calls;
            a.constant_annotations += b.constant_annotations;
            a.property_annotations += b.property_annotations;
            a.instance_annotations += b.instance_annotations;
            a
        });

    let pct = |num: u64, den: u64| -> f64 {
        if den == 0 {
            0.0
        } else {
            (num as f64) * 100.0 / (den as f64)
        }
    };

    DisassemblyStats {
        total_functions: catalog.functions.len(),
        named_functions,
        total_instructions: agg.total_instructions,
        direct_calls: agg.direct_calls,
        resolved_direct_calls: agg.resolved_direct_calls,
        resolved_direct_call_pct: pct(agg.resolved_direct_calls, agg.direct_calls),
        semantic_direct_calls: agg.semantic_direct_calls,
        semantic_direct_call_pct: pct(agg.semantic_direct_calls, agg.direct_calls),
        resolved_indirect_calls: agg.resolved_indirect_calls,
        constant_annotations: agg.constant_annotations,
        property_annotations: agg.property_annotations,
        instance_annotations: agg.instance_annotations,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    }
}

struct StepOutcome {
    annotations: Vec<String>,
    is_direct_call: bool,
    is_resolved_direct_call: bool,
    is_semantic_direct_call: bool,
    resolved_indirect_calls: u64,
    constant_hits: u64,
    property_hits: u64,
    instance_hits: u64,
}

fn collect_local_branch_targets(code: &[u8], func_start: u32, func_end: u32) -> Vec<u32> {
    let decoder = InstDecoder::default();
    let mut targets = Vec::new();
    let start = func_start as usize;
    let end = (func_end as usize).min(code.len());
    let mut pc = start;
    while pc + 4 <= end {
        let mut insn = Instruction::default();
        if decoder
            .decode_into(&mut insn, &mut U8Reader::new(&code[pc..pc + 4]))
            .is_ok()
        {
            let target_delta = match insn.opcode {
                Opcode::B | Opcode::Bcc(_) => match insn.operands[0] {
                    Operand::PCOffset(d) => Some(d),
                    _ => None,
                },
                Opcode::CBZ | Opcode::CBNZ => match insn.operands[1] {
                    Operand::PCOffset(d) => Some(d),
                    _ => None,
                },
                Opcode::TBZ | Opcode::TBNZ => match insn.operands[2] {
                    Operand::PCOffset(d) => Some(d),
                    _ => None,
                },
                _ => None,
            };
            if let Some(d) = target_delta
                && let Some(t) = (pc as i64).checked_add(d)
                && t >= func_start as i64
                && t < func_end as i64
            {
                targets.push(t as u32);
            }
        }
        pc += 4;
    }
    targets
}

#[allow(clippy::too_many_arguments)]
fn step_instruction(
    pc: u32,
    func: &CatalogFunction,
    insn: &Instruction,
    tracker: &mut BlockTracker,
    calls: &CallResolver<'_>,
    constants: &ConstantResolver<'_>,
    text_resolver: &ImageTextResolver<'_>,
    collect_text: bool,
) -> StepOutcome {
    let mut out = StepOutcome {
        annotations: Vec::new(),
        is_direct_call: false,
        is_resolved_direct_call: false,
        is_semantic_direct_call: false,
        resolved_indirect_calls: 0,
        constant_hits: 0,
        property_hits: 0,
        instance_hits: 0,
    };

    let rt_ptr_off = constants.layout().runtime_table_offset;

    match insn.opcode {
        Opcode::BL => {
            out.is_direct_call = true;
            if let Operand::PCOffset(delta) = insn.operands[0]
                && let Some(target) = (pc as i64).checked_add(delta)
                && target >= 0
            {
                let hints = tracker.caller_hints();
                let resolved = calls.resolve_target(target as u32, Some(&hints));
                out.is_resolved_direct_call = resolved.is_resolved();
                out.is_semantic_direct_call = is_semantic_target(&resolved.kind);
                if collect_text {
                    let mut note = resolved.format_annotation();
                    if let Some(site_kind) = calls.stub_return_site_kind(pc + 4) {
                        let _ = write!(note, " [return_site={site_kind}]");
                    }
                    out.annotations.push(note);
                }
            }
            // Calls clobber volatile caller-saved registers x0..x18.
            for r in 0..=18u16 {
                tracker.clear_reg(r);
            }
        }
        Opcode::B => {
            if let Operand::PCOffset(delta) = insn.operands[0]
                && let Some(target) = (pc as i64).checked_add(delta)
                && target >= 0
            {
                let target_u32 = target as u32;
                if target_u32 < func.code_start || target_u32 >= func.code_end {
                    out.is_direct_call = true;
                    let hints = tracker.caller_hints();
                    let resolved = calls.resolve_target(target_u32, Some(&hints));
                    out.is_resolved_direct_call = resolved.is_resolved();
                    out.is_semantic_direct_call = is_semantic_target(&resolved.kind);
                    if collect_text {
                        out.annotations
                            .push(format!("tail {}", resolved.format_annotation()));
                    }
                } else if collect_text {
                    out.annotations
                        .push(format!("-> +{:#x}", target_u32 - func.code_start));
                }
            }
            tracker.reset();
        }
        Opcode::Bcc(_) | Opcode::CBZ | Opcode::CBNZ | Opcode::TBZ | Opcode::TBNZ => {
            let off_op = match insn.opcode {
                Opcode::Bcc(_) => &insn.operands[0],
                Opcode::CBZ | Opcode::CBNZ => &insn.operands[1],
                Opcode::TBZ | Opcode::TBNZ => &insn.operands[2],
                _ => &Operand::Nothing,
            };
            if let Operand::PCOffset(delta) = *off_op
                && let Some(target) = (pc as i64).checked_add(delta)
                && target >= 0
            {
                let target_u32 = target as u32;
                if target_u32 < func.code_start || target_u32 >= func.code_end {
                    let hints = tracker.caller_hints();
                    let resolved = calls.resolve_target(target_u32, Some(&hints));
                    if collect_text && resolved.is_resolved() {
                        out.annotations
                            .push(format!("branch {}", resolved.format_annotation()));
                    }
                } else if collect_text {
                    out.annotations
                        .push(format!("-> +{:#x}", target_u32 - func.code_start));
                }
            }
        }
        Opcode::BLR | Opcode::BR => {
            if let Some(reg) = reg_index(&insn.operands[0])
                && (reg as usize) < 31
            {
                let st = tracker.regs[reg as usize];
                if let Some(entry_off) = st.rt_entry_off
                    && let Some(entry) = runtime_entries::entry_by_table_offset(entry_off)
                {
                    out.resolved_indirect_calls += 1;
                    if collect_text {
                        out.annotations.push(entry.name.to_string());
                    }
                } else if let Some(addr) = st.pc_addr
                    && addr >= 0
                {
                    let hints = tracker.caller_hints();
                    let resolved = calls.resolve_target(addr as u32, Some(&hints));
                    if resolved.is_resolved() {
                        out.resolved_indirect_calls += 1;
                        if collect_text {
                            out.annotations.push(resolved.format_annotation());
                        }
                    }
                }
            }
            if matches!(insn.opcode, Opcode::BLR) {
                for r in 0..=18u16 {
                    tracker.clear_reg(r);
                }
            } else {
                tracker.reset();
            }
        }
        Opcode::RET => {
            tracker.reset();
        }
        Opcode::ADR => {
            if let (Some(rd), Operand::PCOffset(delta)) =
                (reg_index(&insn.operands[0]), &insn.operands[1])
                && (rd as usize) < 31
            {
                tracker.clear_reg(rd);
                tracker.regs[rd as usize].pc_addr = (pc as i64).checked_add(*delta);
            }
        }
        Opcode::ADRP => {
            if let (Some(rd), Operand::PCOffset(delta)) =
                (reg_index(&insn.operands[0]), &insn.operands[1])
                && (rd as usize) < 31
            {
                tracker.clear_reg(rd);
                let page_base = ((pc as i64) & !0xfff).checked_add(*delta);
                tracker.regs[rd as usize].pc_addr = page_base;
            }
        }
        Opcode::MOVZ => {
            if let Some((rd, val)) = decode_movz(insn)
                && (rd as usize) < 31
            {
                tracker.clear_reg(rd);
                tracker.regs[rd as usize].imm = Some(val);
            }
        }
        Opcode::MOVN => {
            if let Some((rd, val)) = decode_movn(insn)
                && (rd as usize) < 31
            {
                tracker.clear_reg(rd);
                tracker.regs[rd as usize].imm = Some(val);
            }
        }
        Opcode::MOVK => {
            if let Some((rd, shift, imm16)) = decode_movk(insn)
                && (rd as usize) < 31
            {
                if let Some(cur) = tracker.regs[rd as usize].imm {
                    let mask = !(0xffffu64 << shift);
                    let next = (cur & mask) | ((imm16 as u64) << shift);
                    tracker.regs[rd as usize].imm = Some(next);
                    if shift == 48
                        && let Some(jsv) = decode_jsvalue(next)
                    {
                        out.constant_hits += 1;
                        if collect_text {
                            out.annotations.push(format!("{jsv} ({next:#018x})"));
                        }
                    }
                } else {
                    tracker.clear_reg(rd);
                }
            }
        }
        Opcode::ORR => {
            let hints = tracker.caller_hints();
            if let Some((rd, val)) = decode_orr_mov(insn, &hints) {
                if (rd as usize) < 31 {
                    tracker.clear_reg(rd);
                    tracker.regs[rd as usize].imm = Some(val);
                }
            } else if let Some(rd) = reg_index(&insn.operands[0]) {
                tracker.clear_reg(rd);
            }
        }
        Opcode::ADD | Opcode::ADDS | Opcode::SUB | Opcode::SUBS => {
            let is_sub = matches!(insn.opcode, Opcode::SUB | Opcode::SUBS);
            if let Some(rd) = reg_index(&insn.operands[0])
                && (rd as usize) < 31
            {
                let rn = reg_index(&insn.operands[1]);
                let imm = imm_operand(&insn.operands[2]);
                let mut next = RegTrack::default();
                if let (Some(rn), Some(imm)) = (rn, imm) {
                    let signed_imm = if is_sub { -(imm as i64) } else { imm as i64 };
                    if rn == 26 {
                        next.x26_off = Some(signed_imm);
                        if let Some(desc) =
                            constants.describe_instance_offset(signed_imm, text_resolver)
                        {
                            record_instance_hit(&desc, &mut out, collect_text);
                        }
                    } else if (rn as usize) < 31 {
                        let base = tracker.regs[rn as usize];
                        if let Some(v) = base.imm {
                            next.imm = Some(v.wrapping_add(signed_imm as u64));
                        }
                        if let Some(p) = base.pc_addr {
                            next.pc_addr = Some(p.wrapping_add(signed_imm));
                        }
                        if let Some(xo) = base.x26_off {
                            let total = xo.wrapping_add(signed_imm);
                            next.x26_off = Some(total);
                            if let Some(desc) =
                                constants.describe_instance_offset(total, text_resolver)
                            {
                                record_instance_hit(&desc, &mut out, collect_text);
                            }
                        }
                    }
                }
                tracker.regs[rd as usize] = next;
            }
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
            // Check PC-relative literal loads first: `LDR rd/dD, PCOffset(delta)`.
            if let Operand::PCOffset(delta) = insn.operands[1] {
                if let Some(target) = (pc as i64).checked_add(delta)
                    && target >= 0
                {
                    let (is_simd, width) = load_reg_width(&insn.operands[0]);
                    if constants.is_in_constant_pool(target as u32)
                        && let Some(desc) =
                            constants.describe_literal_load(target as u32, is_simd, width)
                    {
                        out.constant_hits += 1;
                        if collect_text {
                            out.annotations.push(desc);
                        }
                    }
                }
            } else if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                // `x26` relative or tracked `pc_addr` / `x26_off` / `rt_table` access.
                let mut loaded_rt_table = false;
                let mut loaded_entry_off = None;
                let mut loaded_x26_off = None;

                if base == 26 {
                    if disp == rt_ptr_off {
                        loaded_rt_table = true;
                    }
                    if let Some(desc) = constants.describe_instance_offset(disp, text_resolver) {
                        record_instance_hit(&desc, &mut out, collect_text);
                    }
                    loaded_x26_off = Some(disp);
                } else if (base as usize) < 31 {
                    let st = tracker.regs[base as usize];
                    if st.is_rt_table {
                        if let Ok(off) = u32::try_from(disp)
                            && let Some(entry) = runtime_entries::entry_by_table_offset(off)
                        {
                            loaded_entry_off = Some(off);
                            if collect_text {
                                out.annotations.push(format!("runtime::{}", entry.name));
                            }
                        }
                    } else if let Some(p) = st.pc_addr {
                        if let Ok(addr) = u32::try_from(p.wrapping_add(disp))
                            && constants.is_in_constant_pool(addr)
                        {
                            let (is_simd, width) = load_reg_width(&insn.operands[0]);
                            if let Some(desc) =
                                constants.describe_literal_load(addr, is_simd, width)
                            {
                                out.constant_hits += 1;
                                if collect_text {
                                    out.annotations.push(desc);
                                }
                            }
                        }
                    } else if let Some(xo) = st.x26_off {
                        let total = xo.wrapping_add(disp);
                        if let Some(desc) = constants.describe_instance_offset(total, text_resolver)
                        {
                            record_instance_hit(&desc, &mut out, collect_text);
                        }
                        if total == rt_ptr_off {
                            loaded_rt_table = true;
                        }
                    }
                }

                let _ = loaded_x26_off;
                if let Some(rd) = reg_index(&insn.operands[0])
                    && (rd as usize) < 31
                {
                    tracker.clear_reg(rd);
                    tracker.regs[rd as usize].is_rt_table = loaded_rt_table;
                    tracker.regs[rd as usize].rt_entry_off = loaded_entry_off;
                }
            } else if let Some((base, idx_reg)) = mem_base_reg(&insn.operands[1]) {
                let mut loaded_entry_off = None;
                if (base as usize) < 31 && tracker.regs[base as usize].is_rt_table {
                    let idx_val = if (idx_reg as usize) < 31 {
                        tracker.regs[idx_reg as usize].imm
                    } else {
                        None
                    };
                    if let Some(val) = idx_val
                        && let Ok(off) = u32::try_from(val)
                        && let Some(entry) = runtime_entries::entry_by_table_offset(off)
                    {
                        loaded_entry_off = Some(off);
                        if collect_text {
                            out.annotations.push(format!("runtime::{}", entry.name));
                        }
                    }
                }
                if let Some(rd) = reg_index(&insn.operands[0])
                    && (rd as usize) < 31
                {
                    tracker.clear_reg(rd);
                    tracker.regs[rd as usize].rt_entry_off = loaded_entry_off;
                }
            } else if let Some(rd) = reg_index(&insn.operands[0]) {
                tracker.clear_reg(rd);
            }
        }
        Opcode::STR
        | Opcode::STUR
        | Opcode::STRB
        | Opcode::STRH
        | Opcode::STURB
        | Opcode::STURH => {
            if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                if base == 26 {
                    if let Some(desc) = constants.describe_instance_offset(disp, text_resolver) {
                        record_instance_hit(&desc, &mut out, collect_text);
                    }
                } else if (base as usize) < 31
                    && let Some(xo) = tracker.regs[base as usize].x26_off
                {
                    let total = xo.wrapping_add(disp);
                    if let Some(desc) = constants.describe_instance_offset(total, text_resolver) {
                        record_instance_hit(&desc, &mut out, collect_text);
                    }
                }
            }
        }
        Opcode::LDP => {
            if let Some((base, disp)) = mem_base_disp(&insn.operands[2])
                && base == 26
                && let Some(desc) = constants.describe_instance_offset(disp, text_resolver)
            {
                record_instance_hit(&desc, &mut out, collect_text);
            }
            if let Some(r0) = reg_index(&insn.operands[0]) {
                tracker.clear_reg(r0);
            }
            if let Some(r1) = reg_index(&insn.operands[1]) {
                tracker.clear_reg(r1);
            }
        }
        Opcode::STP => {
            if let Some((base, disp)) = mem_base_disp(&insn.operands[2])
                && base == 26
                && let Some(desc) = constants.describe_instance_offset(disp, text_resolver)
            {
                record_instance_hit(&desc, &mut out, collect_text);
            }
        }
        _ => {
            // Conservatively invalidate destination register `operands[0]` when written.
            if let Some(rd) = reg_index(&insn.operands[0]) {
                tracker.clear_reg(rd);
            }
        }
    }

    out
}

fn is_semantic_target(kind: &CallTargetKind) -> bool {
    match kind {
        CallTargetKind::Unresolved { .. } => false,
        CallTargetKind::SharedCodeStub { label, .. } => label != "stub",
        _ => true,
    }
}

fn record_instance_hit(desc: &str, out: &mut StepOutcome, collect_text: bool) {
    out.instance_hits += 1;
    if desc.starts_with("stringCell[") {
        out.constant_hits += 1;
    } else if desc.starts_with("siteCache[")
        || desc.starts_with("siteAnswer[")
        || desc.starts_with("global[")
    {
        out.property_hits += 1;
    }
    if collect_text {
        out.annotations.push(desc.to_string());
    }
}

fn load_reg_width(op: &Operand) -> (bool, u8) {
    match *op {
        Operand::Register(SizeCode::W, _) => (false, 32),
        Operand::Register(SizeCode::X, _) => (false, 64),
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
