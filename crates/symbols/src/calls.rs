//! Call, stub, veneer, argument-thunk, and runtime-operation target resolution.

use std::collections::HashSet;

use bun_aot_image::{
    AotImage, ImageSection,
    format::{ImageInnerEntry, StubAddressInImage, StubReturnSite},
    program_tables::ProgramTableIndex,
};
use serde::Serialize;
use yaxpeax_arch::Decoder;
use yaxpeax_arm::armv8::a64::{InstDecoder, Opcode, Operand, ShiftStyle, SizeCode};

use crate::catalog::FunctionCatalog;
use crate::constants::ConstantResolver;
use crate::runtime_entries;
use crate::stub_keys::DecodedStubKey;
use crate::text::{ImageTextResolver, read_u32_le};

/// Lightweight register state passed from a caller basic block into stub/thunk resolution.
#[derive(Debug, Clone, Copy, Default)]
pub struct CallerRegHints {
    /// Known 64-bit immediate values for registers `x0..x30`.
    pub imms: [Option<u64>; 31],
}

impl CallerRegHints {
    /// Reads the tracked constant for ARM64 GPR `reg` (`0..31`), if known.
    pub fn get(&self, reg: u16) -> Option<u64> {
        self.imms.get(reg as usize).copied().flatten()
    }
}

/// Classification of a resolved branch or call target.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CallTargetKind {
    /// Target enters a cataloged JS/compiled function (or secondary offset inside it).
    Function {
        /// Function index in `FunctionCatalog`.
        function_index: u32,
        /// Recovered function name.
        name: String,
        /// Byte offset inside the function (`0` for primary entry).
        offset_in_function: u32,
        /// True when the function appears in `constructEntrypoints`.
        is_construct_entrypoint: bool,
    },
    /// Target hits an explicit `ImageInnerEntry`.
    InnerEntry {
        /// Function index recorded by the inner entry.
        function_index: u32,
        /// Recovered function name.
        name: String,
        /// Code offset of the inner entry.
        code_offset: u32,
    },
    /// Target matches a `StubAddresses` record in `SharedCode`.
    Stub {
        /// Offset inside `SharedCode`.
        shared_code_offset: u32,
        /// Human-readable decoded stub key (`Family.form(...)`).
        label: String,
        /// Resolved runtime operation name when `OperationOffset` is known.
        runtime_operation: Option<String>,
    },
    /// Target reaches a runtime table operation directly or through a stub/thunk.
    RuntimeOperation {
        /// Canonical entry name (`operationAOT*`, `HandleException`, etc.).
        name: String,
        /// Index in `JSC::AOT::Entry`.
        entry_index: u16,
        /// Intermediate path description (e.g. `veneer`, `arg_thunk`, `shared_code`).
        via: String,
    },
    /// Target hits a recognized `SharedCode` stub pattern (`CalledByCode`) not listed in `StubAddresses`.
    SharedCodeStub {
        /// Offset inside `SharedCode`.
        shared_code_offset: u32,
        /// Decoded pattern description (e.g., `StringConstant`, `BuiltinCell`, `SiteCache`).
        label: String,
    },
    /// Target lies in WebAssembly, FFI, or RegExp JIT code regions.
    SpecialRegion {
        /// Region label (`wasm`, `ffi`, `regexp`).
        region: &'static str,
        /// Offset relative to region start.
        offset: u32,
    },
    /// Target could not be semantically identified (`SharedCode` unknown stub or out-of-range).
    Unresolved {
        /// Code offset.
        code_offset: u32,
    },
}

/// Resolution result for one call/branch target.
#[derive(Debug, Clone, Serialize)]
pub struct ResolvedTarget {
    /// Original target offset in the image code section.
    pub target_offset: u32,
    /// Decoded target classification.
    pub kind: CallTargetKind,
    /// Optional chain of intermediate hops (veneers / thunks) traversed.
    pub hops: Vec<u32>,
}

impl ResolvedTarget {
    /// Returns true if the target resolved to a named function, inner entry, stub key,
    /// runtime operation, special region, or recognized shared-code stub pattern.
    pub fn is_resolved(&self) -> bool {
        !matches!(self.kind, CallTargetKind::Unresolved { .. })
    }

    /// Formats a compact annotation comment string for disassembly output.
    pub fn format_annotation(&self) -> String {
        match &self.kind {
            CallTargetKind::Function {
                name,
                offset_in_function,
                is_construct_entrypoint,
                ..
            } => {
                let ctor = if *is_construct_entrypoint {
                    " [ctor]"
                } else {
                    ""
                };
                if *offset_in_function == 0 {
                    format!("{name}{ctor}")
                } else {
                    format!("{name}+{offset_in_function:#x}{ctor}")
                }
            }
            CallTargetKind::InnerEntry {
                name, code_offset, ..
            } => {
                format!("{name} [inner@{code_offset:#x}]")
            }
            CallTargetKind::Stub {
                label,
                runtime_operation,
                ..
            } => {
                if let Some(op) = runtime_operation {
                    format!("{label} -> {op}")
                } else {
                    label.clone()
                }
            }
            CallTargetKind::RuntimeOperation { name, via, .. } => {
                if via.is_empty() {
                    name.clone()
                } else {
                    format!("{name} [{via}]")
                }
            }
            CallTargetKind::SharedCodeStub {
                label,
                shared_code_offset,
            } => format!("{label} (shared+{shared_code_offset:#x})"),
            CallTargetKind::SpecialRegion { region, offset } => format!("{region}+{offset:#x}"),
            CallTargetKind::Unresolved { code_offset } => format!("sub_{code_offset:x}"),
        }
    }
}

/// Sorted indices for resolving `BL`, `B`, veneers, thunks, stubs, and `StubReturnSites`.
pub struct CallResolver<'a> {
    code: &'a [u8],
    catalog: &'a FunctionCatalog,
    constants: &'a ConstantResolver<'a>,
    text: &'a ImageTextResolver<'a>,
    shared_code_copies: Vec<u32>,
    shared_code_size: u32,
    functions_end: u32,
    wasm_range: (u32, u32),
    ffi_range: (u32, u32),
    regexp_range: (u32, u32),
    stubs_by_offset: Vec<(u32, StubAddressInImage)>,
    inner_entries: Vec<ImageInnerEntry>,
    stub_return_sites: Vec<StubReturnSite>,
    construct_entrypoints: HashSet<u32>,
}

impl<'a> CallResolver<'a> {
    /// Builds sorted call/stub/inner-entry tables from `image` and `catalog`.
    pub fn new(
        image: &'a AotImage<'a>,
        catalog: &'a FunctionCatalog,
        constants: &'a ConstantResolver<'a>,
        text: &'a ImageTextResolver<'a>,
    ) -> Self {
        let header = image.header();
        let ranges = &header.code;

        let mut shared_code_copies: Vec<u32> = image
            .section_bytes(ImageSection::SharedCodeCopies)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        shared_code_copies.sort_unstable();

        let mut stubs_by_offset: Vec<(u32, StubAddressInImage)> = image
            .stub_addresses()
            .into_iter()
            .map(|s| (s.offset, s))
            .collect();
        stubs_by_offset.sort_unstable_by_key(|(off, s)| (*off, s.key));

        let mut inner_entries =
            parse_inner_entries(image.section_bytes(ImageSection::InnerEntries));
        inner_entries.sort_unstable_by_key(|e| e.code_offset);

        let mut stub_return_sites = image.stub_return_sites();
        stub_return_sites.sort_unstable_by_key(|r| r.offset);

        let construct_bytes = image
            .program_tables()
            .table_bytes(ProgramTableIndex::constructEntrypoints);
        let mut construct_entrypoints = HashSet::new();
        for chunk in construct_bytes.as_chunks::<8>().0 {
            if let Some(fn_id) = read_u32_le(chunk, 0) {
                construct_entrypoints.insert(fn_id);
            }
        }

        Self {
            code: image.code_bytes(),
            catalog,
            constants,
            text,
            shared_code_copies,
            shared_code_size: ranges.shared_code_size,
            functions_end: ranges.functions_end,
            wasm_range: (
                ranges.web_assembly_code_offset,
                ranges
                    .web_assembly_code_offset
                    .saturating_add(ranges.web_assembly_code_size),
            ),
            ffi_range: (
                ranges.ffi_code_offset,
                ranges.ffi_code_offset.saturating_add(ranges.ffi_code_size),
            ),
            regexp_range: (ranges.reg_exp_code_offset, ranges.constants_offset),
            stubs_by_offset,
            inner_entries,
            stub_return_sites,
            construct_entrypoints,
        }
    }

    /// Checks whether `code_offset` is a recorded `StubReturnSite` and returns its raw kind byte.
    pub fn stub_return_site_kind(&self, code_offset: u32) -> Option<u8> {
        let idx = self
            .stub_return_sites
            .binary_search_by_key(&code_offset, |r| r.offset)
            .ok()?;
        Some(self.stub_return_sites[idx].kind)
    }

    /// Resolves a direct code target offset (`BL` or external `B`) into a semantic target.
    pub fn resolve_target(
        &self,
        target_offset: u32,
        caller_hints: Option<&CallerRegHints>,
    ) -> ResolvedTarget {
        let mut hops = Vec::new();
        let mut visited = [0u32; 8];
        let mut cur = target_offset;
        let mut hints = caller_hints.copied().unwrap_or_default();
        for (visited_len, depth) in (0..8).enumerate() {
            if visited[..visited_len].contains(&cur) {
                break;
            }
            visited[visited_len] = cur;

            if let Some(next) = self.follow_veneer_or_thunk_hop(cur, &mut hints) {
                hops.push(cur);
                cur = next;
                continue;
            }

            if depth > 0 {
                // We followed a veneer or thunk to `cur`; now classify `cur`.
                return self.classify_direct_or_shared(target_offset, cur, hops, &hints);
            }
            break;
        }

        self.classify_direct_or_shared(target_offset, cur, hops, &hints)
    }

    fn classify_direct_or_shared(
        &self,
        original_target: u32,
        cur: u32,
        hops: Vec<u32>,
        hints: &CallerRegHints,
    ) -> ResolvedTarget {
        // 1. Check exact InnerEntries first.
        if let Ok(idx) = self
            .inner_entries
            .binary_search_by_key(&cur, |e| e.code_offset)
        {
            let entry = &self.inner_entries[idx];
            let name = self
                .catalog
                .functions
                .get(entry.function as usize)
                .map(|f| f.name.clone())
                .unwrap_or_else(|| format!("<func_{}>", entry.function));
            return ResolvedTarget {
                target_offset: original_target,
                kind: CallTargetKind::InnerEntry {
                    function_index: entry.function,
                    name,
                    code_offset: cur,
                },
                hops,
            };
        }

        // 2. Check SharedCode copies BEFORE functions_end because SharedCodeCopies sit inside [0, functions_end)!
        if let Some(rel) = self.shared_code_offset(cur) {
            return self.resolve_shared_code(original_target, cur, rel, hops, hints);
        }

        // 3. Check cataloged function ranges.
        if let Some(func) = self.catalog.function_at_offset(cur) {
            return ResolvedTarget {
                target_offset: original_target,
                kind: CallTargetKind::Function {
                    function_index: func.index,
                    name: func.name.clone(),
                    offset_in_function: cur - func.code_start,
                    is_construct_entrypoint: self
                        .construct_entrypoints
                        .contains(&func.root_function),
                },
                hops,
            };
        }

        // 4. Special regions (wasm / ffi / regexp).
        if cur >= self.wasm_range.0 && cur < self.wasm_range.1 {
            return ResolvedTarget {
                target_offset: original_target,
                kind: CallTargetKind::SpecialRegion {
                    region: "wasm",
                    offset: cur - self.wasm_range.0,
                },
                hops,
            };
        }
        if cur >= self.ffi_range.0 && cur < self.ffi_range.1 {
            return ResolvedTarget {
                target_offset: original_target,
                kind: CallTargetKind::SpecialRegion {
                    region: "ffi",
                    offset: cur - self.ffi_range.0,
                },
                hops,
            };
        }
        if cur >= self.regexp_range.0 && cur < self.regexp_range.1 {
            return ResolvedTarget {
                target_offset: original_target,
                kind: CallTargetKind::SpecialRegion {
                    region: "regexp",
                    offset: cur - self.regexp_range.0,
                },
                hops,
            };
        }

        let _ = self.functions_end;
        ResolvedTarget {
            target_offset: original_target,
            kind: CallTargetKind::Unresolved { code_offset: cur },
            hops,
        }
    }

    fn resolve_shared_code(
        &self,
        original_target: u32,
        abs_offset: u32,
        rel_offset: u32,
        hops: Vec<u32>,
        hints: &CallerRegHints,
    ) -> ResolvedTarget {
        if let Some(stub) = self.lookup_stub_at(rel_offset) {
            let decoded = DecodedStubKey::decode(stub.key);
            let mut runtime_op = decoded.runtime_entry_name().map(str::to_string);
            if runtime_op.is_none()
                && let Some(fam) = decoded.family
                && matches!(
                    fam.immediate_meaning,
                    crate::stub_keys::ImmediateMeaning::OperationOffset
                )
                && let Some(x9) = hints.get(9)
                && let Ok(off) = u32::try_from(x9)
                && let Some(entry) = runtime_entries::entry_by_table_offset(off)
            {
                runtime_op = Some(entry.name.to_string());
            }
            return ResolvedTarget {
                target_offset: original_target,
                kind: CallTargetKind::Stub {
                    shared_code_offset: rel_offset,
                    label: decoded.to_string(),
                    runtime_operation: runtime_op,
                },
                hops,
            };
        }

        // Inspect stub body instructions at `abs_offset` inside `SharedCode`.
        if let Some(kind) = self.inspect_shared_code_body(abs_offset, rel_offset, hints, &hops) {
            return ResolvedTarget {
                target_offset: original_target,
                kind,
                hops,
            };
        }

        // Any target strictly inside SharedCode without an exact pattern still resolves as a SharedCode stub.
        ResolvedTarget {
            target_offset: original_target,
            kind: CallTargetKind::SharedCodeStub {
                shared_code_offset: rel_offset,
                label: "stub".to_string(),
            },
            hops,
        }
    }

    /// Maps an absolute code offset into a `SharedCode` relative offset if it falls within any `SharedCodeCopy`.
    pub fn shared_code_offset(&self, abs_offset: u32) -> Option<u32> {
        if self.shared_code_size == 0 || self.shared_code_copies.is_empty() {
            return None;
        }
        let pos = self
            .shared_code_copies
            .partition_point(|&copy| copy <= abs_offset);
        let copy = *pos
            .checked_sub(1)
            .and_then(|i| self.shared_code_copies.get(i))?;
        let rel = abs_offset - copy;
        if rel < self.shared_code_size {
            Some(rel)
        } else {
            None
        }
    }

    /// Looks up an exact `StubAddressInImage` at `shared_code_offset`.
    pub fn lookup_stub_at(&self, shared_code_offset: u32) -> Option<&StubAddressInImage> {
        let idx = self
            .stubs_by_offset
            .binary_search_by_key(&shared_code_offset, |(off, _)| *off)
            .ok()?;
        Some(&self.stubs_by_offset[idx].1)
    }

    /// Detects veneers (`ADRP + ADD + BR`, `B`) and short argument/operation-offset thunks (`... ; B target`).
    fn follow_veneer_or_thunk_hop(&self, offset: u32, hints: &mut CallerRegHints) -> Option<u32> {
        let decoder = InstDecoder::default();
        let mut local_hints = *hints;
        let mut pages: [Option<i64>; 31] = [None; 31];
        let mut addrs: [Option<i64>; 31] = [None; 31];

        for step in 0..8usize {
            let pc = offset as usize + step * 4;
            let bytes = self.code.get(pc..pc + 4)?;
            let mut insn = yaxpeax_arm::armv8::a64::Instruction::default();
            if decoder
                .decode_into(&mut insn, &mut yaxpeax_arch::U8Reader::new(bytes))
                .is_err()
            {
                return None;
            }
            match insn.opcode {
                Opcode::B => {
                    if let Operand::PCOffset(delta) = insn.operands[0] {
                        let target = (pc as i64).checked_add(delta)?;
                        if target >= 0 && (target as usize) < self.code.len() {
                            *hints = local_hints;
                            return Some(target as u32);
                        }
                    }
                    return None;
                }
                Opcode::BR => {
                    if let Some(reg) = reg_index(&insn.operands[0])
                        && let Some(target) = addrs.get(reg as usize).copied().flatten()
                        && target >= 0
                        && (target as usize) < self.code.len()
                    {
                        *hints = local_hints;
                        return Some(target as u32);
                    }
                    return None;
                }
                Opcode::ADRP => {
                    if let (Some(rd), Operand::PCOffset(delta)) =
                        (reg_index(&insn.operands[0]), &insn.operands[1])
                        && (rd as usize) < 31
                    {
                        let page_base = ((pc as i64) & !0xfff).wrapping_add(*delta);
                        pages[rd as usize] = Some(page_base);
                        addrs[rd as usize] = Some(page_base);
                        continue;
                    }
                }
                Opcode::ADD => {
                    if let (Some(rd), Some(rn), Some(imm)) = (
                        reg_index(&insn.operands[0]),
                        reg_index(&insn.operands[1]),
                        imm_operand(&insn.operands[2]),
                    ) && (rd as usize) < 31
                        && (rn as usize) < 31
                    {
                        if let Some(base) = pages[rn as usize] {
                            addrs[rd as usize] = Some(base.wrapping_add(imm as i64));
                        } else if let Some(prev) = local_hints.imms[rn as usize] {
                            local_hints.imms[rd as usize] = Some(prev.wrapping_add(imm));
                        }
                        continue;
                    }
                }
                Opcode::MOVZ => {
                    if let Some((rd, val)) = decode_movz(&insn)
                        && (rd as usize) < 31
                    {
                        local_hints.imms[rd as usize] = Some(val);
                        continue;
                    }
                }
                Opcode::MOVN => {
                    if let Some((rd, val)) = decode_movn(&insn)
                        && (rd as usize) < 31
                    {
                        local_hints.imms[rd as usize] = Some(val);
                        continue;
                    }
                }
                Opcode::MOVK => {
                    if let Some((rd, shift, imm16)) = decode_movk(&insn)
                        && (rd as usize) < 31
                        && let Some(cur) = local_hints.imms[rd as usize]
                    {
                        let mask = !(0xffffu64 << shift);
                        local_hints.imms[rd as usize] =
                            Some((cur & mask) | ((imm16 as u64) << shift));
                        continue;
                    }
                }
                Opcode::ORR => {
                    if let Some((rd, val)) = decode_orr_mov(&insn, &local_hints)
                        && (rd as usize) < 31
                    {
                        local_hints.imms[rd as usize] = Some(val);
                        continue;
                    }
                }
                // Simple argument setup moves seen in ArgumentThunks / stub prologues.
                Opcode::STR
                | Opcode::STP
                | Opcode::STUR
                | Opcode::SUB
                | Opcode::SUBS
                | Opcode::LDP
                | Opcode::LDR
                | Opcode::LDUR
                | Opcode::HINT => {
                    // Notice `LDR` from `[x26, ...]` might be a runtime operation stub itself;
                    // only treat as thunk if not branching yet and no register was overwritten
                    // with unknown runtime table pointer, except wait: if a stub does `ldur x11, [x26]`,
                    // it doesn't end in `B`, it ends in `BR`/`BLR`, handled cleanly by `inspect_shared_code_body`.
                    if let Some(rd) = reg_index(&insn.operands[0])
                        && (rd as usize) < 31
                    {
                        local_hints.imms[rd as usize] = None;
                    }
                    continue;
                }
                _ => return None,
            }
        }
        None
    }

    fn inspect_shared_code_body(
        &self,
        abs_offset: u32,
        rel_offset: u32,
        hints: &CallerRegHints,
        hops: &[u32],
    ) -> Option<CallTargetKind> {
        let decoder = InstDecoder::default();
        let rt_ptr_off = self.constants.layout().runtime_table_offset;
        let l = self.constants.layout();

        // Reg state:
        //  reg_is_rt_table[r]: register holds Instance.runtimeTable pointer
        //  reg_is_entry[r]: Some(entry_byte_offset) if loaded from [rt_table, #imm] or [rt_table, x9]
        //  reg_x26_addr[r]: Some(offset_from_x26)
        let mut reg_is_rt_table = [false; 31];
        let mut reg_is_entry: [Option<u32>; 31] = [None; 31];
        let mut reg_x26_addr: [Option<i64>; 31] = [None; 31];
        let mut imms = hints.imms;
        let mut detected_hint: Option<String> = None;
        let mut slow_paths: [u32; 4] = [0; 4];
        let mut slow_len = 0usize;

        // First scan entry basic block (following unconditional `B` up to 3 hops), queuing up to
        // 4 conditional slow-path branch targets inside SharedCode so fast-path `ret` stubs still
        // recover the slow-path `operationAOT*` call when present.
        let mut block_pc = abs_offset as usize;
        let mut jump_hops = 0usize;
        for step in 0..24usize {
            let pc = block_pc + step * 4;
            let bytes = match self.code.get(pc..pc + 4) {
                Some(b) => b,
                None => break,
            };
            let mut insn = yaxpeax_arm::armv8::a64::Instruction::default();
            if decoder
                .decode_into(&mut insn, &mut yaxpeax_arch::U8Reader::new(bytes))
                .is_err()
            {
                break;
            }

            match insn.opcode {
                Opcode::MOVZ => {
                    if let Some((rd, val)) = decode_movz(&insn)
                        && (rd as usize) < 31
                    {
                        imms[rd as usize] = Some(val);
                        reg_is_rt_table[rd as usize] = false;
                        reg_is_entry[rd as usize] = None;
                        reg_x26_addr[rd as usize] = None;
                    }
                }
                Opcode::MOVN => {
                    if let Some((rd, val)) = decode_movn(&insn)
                        && (rd as usize) < 31
                    {
                        imms[rd as usize] = Some(val);
                        reg_is_rt_table[rd as usize] = false;
                        reg_is_entry[rd as usize] = None;
                    }
                }
                Opcode::MOVK => {
                    if let Some((rd, shift, imm16)) = decode_movk(&insn)
                        && (rd as usize) < 31
                        && let Some(cur) = imms[rd as usize]
                    {
                        let mask = !(0xffffu64 << shift);
                        imms[rd as usize] = Some((cur & mask) | ((imm16 as u64) << shift));
                    }
                }
                Opcode::ORR => {
                    if let Some((rd, val)) = decode_orr_mov(&insn, &CallerRegHints { imms })
                        && (rd as usize) < 31
                    {
                        imms[rd as usize] = Some(val);
                        reg_is_rt_table[rd as usize] = false;
                        reg_is_entry[rd as usize] = None;
                    }
                }
                Opcode::ADD => {
                    if let (Some(rd), Some(rn), Some(imm)) = (
                        reg_index(&insn.operands[0]),
                        reg_index(&insn.operands[1]),
                        imm_operand(&insn.operands[2]),
                    ) && (rd as usize) < 31
                    {
                        let base_x26 = if rn == 26 {
                            Some(0i64)
                        } else if (rn as usize) < 31 {
                            reg_x26_addr[rn as usize]
                        } else {
                            None
                        };
                        if let Some(b) = base_x26 {
                            let new_off = b.wrapping_add(imm as i64);
                            reg_x26_addr[rd as usize] = Some(new_off);
                            if new_off >= l.string_cells_start
                                && new_off < l.string_cells_end + 0x10000
                            {
                                detected_hint.get_or_insert_with(|| "StringConstant".to_string());
                            }
                        }
                        if (rn as usize) < 31 && reg_is_rt_table[rn as usize] {
                            let idx = imm as u32;
                            reg_is_entry[rd as usize] = Some(idx);
                        }
                    }
                }
                Opcode::LDR | Opcode::LDUR | Opcode::LDRSW => {
                    if let Some(rd) = reg_index(&insn.operands[0])
                        && (rd as usize) < 31
                    {
                        if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                            if base == 26 {
                                if disp == rt_ptr_off {
                                    reg_is_rt_table[rd as usize] = true;
                                    reg_is_entry[rd as usize] = None;
                                } else if disp == l.prefix_builtin_cells {
                                    detected_hint.get_or_insert_with(|| "BuiltinCell".to_string());
                                } else if disp == l.image_names_of_sites_by_distance {
                                    detected_hint.get_or_insert_with(|| "SiteCache".to_string());
                                } else if let Some(desc) =
                                    self.constants.describe_instance_offset(disp, self.text)
                                {
                                    detected_hint.get_or_insert(desc);
                                }
                            } else if (base as usize) < 31 && reg_is_rt_table[base as usize] {
                                if let Ok(off) = u32::try_from(disp) {
                                    reg_is_entry[rd as usize] = Some(off);
                                }
                            } else if (base as usize) < 31
                                && let Some(x26_off) = reg_x26_addr[base as usize]
                            {
                                let total = x26_off.wrapping_add(disp);
                                if total >= l.string_cells_start
                                    && total < l.string_cells_end + 0x10000
                                {
                                    detected_hint
                                        .get_or_insert_with(|| "StringConstant".to_string());
                                }
                            }
                        } else if let Some((base, idx_reg)) = mem_base_reg(&insn.operands[1]) {
                            if (base as usize) < 31
                                && reg_is_rt_table[base as usize]
                                && let Some(idx_val) = imms.get(idx_reg as usize).copied().flatten()
                                && let Ok(off) = u32::try_from(idx_val)
                            {
                                reg_is_entry[rd as usize] = Some(off);
                            } else if (base as usize) < 31
                                && let Some(x26_off) = reg_x26_addr[base as usize]
                                && x26_off >= l.string_cells_start
                                && x26_off < l.string_cells_end + 0x10000
                            {
                                if let Some(str_idx) =
                                    hints.get(idx_reg).and_then(|v| u32::try_from(v).ok())
                                    && let Some(s) = self.text.resolve_string_constant(str_idx)
                                {
                                    detected_hint = Some(format!("StringConstant({s:?})"));
                                } else {
                                    detected_hint
                                        .get_or_insert_with(|| "StringConstant".to_string());
                                }
                            }
                            if base == 26 {
                                detected_hint.get_or_insert_with(|| "SiteCache".to_string());
                            }
                        }
                    }
                }
                Opcode::BLR | Opcode::BR => {
                    if let Some(target_reg) = reg_index(&insn.operands[0])
                        && (target_reg as usize) < 31
                        && let Some(entry_off) = reg_is_entry[target_reg as usize]
                        && let Some(entry) = runtime_entries::entry_by_table_offset(entry_off)
                    {
                        let via = if hops.is_empty() {
                            format!("shared+{rel_offset:#x}")
                        } else {
                            format!("thunk->shared+{rel_offset:#x}")
                        };
                        return Some(CallTargetKind::RuntimeOperation {
                            name: entry.name.to_string(),
                            entry_index: entry.index,
                            via,
                        });
                    }
                    break;
                }
                Opcode::B => {
                    if jump_hops < 3
                        && let Operand::PCOffset(delta) = insn.operands[0]
                        && let Some(target) = (pc as i64).checked_add(delta)
                        && target >= 0
                        && self.shared_code_offset(target as u32).is_some()
                    {
                        // Reset loop offset via block_pc adjustment below.
                        let _ = target;
                        jump_hops += 1;
                        block_pc = (target as usize).saturating_sub((step + 1) * 4);
                        continue;
                    }
                    break;
                }
                Opcode::Bcc(_) | Opcode::CBZ | Opcode::CBNZ | Opcode::TBZ | Opcode::TBNZ => {
                    let off_op = match insn.opcode {
                        Opcode::Bcc(_) => &insn.operands[0],
                        Opcode::CBZ | Opcode::CBNZ => &insn.operands[1],
                        Opcode::TBZ | Opcode::TBNZ => &insn.operands[2],
                        _ => &Operand::Nothing,
                    };
                    if slow_len < slow_paths.len()
                        && let Operand::PCOffset(delta) = *off_op
                        && delta.abs() <= 0x4000
                        && let Some(target) = (pc as i64).checked_add(delta)
                        && target >= 0
                        && self.shared_code_offset(target as u32).is_some()
                    {
                        slow_paths[slow_len] = target as u32;
                        slow_len += 1;
                    }
                }
                Opcode::RET => break,
                Opcode::BL => {
                    if step <= 4
                        && let Operand::PCOffset(delta) = insn.operands[0]
                        && let Some(sub_target) = (pc as i64).checked_add(delta)
                        && sub_target >= 0
                        && let Some(sub_rel) = self.shared_code_offset(sub_target as u32)
                        && let Some(stub) = self.lookup_stub_at(sub_rel)
                    {
                        let decoded = DecodedStubKey::decode(stub.key);
                        detected_hint.get_or_insert_with(|| decoded.to_string());
                    }
                }
                _ => {}
            }
        }

        // If no direct runtime call was found in the primary block, check queued slow-path blocks
        // (common in fast-path inline checks that branch to `slow:` -> `operationAOT*`).
        for &slow_pc in &slow_paths[..slow_len] {
            if let Some(op_name) = self.scan_slow_path_runtime_call(slow_pc, &imms, rt_ptr_off) {
                let label = if let Some(hint) = detected_hint {
                    format!("{hint} / {op_name}")
                } else {
                    op_name
                };
                return Some(CallTargetKind::SharedCodeStub {
                    shared_code_offset: rel_offset,
                    label,
                });
            }
        }

        detected_hint.map(|label| CallTargetKind::SharedCodeStub {
            shared_code_offset: rel_offset,
            label,
        })
    }

    fn scan_slow_path_runtime_call(
        &self,
        start_pc: u32,
        caller_imms: &[Option<u64>; 31],
        rt_ptr_off: i64,
    ) -> Option<String> {
        let decoder = InstDecoder::default();
        let mut reg_is_rt = [false; 31];
        let mut reg_entry: [Option<u32>; 31] = [None; 31];
        let mut imms = *caller_imms;
        let mut cur_pc = start_pc as usize;

        for _ in 0..18usize {
            let bytes = self.code.get(cur_pc..cur_pc + 4)?;
            let mut insn = yaxpeax_arm::armv8::a64::Instruction::default();
            if decoder
                .decode_into(&mut insn, &mut yaxpeax_arch::U8Reader::new(bytes))
                .is_err()
            {
                return None;
            }
            match insn.opcode {
                Opcode::MOVZ => {
                    if let Some((rd, val)) = decode_movz(&insn)
                        && (rd as usize) < 31
                    {
                        imms[rd as usize] = Some(val);
                    }
                }
                Opcode::MOVK => {
                    if let Some((rd, shift, imm16)) = decode_movk(&insn)
                        && (rd as usize) < 31
                        && let Some(cur) = imms[rd as usize]
                    {
                        imms[rd as usize] =
                            Some((cur & !(0xffffu64 << shift)) | ((imm16 as u64) << shift));
                    }
                }
                Opcode::LDR | Opcode::LDUR => {
                    if let Some(rd) = reg_index(&insn.operands[0])
                        && (rd as usize) < 31
                    {
                        if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                            if base == 26 && disp == rt_ptr_off {
                                reg_is_rt[rd as usize] = true;
                            } else if (base as usize) < 31
                                && reg_is_rt[base as usize]
                                && let Ok(off) = u32::try_from(disp)
                            {
                                reg_entry[rd as usize] = Some(off);
                            }
                        } else if let Some((base, idx_reg)) = mem_base_reg(&insn.operands[1])
                            && (base as usize) < 31
                            && reg_is_rt[base as usize]
                            && let Some(val) = imms.get(idx_reg as usize).copied().flatten()
                            && let Ok(off) = u32::try_from(val)
                        {
                            reg_entry[rd as usize] = Some(off);
                        }
                    }
                }
                Opcode::BLR | Opcode::BR => {
                    if let Some(r) = reg_index(&insn.operands[0])
                        && (r as usize) < 31
                        && let Some(off) = reg_entry[r as usize]
                        && let Some(entry) = runtime_entries::entry_by_table_offset(off)
                    {
                        return Some(entry.name.to_string());
                    }
                    return None;
                }
                Opcode::B => {
                    if let Operand::PCOffset(delta) = insn.operands[0]
                        && let Some(target) = (cur_pc as i64).checked_add(delta)
                        && target >= 0
                        && self.shared_code_offset(target as u32).is_some()
                    {
                        cur_pc = target as usize;
                        continue;
                    }
                    return None;
                }
                Opcode::RET => return None,
                _ => {}
            }
            cur_pc += 4;
        }
        None
    }
}

fn parse_inner_entries(bytes: &[u8]) -> Vec<ImageInnerEntry> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .filter_map(|c| {
            let code_offset = read_u32_le(c, 0)?;
            let function = read_u32_le(c, 4)?;
            Some(ImageInnerEntry {
                code_offset,
                function,
            })
        })
        .collect()
}

pub(crate) fn reg_index(op: &Operand) -> Option<u16> {
    match *op {
        Operand::Register(_, r) | Operand::RegisterOrSP(_, r) => Some(r),
        _ => None,
    }
}

pub(crate) fn imm_operand(op: &Operand) -> Option<u64> {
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

pub(crate) fn mem_base_disp(op: &Operand) -> Option<(u16, i64)> {
    match *op {
        Operand::RegPreIndex(base, disp, _) | Operand::RegPostIndex(base, disp) => {
            Some((base, disp as i64))
        }
        _ => None,
    }
}

pub(crate) fn mem_base_reg(op: &Operand) -> Option<(u16, u16)> {
    match *op {
        Operand::RegRegOffset(base, idx, _, _, _) | Operand::RegPostIndexReg(base, idx) => {
            Some((base, idx))
        }
        _ => None,
    }
}

pub(crate) fn decode_movz(insn: &yaxpeax_arm::armv8::a64::Instruction) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let val = match insn.operands[1] {
        Operand::ImmShift(imm, shift) => (imm as u64) << shift,
        Operand::Immediate(v) => v as u64,
        Operand::Imm64(v) => v,
        Operand::Imm16(v) => v as u64,
        _ => return None,
    };
    Some((
        rd,
        match sz {
            SizeCode::W => (val as u32) as u64,
            SizeCode::X => val,
        },
    ))
}

pub(crate) fn decode_movn(insn: &yaxpeax_arm::armv8::a64::Instruction) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let raw = match insn.operands[1] {
        Operand::ImmShift(imm, shift) => (imm as u64) << shift,
        Operand::Immediate(v) => v as u64,
        Operand::Imm64(v) => v,
        Operand::Imm16(v) => v as u64,
        _ => return None,
    };
    let val = match sz {
        SizeCode::W => (!raw as u32) as u64,
        SizeCode::X => !raw,
    };
    Some((rd, val))
}

pub(crate) fn decode_movk(insn: &yaxpeax_arm::armv8::a64::Instruction) -> Option<(u16, u8, u16)> {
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

pub(crate) fn decode_orr_mov(
    insn: &yaxpeax_arm::armv8::a64::Instruction,
    hints: &CallerRegHints,
) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let Operand::Register(_, rn) = insn.operands[1] else {
        return None;
    };
    if rn == 31 {
        // `orr rd, xzr, #imm` or `mov rd, rm`
        if let Some(imm) = imm_operand(&insn.operands[2]) {
            return Some((
                rd,
                match sz {
                    SizeCode::W => (imm as u32) as u64,
                    SizeCode::X => imm,
                },
            ));
        }
        if let Operand::Register(_, rm) = insn.operands[2] {
            if rm == 31 {
                return Some((rd, 0));
            }
            return hints.get(rm).map(|v| {
                (
                    rd,
                    match sz {
                        SizeCode::W => (v as u32) as u64,
                        SizeCode::X => v,
                    },
                )
            });
        }
        if let Operand::RegShift(ShiftStyle::LSL, 0, _, rm) = insn.operands[2] {
            if rm == 31 {
                return Some((rd, 0));
            }
            return hints.get(rm).map(|v| {
                (
                    rd,
                    match sz {
                        SizeCode::W => (v as u32) as u64,
                        SizeCode::X => v,
                    },
                )
            });
        }
    }
    None
}
