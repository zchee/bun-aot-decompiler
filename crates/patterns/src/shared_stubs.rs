//! Emitter-backed identification of `SharedCode` stubs (`CalledByCode`, `SlotHandlers`, and `StubAddresses`).

use std::collections::{HashMap, HashSet};

use bun_aot_image::{AotImage, ImageSection};
use bun_aot_symbols::{
    CallResolver, CallTargetKind, ConstantResolver, DecodedStubKey, FunctionCatalog,
    ImageTextResolver, runtime_entries,
};
use rayon::prelude::*;
use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::{InstDecoder, Instruction, Opcode, Operand, ShiftStyle, SizeCode};

use crate::ir_ops::{IrOpKind, SpeculationForm};

/// How a `SharedCode` stub entry point was identified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedStubOrigin {
    /// Listed explicitly in `ImageSection::StubAddresses`.
    StubAddresses,
    /// Listed in `ImageSection::SlotHandlers`.
    SlotHandlers,
    /// Identified by structural decoding of the `SharedCode` instruction body.
    BodyFingerprint,
    /// Identified via `CallResolver` runtime operation resolution (e.g. `ArgumentThunk` + `Entry`).
    RuntimeEntryCall,
}

/// Semantic classification of one `SharedCode` stub entry point (`rel_offset`).
#[derive(Debug, Clone)]
pub struct SharedStubInfo {
    /// Offset relative to the start of a `SharedCode` copy.
    pub shared_offset: u32,
    /// WebKit `StubFamily` name (from `AOTStub*Families.def`).
    pub family: &'static str,
    /// Optional stub form name.
    pub form: Option<&'static str>,
    /// Mapped IR operation kind.
    pub op_kind: IrOpKind,
    /// Speculation form for calls to this stub.
    pub speculation_form: SpeculationForm,
    /// Runtime `Entry` operation name if the stub dispatches to a single known operation.
    pub runtime_op: Option<&'static str>,
    /// True if this stub expects a `RuntimeTable::Entry` byte offset in `x9` (`CallOperation` / `TailCallOperation`).
    pub takes_entry_in_x9: bool,
    /// True if this stub expects a `RuntimeTable::Entry` byte offset in `x10` (`CallOperationPreservingRegisters`).
    pub takes_entry_in_x10: bool,
    /// True if this stub takes a `SiteCache` / `NamesOfSites` index in `x9`.
    pub takes_site_in_x9: bool,
    /// How this stub was identified.
    pub origin: SharedStubOrigin,
    /// Exact C++ emitter source reference (`file:line`) in `WebKit/Source/JavaScriptCore/aot/stubs/`.
    pub emitter_ref: &'static str,
}

/// Index of all identified `SharedCode` stubs in an `AotImage`, keyed by `shared_offset`.
pub struct SharedStubTable {
    by_rel_offset: HashMap<u32, SharedStubInfo>,
    slot_handlers: HashSet<u32>,
    shared_code_copies: Vec<u32>,
    shared_code_size: u32,
}

impl SharedStubTable {
    /// Builds a `SharedStubTable` for `image` by combining `StubAddresses`, `SlotHandlers`,
    /// and parallel structural scanning of all `SharedCode` targets called from function bodies.
    pub fn build(
        image: &AotImage<'_>,
        catalog: &FunctionCatalog,
        constants: &ConstantResolver<'_>,
        text: &ImageTextResolver<'_>,
        calls: &CallResolver<'_>,
    ) -> Self {
        let header = image.header();
        let code = image.code_bytes();
        let shared_code_size = header.code.shared_code_size;
        let mut shared_code_copies: Vec<u32> = image
            .section_bytes(ImageSection::SharedCodeCopies)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        shared_code_copies.sort_unstable();

        let mut by_rel_offset: HashMap<u32, SharedStubInfo> = HashMap::new();

        // 1. Seed from `ImageSection::SlotHandlers` (`AOTImageBuilder.cpp:163-177`).
        let mut slot_handlers = HashSet::new();
        let slot_handler_bytes = image.section_bytes(ImageSection::SlotHandlers);
        for (slot_idx, chunk) in slot_handler_bytes.as_chunks::<4>().0.iter().enumerate() {
            let rel_off = u32::from_le_bytes(*chunk);
            if rel_off != u32::MAX && rel_off < shared_code_size {
                slot_handlers.insert(rel_off);
                // First group is `allSlotHandlerTables` (StoreSlot), followed by `allAnswerHandlerTables` (ReadAnswerAtSite).
                // Exact boundary depends on table counts; refine from `StubAddresses` or body below.
                let _ = slot_idx;
            }
        }

        // 2. Seed from `ImageSection::StubAddresses` (`AOTImageBuilder.cpp:145-161`).
        for stub in image.stub_addresses() {
            let decoded = DecodedStubKey::decode(stub.key);
            if let Some(mut info) = classify_stub_family(
                stub.offset,
                decoded.family.map(|f| f.name).unwrap_or("Unknown"),
                decoded.form_name(),
                decoded.runtime_entry_name(),
                SharedStubOrigin::StubAddresses,
            ) {
                if let Some(rt) = info.runtime_op
                    && let Some((rt_kind, rt_form)) = map_runtime_op_to_ir(rt)
                {
                    info.op_kind = rt_kind;
                    info.speculation_form = rt_form;
                }
                by_rel_offset.entry(stub.offset).or_insert(info);
            }
        }

        // 3. Collect all distinct `SharedCode` relative offsets targeted by `BL` / `B` / `B.cc`
        // across all cataloged functions (scanning in parallel with `rayon`).
        let rel_targets = collect_shared_call_targets(
            code,
            catalog,
            &shared_code_copies,
            shared_code_size,
            calls,
        );

        let missing: Vec<u32> = rel_targets
            .into_iter()
            .filter(|rel| !by_rel_offset.contains_key(rel))
            .collect();

        // 4. Identify every `CalledByCode` stub target in parallel by inspecting its first
        // `SharedCodeCopy` (or scanning its body / following thunks).
        let first_copy = shared_code_copies.first().copied().unwrap_or(0);
        let decoded_stubs: Vec<(u32, SharedStubInfo)> = missing
            .par_iter()
            .filter_map(|&rel_off| {
                let abs_off = first_copy.checked_add(rel_off)?;
                let info = identify_shared_code_stub(
                    code,
                    abs_off,
                    rel_off,
                    &shared_code_copies,
                    shared_code_size,
                    constants,
                    text,
                    calls,
                    &by_rel_offset,
                    &slot_handlers,
                )?;
                Some((rel_off, info))
            })
            .collect();

        for (rel_off, info) in decoded_stubs {
            by_rel_offset.entry(rel_off).or_insert(info);
        }

        Self {
            by_rel_offset,
            slot_handlers,
            shared_code_copies,
            shared_code_size,
        }
    }

    /// Maps an absolute code offset into a `SharedCode` relative offset if it falls inside any copy.
    pub fn shared_offset_of(&self, abs_offset: u32) -> Option<u32> {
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

    /// Looks up stub metadata by `SharedCode` relative offset.
    pub fn get_by_rel(&self, shared_offset: u32) -> Option<&SharedStubInfo> {
        self.by_rel_offset.get(&shared_offset)
    }

    /// Looks up stub metadata by absolute code offset (translating through `SharedCodeCopies`).
    pub fn get_by_abs(&self, abs_offset: u32) -> Option<&SharedStubInfo> {
        let rel = self.shared_offset_of(abs_offset)?;
        self.by_rel_offset.get(&rel)
    }

    /// Returns true if `shared_offset` is listed in `ImageSection::SlotHandlers`.
    pub fn is_slot_handler(&self, shared_offset: u32) -> bool {
        self.slot_handlers.contains(&shared_offset)
    }

    /// Returns the number of classified `SharedCode` entry points.
    pub fn len(&self) -> usize {
        self.by_rel_offset.len()
    }

    /// Returns true if no stubs were indexed.
    pub fn is_empty(&self) -> bool {
        self.by_rel_offset.is_empty()
    }

    /// Iterates over all classified `SharedCode` stubs.
    pub fn iter(&self) -> impl Iterator<Item = &SharedStubInfo> {
        self.by_rel_offset.values()
    }

    /// Returns the total byte size of a `SharedCode` template copy.
    pub fn shared_code_size(&self) -> u32 {
        self.shared_code_size
    }

    /// Returns the starting code offsets of all `SharedCodeCopies`.
    pub fn copies(&self) -> &[u32] {
        &self.shared_code_copies
    }
}

fn collect_shared_call_targets(
    code: &[u8],
    catalog: &FunctionCatalog,
    shared_code_copies: &[u32],
    shared_code_size: u32,
    calls: &CallResolver<'_>,
) -> Vec<u32> {
    if shared_code_size == 0 || shared_code_copies.is_empty() {
        return Vec::new();
    }
    let to_rel = |abs_off: u32| -> Option<u32> {
        let pos = shared_code_copies.partition_point(|&copy| copy <= abs_off);
        let copy = *pos.checked_sub(1).and_then(|i| shared_code_copies.get(i))?;
        let rel = abs_off - copy;
        (rel < shared_code_size).then_some(rel)
    };

    let per_func: Vec<HashSet<u32>> = catalog
        .functions
        .par_iter()
        .map(|func| {
            let mut local = HashSet::new();
            let start = func.code_start as usize;
            let end = (func.code_end as usize).min(code.len());
            if start >= end {
                return local;
            }
            let decoder = InstDecoder::default();
            let mut pc = start;
            while pc + 4 <= end {
                let mut insn = Instruction::default();
                if decoder
                    .decode_into(&mut insn, &mut U8Reader::new(&code[pc..pc + 4]))
                    .is_ok()
                {
                    let delta = match insn.opcode {
                        Opcode::BL | Opcode::B | Opcode::Bcc(_) => match insn.operands[0] {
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
                    if let Some(d) = delta
                        && let Some(target) = (pc as i64).checked_add(d)
                        && target >= 0
                        && let Ok(t_u32) = u32::try_from(target)
                        && let Some(rel) = to_rel(t_u32)
                    {
                        local.insert(rel);
                        let resolved = calls.resolve_target(t_u32, None);
                        for hop_abs in resolved.hops {
                            if let Some(hop_rel) = to_rel(hop_abs) {
                                local.insert(hop_rel);
                            }
                        }
                        if let CallTargetKind::SharedCodeStub {
                            shared_code_offset, ..
                        } = resolved.kind
                        {
                            local.insert(shared_code_offset);
                        }
                    }
                }
                pc += 4;
            }
            local
        })
        .collect();

    let mut merged = HashSet::new();
    for set in per_func {
        merged.extend(set);
    }
    let mut out: Vec<u32> = merged.into_iter().collect();
    out.sort_unstable();
    out
}

#[derive(Default)]
struct BodyFingerprint {
    runtime_ops: Vec<&'static str>,
    uses_dynamic_rt_entry_x9: bool,
    uses_dynamic_rt_entry_x10: bool,
    accesses_string_cells: bool,
    accesses_wide_string_cells: bool,
    accesses_key_cells: bool,
    accesses_builtin_cells: bool,
    accesses_global_bindings: bool,
    accesses_site_caches_or_names: bool,
    accesses_property_caches: bool,
    accesses_rope_allocator: bool,
    accesses_string_header_or_words: bool,
    accesses_closure_allocators_or_words: bool,
    accesses_function_tables: bool,
    accesses_cell_allocators: bool,
    accesses_new_array_header_or_short: bool,
    accesses_direct_functions: bool,
    accesses_functions_as_built: bool,
    accesses_host_or_bound_structure: bool,
    accesses_closure_headers: bool,
    accesses_construct_words: bool,
    accesses_type_strings: bool,
    accesses_barrier_threshold: bool,
    accesses_mark_stack_or_log: bool,
    accesses_stack_mirror: bool,
    accesses_coroutines: bool,
    accesses_number_tag: bool,
    reads_link_register_word: bool,
    branches_on_undefined: bool,
    checks_string_or_bigint_type: bool,
    checks_array_indexing_type: bool,
    checks_this_or_callee_struct: bool,
    jumps_via_register: bool,
    checks_frame_fp: bool,
    writes_async_await_state: bool,
    writes_async_yield_state: bool,
    stores_value_with_barrier: bool,
    returns_flags_in_nzcv: bool,
    called_sub_stubs: Vec<u32>,
    called_slot_handler: bool,
}

#[allow(clippy::too_many_arguments)]
fn identify_shared_code_stub(
    code: &[u8],
    abs_offset: u32,
    rel_offset: u32,
    shared_code_copies: &[u32],
    shared_code_size: u32,
    constants: &ConstantResolver<'_>,
    text: &ImageTextResolver<'_>,
    calls: &CallResolver<'_>,
    seeded: &HashMap<u32, SharedStubInfo>,
    slot_handlers: &HashSet<u32>,
) -> Option<SharedStubInfo> {
    // First check `ImageSection::StubAddresses` (`CallTargetKind::Stub`).
    // Do NOT overwrite non-generic stub families (`ConstructFrontEnd`, `CallMethodAtSite`,
    // `PutById`, `ReadAtSite`) with slow-path `runtime_operation` fallbacks.
    let resolved = calls.resolve_target(abs_offset, None);
    if let CallTargetKind::Stub {
        label,
        runtime_operation,
        ..
    } = &resolved.kind
    {
        let fam_slice = label.split(['.', '#', '(', '[']).next().unwrap_or("Stub");
        let fam_name = bun_aot_symbols::stub_keys::STUB_FAMILIES
            .iter()
            .find(|f| f.name == fam_slice)
            .map(|f| f.name)
            .unwrap_or("Unknown");
        let rt_str = runtime_operation.as_deref();
        if let Some(mut info) = classify_stub_family(
            rel_offset,
            fam_name,
            None,
            rt_str,
            SharedStubOrigin::StubAddresses,
        ) {
            if matches!(
                fam_name,
                "CallOperation"
                    | "TailCallOperation"
                    | "CallOperationPreservingRegisters"
                    | "Unknown"
            ) && let Some(rt) = rt_str
                && let Some((k, f)) = map_runtime_op_to_ir(rt)
            {
                info.op_kind = k;
                info.speculation_form = f;
                info.runtime_op = leak_known_op(rt);
            }
            return Some(info);
        }
    }

    // Structural scan of the stub body (plus queued conditional branches inside SharedCode).
    let fp = scan_stub_body(
        code,
        abs_offset,
        shared_code_copies,
        shared_code_size,
        constants,
        text,
        slot_handlers,
    );

    // Check `CallTargetKind::RuntimeOperation` ONLY when the body is a genuine thin thunk
    // (no fast-path cache/table/closure/allocation/coroutine speculation before runtime call).
    let has_fast_path_speculation = fp.accesses_site_caches_or_names
        || fp.accesses_property_caches
        || fp.accesses_function_tables
        || fp.accesses_closure_allocators_or_words
        || fp.accesses_cell_allocators
        || fp.accesses_construct_words
        || fp.accesses_coroutines
        || fp.accesses_new_array_header_or_short
        || fp.checks_string_or_bigint_type
        || fp.checks_array_indexing_type
        || fp.jumps_via_register;
    if !has_fast_path_speculation
        && let CallTargetKind::RuntimeOperation { name, .. } = &resolved.kind
    {
        let (op_kind, spec_form) =
            map_runtime_op_to_ir(name).unwrap_or((IrOpKind::Call, SpeculationForm::Runtime));
        return Some(SharedStubInfo {
            shared_offset: rel_offset,
            family: "CallOperation",
            form: Some("Thunk"),
            op_kind,
            speculation_form: spec_form,
            runtime_op: leak_known_op(name),
            takes_entry_in_x9: false,
            takes_entry_in_x10: false,
            takes_site_in_x9: false,
            origin: SharedStubOrigin::RuntimeEntryCall,
            emitter_ref: "AOTStubsOperations.cpp:104",
        });
    }

    // Check if the stub directly calls or jumps to a `SlotHandler` (`StoreSlot` / `ReadAnswerAtSite`).
    for &sub_rel in &fp.called_sub_stubs {
        if let Some(sub) = seeded.get(&sub_rel) {
            match sub.family {
                "StoreSlot" | "StoreSlotExit" => {
                    return Some(make_stub(
                        rel_offset,
                        "PutById",
                        None,
                        IrOpKind::PropSet,
                        SpeculationForm::Closed,
                        None,
                        false,
                        false,
                        true,
                        "AOTStubsPropertyStore.cpp:65",
                    ));
                }
                "ReadAnswerAtSite" => {
                    return Some(make_stub(
                        rel_offset,
                        "ReadAtSiteAskingStructureFirst",
                        None,
                        IrOpKind::PropGet,
                        SpeculationForm::Closed,
                        None,
                        false,
                        false,
                        true,
                        "AOTStubsPropertySiteCaches.cpp:1561",
                    ));
                }
                "CallBoxedBuiltin" => {
                    return Some(make_stub(
                        rel_offset,
                        "CallFunctionOfBuiltinAtSite",
                        None,
                        IrOpKind::CallBuiltin,
                        SpeculationForm::Closed,
                        None,
                        false,
                        false,
                        false,
                        "AOTStubsCallHost.cpp:281",
                    ));
                }
                _ => {}
            }
        }
    }

    // Match dynamic runtime-table dispatch stubs (`CallOperation` / `TailCallOperation` / `CallOperationPreservingRegisters`).
    // Ignore `operationAOTLookupExceptionHandler` in `fp.runtime_ops` since `CallOperation` thunks
    // invoke it on their exception-check tail after `blr x11`.
    let has_only_exception_helper = fp
        .runtime_ops
        .iter()
        .all(|r| r.starts_with("operationAOTLookupExceptionHandler"));
    if fp.uses_dynamic_rt_entry_x9 && has_only_exception_helper {
        return Some(SharedStubInfo {
            shared_offset: rel_offset,
            family: "CallOperation",
            form: Some("DynamicEntryInX9"),
            op_kind: IrOpKind::Call,
            speculation_form: SpeculationForm::Runtime,
            runtime_op: None,
            takes_entry_in_x9: true,
            takes_entry_in_x10: false,
            takes_site_in_x9: false,
            origin: SharedStubOrigin::BodyFingerprint,
            emitter_ref: "AOTStubsOperations.cpp:104",
        });
    }
    if fp.uses_dynamic_rt_entry_x10 && has_only_exception_helper {
        return Some(SharedStubInfo {
            shared_offset: rel_offset,
            family: "CallOperationPreservingRegisters",
            form: Some("DynamicEntryInX10"),
            op_kind: IrOpKind::Call,
            speculation_form: SpeculationForm::Runtime,
            runtime_op: None,
            takes_entry_in_x9: false,
            takes_entry_in_x10: true,
            takes_site_in_x9: false,
            origin: SharedStubOrigin::BodyFingerprint,
            emitter_ref: "AOTStubsOperations.cpp:129",
        });
    }

    // Check distinctive runtime operation calls discovered in primary or slow paths.
    if let Some(info) = classify_from_fingerprint(rel_offset, &fp) {
        return Some(info);
    }

    // Fall back to direct runtime operation mapping if exactly one recognizable op was seen.
    if let Some(&rt) = fp.runtime_ops.first()
        && let Some((kind, _)) = map_runtime_op_to_ir(rt)
    {
        return Some(make_stub(
            rel_offset,
            "RuntimeDispatch",
            None,
            kind,
            SpeculationForm::Runtime,
            Some(rt),
            false,
            false,
            false,
            "AOTStubsOperations.cpp:104",
        ));
    }

    None
}

fn scan_stub_body(
    code: &[u8],
    abs_offset: u32,
    shared_code_copies: &[u32],
    shared_code_size: u32,
    constants: &ConstantResolver<'_>,
    text: &ImageTextResolver<'_>,
    slot_handlers: &HashSet<u32>,
) -> BodyFingerprint {
    let mut fp = BodyFingerprint::default();
    let decoder = InstDecoder::default();
    let l = constants.layout();
    let rt_ptr_off = l.runtime_table_offset;

    let to_rel = |abs: u32| -> Option<u32> {
        let pos = shared_code_copies.partition_point(|&c| c <= abs);
        let copy = *pos.checked_sub(1).and_then(|i| shared_code_copies.get(i))?;
        let rel = abs - copy;
        (rel < shared_code_size).then_some(rel)
    };

    // Part offsets from `ConstantResolver::layout()`.
    let find_part = |name: &str, default_off: i64| -> (i64, i64) {
        l.instance_parts
            .iter()
            .find(|&&(_, _, n)| n == name)
            .map_or((default_off, 128), |&(off, sz, _)| (off, sz))
    };
    let (prop_caches_off, prop_caches_sz) = find_part("propertyCaches", 200);
    let (image_off, _) = find_part("image", 6768);
    let (alloc_off, alloc_sz) = find_part("allocation", 6976);
    let (heap_off, heap_sz) = find_part("heap", 7888);
    let (realm_off, realm_sz) = find_part("realm", 7912);
    let (objects_off, objects_sz) = find_part("objects", 9640);
    let (fn_tables_off, _) = find_part("functionTables", 9768);
    let (closures_off, closures_sz) = find_part("closures", 9776);
    let (coroutines_off, coroutines_sz) = find_part("coroutines", 9952);
    let (builtins_off, builtins_sz) = find_part("builtins", 10360);
    let (construct_off, construct_sz) = find_part("constructWords", 14096);
    let (short_arr_off, short_arr_sz) = find_part("shortArrays", 14200);

    let mut queue: Vec<u32> = vec![abs_offset];
    let mut visited: HashSet<u32> = HashSet::new();
    let mut blocks_scanned = 0usize;

    while let Some(block_start) = queue.pop() {
        if !visited.insert(block_start) || blocks_scanned >= 16 {
            continue;
        }
        blocks_scanned += 1;

        let mut reg_is_rt_table = [false; 31];
        let mut reg_entry_off: [Option<u32>; 31] = [None; 31];
        let mut reg_x26_off: [Option<i64>; 31] = [None; 31];
        let mut reg_imm: [Option<u64>; 31] = [None; 31];
        let mut reg_entry_idx_reg: [Option<u16>; 31] = [None; 31];
        let mut last_was_cmp_or_tst = false;

        let mut cur = block_start as usize;
        for step in 0..64usize {
            let Some(bytes) = code.get(cur..cur + 4) else {
                break;
            };
            let mut insn = Instruction::default();
            if decoder
                .decode_into(&mut insn, &mut U8Reader::new(bytes))
                .is_err()
            {
                break;
            }

            let mut check_x26_off = |off: i64, is_store: bool| {
                if off == -24 {
                    fp.accesses_builtin_cells = true;
                } else if off == -168 {
                    fp.accesses_rope_allocator = true;
                } else if off == -176 || off == -8 {
                    fp.accesses_string_header_or_words = true;
                } else if off == -32 || (-144..=-128).contains(&off) || off == -184 {
                    fp.accesses_new_array_header_or_short = true;
                } else if (-160..=-152).contains(&off) {
                    fp.accesses_cell_allocators = true;
                } else if (24..56).contains(&off) {
                    fp.accesses_stack_mirror = true;
                } else if (64..80).contains(&off) {
                    fp.accesses_closure_headers = true;
                } else if off == 80 {
                    fp.accesses_closure_allocators_or_words = true;
                } else if off == 96 {
                    fp.accesses_number_tag = true;
                } else if off == 128 || off == 56 || off == 60 {
                    fp.accesses_barrier_threshold = true;
                } else if (136..200).contains(&off) {
                    fp.accesses_type_strings = true;
                } else if off == l.runtime_wide_string_cells {
                    fp.accesses_wide_string_cells = true;
                } else if off == l.runtime_key_cells || off == l.runtime_wide_key_cells {
                    fp.accesses_key_cells = true;
                } else if off == l.runtime_global_bindings
                    || (off >= l.global_bindings_start && off < l.global_bindings_end)
                {
                    fp.accesses_global_bindings = true;
                } else if off == l.image_names_of_sites_by_distance
                    || (off >= l.site_caches_start && off < l.site_caches_end)
                    || (off >= l.site_answer_indices_start && off < l.site_answer_indices_end)
                {
                    fp.accesses_site_caches_or_names = true;
                } else if off >= l.string_cells_start && off < l.string_cells_end + 0x10000 {
                    fp.accesses_string_cells = true;
                    if is_store {
                        fp.stores_value_with_barrier = true;
                    }
                } else if off == image_off + 32
                    || off == image_off + 40
                    || off == image_off + 176
                    || off == image_off + 16
                    || off == image_off + 24
                {
                    fp.accesses_string_header_or_words = true;
                } else if off >= prop_caches_off && off < prop_caches_off + prop_caches_sz {
                    fp.accesses_property_caches = true;
                } else if off >= heap_off && off < heap_off + heap_sz {
                    fp.accesses_mark_stack_or_log = true;
                } else if off >= objects_off && off < objects_off + objects_sz {
                    fp.accesses_cell_allocators = true;
                } else if off == fn_tables_off {
                    fp.accesses_function_tables = true;
                } else if off >= closures_off && off < closures_off + closures_sz {
                    fp.accesses_closure_allocators_or_words = true;
                } else if off == l.builtin_bindings_offset {
                    fp.accesses_direct_functions = true;
                } else if off >= builtins_off && off < builtins_off + builtins_sz {
                    fp.accesses_functions_as_built = true;
                } else if off >= realm_off && off < realm_off + realm_sz {
                    // Realm structure IDs for host/bound functions sit near +80..+100 inside RealmWords.
                    if (72..=112).contains(&(off - realm_off)) {
                        fp.accesses_host_or_bound_structure = true;
                    }
                } else if off >= coroutines_off && off < coroutines_off + coroutines_sz {
                    fp.accesses_coroutines = true;
                } else if off >= construct_off && off < construct_off + construct_sz {
                    fp.accesses_construct_words = true;
                } else if off >= short_arr_off && off < short_arr_off + short_arr_sz {
                    fp.accesses_new_array_header_or_short = true;
                } else if off >= alloc_off && off < alloc_off + alloc_sz {
                    let rel_alloc = off - alloc_off;
                    if (32..32 + 19 * 16).contains(&rel_alloc) {
                        // inlineAllocations: could be object/array/promise/regexp; check further.
                    }
                }
                let _ = text;
            };

            match insn.opcode {
                Opcode::MOVZ => {
                    if let Some((rd, val)) = decode_movz(&insn)
                        && (rd as usize) < 31
                    {
                        reg_imm[rd as usize] = Some(val);
                        reg_is_rt_table[rd as usize] = false;
                        reg_entry_off[rd as usize] = None;
                        reg_x26_off[rd as usize] = None;
                        reg_entry_idx_reg[rd as usize] = None;
                    }
                }
                Opcode::MOVN => {
                    if let Some((rd, val)) = decode_movn(&insn)
                        && (rd as usize) < 31
                    {
                        reg_imm[rd as usize] = Some(val);
                        reg_is_rt_table[rd as usize] = false;
                    }
                }
                Opcode::MOVK => {
                    if let Some((rd, shift, imm16)) = decode_movk(&insn)
                        && (rd as usize) < 31
                        && let Some(c) = reg_imm[rd as usize]
                    {
                        let next = (c & !(0xffffu64 << shift)) | ((imm16 as u64) << shift);
                        reg_imm[rd as usize] = Some(next);
                        if shift == 48 {
                            if next == 0xfffe_0000_0000_0004 {
                                fp.writes_async_await_state = true;
                            } else if next == 0xfffe_0000_0000_0005 || next == 0xfffe_0000_0000_0006
                            {
                                fp.writes_async_yield_state = true;
                            }
                        }
                    }
                }
                Opcode::ADD | Opcode::ADDS | Opcode::SUB | Opcode::SUBS => {
                    let is_sub = matches!(insn.opcode, Opcode::SUB | Opcode::SUBS);
                    let rm_any = any_reg_index(&insn.operands[2]);
                    let saw_x27 = reg_index(&insn.operands[1]) == Some(27) || rm_any == Some(27);
                    if let (Some(rd), Some(rn), Some(imm)) = (
                        reg_index(&insn.operands[0]),
                        reg_index(&insn.operands[1]),
                        imm_operand(&insn.operands[2]),
                    ) && (rd as usize) < 31
                    {
                        let simm = if is_sub { -(imm as i64) } else { imm as i64 };
                        if rn == 26 {
                            reg_x26_off[rd as usize] = Some(simm);
                            check_x26_off(simm, false);
                        } else if (rn as usize) < 31 {
                            if let Some(xo) = reg_x26_off[rn as usize] {
                                let total = xo.wrapping_add(simm);
                                reg_x26_off[rd as usize] = Some(total);
                                check_x26_off(total, false);
                            } else if reg_is_rt_table[rn as usize] {
                                if let Ok(off) = u32::try_from(simm) {
                                    reg_entry_off[rd as usize] = Some(off);
                                }
                            } else if rd == 30 && rn == 30 && simm == 4 {
                                fp.reads_link_register_word = true;
                            }
                        }
                    } else if matches!(insn.opcode, Opcode::SUBS | Opcode::ADDS)
                        && matches!(insn.operands[0], Operand::Register(_, 31))
                    {
                        last_was_cmp_or_tst = true;
                        if reg_index(&insn.operands[1]) == Some(29) || rm_any == Some(29) {
                            fp.checks_frame_fp = true;
                        }
                        if let Some(imm) = imm_operand(&insn.operands[2])
                            && imm == 0x0a
                        {
                            fp.branches_on_undefined = true;
                        }
                    }
                    if saw_x27 {
                        fp.accesses_number_tag = true;
                    }
                }
                Opcode::LDR
                | Opcode::LDUR
                | Opcode::LDRB
                | Opcode::LDURB
                | Opcode::LDRH
                | Opcode::LDURH
                | Opcode::LDRSB
                | Opcode::LDURSB
                | Opcode::LDRSW => {
                    if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                        if base == 30 && disp == 0 {
                            fp.reads_link_register_word = true;
                        } else if base == 26 {
                            if disp == rt_ptr_off
                                && let Some(rd) = reg_index(&insn.operands[0])
                                && (rd as usize) < 31
                            {
                                reg_is_rt_table[rd as usize] = true;
                            }
                            check_x26_off(disp, false);
                        } else if (base as usize) < 31 {
                            if reg_is_rt_table[base as usize] {
                                if let Some(rd) = reg_index(&insn.operands[0])
                                    && (rd as usize) < 31
                                    && let Ok(off) = u32::try_from(disp)
                                {
                                    reg_entry_off[rd as usize] = Some(off);
                                }
                            } else if let Some(xo) = reg_x26_off[base as usize] {
                                check_x26_off(xo.wrapping_add(disp), false);
                            } else if (base == 8 || base == 10) && matches!(disp, 4 | 5 | 8 | 15) {
                                fp.checks_this_or_callee_struct = true;
                            }
                        }
                        // Check JSCell typeInfoTypeOffset (offset 5) or indexingTypeAndMiscOffset (offset 4)
                        if disp == 5
                            && let Some(rd) = reg_index(&insn.operands[0])
                        {
                            let _ = rd;
                            fp.checks_string_or_bigint_type = true;
                        }
                        if disp == 4 {
                            fp.checks_array_indexing_type = true;
                        }
                    } else if let Some((base, idx_reg)) = mem_base_reg(&insn.operands[1])
                        && (base as usize) < 31
                    {
                        if reg_is_rt_table[base as usize] {
                            if let Some(rd) = reg_index(&insn.operands[0])
                                && (rd as usize) < 31
                            {
                                if let Some(v) = reg_imm.get(idx_reg as usize).copied().flatten()
                                    && let Ok(off) = u32::try_from(v)
                                {
                                    reg_entry_off[rd as usize] = Some(off);
                                } else {
                                    reg_entry_idx_reg[rd as usize] = Some(idx_reg);
                                }
                            }
                        } else if let Some(xo) = reg_x26_off[base as usize] {
                            check_x26_off(xo, false);
                        }
                    }
                }
                Opcode::STR | Opcode::STUR | Opcode::STRB | Opcode::STURB => {
                    if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                        if base == 26 {
                            check_x26_off(disp, true);
                        } else if (base as usize) < 31
                            && let Some(xo) = reg_x26_off[base as usize]
                        {
                            check_x26_off(xo.wrapping_add(disp), true);
                        }
                    }
                }
                Opcode::ANDS => {
                    if matches!(insn.operands[0], Operand::Register(_, 31)) {
                        last_was_cmp_or_tst = true;
                        if let Some(imm) = imm_operand(&insn.operands[2])
                            && imm == 0x0a
                        {
                            fp.branches_on_undefined = true;
                        }
                    }
                }
                Opcode::CSINC => {
                    last_was_cmp_or_tst = false;
                }
                Opcode::BLR | Opcode::BR => {
                    if let Some(r) = reg_index(&insn.operands[0])
                        && (r as usize) < 31
                    {
                        if let Some(off) = reg_entry_off[r as usize]
                            && let Some(entry) = runtime_entries::entry_by_table_offset(off)
                        {
                            fp.runtime_ops.push(entry.name);
                        } else if let Some(idx_reg) = reg_entry_idx_reg[r as usize] {
                            if idx_reg == 9 {
                                fp.uses_dynamic_rt_entry_x9 = true;
                            } else if idx_reg == 10 {
                                fp.uses_dynamic_rt_entry_x10 = true;
                            }
                        }
                    }
                    if matches!(insn.opcode, Opcode::BR) {
                        if let Some(r) = reg_index(&insn.operands[0])
                            && (r as usize) < 31
                            && reg_entry_off[r as usize].is_none()
                            && reg_entry_idx_reg[r as usize].is_none()
                        {
                            fp.jumps_via_register = true;
                        }
                        break;
                    }
                }
                Opcode::BL => {
                    if let Operand::PCOffset(delta) = insn.operands[0]
                        && let Some(t) = (cur as i64).checked_add(delta)
                        && t >= 0
                        && let Ok(t_u32) = u32::try_from(t)
                        && let Some(rel) = to_rel(t_u32)
                    {
                        fp.called_sub_stubs.push(rel);
                        if slot_handlers.contains(&rel) {
                            fp.called_slot_handler = true;
                        }
                    }
                }
                Opcode::B => {
                    if let Operand::PCOffset(delta) = insn.operands[0]
                        && let Some(t) = (cur as i64).checked_add(delta)
                        && t >= 0
                        && let Ok(t_u32) = u32::try_from(t)
                        && let Some(rel) = to_rel(t_u32)
                    {
                        if slot_handlers.contains(&rel) {
                            fp.called_slot_handler = true;
                        }
                        if step < 12 && rel != abs_offset {
                            fp.called_sub_stubs.push(rel);
                        }
                        if queue.len() < 12 {
                            queue.push(t_u32);
                        }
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
                    if let Operand::PCOffset(delta) = *off_op
                        && delta.abs() <= 0x8000
                        && let Some(t) = (cur as i64).checked_add(delta)
                        && t >= 0
                        && let Ok(t_u32) = u32::try_from(t)
                        && to_rel(t_u32).is_some()
                        && queue.len() < 12
                    {
                        queue.push(t_u32);
                    }
                }
                Opcode::RET => {
                    if last_was_cmp_or_tst {
                        fp.returns_flags_in_nzcv = true;
                    }
                    break;
                }
                _ => {
                    last_was_cmp_or_tst = false;
                }
            }
            cur += 4;
        }
    }

    fp
}

fn classify_from_fingerprint(rel_offset: u32, fp: &BodyFingerprint) -> Option<SharedStubInfo> {
    let has_rt = |prefix: &str| fp.runtime_ops.iter().any(|op| op.starts_with(prefix));

    // 0. String concatenation (`operationAOTConcat*`) must run before `reads_link_register_word`
    // because `ConcatThree` / inline concat stubs can read LR or string cells first.
    if (fp.accesses_rope_allocator || has_rt("operationAOTConcat"))
        && !has_rt("operationAOTSubstring")
        && !has_rt("operationAOTLookupExceptionHandler")
    {
        return Some(make_stub(
            rel_offset,
            "ConvertAndConcatenate",
            None,
            IrOpKind::Strcat,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            "AOTStubsStringConcatenation.cpp:409",
        ));
    }

    // 1. Check `CreateConstantAtSite` (`reads_link_register_word`).
    if fp.reads_link_register_word {
        if fp.accesses_builtin_cells || has_rt("operationAOTBuiltinCell") {
            return Some(make_stub(
                rel_offset,
                "CreateConstantAtSite",
                Some("BuiltinCell"),
                IrOpKind::Builtin,
                SpeculationForm::Closed,
                None,
                false,
                false,
                false,
                "AOTStubsConstants.cpp:605",
            ));
        }
        if fp.accesses_key_cells || has_rt("operationAOTKeyConstant") {
            return Some(make_stub(
                rel_offset,
                "CreateConstantAtSite",
                Some("Key"),
                IrOpKind::Constant,
                SpeculationForm::Closed,
                None,
                false,
                false,
                false,
                "AOTStubsConstants.cpp:605",
            ));
        }
        return Some(make_stub(
            rel_offset,
            "CreateConstantAtSite",
            Some("String"),
            IrOpKind::String,
            SpeculationForm::Closed,
            None,
            false,
            false,
            false,
            "AOTStubsConstants.cpp:605",
        ));
    }

    // 1b. Direct specific runtime operation calls observed inside the stub body,
    // prioritized so construct/generator-creation/coroutine stubs aren't masked by helper calls.
    if has_rt("operationAOTNewAsyncGenerator") || has_rt("operationAOTNewGenerator") {
        let rt = fp.runtime_ops.iter().copied().find(|r| {
            r.starts_with("operationAOTNewAsyncGenerator")
                || r.starts_with("operationAOTNewGenerator")
        });
        return Some(make_stub(
            rel_offset,
            "AllocateGenerator",
            None,
            IrOpKind::NewObject,
            SpeculationForm::Closed,
            rt,
            false,
            false,
            false,
            "AOTStubsCoroutineSteps.cpp:578",
        ));
    }
    if has_rt("operationAOTNewHeapFrame") {
        return Some(make_stub(
            rel_offset,
            "EnterGeneratorFrame",
            None,
            IrOpKind::Yield,
            SpeculationForm::Closed,
            Some("operationAOTNewHeapFrame"),
            false,
            false,
            false,
            "AOTStubsCoroutineSteps.cpp:573",
        ));
    }
    if fp.accesses_construct_words
        || has_rt("operationAOTConstruct")
        || has_rt("operationAOTSuperConstruct")
        || has_rt("operationAOTCreateThis")
    {
        let fam = if has_rt("operationAOTSuperConstruct") || has_rt("operationAOTCreateThis") {
            "SuperConstructFrontEnd"
        } else {
            "ConstructValue"
        };
        return Some(make_stub(
            rel_offset,
            fam,
            None,
            IrOpKind::Construct,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            "AOTStubsCalls.cpp:1162",
        ));
    }

    // `Coroutines` (`AwaitBySavingFrame`, `SuspendGenerator`, `AsyncGeneratorYield`)
    // must run BEFORE generic `PRIORITY_KINDS` so fallback `ToBoolean`/`Convert` or exception calls
    // inside suspension stubs never mask `Await` / `Yield`.
    if fp.accesses_coroutines
        || fp.writes_async_await_state
        || fp.writes_async_yield_state
        || has_rt("operationAOTSaveFrameAndAwait")
        || has_rt("operationAOTSaveFrameAndYield")
        || has_rt("operationAOTAsyncIteratorStep")
        || has_rt("operationAOTStepGenerator")
    {
        let is_await = (fp.writes_async_await_state
            || has_rt("operationAOTSaveFrameAndAwait")
            || (fp.checks_frame_fp && fp.accesses_coroutines))
            && !fp.writes_async_yield_state;
        return Some(make_stub(
            rel_offset,
            if is_await {
                "AwaitBySavingFrame"
            } else {
                "SuspendGenerator"
            },
            None,
            if is_await {
                IrOpKind::Await
            } else {
                IrOpKind::Yield
            },
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            if is_await {
                "AOTStubsCoroutineSuspension.cpp:855"
            } else {
                "AOTStubsCoroutineSuspension.cpp:1189"
            },
        ));
    }

    const PRIORITY_KINDS: &[IrOpKind] = &[
        IrOpKind::NewClass,
        IrOpKind::Construct,
        IrOpKind::Strcat,
        IrOpKind::NewArray,
        IrOpKind::NewDictionary,
        IrOpKind::Constant,
        IrOpKind::ElemDelete,
        IrOpKind::PropDelete,
        IrOpKind::ElemHas,
        IrOpKind::PropHas,
        IrOpKind::Branch,
        IrOpKind::Convert,
        IrOpKind::CallBuiltin,
    ];
    for &wanted_kind in PRIORITY_KINDS {
        if let Some(&rt) = fp
            .runtime_ops
            .iter()
            .find(|&&rt| map_runtime_op_to_ir(rt).is_some_and(|(k, _)| k == wanted_kind))
        {
            return Some(make_stub(
                rel_offset,
                "RuntimeDispatch",
                None,
                wanted_kind,
                SpeculationForm::Closed,
                Some(rt),
                false,
                false,
                false,
                "AOTStubsOperations.cpp:104",
            ));
        }
    }

    // 2. String concatenation (`Concatenate` / `ConvertAndConcatenate` / `RopeCharacters`).
    if (fp.accesses_rope_allocator || has_rt("operationAOTConcat"))
        && !has_rt("operationAOTSubstring")
        && !has_rt("operationAOTLookupExceptionHandler")
    {
        return Some(make_stub(
            rel_offset,
            "ConvertAndConcatenate",
            None,
            IrOpKind::Strcat,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            "AOTStubsStringConcatenation.cpp:409",
        ));
    }

    // 3. String literal comparison / switch (`StringEqualsLiteral` / `StringSwitchCase`).
    if fp.accesses_string_header_or_words
        && (has_rt("operationAOTStringEquals")
            || has_rt("operationAOTStringImpl")
            || has_rt("operationAOTCharactersEqual")
            || has_rt("operationAOTStringSwitchCase"))
    {
        return Some(make_stub(
            rel_offset,
            "StringEqualsLiteral",
            None,
            IrOpKind::Compare,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            "AOTStubsStringLiterals.cpp:69",
        ));
    }

    // 4. `BuiltinCell` (`AOTStubsConstants.cpp:566`).
    if fp.accesses_builtin_cells && !fp.accesses_host_or_bound_structure {
        return Some(make_stub(
            rel_offset,
            "BuiltinCell",
            None,
            IrOpKind::Builtin,
            SpeculationForm::Closed,
            Some("operationAOTBuiltinCell"),
            false,
            false,
            false,
            "AOTStubsConstants.cpp:566",
        ));
    }

    // 5. `GetGlobalBinding` / `SetGlobalBinding` (`AOTStubsConstants.cpp:642,680`).
    if fp.accesses_global_bindings
        || has_rt("operationAOTGetGlobal")
        || has_rt("operationAOTSetGlobal")
    {
        let is_set = has_rt("operationAOTSetGlobal");
        return Some(make_stub(
            rel_offset,
            if is_set {
                "SetGlobalBinding"
            } else {
                "GetGlobalBinding"
            },
            None,
            if is_set {
                IrOpKind::GlobalSet
            } else {
                IrOpKind::GlobalGet
            },
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            if is_set {
                "AOTStubsConstants.cpp:680"
            } else {
                "AOTStubsConstants.cpp:642"
            },
        ));
    }

    // 6. `CreateConstant.String` / `StoreStringConstant` / `CreateConstant.Key`.
    if (fp.accesses_string_cells
        || fp.accesses_wide_string_cells
        || has_rt("operationAOTStringConstant"))
        && !fp.accesses_site_caches_or_names
        && !fp.accesses_property_caches
    {
        let fam = if fp.stores_value_with_barrier {
            "StoreStringConstant"
        } else {
            "CreateConstant"
        };
        return Some(make_stub(
            rel_offset,
            fam,
            Some("String"),
            IrOpKind::String,
            SpeculationForm::Closed,
            Some("operationAOTStringConstant"),
            false,
            false,
            false,
            "AOTStubsConstants.cpp:540",
        ));
    }
    if fp.accesses_key_cells || has_rt("operationAOTKeyConstant") {
        return Some(make_stub(
            rel_offset,
            "CreateConstant",
            Some("Key"),
            IrOpKind::Constant,
            SpeculationForm::Closed,
            Some("operationAOTKeyConstant"),
            false,
            false,
            false,
            "AOTStubsConstants.cpp:547",
        ));
    }

    // 7a. `NewClosure` / `NewSlimClosure` / `ClosureOfTable` (check before SiteCache so closure lookups aren't masked).
    if fp.accesses_closure_allocators_or_words || has_rt("operationAOTNewClosureSlow") {
        return Some(make_stub(
            rel_offset,
            "NewClosure",
            None,
            IrOpKind::NewClosure,
            SpeculationForm::Closed,
            Some("operationAOTNewClosureSlow"),
            false,
            false,
            false,
            "AOTStubsClosures.cpp:125",
        ));
    }

    // 7b. Property access stubs (`ReadAtSite*`, `PutById*`, `FindsNameAtSite`, `DeleteByIdCached`).
    if fp.accesses_site_caches_or_names || fp.accesses_property_caches {
        if has_rt("operationAOTDeleteById") {
            return Some(make_stub(
                rel_offset,
                "DeleteByIdCached",
                None,
                IrOpKind::PropDelete,
                SpeculationForm::Closed,
                Some("operationAOTDeleteById"),
                false,
                false,
                true,
                "AOTStubsKeyedAccess.cpp:2145",
            ));
        }
        if has_rt("operationAOTInById") || has_rt("operationAOTHasOwnById") {
            return Some(make_stub(
                rel_offset,
                "FindsNameAtSite",
                None,
                IrOpKind::PropHas,
                SpeculationForm::Closed,
                fp.runtime_ops.first().copied(),
                false,
                false,
                true,
                "AOTStubsPropertyProbes.cpp:64",
            ));
        }
        if fp.accesses_direct_functions
            || fp.accesses_host_or_bound_structure
            || fp.accesses_closure_headers
            || has_rt("operationAOTThrowUnlessCallable")
            || has_rt("operationAOTCall")
            || has_rt("operationAOTArraySlice")
        {
            return Some(make_stub(
                rel_offset,
                "CallMethodAtSite",
                None,
                IrOpKind::Call,
                SpeculationForm::Closed,
                fp.runtime_ops.first().copied(),
                false,
                false,
                true,
                "AOTStubsPropertySiteCaches.cpp:2356",
            ));
        }
        if has_rt("operationAOTPutById") || has_rt("operationAOTDefineById") {
            return Some(make_stub(
                rel_offset,
                "PutByIdAtSite",
                None,
                IrOpKind::PropSet,
                SpeculationForm::Closed,
                fp.runtime_ops.first().copied(),
                false,
                false,
                true,
                "AOTStubsPropertyStore.cpp:65",
            ));
        }
        return Some(make_stub(
            rel_offset,
            "ReadAtSiteAskingStructureFirst",
            None,
            IrOpKind::PropGet,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            true,
            "AOTStubsPropertySiteCaches.cpp:1561",
        ));
    }

    // 8. `AllocateCell` / `AllocateCellFromTemplate`.
    if fp.accesses_cell_allocators || has_rt("operationAOTAllocateSlow") {
        return Some(make_stub(
            rel_offset,
            "AllocateCell",
            None,
            IrOpKind::NewObject,
            SpeculationForm::Closed,
            Some("operationAOTAllocateSlow"),
            false,
            false,
            false,
            "AOTStubsAllocation.cpp:262",
        ));
    }

    // 10. `NewArray` / `ArrayLiteral` / `NewEmptyArrayAtSite`.
    if fp.accesses_new_array_header_or_short
        || has_rt("operationAOTNewArray")
        || has_rt("operationAOTNewEmptyArray")
    {
        return Some(make_stub(
            rel_offset,
            "ArrayLiteral",
            None,
            IrOpKind::NewArray,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            "AOTStubsArrayLiterals.cpp:159",
        ));
    }

    // 11. `CallDirectFunction` / `CallHostFunction` / `CallValue` / `ConstructValue`.
    if fp.accesses_direct_functions {
        return Some(make_stub(
            rel_offset,
            "CallDirectFunction",
            None,
            IrOpKind::CallBuiltin,
            SpeculationForm::Closed,
            None,
            false,
            false,
            false,
            "AOTStubsCallHost.cpp:67",
        ));
    }
    if fp.accesses_functions_as_built {
        return Some(make_stub(
            rel_offset,
            "CallFunctionOfBuiltinAtSite",
            None,
            IrOpKind::CallBuiltin,
            SpeculationForm::Closed,
            None,
            false,
            false,
            false,
            "AOTStubsCallHost.cpp:281",
        ));
    }
    if fp.accesses_host_or_bound_structure
        || fp.accesses_closure_headers
        || fp.accesses_function_tables
        || fp.jumps_via_register
    {
        let is_call_val =
            fp.accesses_closure_headers || fp.accesses_function_tables || fp.jumps_via_register;
        let fam = if is_call_val {
            "CallValue"
        } else {
            "CallHostFunction"
        };
        let kind = if is_call_val {
            IrOpKind::Call
        } else {
            IrOpKind::CallBuiltin
        };
        return Some(make_stub(
            rel_offset,
            fam,
            None,
            kind,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            if is_call_val {
                "AOTStubsCalls.cpp:498"
            } else {
                "AOTStubsCallHost.cpp:208"
            },
        ));
    }
    if has_rt("operationAOTThrowUnlessCallable") {
        return Some(make_stub(
            rel_offset,
            "ThrowUnlessCallable",
            None,
            IrOpKind::TypeTest,
            SpeculationForm::Runtime,
            Some("operationAOTThrowUnlessCallable"),
            false,
            false,
            false,
            "AOTStubsValues.cpp:262",
        ));
    }

    // 12. `TypeOf` (`AOTStubsValues.cpp:190`).
    if fp.accesses_type_strings || has_rt("operationAOTTypeOf") {
        return Some(make_stub(
            rel_offset,
            "TypeOf",
            None,
            IrOpKind::TypeTest,
            SpeculationForm::Runtime,
            Some("operationAOTTypeOf"),
            false,
            false,
            false,
            "AOTStubsValues.cpp:190",
        ));
    }

    // 14. `PollAtPrologue` (`AOTStubsPolls.cpp:70`).
    // Only match genuine poll stubs, not arbitrary host/string stubs that begin with a stack check.
    if has_rt("operationAOTPollAtPrologue")
        || (fp.accesses_stack_mirror
            && fp.runtime_ops.is_empty()
            && !fp.accesses_string_header_or_words
            && !fp.accesses_host_or_bound_structure
            && !fp.accesses_closure_headers
            && !fp.accesses_functions_as_built)
    {
        return Some(make_stub(
            rel_offset,
            "PollAtPrologue",
            None,
            IrOpKind::Poll,
            SpeculationForm::Open,
            Some("operationAOTPollAtPrologue"),
            false,
            false,
            false,
            "AOTStubsPolls.cpp:70",
        ));
    }

    // 15. `WriteBarrier` / `RememberElement` (`AOTStubsBarriers.cpp:117,160`).
    if (fp.accesses_barrier_threshold || fp.accesses_mark_stack_or_log)
        && !fp.checks_array_indexing_type
    {
        let fam = if has_rt("operationAOTRememberElement") {
            "RememberElement"
        } else {
            "WriteBarrier"
        };
        return Some(make_stub(
            rel_offset,
            fam,
            None,
            IrOpKind::WriteBarrier,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            "AOTStubsBarriers.cpp:117",
        ));
    }

    // 16. `Equal` / `ToBoolean` / `ValueIsTruthy` / `IsCallableCell` / `BinaryOperation` / `GetByVal` / `PutByVal`.
    if has_rt("operationAOTEqual") || has_rt("operationAOTStrictEqual") {
        return Some(make_stub(
            rel_offset,
            "Equal",
            None,
            IrOpKind::Compare,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            "AOTStubsValues.cpp:477",
        ));
    }
    if has_rt("operationAOTGetByVal")
        || has_rt("operationAOTPutByVal")
        || has_rt("operationAOTInByVal")
        || has_rt("operationAOTDefineField")
        || has_rt("operationAOTArrayPutAtIndex")
    {
        let (fam, kind, eref) = if has_rt("operationAOTPutByVal")
            || has_rt("operationAOTDefineField")
            || has_rt("operationAOTArrayPutAtIndex")
        {
            ("PutByVal", IrOpKind::ElemSet, "AOTStubsElements.cpp:1238")
        } else if has_rt("operationAOTInByVal") {
            (
                "InByValCached",
                IrOpKind::ElemHas,
                "AOTStubsKeyedAccess.cpp:1847",
            )
        } else {
            ("GetByVal", IrOpKind::ElemGet, "AOTStubsElements.cpp:695")
        };
        return Some(make_stub(
            rel_offset,
            fam,
            None,
            kind,
            SpeculationForm::Closed,
            fp.runtime_ops.first().copied(),
            false,
            false,
            false,
            eref,
        ));
    }
    if fp.checks_array_indexing_type && fp.runtime_ops.is_empty() {
        return Some(make_stub(
            rel_offset,
            "ArrayGetAtIndex",
            None,
            IrOpKind::ElemGet,
            SpeculationForm::Closed,
            None,
            false,
            false,
            false,
            "AOTStubsElements.cpp:695",
        ));
    }
    if fp.branches_on_undefined && !fp.checks_string_or_bigint_type {
        return Some(make_stub(
            rel_offset,
            if fp.returns_flags_in_nzcv {
                "ValueIsTruthy"
            } else {
                "ToBoolean"
            },
            None,
            IrOpKind::Convert,
            SpeculationForm::Closed,
            None,
            false,
            false,
            false,
            "AOTStubsValues.cpp:234",
        ));
    }
    if fp.branches_on_undefined && fp.checks_string_or_bigint_type && fp.runtime_ops.is_empty() {
        return Some(make_stub(
            rel_offset,
            if fp.returns_flags_in_nzcv {
                "ValueIsTruthy"
            } else {
                "ToBoolean"
            },
            None,
            IrOpKind::Convert,
            SpeculationForm::Closed,
            None,
            false,
            false,
            false,
            "AOTStubsValues.cpp:83",
        ));
    }
    if fp.accesses_number_tag && fp.runtime_ops.is_empty() {
        return Some(make_stub(
            rel_offset,
            "BoxNumber",
            None,
            IrOpKind::Convert,
            SpeculationForm::Closed,
            None,
            false,
            false,
            false,
            "AOTStubsArithmetic.cpp:1015",
        ));
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn make_stub(
    shared_offset: u32,
    family: &'static str,
    form: Option<&'static str>,
    op_kind: IrOpKind,
    speculation_form: SpeculationForm,
    runtime_op: Option<&'static str>,
    takes_entry_in_x9: bool,
    takes_entry_in_x10: bool,
    takes_site_in_x9: bool,
    emitter_ref: &'static str,
) -> SharedStubInfo {
    SharedStubInfo {
        shared_offset,
        family,
        form,
        op_kind,
        speculation_form,
        runtime_op,
        takes_entry_in_x9,
        takes_entry_in_x10,
        takes_site_in_x9,
        origin: SharedStubOrigin::BodyFingerprint,
        emitter_ref,
    }
}

/// Maps a known `StubFamily` (from `StubAddresses` or `StubKey`) to `(IrOpKind, SpeculationForm, emitter_ref)`.
pub fn classify_stub_family(
    shared_offset: u32,
    family: &'static str,
    form: Option<&'static str>,
    runtime_op: Option<&str>,
    origin: SharedStubOrigin,
) -> Option<SharedStubInfo> {
    let (op_kind, spec_form, emitter_ref, takes_x9, takes_x10, takes_site) = match family {
        "CallOperation" => (
            IrOpKind::Call,
            SpeculationForm::Runtime,
            "AOTStubsOperations.cpp:104",
            runtime_op.is_none(),
            false,
            false,
        ),
        "TailCallOperation" => (
            IrOpKind::TailCall,
            SpeculationForm::Runtime,
            "AOTStubsOperations.cpp:116",
            runtime_op.is_none(),
            false,
            false,
        ),
        "CallOperationPreservingRegisters" => (
            IrOpKind::Call,
            SpeculationForm::Runtime,
            "AOTStubsOperations.cpp:129",
            false,
            runtime_op.is_none(),
            false,
        ),
        "BuiltinCell" => (
            IrOpKind::Builtin,
            SpeculationForm::Closed,
            "AOTStubsConstants.cpp:566",
            false,
            false,
            false,
        ),
        "CreateConstant" | "CreateConstantAtSite" | "StoreStringConstant" => {
            let kind = match form {
                Some("Key") => IrOpKind::Constant,
                Some("BuiltinCell") => IrOpKind::Builtin,
                _ => IrOpKind::String,
            };
            (
                kind,
                SpeculationForm::Closed,
                "AOTStubsConstants.cpp:540",
                false,
                false,
                false,
            )
        }
        "GetGlobalBinding" => (
            IrOpKind::GlobalGet,
            SpeculationForm::Closed,
            "AOTStubsConstants.cpp:642",
            false,
            false,
            false,
        ),
        "SetGlobalBinding" => (
            IrOpKind::GlobalSet,
            SpeculationForm::Closed,
            "AOTStubsConstants.cpp:680",
            false,
            false,
            false,
        ),
        "ReadAtSite"
        | "ReadAtSiteAskingStructureFirst"
        | "ReadAtSiteRunningNoCode"
        | "ReadAtSiteUnlessAsMade"
        | "ReadTruthAtSite"
        | "ReadTruthAtSiteAskingStructureFirst"
        | "ReadLengthAtSite"
        | "ReadBehindSite"
        | "ReadAnswerAtSite"
        | "GetById"
        | "GetByIdKeepingRegisters"
        | "GetByIdOutsideSlot"
        | "GetByIdAfterFrontProbe"
        | "GetByIdHashed"
        | "GetByIdCheckingColumn"
        | "GetByIdOfCell"
        | "ReadOwnSlot"
        | "GetterAtSite"
        | "TryGetSuperById" => (
            IrOpKind::PropGet,
            SpeculationForm::Closed,
            "AOTStubsPropertySiteCaches.cpp:1536",
            false,
            false,
            true,
        ),
        "PutById"
        | "PutByIdAtSite"
        | "PutByIdOnce"
        | "PutByIdAfterFrontProbe"
        | "PutByIdHashed"
        | "PutByIdOfSymbolOfRealm"
        | "PutByIdBehindFieldTable"
        | "PutKnownField"
        | "StoreSlot"
        | "StoreSlotExit"
        | "SetterAtSite" => (
            IrOpKind::PropSet,
            SpeculationForm::Closed,
            "AOTStubsPropertyStore.cpp:65",
            false,
            false,
            true,
        ),
        "InById" | "FindsNameAtSite" | "FindsNoExtraPropertyAtSite" => (
            IrOpKind::PropHas,
            SpeculationForm::Closed,
            "AOTStubsPropertyProbes.cpp:64",
            false,
            false,
            true,
        ),
        "DeleteByIdCached" => (
            IrOpKind::PropDelete,
            SpeculationForm::Closed,
            "AOTStubsKeyedAccess.cpp:2145",
            false,
            false,
            true,
        ),
        "GetByVal"
        | "GetByValAtIndex"
        | "GetByValKeepingRegisters"
        | "GetByValAtConstantIndex"
        | "GetByValAtKnownIndex"
        | "GetByValExpecting"
        | "GetByValAtIndexExpecting"
        | "GetByValCached"
        | "GetByValCachedOrOwnAccessor"
        | "GetByValRunningNoCode"
        | "GetByValCachedKeepingRegisters"
        | "GetByValOfKeyOfPair"
        | "ArrayGetAtIndex" => (
            IrOpKind::ElemGet,
            SpeculationForm::Closed,
            "AOTStubsElements.cpp:695",
            false,
            false,
            false,
        ),
        "PutByVal"
        | "PutByValAtIndex"
        | "PutByValAtConstantIndex"
        | "PutByValAtKnownIndex"
        | "PutByValExpecting"
        | "PutByValAtIndexExpecting"
        | "PutByValCached"
        | "DefineByValCached"
        | "ArrayPutAtIndex"
        | "StoreElementOfCompiledObject"
        | "ShiftFewElements"
        | "ShiftArrayStart" => (
            IrOpKind::ElemSet,
            SpeculationForm::Closed,
            "AOTStubsElements.cpp:1238",
            false,
            false,
            false,
        ),
        "InByValCached" => (
            IrOpKind::ElemHas,
            SpeculationForm::Closed,
            "AOTStubsKeyedAccess.cpp:1847",
            false,
            false,
            false,
        ),
        "CallBoxedBuiltin"
        | "CallHostFunction"
        | "CallHostFunctionWithoutBoxedCall"
        | "CallHostFunctionThatMayBeUnfetched"
        | "CallHostFunctionCheckingResult"
        | "CallHostFunctionThatMayBeUnfetchedCheckingResult"
        | "CallHostFunctionWithCount"
        | "CallHostGetter"
        | "CallDirectFunction"
        | "CallFunctionOfBuiltinAtSite" => (
            IrOpKind::CallBuiltin,
            SpeculationForm::Closed,
            "AOTStubsCallHost.cpp:208",
            false,
            false,
            false,
        ),
        "CallValue"
        | "CallValueLending"
        | "CallValueWithCount"
        | "CallValueCell"
        | "CallValueWithoutThis"
        | "CallValueCellWithoutThis"
        | "CallValueFunctionOfEngine"
        | "CallMethodAtSite"
        | "CallMethodAtSiteLending"
        | "CallMethodById"
        | "CallMethodByIdLending"
        | "CallMethodOfBuiltinClass"
        | "CallMethodOfBuiltinClassByValue"
        | "CallMethodOfTable"
        | "CallInternalFunction"
        | "ResolveCallValue"
        | "EnterClosure" => (
            IrOpKind::Call,
            SpeculationForm::Closed,
            "AOTStubsCalls.cpp:498",
            false,
            false,
            false,
        ),
        "ConstructValue"
        | "ConstructFrontEnd"
        | "SuperConstructFrontEnd"
        | "ConstructWithArray" => (
            IrOpKind::Construct,
            SpeculationForm::Closed,
            "AOTStubsCalls.cpp:1162",
            false,
            false,
            false,
        ),
        "AllocateCell"
        | "AllocateCellFromTemplate"
        | "InitializeObjectInFrame"
        | "AllocateInstance"
        | "AllocateInstanceOutOfLine"
        | "AllocateExtension"
        | "AllocateExtensionSlow" => (
            IrOpKind::NewObject,
            SpeculationForm::Closed,
            "AOTStubsAllocation.cpp:262",
            false,
            false,
            false,
        ),
        "NewDictionary" => (
            IrOpKind::NewDictionary,
            SpeculationForm::Closed,
            "AOTStubsAllocation.cpp:262",
            false,
            false,
            false,
        ),
        "NewTypedArray"
        | "NewTypedArrayOfArray"
        | "ArrayLiteral"
        | "ArrayLiteralWithInt32"
        | "NewEmptyArrayAtSite"
        | "NewCopyOnWriteArray" => (
            IrOpKind::NewArray,
            SpeculationForm::Closed,
            "AOTStubsArrayLiterals.cpp:159",
            false,
            false,
            false,
        ),
        "NewClosure"
        | "NewSlimClosure"
        | "NewSlimClosureInFrame"
        | "MakeClosureOfField"
        | "ClosureOfTable"
        | "ChangedClosureHasNumber" => (
            IrOpKind::NewClosure,
            SpeculationForm::Closed,
            "AOTStubsClosures.cpp:125",
            false,
            false,
            false,
        ),
        "Concatenate"
        | "ConcatenateWithConstants"
        | "ConcatenateInteger"
        | "ConvertAndConcatenate"
        | "RopeCharacters" => (
            IrOpKind::Strcat,
            SpeculationForm::Closed,
            "AOTStubsStringConcatenation.cpp:409",
            false,
            false,
            false,
        ),
        "Substring" => (
            IrOpKind::Convert,
            SpeculationForm::Closed,
            "AOTStubsStringSubstrings.cpp:131",
            false,
            false,
            false,
        ),
        "StringEqualsLiteral"
        | "ValueEqualsLiteral"
        | "StringEqualsCharacters"
        | "ValueEqualsCharacters"
        | "StringEqualsLiteralOfLength"
        | "ValueEqualsLiteralOfLength"
        | "StringSwitchCase"
        | "ValueSwitchCase"
        | "Equal" => (
            IrOpKind::Compare,
            SpeculationForm::Closed,
            "AOTStubsValues.cpp:477",
            false,
            false,
            false,
        ),
        "BinaryOperation" | "BinaryWithDouble" => {
            let kind = match form {
                Some(f)
                    if f.starts_with("Bit")
                        || f.starts_with("LShift")
                        || f.starts_with("RShift")
                        || f.starts_with("URShift") =>
                {
                    IrOpKind::Bitwise
                }
                Some(f) if f.starts_with("Less") || f.starts_with("Greater") => IrOpKind::Compare,
                _ => IrOpKind::Arith,
            };
            (
                kind,
                SpeculationForm::Closed,
                "AOTStubsArithmetic.cpp:708",
                false,
                false,
                false,
            )
        }
        "UnaryOperation" => {
            let kind = match form {
                Some("BitNot") => IrOpKind::Bitwise,
                Some("ToNumeric") | Some("AddToEmptyString") | Some("ToString") => {
                    IrOpKind::Convert
                }
                _ => IrOpKind::Arith,
            };
            (
                kind,
                SpeculationForm::Closed,
                "AOTStubsArithmetic.cpp:708",
                false,
                false,
                false,
            )
        }
        "ToBoolean" | "ValueIsTruthy" | "BoxNumber" | "ToNumberAsDouble" | "NumberOfAnyValue" => (
            IrOpKind::Convert,
            SpeculationForm::Closed,
            "AOTStubsValues.cpp:234",
            false,
            false,
            false,
        ),
        "IsCallableCell" | "TypeOf" | "CheckProofOfKinds" | "CheckProofOfType" => (
            IrOpKind::TypeTest,
            SpeculationForm::Runtime,
            "AOTStubsValues.cpp:190",
            false,
            false,
            false,
        ),
        "ThrowAtSite"
        | "ThrowAtFault"
        | "HandleException"
        | "HandleExceptionPreservingRegisters"
        | "HandleExceptionAtPrologue"
        | "ThrowStackOverflow"
        | "ThrowUnlessCallable"
        | "ThrowUnlessForwardedCallCanBeMade"
        | "Catch"
        | "RejectInFrame"
        | "RejectAwaitedCall" => (
            IrOpKind::Throw,
            SpeculationForm::Runtime,
            "AOTStubsOperations.cpp:243",
            false,
            false,
            false,
        ),
        "PollAtPrologue"
        | "PollAtPrologueWithoutCollecting"
        | "PollAtLoop"
        | "PollBeforeEntering" => (
            IrOpKind::Poll,
            SpeculationForm::Open,
            "AOTStubsPolls.cpp:115",
            false,
            false,
            false,
        ),
        "WriteBarrier" | "RememberElement" => (
            IrOpKind::WriteBarrier,
            SpeculationForm::Closed,
            "AOTStubsBarriers.cpp:117",
            false,
            false,
            false,
        ),
        "AwaitBySavingFrame" | "AwaitCallBySavingFrame" => (
            IrOpKind::Await,
            SpeculationForm::Closed,
            "AOTStubsCoroutineSuspension.cpp:198",
            false,
            false,
            false,
        ),
        "SuspendGenerator" | "StepAsyncGenerator" | "EnterGeneratorFrame" => (
            IrOpKind::Yield,
            SpeculationForm::Closed,
            "AOTStubsCoroutineSuspension.cpp:1189",
            false,
            false,
            false,
        ),
        "ReturnAsyncResult" | "ReturnAsyncResultInTailPosition" => (
            IrOpKind::Return,
            SpeculationForm::Closed,
            "AOTStubsCoroutinePromises.cpp:755",
            false,
            false,
            false,
        ),
        _ => return None,
    };

    Some(SharedStubInfo {
        shared_offset,
        family,
        form,
        op_kind,
        speculation_form: spec_form,
        runtime_op: runtime_op.and_then(leak_known_op),
        takes_entry_in_x9: takes_x9,
        takes_entry_in_x10: takes_x10,
        takes_site_in_x9: takes_site,
        origin,
        emitter_ref,
    })
}

/// Maps an `Entry::operationAOT*` name to `(IrOpKind, SpeculationForm)`.
pub fn map_runtime_op_to_ir(name: &str) -> Option<(IrOpKind, SpeculationForm)> {
    let op = name.strip_prefix("operationAOT").unwrap_or(name);
    if op == "HandleException" || op.starts_with("Throw") || op.starts_with("Stop") {
        return Some((IrOpKind::Throw, SpeculationForm::Runtime));
    }
    if op.starts_with("Catch") {
        return Some((IrOpKind::Throw, SpeculationForm::Runtime));
    }
    if op.starts_with("Poll") {
        return Some((IrOpKind::Poll, SpeculationForm::Runtime));
    }
    if op.starts_with("Barrier") || op.starts_with("Remember") {
        return Some((IrOpKind::WriteBarrier, SpeculationForm::Runtime));
    }
    if op.starts_with("StringConstant") {
        return Some((IrOpKind::String, SpeculationForm::Runtime));
    }
    if op.starts_with("KeyConstant") || op.starts_with("NewFromData") {
        return Some((IrOpKind::Constant, SpeculationForm::Runtime));
    }
    if op.starts_with("BuiltinCell")
        || op.starts_with("ModuleBuiltinCell")
        || op.starts_with("FillBuiltinValue")
        || op.starts_with("FillWatchedBuiltinValue")
        || op.starts_with("FunctionOfBuiltinAsBuilt")
    {
        return Some((IrOpKind::Builtin, SpeculationForm::Runtime));
    }
    if op.starts_with("GetGlobal") {
        return Some((IrOpKind::GlobalGet, SpeculationForm::Runtime));
    }
    if op.starts_with("SetGlobal") {
        return Some((IrOpKind::GlobalSet, SpeculationForm::Runtime));
    }
    if op.starts_with("NewClosure") || op.starts_with("MaterializeDeferredClosure") {
        return Some((IrOpKind::NewClosure, SpeculationForm::Runtime));
    }
    if op.starts_with("NewClass") {
        return Some((IrOpKind::NewClass, SpeculationForm::Runtime));
    }
    if op.starts_with("NewDictionary") {
        return Some((IrOpKind::NewDictionary, SpeculationForm::Runtime));
    }
    if op.starts_with("NewArray")
        || op.starts_with("NewEmptyArray")
        || op.starts_with("NewArgumentList")
        || op.starts_with("NewRegExpMatchArray")
        || op.starts_with("NewArrayOf")
        || op.starts_with("NewStringSplitArray")
    {
        return Some((IrOpKind::NewArray, SpeculationForm::Runtime));
    }
    if op.starts_with("Allocate")
        || op.starts_with("NewObject")
        || op.starts_with("NewRegExp")
        || op.starts_with("SharedRegExp")
        || op.starts_with("NewTemplateObject")
        || op.starts_with("NewRuntimeError")
        || op.starts_with("NewSuppressedError")
        || op.starts_with("NewGenerator")
        || op.starts_with("NewAsyncGenerator")
        || op.starts_with("CreateUnmappedArguments")
        || op.starts_with("CreateMappedArguments")
        || op.starts_with("NewSetFromData")
        || op.starts_with("NewMapFromData")
        || op.starts_with("CopyObject")
    {
        return Some((IrOpKind::NewObject, SpeculationForm::Runtime));
    }
    if op.starts_with("GetById")
        || op.starts_with("ReadAtSite")
        || op.starts_with("SuperGet")
        || op.starts_with("GetSuperBase")
        || op.starts_with("MovedStaticField")
        || op.starts_with("TypedArrayLength")
        || op.starts_with("GetLength")
    {
        return Some((IrOpKind::PropGet, SpeculationForm::Runtime));
    }
    if op.starts_with("PutById")
        || op.starts_with("DefineById")
        || op.starts_with("DefineOwnProperty")
        || op.starts_with("DefineAccessor")
        || op.starts_with("SetLiteralPrototype")
        || op.starts_with("SetFunctionName")
        || op.starts_with("CopyDataProperties")
        || op.starts_with("SuperSet")
        || op.starts_with("SetArrayLength")
        || op.starts_with("DidCreateField")
    {
        return Some((IrOpKind::PropSet, SpeculationForm::Runtime));
    }
    if op.starts_with("InById") || op.starts_with("HasOwnById") {
        return Some((IrOpKind::PropHas, SpeculationForm::Runtime));
    }
    if op.starts_with("DeleteById") {
        return Some((IrOpKind::PropDelete, SpeculationForm::Runtime));
    }
    if op.starts_with("GetByVal")
        || op.starts_with("EnumeratorGetByVal")
        || op.starts_with("GetMappedArgument")
    {
        return Some((IrOpKind::ElemGet, SpeculationForm::Runtime));
    }
    if op.starts_with("PutByVal")
        || op.starts_with("DefineField")
        || op.starts_with("ArrayPush")
        || op.starts_with("ArrayPutAtIndex")
        || op.starts_with("AppendElement")
        || op.starts_with("AppendIterable")
        || op.starts_with("AppendMember")
        || op.starts_with("AppendValuesOfMap")
        || op.starts_with("SetMappedArgument")
    {
        return Some((IrOpKind::ElemSet, SpeculationForm::Runtime));
    }
    if op.starts_with("InByVal") {
        return Some((IrOpKind::ElemHas, SpeculationForm::Runtime));
    }
    if op.starts_with("DeleteByVal") {
        return Some((IrOpKind::ElemDelete, SpeculationForm::Runtime));
    }
    if op.starts_with("Strcat")
        || op.starts_with("Concat")
        || op.starts_with("StringBuilder")
        || op.starts_with("StackStringBuilder")
    {
        return Some((IrOpKind::Strcat, SpeculationForm::Runtime));
    }
    if op.starts_with("SaveFrameAndAwait") || op.starts_with("Await") {
        return Some((IrOpKind::Await, SpeculationForm::Runtime));
    }
    if op.starts_with("SaveFrameAndYield")
        || op.starts_with("NewHeapFrame")
        || op.starts_with("AsyncIteratorStep")
        || op.starts_with("TakeGenerator")
        || op.starts_with("StepGenerator")
        || op.starts_with("ResumeGenerator")
        || op.starts_with("CreateAsyncFromSyncIterator")
        || op.starts_with("StepAsyncGenerator")
        || op.starts_with("ForIn")
        || op.starts_with("Enumerator")
        || op.starts_with("MapNext")
        || op.starts_with("SetNext")
        || op.starts_with("ResolvePromise")
        || op.starts_with("RejectPromise")
        || op.starts_with("FulfillFreshPromise")
        || op.starts_with("PromiseAll")
    {
        return Some((IrOpKind::Yield, SpeculationForm::Runtime));
    }
    if op.starts_with("RequireModule") {
        return Some((IrOpKind::GlobalGet, SpeculationForm::Runtime));
    }
    if op.starts_with("TypeOf")
        || op.starts_with("InstanceOf")
        || op.starts_with("DefaultHasInstance")
        || op.starts_with("IsCallable")
        || op.starts_with("IsConstructor")
        || op.starts_with("CheckInitialized")
        || op.starts_with("CheckEvaluation")
        || op.starts_with("ThrowUnlessCallable")
        || op.starts_with("RememberStructure")
        || op.starts_with("AreHeldFieldsFilled")
    {
        return Some((IrOpKind::TypeTest, SpeculationForm::Runtime));
    }
    if op.starts_with("StringSwitchCase") || op.starts_with("ValueSwitchCase") {
        return Some((IrOpKind::Branch, SpeculationForm::Closed));
    }
    if op.starts_with("Compare")
        || op.starts_with("Equal")
        || op.starts_with("StrictEqual")
        || op.starts_with("StringEquals")
        || op.starts_with("RegExpTest")
    {
        return Some((IrOpKind::Compare, SpeculationForm::Runtime));
    }
    if op.starts_with("BitAnd")
        || op.starts_with("BitOr")
        || op.starts_with("BitXor")
        || op.starts_with("LShift")
        || op.starts_with("RShift")
        || op.starts_with("URShift")
        || op.starts_with("BitNot")
        || op.starts_with("ValueBit")
    {
        return Some((IrOpKind::Bitwise, SpeculationForm::Runtime));
    }
    if op.starts_with("Add")
        || op.starts_with("Sub")
        || op.starts_with("Mul")
        || op.starts_with("Div")
        || op.starts_with("Mod")
        || op.starts_with("Pow")
        || op.starts_with("Negate")
        || op.starts_with("Increment")
        || op.starts_with("Decrement")
        || op.starts_with("ValueAdd")
        || op.starts_with("ValueSub")
        || op.starts_with("ValueMul")
        || op.starts_with("ValueDiv")
        || op.starts_with("ValueMod")
        || op.starts_with("ValuePow")
        || op.starts_with("ValueNegate")
    {
        return Some((IrOpKind::Arith, SpeculationForm::Runtime));
    }
    if op.starts_with("ToBoolean")
        || op.starts_with("ToNumber")
        || op.starts_with("NumberOfAnyValue")
        || op.starts_with("ToNumeric")
        || op.starts_with("ToString")
        || op.starts_with("DoubleToString")
        || op.starts_with("Int32ToString")
        || op.starts_with("ToKey")
        || op.starts_with("ToObject")
        || op.starts_with("ToThis")
        || op.starts_with("ToLength")
        || op.starts_with("ToInt32")
        || op.starts_with("RoundToIntegerBound")
        || op.starts_with("Substring")
        || op.starts_with("Flatten")
        || op.starts_with("TryResolveRope")
        || op.starts_with("StringIndexOf")
        || op.starts_with("StringLastIndexOf")
    {
        return Some((IrOpKind::Convert, SpeculationForm::Runtime));
    }
    if op.starts_with("CreateThis")
        || op.starts_with("Construct")
        || op.starts_with("SuperConstruct")
        || op.starts_with("ResolveHeritage")
        || op.starts_with("DefaultDerivedConstructor")
    {
        return Some((IrOpKind::Construct, SpeculationForm::Runtime));
    }
    if op.starts_with("FillBuiltin")
        || op.starts_with("FillWatchedBuiltin")
        || op.starts_with("InitializeBuiltin")
        || op.starts_with("BuiltinCell")
    {
        return Some((IrOpKind::Builtin, SpeculationForm::Runtime));
    }
    if op.starts_with("CallBuiltin")
        || op.starts_with("CallBoxedBuiltin")
        || op.starts_with("CallFunctionOfBuiltin")
        || op.starts_with("CallHost")
        || op.starts_with("CallInline")
        || op.starts_with("TryCallInline")
        || op.starts_with("NewTypedArray")
        || op.starts_with("TypedArrayOf")
        || op.starts_with("StringTrim")
        || op.starts_with("StringSplit")
        || op.starts_with("StringReplace")
        || op.starts_with("StringFind")
    {
        return Some((IrOpKind::CallBuiltin, SpeculationForm::Runtime));
    }
    if op.starts_with("NewFromData") {
        return Some((IrOpKind::Constant, SpeculationForm::Runtime));
    }
    if op.starts_with("Throw")
        || op.starts_with("StopAtNative")
        || op.starts_with("LookupExceptionHandler")
    {
        return Some((IrOpKind::Throw, SpeculationForm::Runtime));
    }
    if op.starts_with("EnterBodyThatRunsOnce") || op.starts_with("KeepPointer") {
        return Some((IrOpKind::Poll, SpeculationForm::Open));
    }
    if op.starts_with("Call")
        || op.starts_with("Apply")
        || op.starts_with("BeginModuleEvaluation")
        || op.starts_with("StartReactionChain")
    {
        return Some((IrOpKind::Call, SpeculationForm::Runtime));
    }
    None
}

fn leak_known_op(name: &str) -> Option<&'static str> {
    runtime_entries::RUNTIME_ENTRIES
        .iter()
        .find(|e| e.name == name)
        .map(|e| e.name)
}

fn decode_movz(insn: &Instruction) -> Option<(u16, u64)> {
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

fn decode_movn(insn: &Instruction) -> Option<(u16, u64)> {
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
