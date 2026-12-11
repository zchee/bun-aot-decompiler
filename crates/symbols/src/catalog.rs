//! Parallel function catalog recovery (`[start, end)`, metadata, names, modules, and frames).

use std::collections::HashMap;

use bun_aot_image::{
    AotImage, ImageSection,
    format::ImageFrame,
    program_tables::{ProgramTableIndex, ProgramTables, ProgramTablesHeader},
};
use rayon::prelude::*;
use serde::Serialize;

use crate::error::SymbolsError;
use crate::runtime_entries;
use crate::text::{ImageTextResolver, read_u16_le, read_u32_le};

const UNSHARED_FUNCTION_RECORD: u8 = u8::MAX;
const SIDE_TABLE_BYTE_COUNT: usize = 38;
const SIDE_TABLE_PLACES_SIZE: usize = (SIDE_TABLE_BYTE_COUNT + 1) * 4;
const PREFIX_MAX_LENGTH: u32 = 15;

const MODULE_SIZE: usize = 40;
const MODULE_NO_DISPLAY_PATH: u8 = u8::MAX - 1;
const MODULE_DISPLAY_PATH_IS_LISTED: u8 = u8::MAX;

/// Decoded flags from `FunctionKindData` and `FunctionTraceData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct FunctionKindFlags {
    /// Raw 16-bit `FunctionKindData`.
    pub kind_raw: u16,
    /// Raw 16-bit `FunctionTraceData`.
    pub trace_raw: u16,
    /// Function has slim closure layout.
    pub is_slim: bool,
    /// Async function or method.
    pub is_async: bool,
    /// Generator function or method.
    pub is_generator: bool,
    /// CommonJS module wrapper function.
    pub is_commonjs_module: bool,
    /// Class or function constructor.
    pub is_constructor: bool,
    /// Derived class constructor (`extends`).
    pub is_derived_constructor: bool,
    /// Accessor kind (`0 = Method`, `1 = Getter`, `2 = Setter`).
    pub accessor_kind: u8,
    /// Strict mode flag from `FunctionTraceData`.
    pub is_strict: bool,
    /// Implements a named engine builtin.
    pub implements_builtin: bool,
}

impl FunctionKindFlags {
    fn from_raw(kind_raw: u16, trace_raw: u16) -> Self {
        Self {
            kind_raw,
            trace_raw,
            is_slim: (kind_raw & (1 << 3)) != 0,
            is_async: (kind_raw & (1 << 4)) != 0,
            is_generator: (kind_raw & (1 << 5)) != 0,
            is_commonjs_module: (kind_raw & (1 << 7)) != 0,
            accessor_kind: ((kind_raw >> 9) & 0x3) as u8,
            is_constructor: (kind_raw & (1 << 11)) != 0,
            is_derived_constructor: (kind_raw & (1 << 14)) != 0,
            is_strict: (trace_raw & (1 << 7)) != 0,
            implements_builtin: (trace_raw & (1 << 12)) != 0,
        }
    }

    /// Optional `"get "` or `"set "` prefix when `accessor_kind != 0`.
    pub fn accessor_prefix(self) -> &'static str {
        match self.accessor_kind {
            1 => "get ",
            2 => "set ",
            _ => "",
        }
    }
}

/// Decoded stack frame descriptor for a function entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct FrameInfo {
    /// Whether the function side table contains a frame entry.
    pub has_frame: bool,
    /// Frame descriptor index into `ImageSection::Frames`.
    pub frame_index: Option<u32>,
    /// Total frame allocation in bytes.
    pub frame_size_bytes: u32,
    /// Whether the function establishes an FP/LR frame record.
    pub has_frame_record: bool,
    /// Callee-save start unit offset.
    pub start_of_callee_saves: u16,
    /// Bytes reserved above the frame record.
    pub bytes_above_frame_record: u32,
    /// Whether callee saves lie below spilled arguments.
    pub lies_below_spilled_arguments: bool,
    /// Whether the frame is marked empty.
    pub is_empty: bool,
    /// Unpacked ARM64 GPR bitmask (bits 16..=31 correspond to `x16..=x30, sp`).
    pub callee_save_gpr_mask: u32,
    /// Unpacked ARM64 FPR bitmask (bits 0..=15).
    pub callee_save_fpr_mask: u16,
}

impl FrameInfo {
    fn from_image_frame(
        frame_index: Option<u32>,
        frame: Option<&ImageFrame>,
        flags_byte: u8,
    ) -> Self {
        let Some(frame) = frame else {
            return Self::default();
        };
        let packed = frame.callee_save_registers;
        let spills_args = (flags_byte & (1 << 1)) != 0;
        Self {
            has_frame: true,
            frame_index,
            frame_size_bytes: frame.frame_size_in_bytes(),
            has_frame_record: frame.has_frame_record(),
            start_of_callee_saves: frame.start_of_callee_saves(),
            bytes_above_frame_record: frame.bytes_above_frame_record(),
            lies_below_spilled_arguments: frame.lies_below_spilled_arguments() || spills_args,
            is_empty: frame.is_empty(),
            callee_save_gpr_mask: (packed & 0xffff) << 16,
            callee_save_fpr_mask: (packed >> 16) as u16,
        }
    }
}

/// Decoded module entry from `ProgramTableIndex::modules`.
#[derive(Debug, Clone, Serialize)]
pub struct ModuleInfo {
    /// Zero-based module index.
    pub id: u32,
    /// Display path or module specifier if present.
    pub display_path: Option<String>,
    /// Entry/body `FunctionID` recorded in `ModuleData::body`.
    pub body_function: Option<u32>,
}

/// Complete catalog entry for one compiled function (`0..counts.functions`).
#[derive(Debug, Clone, Serialize)]
pub struct CatalogFunction {
    /// Function index in `ImageSection::Functions` / `FunctionStarts`.
    pub index: u32,
    /// Root `FunctionID` stored in `ImageSection::Functions`.
    pub root_function: u32,
    /// Canonical `sourceFunction` ID mapped through `sourceFunctions`.
    pub source_function: u32,
    /// Start byte offset inside the image code section.
    pub code_start: u32,
    /// Exclusive end byte offset inside the image code section.
    pub code_end: u32,
    /// Best recovered name, or `<anon@func_N>` when anonymous.
    pub name: String,
    /// True if a real name (identifier/builtin/module) was recovered rather than synthetic.
    pub has_explicit_name: bool,
    /// Owning module ID, when known.
    pub module_id: Option<u32>,
    /// Owning module display path, when known.
    pub module_path: Option<String>,
    /// Function kind and trace flags.
    pub kind: FunctionKindFlags,
    /// Decoded stack frame metadata.
    pub frame: FrameInfo,
}

/// Parallelized catalog of all functions and modules in a `BUNAOT01` image.
#[derive(Debug, Clone)]
pub struct FunctionCatalog {
    /// Every function `0..counts.functions` in table order.
    pub functions: Vec<CatalogFunction>,
    /// Every module in `ProgramTableIndex::modules`.
    pub modules: Vec<ModuleInfo>,
    /// Code ranges sorted by `code_start`: `(code_start, function_index)`.
    pub by_start: Vec<(u32, u32)>,
}

impl FunctionCatalog {
    /// Builds the full function catalog using `rayon` parallel iterators.
    pub fn build(
        image: &AotImage<'_>,
        text: &ImageTextResolver<'_>,
        engine_stamp: Option<u64>,
    ) -> Result<Self, SymbolsError> {
        let header = image.header();
        let num_functions = header.counts.functions as usize;
        let functions_end = header.code.functions_end;
        let starts = image.decode_function_starts()?;
        if starts.len() < num_functions {
            return Err(SymbolsError::InvalidTable(
                "decoded FunctionStarts shorter than counts.functions",
            ));
        }

        let image_functions = image.image_functions()?;
        let frames = image.frames();
        let side_tables = image.section_bytes(ImageSection::SideTables);
        let side_table_codes = SideTableCodes::parse(side_tables);

        let shared_copies: Vec<u32> = image
            .section_bytes(ImageSection::SharedCodeCopies)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let pt = image.program_tables();
        let pt_header = pt.header();

        let modules = decode_modules(pt, text, num_functions)?;
        let mut module_by_body_fn: HashMap<u32, u32> = HashMap::new();
        for m in &modules {
            if let Some(body_fn) = m.body_function {
                module_by_body_fn.entry(body_fn).or_insert(m.id);
            }
        }
        // Also attribute functions listed in moduleStartSteps (CallBody / Begin)
        let module_starts_bytes = pt.table_bytes(ProgramTableIndex::moduleStarts);
        let module_steps_bytes = pt.table_bytes(ProgramTableIndex::moduleStartSteps);
        if module_starts_bytes.len() >= 8 {
            let num_starts = (module_starts_bytes.len() / 4).saturating_sub(1);
            for mod_id in 0..num_starts.min(modules.len()) {
                let first_step = read_u32_le(module_starts_bytes, mod_id * 4).unwrap_or(0) as usize;
                let end_step =
                    read_u32_le(module_starts_bytes, (mod_id + 1) * 4).unwrap_or(0) as usize;
                for step in first_step..end_step {
                    if let Some(bits) = read_u32_le(module_steps_bytes, step * 4) {
                        let op = bits & 0xf;
                        // CallBody (2) carries a FunctionID operand.
                        if op == 2 {
                            let fn_id = bits >> 5;
                            if (fn_id as usize) < num_functions {
                                module_by_body_fn.entry(fn_id).or_insert(mod_id as u32);
                            }
                        }
                    }
                }
            }
        }

        // Pre-index tables needed per function in parallel.
        let tables = TableSlices::from_program_tables(pt, pt_header);

        let mut functions = (0..num_functions)
            .into_par_iter()
            .map(|func_idx| -> Result<CatalogFunction, SymbolsError> {
                let code_start = starts[func_idx];
                let next_func_start = starts.get(func_idx + 1).copied().unwrap_or(functions_end);
                let next_shared = next_shared_copy_above(&shared_copies, code_start);
                let code_end = next_func_start.min(next_shared).max(code_start);

                let root_function = image_functions.number_of(func_idx)?;
                let side_table_offset = image_functions.side_table_of(func_idx)?;
                let source_function = tables.source_function_of(root_function);
                let kind = tables.kind_and_trace_of(root_function);

                let module_id = module_by_body_fn
                    .get(&root_function)
                    .copied()
                    .or_else(|| module_by_body_fn.get(&source_function).copied());
                let module_path = module_id
                    .and_then(|id| modules.get(id as usize))
                    .and_then(|m| m.display_path.clone());

                let (name, has_explicit_name) = resolve_function_name(
                    func_idx as u32,
                    root_function,
                    source_function,
                    kind,
                    module_path.as_deref(),
                    &tables,
                    text,
                    engine_stamp,
                );

                let frame = read_function_frame(
                    side_tables,
                    side_table_codes.as_ref(),
                    side_table_offset,
                    &frames,
                );

                Ok(CatalogFunction {
                    index: func_idx as u32,
                    root_function,
                    source_function,
                    code_start,
                    code_end,
                    name,
                    has_explicit_name,
                    module_id,
                    module_path,
                    kind,
                    frame,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Sort starts for O(log N) address lookup while preserving `functions` indexed by ID.
        let mut by_start: Vec<(u32, u32)> =
            functions.iter().map(|f| (f.code_start, f.index)).collect();
        by_start.par_sort_unstable();

        // Ensure functions in module order without overlap issues.
        functions.shrink_to_fit();

        Ok(Self {
            functions,
            modules,
            by_start,
        })
    }

    /// Looks up the function containing `code_offset` (or exact start).
    pub fn function_at_offset(&self, code_offset: u32) -> Option<&CatalogFunction> {
        let pos = self
            .by_start
            .partition_point(|&(start, _)| start <= code_offset);
        let &(_, func_idx) = pos.checked_sub(1).and_then(|i| self.by_start.get(i))?;
        let func = self.functions.get(func_idx as usize)?;
        if code_offset >= func.code_start && code_offset < func.code_end {
            Some(func)
        } else {
            None
        }
    }

    /// Resolves a CLI selector (`--function <name|index|address>`) against the catalog.
    pub fn find_by_selector(&self, selector: &str) -> Result<Vec<u32>, SymbolsError> {
        let trimmed = selector.trim();
        if let Some(hex_str) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            if let Ok(addr) = u32::from_str_radix(hex_str, 16)
                && let Some(func) = self.function_at_offset(addr)
            {
                return Ok(vec![func.index]);
            }
            return Err(SymbolsError::FunctionNotFound(selector.to_string()));
        }

        if let Ok(index) = trimmed.parse::<usize>() {
            if index < self.functions.len() {
                return Ok(vec![index as u32]);
            }
            return Err(SymbolsError::FunctionNotFound(selector.to_string()));
        }

        // Exact name matches first, then substring matches.
        let exact: Vec<u32> = self
            .functions
            .iter()
            .filter(|f| f.name == trimmed)
            .map(|f| f.index)
            .collect();
        if !exact.is_empty() {
            return Ok(exact);
        }

        let substr: Vec<u32> = self
            .functions
            .iter()
            .filter(|f| f.name.contains(trimmed))
            .map(|f| f.index)
            .collect();
        if !substr.is_empty() {
            return Ok(substr);
        }

        Err(SymbolsError::FunctionNotFound(selector.to_string()))
    }
}

fn next_shared_copy_above(shared_copies: &[u32], start: u32) -> u32 {
    if shared_copies.is_empty() {
        return u32::MAX;
    }
    let idx = shared_copies.partition_point(|&off| off <= start);
    shared_copies.get(idx).copied().unwrap_or(u32::MAX)
}

fn decode_modules(
    pt: &ProgramTables<'_>,
    text: &ImageTextResolver<'_>,
    num_functions: usize,
) -> Result<Vec<ModuleInfo>, SymbolsError> {
    let modules_bytes = pt.table_bytes(ProgramTableIndex::modules);
    let display_paths_bytes = pt.table_bytes(ProgramTableIndex::moduleDisplayPaths);
    let count = modules_bytes.len() / MODULE_SIZE;

    let mut listed_paths: HashMap<u32, u32> = HashMap::new();
    for chunk in display_paths_bytes.as_chunks::<6>().0 {
        let module_id = read_u24_le(chunk, 0);
        let path_id = read_u24_le(chunk, 3);
        listed_paths.insert(module_id, path_id);
    }

    let mut out = Vec::with_capacity(count);
    for id in 0..count {
        let off = id * MODULE_SIZE;
        let rec = &modules_bytes[off..off + MODULE_SIZE];
        let public_path_or_name = read_u32_le(rec, 0).unwrap_or(0);
        let chars_in_front = rec[7];
        let body_raw = read_u24_le(rec, 15);
        let body_function = if (body_raw as usize) < num_functions {
            Some(body_raw)
        } else {
            None
        };

        let display_path = if chars_in_front == MODULE_NO_DISPLAY_PATH {
            None
        } else if chars_in_front == MODULE_DISPLAY_PATH_IS_LISTED {
            listed_paths
                .get(&(id as u32))
                .and_then(|&sid| text.resolve_string(sid))
        } else {
            text.resolve_string(public_path_or_name).map(|s| {
                let skip = chars_in_front as usize;
                s.chars().skip(skip).collect()
            })
        };

        out.push(ModuleInfo {
            id: id as u32,
            display_path,
            body_function,
        });
    }
    Ok(out)
}

struct TableSlices<'a> {
    closure_first: u32,
    closure_fact_numbers: &'a [u8],
    closure_facts: &'a [u8],
    record_numbers: &'a [u8],
    records: &'a [u8],
    unshared_records: &'a [u8],
    source_functions: &'a [u8],
    function_name_groups: &'a [u8],
    function_names: &'a [u8],
    closure_property_names: &'a [u8],
    implemented_builtins: &'a [u8],
    constructors: &'a [u8],
}

impl<'a> TableSlices<'a> {
    fn from_program_tables(pt: &ProgramTables<'a>, header: &ProgramTablesHeader) -> Self {
        Self {
            closure_first: header.closure_functions.first,
            closure_fact_numbers: pt.table_bytes(ProgramTableIndex::closureFactNumbers),
            closure_facts: pt.table_bytes(ProgramTableIndex::closureFacts),
            record_numbers: pt.table_bytes(ProgramTableIndex::functionRecordNumbers),
            records: pt.table_bytes(ProgramTableIndex::functionRecords),
            unshared_records: pt.table_bytes(ProgramTableIndex::unsharedFunctionRecords),
            source_functions: pt.table_bytes(ProgramTableIndex::sourceFunctions),
            function_name_groups: pt.table_bytes(ProgramTableIndex::functionNameGroups),
            function_names: pt.table_bytes(ProgramTableIndex::functionNames),
            closure_property_names: pt.table_bytes(ProgramTableIndex::closurePropertyNames),
            implemented_builtins: pt.table_bytes(ProgramTableIndex::implementedBuiltins),
            constructors: pt.table_bytes(ProgramTableIndex::constructors),
        }
    }

    fn source_function_of(&self, root_function: u32) -> u32 {
        if self.source_functions.is_empty() || root_function < self.closure_first {
            return root_function;
        }
        let idx = root_function - self.closure_first;
        ascending_table_at(self.source_functions, idx).unwrap_or(root_function)
    }

    fn record_of_function(&self, function: u32) -> (u16, u16) {
        let Some(&num) = self.record_numbers.get(function as usize) else {
            return (0, 0);
        };
        if num != UNSHARED_FUNCTION_RECORD {
            let off = (num as usize) * 4;
            let kind = read_u16_le(self.records, off).unwrap_or(0);
            let trace = read_u16_le(self.records, off + 2).unwrap_or(0);
            return (kind, trace);
        }
        // Binary search unsharedFunctionRecords (8B: u32 function, u16 kind, u16 trace).
        let count = self.unshared_records.len() / 8;
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let fn_id = read_u32_le(self.unshared_records, mid * 8).unwrap_or(u32::MAX);
            match fn_id.cmp(&function) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let kind = read_u16_le(self.unshared_records, mid * 8 + 4).unwrap_or(0);
                    let trace = read_u16_le(self.unshared_records, mid * 8 + 6).unwrap_or(0);
                    return (kind, trace);
                }
            }
        }
        (0, 0)
    }

    fn kind_and_trace_of(&self, function: u32) -> FunctionKindFlags {
        let (record_kind, trace_raw) = self.record_of_function(function);
        if let Some(rel) = function.checked_sub(self.closure_first)
            && let Some(fact_idx) = read_u16_le(self.closure_fact_numbers, (rel as usize) * 2)
            && let Some(closure_kind) = read_u16_le(self.closure_facts, (fact_idx as usize) * 4)
        {
            return FunctionKindFlags::from_raw(closure_kind, trace_raw);
        }
        FunctionKindFlags::from_raw(record_kind, trace_raw)
    }

    fn name_of_function(&self, source_function: u32) -> Option<u32> {
        let group_idx = (source_function / 32) as usize * 8;
        let mask = read_u32_le(self.function_name_groups, group_idx)?;
        let base = read_u32_le(self.function_name_groups, group_idx + 4)?;
        let bit = source_function % 32;
        if ((mask >> bit) & 1) == 0 {
            return None;
        }
        let low_mask = if bit == 0 { 0 } else { (1u32 << bit) - 1 };
        let name_idx = base as usize + (mask & low_mask).count_ones() as usize;
        read_u24_at(self.function_names, name_idx * 3)
    }

    fn closure_property_name(&self, function: u32) -> Option<u32> {
        binary_search_u32_pair(self.closure_property_names, function)
    }

    fn implemented_builtin(&self, function: u32) -> Option<u32> {
        binary_search_u32_pair(self.implemented_builtins, function)
    }

    fn constructor_layout(&self, function: u32) -> Option<u32> {
        binary_search_u32_pair(self.constructors, function)
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_function_name(
    func_idx: u32,
    root_function: u32,
    source_function: u32,
    kind: FunctionKindFlags,
    module_path: Option<&str>,
    tables: &TableSlices<'_>,
    text: &ImageTextResolver<'_>,
    engine_stamp: Option<u64>,
) -> (String, bool) {
    if let Some(name_id) = tables.name_of_function(source_function)
        && let Some(raw_name) = text.resolve_string(name_id)
        && !raw_name.is_empty()
    {
        let prefix = kind.accessor_prefix();
        if prefix.is_empty() {
            return (raw_name, true);
        }
        return (format!("{prefix}{raw_name}"), true);
    }

    if let Some(prop_id) = tables
        .closure_property_name(root_function)
        .or_else(|| tables.closure_property_name(source_function))
        && let Some(prop_name) = text.resolve_string(prop_id)
        && !prop_name.is_empty()
    {
        return (prop_name, true);
    }

    if let Some(builtin_id) = tables.implemented_builtin(root_function) {
        if let Some(name) = runtime_entries::builtin_name(builtin_id, engine_stamp) {
            return (format!("builtin::{name}"), true);
        }
        return (format!("builtin#{builtin_id}"), true);
    }

    if let Some(path) = module_path {
        return (format!("module:{path}"), true);
    }

    if let Some(layout_idx) = tables.constructor_layout(root_function) {
        return (format!("<ctor@layout_{layout_idx}>"), true);
    }

    (format!("<anon@func_{func_idx}>"), false)
}

fn ascending_table_at(bytes: &[u8], index: u32) -> Option<u32> {
    let group_off = ((index / 32) as usize) * 8;
    let g0 = read_u32_le(bytes, group_off)?;
    let g1 = read_u32_le(bytes, group_off + 4)?;
    let entry = index % 32;
    let is_listed_flag = 1u32 << 31;
    if (g1 & is_listed_flag) != 0 {
        let word_idx = (g1 & !is_listed_flag) as usize + entry as usize;
        return read_u32_le(bytes, word_idx * 4);
    }
    if entry == 0 {
        return Some(g0);
    }
    let mut word = (g1 / 32) as usize;
    let mut bits = read_u32_le(bytes, word * 4)? & (!0u32 << (g1 % 32));
    let mut ones_left = entry;
    while bits.count_ones() < ones_left {
        ones_left -= bits.count_ones();
        word += 1;
        bits = read_u32_le(bytes, word * 4)?;
    }
    while ones_left > 1 {
        bits &= bits - 1;
        ones_left -= 1;
    }
    let place_of_one = (word as u32) * 32 + bits.trailing_zeros();
    Some(g0 + (place_of_one - g1) - (entry - 1))
}

fn binary_search_u32_pair(bytes: &[u8], key: u32) -> Option<u32> {
    let count = bytes.len() / 8;
    let mut lo = 0usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let k = read_u32_le(bytes, mid * 8)?;
        match k.cmp(&key) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return read_u32_le(bytes, mid * 8 + 4),
        }
    }
    None
}

fn read_u24_le(bytes: &[u8], offset: usize) -> u32 {
    bytes[offset] as u32 | ((bytes[offset + 1] as u32) << 8) | ((bytes[offset + 2] as u32) << 16)
}

fn read_u24_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let s = bytes.get(offset..offset + 3)?;
    Some(s[0] as u32 | ((s[1] as u32) << 8) | ((s[2] as u32) << 16))
}

struct PrefixCodeView {
    short_words_offset: usize,
    shift: u32,
    short_code_bits: u32,
}

struct SideTableCodes {
    places: [PrefixCodeView; SIDE_TABLE_BYTE_COUNT],
}

impl SideTableCodes {
    fn parse(section: &[u8]) -> Option<Self> {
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

struct SideTableReader<'a> {
    section: &'a [u8],
    codes: &'a SideTableCodes,
    cursor: usize,
    bits: u64,
    number_of_bits: u32,
}

impl<'a> SideTableReader<'a> {
    fn new(section: &'a [u8], codes: &'a SideTableCodes, start_offset: usize) -> Self {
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
}

fn read_function_frame(
    side_tables: &[u8],
    codes: Option<&SideTableCodes>,
    side_table_offset: u32,
    frames: &[ImageFrame],
) -> FrameInfo {
    let Some(codes) = codes else {
        return FrameInfo::default();
    };
    let mut reader = SideTableReader::new(side_tables, codes, side_table_offset as usize);
    let flags_byte = reader.next(0).unwrap_or(0); // Flags = 0
    let Some(mut changes) = reader.next_varint(1, 37) else {
        return FrameInfo::default();
    };
    if changes == 0 {
        return FrameInfo::default();
    }
    let mut kind = 2usize; // FirstFrameChange = 2
    while changes > 0 {
        changes -= 1;
        let Some(_byte) = reader.next(kind) else {
            return FrameInfo::default();
        };
        kind = 3usize; // LaterFrameChange = 3
    }
    let Some(frame_number) = reader.next_varint(4, 37) else {
        return FrameInfo::default();
    };
    let idx = frame_number as usize;
    FrameInfo::from_image_frame(Some(frame_number as u32), frames.get(idx), flags_byte)
}
