//! Constant pool, `JSValue` tagging, `InstanceLayout`, and `x26` (`instanceGPR`) memory resolution.

use bun_aot_image::{
    AotImage,
    program_tables::{InstanceSizes, ProgramTableIndex},
    runtime_desc::RuntimeDescription,
};

use crate::host_builtins;
use crate::runtime_entries;
use crate::text::{ImageTextResolver, read_u32_le, read_u64_le};

const KB: i64 = 1024;
const MB: i64 = 1024 * 1024;

const NAN_BOXING_INT32_TAG: u64 = 0xfffe;
const DOUBLE_ENCODE_OFFSET: u64 = 1u64 << 49;

const JS_EMPTY: u64 = 0x00;
const JS_NULL: u64 = 0x02;
const JS_FALSE: u64 = 0x06;
const JS_TRUE: u64 = 0x07;
const JS_UNDEFINED: u64 = 0x0a;

/// Byte offsets relative to `x26` (`instanceGPR`) and dynamic `InstanceLayout` regions.
#[derive(Debug, Clone)]
pub struct InstanceLayoutInfo {
    /// True if built with `BUN_HARDENED`.
    pub is_hardened: bool,
    /// Platform page granule used above `Instance` (`16 KiB` Darwin, `64 KiB` Linux ARM64).
    pub largest_page_size: i64,
    /// `runtimeTable` pointer offset from `x26` (`0` unless hardened -> `16 KiB`).
    pub runtime_table_offset: i64,
    /// `InstancePrefix::builtinCells` offset (`-24`).
    pub prefix_builtin_cells: i64,
    /// `InstancePrefix::structureIDBase` offset (`-16`).
    pub prefix_structure_id_base: i64,
    /// `InstancePrefix::emptyString` offset (`-8`).
    pub prefix_empty_string: i64,
    /// `Instance::image.namesOfSitesByDistance` offset (`6816`).
    pub image_names_of_sites_by_distance: i64,
    /// `Instance::runtime.bindings.globalBindings` offset (`9536`).
    pub runtime_global_bindings: i64,
    /// `Instance::runtime.constants.wideStringCells` offset (`9576`).
    pub runtime_wide_string_cells: i64,
    /// `Instance::runtime.constants.keyCells` offset (`9584`).
    pub runtime_key_cells: i64,
    /// `Instance::runtime.constants.wideKeyCells` offset (`9592`).
    pub runtime_wide_key_cells: i64,
    /// Base offset of inline `StringCells` (`384 KiB + shift`).
    pub string_cells_start: i64,
    /// Exclusive end of `StringCells`.
    pub string_cells_end: i64,
    /// Base offset of inline `BuiltinCells` (`128 KiB + shift`).
    pub builtin_cells_start: i64,
    /// Base offset of inline `BuiltinValues` (`256 KiB + shift`).
    pub builtin_values_start: i64,
    /// Base offset of `GlobalBindings` (`24` B each).
    pub global_bindings_start: i64,
    /// Exclusive end of `GlobalBindings`.
    pub global_bindings_end: i64,
    /// Base offset of `MethodTable`.
    pub method_table_start: i64,
    /// Exclusive end of `MethodTable`.
    pub method_table_end: i64,
    /// Base offset of `SiteCaches` (`16` B each).
    pub site_caches_start: i64,
    /// Exclusive end of `SiteCaches`.
    pub site_caches_end: i64,
    /// Base offset of `IndicesOfSiteAnswers` (`2` B each).
    pub site_answer_indices_start: i64,
    /// Exclusive end of `IndicesOfSiteAnswers`.
    pub site_answer_indices_end: i64,
    /// Base offset of `Statics` below `Instance`.
    pub statics_start: i64,
    /// Exclusive end of `Statics`.
    pub statics_end: i64,
    /// Ordered `(offset, size, name)` table of `Instance` sub-parts from `facts` / `AOTInstance.h`.
    pub instance_parts: Vec<(i64, i64, &'static str)>,
    /// Exact `(offset, name)` of `Instance::image` sub-fields.
    pub image_offset: i64,
    /// Offset of `Instance::builtinBindings` (`directFunctions`).
    pub builtin_bindings_offset: i64,
    /// Offset of `Instance::builtins`.
    pub builtins_offset: i64,
}

impl InstanceLayoutInfo {
    /// Computes all `Instance` and `InstanceLayout` regions from `sizes` and optional `RuntimeDescription`.
    pub fn new(sizes: InstanceSizes, runtime_desc: Option<&RuntimeDescription>) -> Self {
        let facts = runtime_desc
            .and_then(|r| r.engine.as_ref())
            .map(|e| e.facts.as_slice());

        let is_hardened = facts
            .and_then(|f| f.get(5).copied())
            .is_some_and(|v| v != 0);
        let page_from_facts = facts.and_then(|f| f.get(31).copied()).map(|v| v as i64);
        let is_linux_arm64 = runtime_desc
            .and_then(|r| r.engine.as_ref())
            .is_some_and(|e| e.header.architecture == 0 && e.header.platform == 0);
        let largest_page_size =
            page_from_facts.unwrap_or(if is_linux_arm64 { 64 * KB } else { 16 * KB });
        let distance_to_page_edge = if largest_page_size == 64 * KB {
            16 * KB
        } else {
            0
        };
        let shift = largest_page_size - 16 * KB;

        let runtime_table_offset = if is_hardened { 16 * KB } else { 0 };

        const INSTANCE_PART_NAMES: [&str; 29] = [
            "propertyCaches",
            "image",
            "allocation",
            "heap",
            "realm",
            "numbers",
            "runtime",
            "modules",
            "objects",
            "functionTables",
            "closures",
            "classes",
            "coroutines",
            "builtins",
            "builtinBindings",
            "arrays",
            "iteration",
            "json",
            "stringBuilder",
            "stubs",
            "constructWords",
            "lazyStrings",
            "callsByValue",
            "closureTable",
            "shortArrays",
            "emptyTable",
            "collation",
            "defaultCollator",
            "effectsNet",
        ];
        let mut instance_parts = Vec::with_capacity(INSTANCE_PART_NAMES.len());
        if let Some(f) = facts
            && f.len() >= 50 + INSTANCE_PART_NAMES.len() * 2
        {
            for (i, &part_name) in INSTANCE_PART_NAMES.iter().enumerate() {
                let off = f[50 + i * 2] as i64;
                let sz = f[50 + i * 2 + 1] as i64;
                if off > 0 && sz > 0 && off < 32768 {
                    instance_parts.push((off, sz, part_name));
                }
            }
        }
        let find_part = |target: &str, default_off: i64| -> i64 {
            instance_parts
                .iter()
                .find(|&&(_, _, n)| n == target)
                .map_or(default_off, |&(off, _, _)| off)
        };
        let image_offset = find_part("image", 6768);
        let runtime_offset = find_part("runtime", 9504);
        let builtins_offset = find_part("builtins", 10360);
        let builtin_bindings_offset = find_part("builtinBindings", 13472);

        let string_cells_start = 384 * KB + shift;
        let string_cells_end = string_cells_start + (sizes.number_of_string_cells as i64) * 4;
        let builtin_cells_start = 128 * KB + shift;
        let builtin_values_start = 256 * KB + shift;

        let global_bindings_start = round_up(string_cells_end, 8);
        let global_bindings_end =
            global_bindings_start + (sizes.number_of_global_bindings as i64) * 24;

        let method_table_start = round_up(global_bindings_end, largest_page_size);
        let method_table_end = method_table_start + sizes.size_of_method_table as i64;

        let site_caches_start = round_up(method_table_end, largest_page_size);
        let site_caches_end = site_caches_start + (sizes.number_of_site_caches as i64) * 16;

        let site_answer_indices_start = round_up(site_caches_end, largest_page_size);
        let site_answer_indices_end =
            site_answer_indices_start + (sizes.number_of_site_caches as i64) * 2;

        let bytes_for_prefix_and_poll = MB
            + if distance_to_page_edge != 0 {
                largest_page_size - distance_to_page_edge
            } else {
                0
            };
        let statics_bytes = if sizes.size_of_statics == 0 {
            0
        } else {
            round_up(sizes.size_of_statics as i64, 64 * KB)
        };
        let statics_start = -(bytes_for_prefix_and_poll + statics_bytes);
        let statics_end = -bytes_for_prefix_and_poll;

        Self {
            is_hardened,
            largest_page_size,
            runtime_table_offset,
            prefix_builtin_cells: -24,
            prefix_structure_id_base: -16,
            prefix_empty_string: -8,
            image_names_of_sites_by_distance: image_offset + 48,
            runtime_global_bindings: runtime_offset + 32,
            runtime_wide_string_cells: runtime_offset + 72,
            runtime_key_cells: runtime_offset + 80,
            runtime_wide_key_cells: runtime_offset + 88,
            string_cells_start,
            string_cells_end,
            builtin_cells_start,
            builtin_values_start,
            global_bindings_start,
            global_bindings_end,
            method_table_start,
            method_table_end,
            site_caches_start,
            site_caches_end,
            site_answer_indices_start,
            site_answer_indices_end,
            statics_start,
            statics_end,
            instance_parts,
            image_offset,
            builtin_bindings_offset,
            builtins_offset,
        }
    }
}

/// Resolves constant-pool loads, `JSValue` tagged immediates, and `x26` (`instanceGPR`) accesses.
pub struct ConstantResolver<'a> {
    image: &'a AotImage<'a>,
    layout: InstanceLayoutInfo,
    engine_stamp: Option<u64>,
    host_builtin_stamp_matches: bool,
    key_cell_identifiers: &'a [u8],
    builtin_cells: &'a [u8],
    global_binding_identifiers: &'a [u8],
    constant_pool: &'a [u8],
    constants_offset: u32,
    constants_end: u32,
}

impl<'a> ConstantResolver<'a> {
    /// Creates a new constant and `x26` resolver for `image`.
    pub fn new(image: &'a AotImage<'a>, runtime_desc: Option<&RuntimeDescription>) -> Self {
        let header = image.header();
        let pt = image.program_tables();
        let sizes = pt.header().instance_sizes;
        let layout = InstanceLayoutInfo::new(sizes, runtime_desc);
        let engine_stamp = runtime_desc.and_then(|r| r.engine.as_ref()).and_then(|e| {
            let lo = *e.facts.get(8)? as u64;
            let hi = *e.facts.get(9)? as u64;
            Some(lo | (hi << 32))
        });
        let host_builtin_stamp_matches = runtime_desc
            .and_then(|r| r.builtin_table.as_ref())
            .is_none_or(|tb| {
                tb.hash_of_builtin_tokens == host_builtins::PINNED_BUILTIN_TOKENS_HASH
                    && tb.hash_of_table == host_builtins::PINNED_BUILTIN_TABLE_HASH
                    && tb.hash_of_host_bindings == host_builtins::PINNED_HOST_BINDINGS_HASH
            });
        let constants_offset = header.code.constants_offset;
        let constants_end = constants_offset.saturating_add(header.code.constants_size);
        Self {
            image,
            layout,
            engine_stamp,
            host_builtin_stamp_matches,
            key_cell_identifiers: pt.table_bytes(ProgramTableIndex::keyCellIdentifiers),
            builtin_cells: pt.table_bytes(ProgramTableIndex::builtinCells),
            global_binding_identifiers: pt.table_bytes(ProgramTableIndex::globalBindings),
            constant_pool: image.constant_pool(),
            constants_offset,
            constants_end,
        }
    }

    /// Returns the computed `InstanceLayoutInfo`.
    pub fn layout(&self) -> &InstanceLayoutInfo {
        &self.layout
    }

    /// Reads an 8-byte literal from the code section or constant pool at `code_offset`.
    pub fn read_literal_u64(&self, code_offset: u32) -> Option<u64> {
        let code = self.image.code_bytes();
        read_u64_le(code, code_offset as usize)
    }

    /// Reads a 4-byte literal from the code section or constant pool at `code_offset`.
    pub fn read_literal_u32(&self, code_offset: u32) -> Option<u32> {
        let code = self.image.code_bytes();
        read_u32_le(code, code_offset as usize)
    }

    /// Returns true if `code_offset` lies inside `[constants_offset .. constants_offset + constants_size)`.
    pub fn is_in_constant_pool(&self, code_offset: u32) -> bool {
        let _ = &self.constant_pool;
        code_offset >= self.constants_offset && code_offset < self.constants_end
    }

    /// Formats a literal load (`LDR xD, target` / `LDR dD, target` / `LDR wD, target`).
    pub fn describe_literal_load(
        &self,
        code_offset: u32,
        is_simd: bool,
        width_bits: u8,
    ) -> Option<String> {
        if is_simd {
            if width_bits == 64 {
                let bits = self.read_literal_u64(code_offset)?;
                let val = f64::from_bits(bits);
                return Some(format!("const f64 = {val} ({bits:#018x})"));
            }
            if width_bits == 32 {
                let bits = self.read_literal_u32(code_offset)?;
                let val = f32::from_bits(bits);
                return Some(format!("const f32 = {val} ({bits:#010x})"));
            }
        }
        if width_bits == 64 {
            let val = self.read_literal_u64(code_offset)?;
            if let Some(jsv) = decode_jsvalue(val) {
                return Some(format!("const {jsv} ({val:#018x})"));
            }
            return Some(format!("const u64 = {val:#x}"));
        }
        if width_bits == 32 {
            let val = self.read_literal_u32(code_offset)?;
            return Some(format!("const u32 = {val:#x}"));
        }
        None
    }

    /// Resolves a memory access or effective address relative to `x26` (`instanceGPR`).
    pub fn describe_instance_offset(
        &self,
        offset: i64,
        text: &ImageTextResolver<'_>,
    ) -> Option<String> {
        let l = &self.layout;
        if offset == l.runtime_table_offset {
            return Some("instance.runtimeTable".to_string());
        }
        if offset == 8 {
            return Some("instance.shapeSets".to_string());
        }
        if offset == 16 {
            return Some("instance.vm".to_string());
        }
        if offset == 80 {
            return Some("instance.closureCells".to_string());
        }
        if offset == 88 {
            return Some("instance.singleCharacterStrings".to_string());
        }
        if offset == 96 {
            return Some("instance.numberTag".to_string());
        }
        if offset == 104 {
            return Some("instance.notCellMask".to_string());
        }
        if offset == 112 {
            return Some("instance.globalObject".to_string());
        }
        if offset == 120 {
            return Some("instance.cellCageBase".to_string());
        }
        if offset == l.prefix_builtin_cells {
            return Some("instance.prefix.builtinCells".to_string());
        }
        if offset == l.prefix_structure_id_base {
            return Some("instance.prefix.structureIDBase".to_string());
        }
        if offset == l.prefix_empty_string {
            return Some("instance.prefix.emptyString".to_string());
        }
        if offset == l.image_names_of_sites_by_distance {
            return Some("instance.image.namesOfSitesByDistance".to_string());
        }
        if offset == l.image_offset + 80 {
            return Some("instance.image.fieldTableEntries".to_string());
        }
        if offset == l.image_offset + 88 {
            return Some("instance.image.fieldRecordIndices".to_string());
        }
        if offset == l.image_offset + 96 {
            return Some("instance.image.classAccessors".to_string());
        }
        if offset == l.runtime_global_bindings {
            return Some("instance.runtime.globalBindings".to_string());
        }
        if offset == l.runtime_key_cells {
            return Some("instance.runtime.keyCells".to_string());
        }
        if offset == l.runtime_wide_key_cells {
            return Some("instance.runtime.wideKeyCells".to_string());
        }
        if offset == l.runtime_wide_string_cells {
            return Some("instance.runtime.wideStringCells".to_string());
        }
        if offset == l.builtin_bindings_offset {
            return Some("instance.builtinBindings.directFunctions".to_string());
        }
        if offset == l.builtin_bindings_offset - 8 {
            return Some("instance.builtins.hostValues".to_string());
        }

        // Inline stringCells: 4 bytes per cell.
        if offset >= l.string_cells_start && offset < l.string_cells_end {
            let idx = ((offset - l.string_cells_start) / 4) as u32;
            if let Some(s) = text.resolve_string_constant(idx) {
                return Some(format!("stringCell[{idx}] = {:?}", truncate_str(&s, 48)));
            }
            return Some(format!("stringCell[{idx}]"));
        }

        // Inline builtinCells: 8 bytes per entry.
        let builtin_end = l.builtin_values_start;
        if offset >= l.builtin_cells_start && offset < builtin_end {
            let idx = ((offset - l.builtin_cells_start) / 8) as usize;
            if let Some(word) = read_u32_le(self.builtin_cells, idx * 4) {
                let id = word & 0x00ff_ffff;
                if let Some(name) = self.resolve_merged_builtin(id) {
                    return Some(format!("builtinCell[{idx}] = {name}"));
                }
                return Some(format!("builtinCell[{idx}] (host_builtin#{id})"));
            }
            return Some(format!("builtinCell[{idx}]"));
        }

        // BuiltinValues: 8 bytes per entry.
        if offset >= l.builtin_values_start && offset < l.string_cells_start {
            let idx = ((offset - l.builtin_values_start) / 8) as usize;
            return Some(format!("builtinValue[{idx}]"));
        }

        // GlobalBindings: 24 bytes per entry.
        if offset >= l.global_bindings_start && offset < l.global_bindings_end {
            let rel = offset - l.global_bindings_start;
            let idx = (rel / 24) as usize;
            let field = match rel % 24 {
                0..8 => "constant",
                8..12 => "structureID",
                12..16 => "epoch",
                _ => "location",
            };
            if let Some(ident) = read_u32_le(self.global_binding_identifiers, idx * 4)
                && let Some(name) = text.resolve_identifier(ident)
            {
                return Some(format!("global[{idx} `{name}`].{field}"));
            }
            return Some(format!("global[{idx}].{field}"));
        }

        // MethodTable.
        if offset >= l.method_table_start && offset < l.method_table_end {
            let rel = offset - l.method_table_start;
            return Some(format!("methodTable+{rel:#x}"));
        }

        // SiteCaches: 16 bytes per site cache.
        if offset >= l.site_caches_start && offset < l.site_caches_end {
            let site_idx = ((offset - l.site_caches_start) / 16) as u32;
            if let Some(prop) = text.resolve_site_name(site_idx) {
                return Some(format!("siteCache[{site_idx}] `.{prop}`"));
            }
            return Some(format!("siteCache[{site_idx}]"));
        }

        // IndicesOfSiteAnswers: 2 bytes per site cache.
        if offset >= l.site_answer_indices_start && offset < l.site_answer_indices_end {
            let site_idx = ((offset - l.site_answer_indices_start) / 2) as u32;
            if let Some(prop) = text.resolve_site_name(site_idx) {
                return Some(format!("siteAnswer[{site_idx}] `.{prop}`"));
            }
            return Some(format!("siteAnswer[{site_idx}]"));
        }

        // Statics below Instance.
        if l.statics_start < l.statics_end && offset >= l.statics_start && offset < l.statics_end {
            let rel = offset - l.statics_start;
            return Some(format!("static+{rel:#x}"));
        }

        // Remaining `Instance` part offsets.
        for &(part_off, part_sz, part_name) in &l.instance_parts {
            if offset >= part_off && offset < part_off + part_sz {
                let rel = offset - part_off;
                if rel == 0 {
                    return Some(format!("instance.{part_name}"));
                }
                return Some(format!("instance.{part_name}+{rel:#x}"));
            }
        }

        None
    }

    /// Resolves a key-cell index (`offset / 4`) via `ProgramTableIndex::keyCellIdentifiers`.
    pub fn resolve_key_cell(&self, index: usize, text: &ImageTextResolver<'_>) -> Option<String> {
        let ident = read_u32_le(self.key_cell_identifiers, index * 4)?;
        text.resolve_identifier(ident)
    }

    /// Resolves a builtin index via `runtime_entries::builtin_name`.
    pub fn resolve_builtin(&self, id: u32) -> Option<&'static str> {
        runtime_entries::builtin_name(id, self.engine_stamp)
    }

    /// Returns whether the image `BUNAOTTB` hashes match the pinned format-5 host builtin table.
    pub fn host_builtin_stamp_matches(&self) -> bool {
        self.host_builtin_stamp_matches
    }

    /// Resolves a merged `BuiltinId` (`AOTBuiltinTableRealm.h`) when `BUNAOTTB` matches the pinned build.
    pub fn resolve_merged_builtin(&self, builtin_id: u32) -> Option<&'static str> {
        host_builtins::merged_builtin_name(builtin_id, self.host_builtin_stamp_matches)
    }

    /// Decodes a packed `BuiltinCellKey` word (`(kind << 24) | builtin_id`) into `(kind, builtin_id, name)`.
    pub fn resolve_encoded_builtin_key(&self, encoded: u32) -> (u8, u32, Option<&'static str>) {
        let kind = (encoded >> 24) as u8;
        let builtin_id = encoded & 0x00ff_ffff;
        let name = self.resolve_merged_builtin(builtin_id);
        (kind, builtin_id, name)
    }

    /// Resolves an index into `ProgramTableIndex::builtinCells` (used with `hostValues[cell_num]` and
    /// `builtinCells[cell_num]`) to `(kind, builtin_id, name)`.
    pub fn resolve_builtin_cell_number(
        &self,
        cell_num: u32,
    ) -> Option<(u8, u32, Option<&'static str>)> {
        let off = (cell_num as usize).checked_mul(4)?;
        let encoded = read_u32_le(self.builtin_cells, off)?;
        Some(self.resolve_encoded_builtin_key(encoded))
    }

    /// Converts an `Instance`-relative `IndicesOfSiteAnswers` distance (`offsetOfIndicesOfSiteAnswers + 2 * site`)
    /// or `SiteCaches` offset (`offsetOfSiteCaches + 16 * site`) passed in `x9` into `(site_index, property_name)`.
    pub fn resolve_site_distance(
        &self,
        raw_x9: i64,
        text: &ImageTextResolver<'_>,
    ) -> Option<(u32, String)> {
        let l = &self.layout;
        let site_idx = if raw_x9 >= l.site_answer_indices_start
            && raw_x9 < l.site_answer_indices_end
            && (raw_x9 - l.site_answer_indices_start) % 2 == 0
        {
            ((raw_x9 - l.site_answer_indices_start) / 2) as u32
        } else if raw_x9 >= l.site_caches_start && raw_x9 < l.site_caches_end {
            ((raw_x9 - l.site_caches_start) / 16) as u32
        } else if raw_x9 >= 0 {
            let num_sites = ((l.site_answer_indices_end - l.site_answer_indices_start) / 2).max(0);
            if raw_x9 < num_sites {
                raw_x9 as u32
            } else {
                return None;
            }
        } else {
            return None;
        };
        text.resolve_site_name(site_idx)
            .map(|name| (site_idx, name))
    }
}

/// Decodes a 64-bit NaN-boxed `JSValue` when it represents a known immediate/boxed number.
pub fn decode_jsvalue(val: u64) -> Option<String> {
    match val {
        JS_EMPTY => Some("JSValue::empty".to_string()),
        JS_NULL => Some("JSValue::null".to_string()),
        JS_FALSE => Some("JSValue::false".to_string()),
        JS_TRUE => Some("JSValue::true".to_string()),
        JS_UNDEFINED => Some("JSValue::undefined".to_string()),
        _ => {
            let top = val >> 48;
            if top == NAN_BOXING_INT32_TAG {
                let i = (val as u32) as i32;
                return Some(format!("JSValue::int32({i})"));
            }
            if (0x0002..=0xfffc).contains(&top) {
                let unboxed = f64::from_bits(val.wrapping_sub(DOUBLE_ENCODE_OFFSET));
                if unboxed.is_finite() {
                    return Some(format!("JSValue::f64({unboxed})"));
                }
            }
            None
        }
    }
}

fn round_up(value: i64, align: i64) -> i64 {
    if align <= 1 {
        return value;
    }
    let rem = value.rem_euclid(align);
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

#[cfg(test)]
#[path = "constants_tests.rs"]
mod constants_tests;
