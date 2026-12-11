//! Parser for Bun's `StandaloneModuleGraph` trailer, flags, module table, and `CompiledProgram`
//! record inside an executable payload.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable, pod_read_unaligned};
use serde::Serialize;

use crate::error::ImageError;

/// 16-byte trailer terminating a serialized `StandaloneModuleGraph` payload.
pub const STANDALONE_TRAILER: &[u8; 16] = b"\n---- Bun! ----\n";

/// Number of regions in a linked bytecode payload (`LINKED_BYTECODE_REGION_COUNT`).
const LINKED_BYTECODE_REGION_COUNT: usize = 6;

/// `(offset, length)` span into the serialized standalone graph payload.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct StringPointer {
    /// Byte offset from the start of the payload.
    pub offset: u32,
    /// Byte length of the slice.
    pub length: u32,
}

const _: () = assert!(size_of::<StringPointer>() == 8);

/// 32-byte `StandaloneModuleGraph::Offsets` footer immediately preceding [`STANDALONE_TRAILER`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GraphOffsets {
    /// Total byte count of the serialized graph (`usize` on 64-bit targets).
    pub byte_count: u64,
    /// Span of the `[CompiledModuleGraphFile]` module table.
    pub modules_ptr: StringPointer,
    /// Index of the entry-point module in `files`.
    pub entry_point_id: u32,
    /// Span of the NUL-terminated `compile_exec_argv` string.
    pub compile_exec_argv_ptr: StringPointer,
    /// Bitmask of `StandaloneModuleGraph::Flags`.
    pub flags: u32,
}

const _: () = assert!(size_of::<GraphOffsets>() == 32);

/// 52-byte `CompiledModuleGraphFile` entry inside `modules_ptr`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CompiledModuleGraphFile {
    /// Virtual path (`/$bunfs/...` or `B:/~BUN/...`).
    pub name: StringPointer,
    /// Source or asset contents.
    pub contents: StringPointer,
    /// Serialized sourcemap slice.
    pub sourcemap: StringPointer,
    /// Bytecode or linked payload offset.
    pub bytecode: StringPointer,
    /// Serialized module info slice.
    pub module_info: StringPointer,
    /// Original path used for bytecode cache matching.
    pub bytecode_origin_path: StringPointer,
    /// Text encoding (`0 = Binary`, `1 = Latin1`, `2 = Utf16`).
    pub encoding: u8,
    /// Bundler loader discriminant.
    pub loader: u8,
    /// Module format (`0 = None`, `1 = Esm`, `2 = Cjs`).
    pub module_format: u8,
    /// Execution side (`0 = Server`, `1 = Client`).
    pub side: u8,
}

const _: () = assert!(size_of::<CompiledModuleGraphFile>() == 52);

/// 16-byte `CompiledProgramRecord` written when `Flags::HAS_COMPILED_PROGRAM` is set.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CompiledProgramRecord {
    /// Span of the embedded `BUNAOT01` image relative to the start of the payload.
    pub image: StringPointer,
    /// Number of `CompiledEntryPointRecord`s immediately following this record.
    pub entry_point_count: u32,
    /// Program flags (`PRESERVES_SOURCE_PATHS`, `ALLOWS_CODE_FROM_DISK`, etc.).
    pub flags: u32,
}

const _: () = assert!(size_of::<CompiledProgramRecord>() == 16);

/// 16-byte `CompiledEntryPointRecord` inside a serialized `CompiledProgram`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CompiledEntryPointRecord {
    /// Index into the graph's module table.
    pub file_index: u32,
    /// Module ID assigned by the AOT engine.
    pub module_id: u32,
    /// Source path of the entry point.
    pub source_path: StringPointer,
}

const _: () = assert!(size_of::<CompiledEntryPointRecord>() == 16);

/// Bit definitions matching `StandaloneModuleGraph::Flags`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GraphFlags(pub u32);

impl GraphFlags {
    /// `DISABLE_DEFAULT_ENV_FILES` (`1 << 0`).
    pub const DISABLE_DEFAULT_ENV_FILES: u32 = 1 << 0;
    /// `DISABLE_AUTOLOAD_BUNFIG` (`1 << 1`).
    pub const DISABLE_AUTOLOAD_BUNFIG: u32 = 1 << 1;
    /// `DISABLE_AUTOLOAD_TSCONFIG` (`1 << 2`).
    pub const DISABLE_AUTOLOAD_TSCONFIG: u32 = 1 << 2;
    /// `DISABLE_AUTOLOAD_PACKAGE_JSON` (`1 << 3`).
    pub const DISABLE_AUTOLOAD_PACKAGE_JSON: u32 = 1 << 3;
    /// `SOURCE_TEXT_CONTIGUOUS` (`1 << 4`).
    pub const SOURCE_TEXT_CONTIGUOUS: u32 = 1 << 4;
    /// `HAS_SOURCE_HASHES` (`1 << 5`).
    pub const HAS_SOURCE_HASHES: u32 = 1 << 5;
    /// `HAS_BUILTIN_BYTECODE` (`1 << 6`).
    pub const HAS_BUILTIN_BYTECODE: u32 = 1 << 6;
    /// `HAS_BYTECODE_STRING_TABLE` (`1 << 7`).
    pub const HAS_BYTECODE_STRING_TABLE: u32 = 1 << 7;
    /// `HAS_STARTUP_MODULE_COUNT` (`1 << 8`).
    pub const HAS_STARTUP_MODULE_COUNT: u32 = 1 << 8;
    /// `HAS_MODULE_INFO_STRING_TABLE` (`1 << 9`).
    pub const HAS_MODULE_INFO_STRING_TABLE: u32 = 1 << 9;
    /// `CROSS_COMPILED_BYTECODE` (`1 << 10`).
    pub const CROSS_COMPILED_BYTECODE: u32 = 1 << 10;
    /// `HAS_PRELINKED_MODULE_GRAPH` (`1 << 11`).
    pub const HAS_PRELINKED_MODULE_GRAPH: u32 = 1 << 11;
    /// `HAS_RUNTIME_OPTIONS` (`1 << 12`).
    pub const HAS_RUNTIME_OPTIONS: u32 = 1 << 12;
    /// `HAS_LINKED_BYTECODE_PAYLOAD` (`1 << 13`).
    pub const HAS_LINKED_BYTECODE_PAYLOAD: u32 = 1 << 13;
    /// `HAS_COMPILED_PROGRAM` (`1 << 14`).
    pub const HAS_COMPILED_PROGRAM: u32 = 1 << 14;

    /// Returns human-readable flag names for every set bit.
    #[must_use]
    pub fn names(self) -> Vec<&'static str> {
        let table: &[(u32, &str)] = &[
            (Self::DISABLE_DEFAULT_ENV_FILES, "DISABLE_DEFAULT_ENV_FILES"),
            (Self::DISABLE_AUTOLOAD_BUNFIG, "DISABLE_AUTOLOAD_BUNFIG"),
            (Self::DISABLE_AUTOLOAD_TSCONFIG, "DISABLE_AUTOLOAD_TSCONFIG"),
            (
                Self::DISABLE_AUTOLOAD_PACKAGE_JSON,
                "DISABLE_AUTOLOAD_PACKAGE_JSON",
            ),
            (Self::SOURCE_TEXT_CONTIGUOUS, "SOURCE_TEXT_CONTIGUOUS"),
            (Self::HAS_SOURCE_HASHES, "HAS_SOURCE_HASHES"),
            (Self::HAS_BUILTIN_BYTECODE, "HAS_BUILTIN_BYTECODE"),
            (Self::HAS_BYTECODE_STRING_TABLE, "HAS_BYTECODE_STRING_TABLE"),
            (Self::HAS_STARTUP_MODULE_COUNT, "HAS_STARTUP_MODULE_COUNT"),
            (
                Self::HAS_MODULE_INFO_STRING_TABLE,
                "HAS_MODULE_INFO_STRING_TABLE",
            ),
            (Self::CROSS_COMPILED_BYTECODE, "CROSS_COMPILED_BYTECODE"),
            (
                Self::HAS_PRELINKED_MODULE_GRAPH,
                "HAS_PRELINKED_MODULE_GRAPH",
            ),
            (Self::HAS_RUNTIME_OPTIONS, "HAS_RUNTIME_OPTIONS"),
            (
                Self::HAS_LINKED_BYTECODE_PAYLOAD,
                "HAS_LINKED_BYTECODE_PAYLOAD",
            ),
            (Self::HAS_COMPILED_PROGRAM, "HAS_COMPILED_PROGRAM"),
        ];
        table
            .iter()
            .filter_map(|&(bit, name)| ((self.0 & bit) != 0).then_some(name))
            .collect()
    }
}

/// Decoded `CompiledEntryPoint` metadata from the standalone graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompiledEntryPointInfo {
    /// Index into the graph's module table.
    pub file_index: u32,
    /// Module ID in the AOT program tables.
    pub module_id: u32,
    /// Entry-point source path.
    pub source_path: String,
    /// Entry-point module path.
    pub module_path: String,
}

/// Decoded `CompiledProgramRecord` metadata from the standalone graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompiledProgramInfo {
    /// Span of the AOT image inside the standalone payload.
    pub image: StringPointer,
    /// Number of compiled entry points.
    pub entry_point_count: u32,
    /// Compiled program flags bitmask.
    pub flags: u32,
    /// Decoded compiled entry points.
    pub entry_points: Vec<CompiledEntryPointInfo>,
}

/// Summary of a parsed `StandaloneModuleGraph` payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StandaloneGraphInfo {
    /// Byte count recorded in the `Offsets` footer.
    pub byte_count: u64,
    /// Number of entries in the module table.
    pub module_count: usize,
    /// Entry-point module index.
    pub entry_point_id: u32,
    /// Raw `Flags` bitmask.
    pub flags: u32,
    /// Names of all set `Flags` bits.
    pub flag_names: Vec<&'static str>,
    /// Baked `compile_exec_argv` string.
    pub compile_exec_argv: String,
    /// Number of startup modules in the static import closure, if recorded.
    pub startup_module_count: Option<u32>,
    /// Optional `CompiledProgram` metadata and AOT image pointer.
    pub compiled_program: Option<CompiledProgramInfo>,
}

fn read_u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn slice_ptr(bytes: &[u8], ptr: StringPointer) -> Option<&[u8]> {
    if ptr.length == 0 {
        return Some(&[]);
    }
    let start = ptr.offset as usize;
    let end = start.checked_add(ptr.length as usize)?;
    bytes.get(start..end)
}

impl StandaloneGraphInfo {
    /// Parses the `Offsets` footer, optional graph records, `compile_exec_argv`, and
    /// `CompiledProgramRecord` from a standalone module graph payload slice.
    ///
    /// # Errors
    /// Returns [`ImageError::MissingSection`] if the payload lacks the `\n---- Bun! ----\n`
    /// trailer, or [`ImageError::CorruptedStandaloneGraph`] if offsets or optional records
    /// extend out of bounds.
    pub fn parse(payload: &[u8]) -> Result<Self, ImageError> {
        let footer_len = size_of::<GraphOffsets>() + STANDALONE_TRAILER.len();
        if payload.len() < footer_len {
            return Err(ImageError::CorruptedStandaloneGraph(
                "payload shorter than footer",
            ));
        }
        let footer_start = payload.len() - footer_len;
        let footer = &payload[footer_start..];
        if !footer.ends_with(STANDALONE_TRAILER) {
            return Err(ImageError::MissingSection("standalone graph trailer"));
        }
        let offsets: GraphOffsets = pod_read_unaligned(&footer[..size_of::<GraphOffsets>()]);

        let modules_bytes = slice_ptr(payload, offsets.modules_ptr).ok_or(
            ImageError::CorruptedStandaloneGraph("modules_ptr out of bounds"),
        )?;
        if !modules_bytes
            .len()
            .is_multiple_of(size_of::<CompiledModuleGraphFile>())
        {
            return Err(ImageError::CorruptedStandaloneGraph(
                "modules table size is not a multiple of 52 bytes",
            ));
        }
        let module_count = modules_bytes.len() / size_of::<CompiledModuleGraphFile>();

        let argv_bytes = slice_ptr(payload, offsets.compile_exec_argv_ptr).ok_or(
            ImageError::CorruptedStandaloneGraph("compile_exec_argv_ptr out of bounds"),
        )?;
        let compile_exec_argv = String::from_utf8_lossy(argv_bytes).into_owned();

        let mut record_at = (offsets.modules_ptr.offset as usize)
            .checked_add(offsets.modules_ptr.length as usize)
            .ok_or(ImageError::CorruptedStandaloneGraph("record_at overflow"))?;
        let flags = offsets.flags;

        if (flags & GraphFlags::HAS_SOURCE_HASHES) != 0 {
            record_at = record_at
                .checked_add(module_count.saturating_mul(size_of::<u32>()))
                .ok_or(ImageError::CorruptedStandaloneGraph(
                    "source hashes out of bounds",
                ))?;
        }
        if (flags & GraphFlags::HAS_BUILTIN_BYTECODE) != 0 {
            let count = read_u32_at(payload, record_at).ok_or(
                ImageError::CorruptedStandaloneGraph("builtin bytecode count truncated"),
            )? as usize;
            record_at = record_at
                .checked_add(size_of::<u32>() + count.saturating_mul(3 * size_of::<u32>()))
                .ok_or(ImageError::CorruptedStandaloneGraph(
                    "builtin bytecode table overflow",
                ))?;
        }
        if (flags & GraphFlags::HAS_BYTECODE_STRING_TABLE) != 0 {
            record_at = record_at.checked_add(2 * size_of::<u32>()).ok_or(
                ImageError::CorruptedStandaloneGraph("bytecode string table ptr overflow"),
            )?;
        }

        let mut startup_module_count = None;
        if (flags & GraphFlags::HAS_STARTUP_MODULE_COUNT) != 0
            && let Some(count) = read_u32_at(payload, record_at)
        {
            startup_module_count = Some(count);
            record_at += size_of::<u32>();
        }

        if (flags & GraphFlags::HAS_MODULE_INFO_STRING_TABLE) != 0
            && record_at.saturating_add(2 * size_of::<u32>()) <= payload.len()
        {
            record_at += 2 * size_of::<u32>();
        }

        if (flags & GraphFlags::HAS_PRELINKED_MODULE_GRAPH) != 0
            && record_at.saturating_add(3 * size_of::<u32>()) <= payload.len()
        {
            let count = read_u32_at(payload, record_at + 8).unwrap_or(0) as usize;
            let needed = 3 * size_of::<u32>() + count.saturating_mul(size_of::<u32>());
            if record_at.saturating_add(needed) <= payload.len() {
                record_at += needed;
            } else {
                record_at = payload.len();
            }
        }

        if (flags & GraphFlags::HAS_RUNTIME_OPTIONS) != 0
            && record_at.saturating_add(2 * size_of::<u32>()) <= payload.len()
        {
            record_at += 2 * size_of::<u32>();
        }

        if (flags & GraphFlags::HAS_LINKED_BYTECODE_PAYLOAD) != 0 {
            let linked_record_size = (2 + LINKED_BYTECODE_REGION_COUNT) * size_of::<u32>();
            if record_at.saturating_add(linked_record_size) <= payload.len() {
                record_at += linked_record_size;
            }
        }

        let compiled_program = if (flags & GraphFlags::HAS_COMPILED_PROGRAM) != 0 {
            Some(parse_compiled_program(payload, record_at, module_count)?)
        } else {
            None
        };

        Ok(Self {
            byte_count: offsets.byte_count,
            module_count,
            entry_point_id: offsets.entry_point_id,
            flags,
            flag_names: GraphFlags(flags).names(),
            compile_exec_argv,
            startup_module_count,
            compiled_program,
        })
    }
}

fn parse_compiled_program(
    payload: &[u8],
    record_at: usize,
    module_count: usize,
) -> Result<CompiledProgramInfo, ImageError> {
    let header_end = record_at
        .checked_add(size_of::<CompiledProgramRecord>())
        .ok_or(ImageError::CorruptedStandaloneGraph(
            "compiled program header overflow",
        ))?;
    let header_bytes =
        payload
            .get(record_at..header_end)
            .ok_or(ImageError::CorruptedStandaloneGraph(
                "compiled program header truncated",
            ))?;
    let header: CompiledProgramRecord = pod_read_unaligned(header_bytes);
    let entry_count = header.entry_point_count as usize;
    if entry_count > module_count {
        return Err(ImageError::CorruptedStandaloneGraph(
            "compiled entry point count exceeds module count",
        ));
    }
    if slice_ptr(payload, header.image).is_none() || header.image.length == 0 {
        return Err(ImageError::CorruptedStandaloneGraph(
            "compiled program image pointer out of bounds",
        ));
    }

    let entries_start = header_end;
    let entries_size = entry_count
        .checked_mul(size_of::<CompiledEntryPointRecord>())
        .ok_or(ImageError::CorruptedStandaloneGraph(
            "compiled entry points size overflow",
        ))?;
    let order_start =
        entries_start
            .checked_add(entries_size)
            .ok_or(ImageError::CorruptedStandaloneGraph(
                "order offset overflow",
            ))?;
    let order_size = entry_count
        .checked_mul(size_of::<u32>())
        .ok_or(ImageError::CorruptedStandaloneGraph("order size overflow"))?;
    let module_paths_start =
        order_start
            .checked_add(order_size)
            .ok_or(ImageError::CorruptedStandaloneGraph(
                "module paths offset overflow",
            ))?;
    let module_paths_size = entry_count.checked_mul(size_of::<StringPointer>()).ok_or(
        ImageError::CorruptedStandaloneGraph("module paths size overflow"),
    )?;
    let module_paths_end = module_paths_start.checked_add(module_paths_size).ok_or(
        ImageError::CorruptedStandaloneGraph("module paths end overflow"),
    )?;
    if module_paths_end > payload.len() {
        return Err(ImageError::CorruptedStandaloneGraph(
            "compiled entry point records exceed payload",
        ));
    }

    let entries_bytes = &payload[entries_start..order_start];
    let module_paths_bytes = &payload[module_paths_start..module_paths_end];
    let mut entry_points = Vec::with_capacity(entry_count);

    for (entry_chunk, path_chunk) in entries_bytes
        .as_chunks::<{ size_of::<CompiledEntryPointRecord>() }>()
        .0
        .iter()
        .zip(
            module_paths_bytes
                .as_chunks::<{ size_of::<StringPointer>() }>()
                .0,
        )
    {
        let entry: CompiledEntryPointRecord = pod_read_unaligned(entry_chunk);
        let mod_path_ptr: StringPointer = pod_read_unaligned(path_chunk);
        let source_path = slice_ptr(payload, entry.source_path).ok_or(
            ImageError::CorruptedStandaloneGraph("entry source path out of bounds"),
        )?;
        let module_path = slice_ptr(payload, mod_path_ptr).ok_or(
            ImageError::CorruptedStandaloneGraph("entry module path out of bounds"),
        )?;
        entry_points.push(CompiledEntryPointInfo {
            file_index: entry.file_index,
            module_id: entry.module_id,
            source_path: String::from_utf8_lossy(source_path).into_owned(),
            module_path: String::from_utf8_lossy(module_path).into_owned(),
        });
    }

    Ok(CompiledProgramInfo {
        image: header.image,
        entry_point_count: header.entry_point_count,
        flags: header.flags,
        entry_points,
    })
}

#[cfg(test)]
#[path = "standalone_tests.rs"]
mod tests;
