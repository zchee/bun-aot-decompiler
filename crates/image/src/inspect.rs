//! High-level zero-copy (`memmap2::Mmap`) inspection of compiled Bun executables and format-5
//! `BUNAOT01` images.

use std::fmt::Write as _;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Serialize;

use crate::carrier::{CarrierInfo, ExecutableFormat, TargetArchitecture};
use crate::error::ImageError;
use crate::format::{
    AotImage, ImageCodeRanges, ImageCounts, ImageForm, ImageHeapOptions, ImageNumberRanges,
    ImageSection, NUMBER_OF_IMAGE_SECTIONS, RecordedOptions, find_image_offsets,
};
use crate::program_tables::{InstanceSizes, NUMBER_OF_PROGRAM_TABLES, ProgramTableIndex};
use crate::runtime_desc::RuntimeDescription;
use crate::standalone::StandaloneGraphInfo;

/// Zero-copy memory-mapped Bun executable.
#[derive(Debug)]
pub struct MappedExecutable {
    mmap: Mmap,
}

impl MappedExecutable {
    /// Opens `path` read-only and maps it into virtual memory via `memmap2::Mmap`.
    ///
    /// # Errors
    /// Returns [`ImageError::Io`] if opening or mapping the file fails.
    pub fn open(path: &Path) -> Result<Self, ImageError> {
        let file = File::open(path)?;
        // SAFETY: The mapped backing file is treated as immutable read-only bytes for inspection.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self { mmap })
    }

    /// Borrowed zero-copy slice of the entire mapped file.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }
}

/// Summary of one of the 27 `ImageSection`s in a `BUNAOT01` header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SectionSummary {
    /// Section index (`0..27`).
    pub index: usize,
    /// Canonical section name.
    pub name: &'static str,
    /// Byte offset relative to the start of the `ImageHeader`.
    pub offset: u32,
    /// Byte length of the section.
    pub size: u32,
}

/// Summary of one of the 103 sub-tables inside `ProgramTables` (`CYPD`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProgramTableSummary {
    /// Sub-table index (`0..103`).
    pub index: usize,
    /// Canonical `ProgramTables` field name.
    pub name: &'static str,
    /// Offset relative to `ImageSection::ProgramTables`.
    pub offset: u32,
    /// Element count.
    pub count: u32,
    /// Byte size per element.
    pub element_size: usize,
    /// Total byte span (`count * element_size`).
    pub byte_size: usize,
}

/// Summary of `ProgramTables` (`CYPD`, 892-byte header + 103 ranges).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProgramTablesSummary {
    /// `0x44505943` (`"CYPD"`).
    pub magic: u32,
    /// Program-level flags.
    pub flags: u32,
    /// Instance sizes block.
    pub instance_sizes: InstanceSizes,
    /// Total shape count.
    pub number_of_shapes: u32,
    /// First environment shape index.
    pub first_environment_shape: u32,
    /// Number of layout indices.
    pub number_of_layout_indices: u32,
    /// Row count of the field table.
    pub number_of_field_table_rows: u32,
    /// Column count of the field table.
    pub number_of_field_table_columns: u32,
    /// Number of closure cells.
    pub number_of_closure_cells: u32,
    /// Bit shift applied to type numbers.
    pub shift_of_type_numbers: u32,
    /// Total number of `TableRange` descriptors (`103`).
    pub table_count: usize,
    /// Non-empty sub-tables in index order.
    pub non_empty_tables: Vec<ProgramTableSummary>,
    /// All 103 sub-table descriptors.
    pub tables: Vec<ProgramTableSummary>,
}

/// Summary of a validated format-5 `BUNAOT01` image.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ImageInspection {
    /// Byte offset of this `BUNAOT01` header inside the executable file.
    pub file_offset: u64,
    /// Total image byte size (`ImageHeader::size`).
    pub size: u64,
    /// Format version (`5`).
    pub format_version: u32,
    /// `Absolute` vs `PositionIndependent`.
    pub form: ImageForm,
    /// Hex-formatted 64-bit runtime stamp.
    pub stamp: String,
    /// Hex-formatted 16-byte executable identity.
    pub identity: String,
    /// Preferred virtual base address (`0` for PIC or unrelocated images).
    pub address: u64,
    /// Byte offset of the code segment from image start.
    pub code_offset: u64,
    /// Byte size of the code segment.
    pub code_size: u64,
    /// Byte size of the executable code portion.
    pub executable_size: u64,
    /// Recorded compile options (`16` bytes).
    pub options: RecordedOptions,
    /// Heap parameters (`16` bytes).
    pub heap: ImageHeapOptions,
    /// Function and RegExp counts.
    pub counts: ImageCounts,
    /// Sub-region layout within the code segment.
    pub code_ranges: ImageCodeRanges,
    /// Identifier, coded-text, string-word, and constant counts.
    pub numbers: ImageNumberRanges,
    /// Raw `ImageFlag` bitmask.
    pub flags: u32,
    /// All 27 `ImageSection` entries.
    pub sections: Vec<SectionSummary>,
    /// Decoded `FunctionStarts` count.
    pub function_starts_count: usize,
    /// Decoded `ImageFunctions` count.
    pub functions_count: usize,
    /// Decoded `ImageFrame` record count.
    pub frames_count: usize,
    /// `FrameMaps` word count (`uint32_t`).
    pub frame_maps_words: usize,
    /// `StubAddresses` entry count.
    pub stub_addresses_count: usize,
    /// `StubReturnSites` entry count.
    pub stub_return_sites_count: usize,
    /// Size in bytes of the `MethodTable` dispatch data.
    pub method_table_size: usize,
    /// Size in bytes of the code-segment constant pool.
    pub constant_pool_size: usize,
    /// Validated `ProgramTables` (`CYPD`) summary.
    pub program_tables: ProgramTablesSummary,
}

/// Complete inspection report returned by [`inspect_executable`] and [`inspect_bytes`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct InspectReport {
    /// Input path or synthetic label.
    pub path: String,
    /// Total file byte length.
    pub file_size: u64,
    /// Executable container format (`mach_o`, `elf`, or `pe`).
    pub format: ExecutableFormat,
    /// Target CPU architecture (`aarch64` or `x86_64`).
    pub architecture: TargetArchitecture,
    /// File offset of the standalone payload, if present.
    pub payload_file_offset: Option<u64>,
    /// Byte length of the standalone payload, if present.
    pub payload_size: Option<u64>,
    /// File offset of the runtime description section, if present.
    pub runtime_description_offset: Option<u64>,
    /// Byte length of the runtime description section, if present.
    pub runtime_description_size: Option<u64>,
    /// Parsed `BUNAOT*` runtime description, if present.
    pub runtime_description: Option<RuntimeDescription>,
    /// Parsed `StandaloneModuleGraph` trailer and compiled program metadata, if present.
    pub standalone_graph: Option<StandaloneGraphInfo>,
    /// All validated format-5 `BUNAOT01` images contained in the executable.
    pub images: Vec<ImageInspection>,
}

/// Opens `path` using zero-copy `memmap2::Mmap` and builds an [`InspectReport`].
///
/// # Errors
/// Returns [`ImageError`] if mapping fails or any container, standalone graph, runtime
/// description, or AOT image structure fails validation.
pub fn inspect_executable(path: &Path) -> Result<InspectReport, ImageError> {
    let mapped = MappedExecutable::open(path)?;
    inspect_bytes(&path.display().to_string(), mapped.bytes())
}

/// Inspects an already-mapped or in-memory executable byte slice without copying section data.
///
/// # Errors
/// Returns [`ImageError`] if the container, standalone graph, runtime description, or AOT image
/// fails validation.
pub fn inspect_bytes(label: &str, file_bytes: &[u8]) -> Result<InspectReport, ImageError> {
    let carrier = CarrierInfo::parse(file_bytes)?;
    let standalone_graph = carrier
        .payload
        .as_ref()
        .map(|payload| StandaloneGraphInfo::parse(payload.bytes))
        .transpose()?;

    let mut image_spans: Vec<(u64, &[u8])> = Vec::new();
    if let (Some(payload), Some(graph)) = (&carrier.payload, &standalone_graph)
        && let Some(prog) = &graph.compiled_program
    {
        let start = prog.image.offset as usize;
        let end = start
            .checked_add(prog.image.length as usize)
            .ok_or(ImageError::CorruptedStandaloneGraph("image span overflow"))?;
        let slice = payload
            .bytes
            .get(start..end)
            .ok_or(ImageError::CorruptedStandaloneGraph(
                "compiled program image extends outside payload",
            ))?;
        image_spans.push((payload.file_offset + u64::from(prog.image.offset), slice));
    }

    // Fallback: if the executable has no CompiledProgram pointer in its graph, still surface
    // any aligned BUNAOT01 images present in the binary.
    if image_spans.is_empty() {
        for off in find_image_offsets(file_bytes) {
            image_spans.push((off as u64, &file_bytes[off..]));
        }
    }

    let mut images = Vec::with_capacity(image_spans.len());
    for (file_offset, slice) in image_spans {
        let aot = AotImage::parse(slice)?;
        images.push(summarize_image(file_offset, &aot)?);
    }

    Ok(InspectReport {
        path: label.to_string(),
        file_size: file_bytes.len() as u64,
        format: carrier.format,
        architecture: carrier.architecture,
        payload_file_offset: carrier.payload.as_ref().map(|p| p.file_offset),
        payload_size: carrier.payload.as_ref().map(|p| p.bytes.len() as u64),
        runtime_description_offset: carrier
            .runtime_description_section
            .as_ref()
            .map(|s| s.file_offset),
        runtime_description_size: carrier
            .runtime_description_section
            .as_ref()
            .map(|s| s.bytes.len() as u64),
        runtime_description: carrier.runtime_description,
        standalone_graph,
        images,
    })
}

fn summarize_image(file_offset: u64, image: &AotImage<'_>) -> Result<ImageInspection, ImageError> {
    let header = image.header();
    let sections = ImageSection::ALL
        .iter()
        .enumerate()
        .map(|(index, &sec)| {
            let range = header.sections[index];
            SectionSummary {
                index,
                name: sec.name(),
                offset: range.offset,
                size: range.size,
            }
        })
        .collect();
    debug_assert_eq!(NUMBER_OF_IMAGE_SECTIONS, ImageSection::ALL.len());

    let function_starts = image.decode_function_starts()?;
    let functions = image.image_functions()?;
    let frames = image.frames();
    let frame_maps_words = image.section_bytes(ImageSection::FrameMaps).len() / size_of::<u32>();
    let stub_addresses = image.stub_addresses();
    let stub_return_sites = image.stub_return_sites();
    let method_table_size = image.method_table_bytes().len();
    let constant_pool_size = image.constant_pool().len();

    let pt = image.program_tables();
    let pt_header = pt.header();
    let mut tables = Vec::with_capacity(NUMBER_OF_PROGRAM_TABLES);
    let mut non_empty_tables = Vec::new();
    for (index, &(variant, name, element_size)) in ProgramTableIndex::ALL.iter().enumerate() {
        let range = pt.table_range(variant);
        let entry = ProgramTableSummary {
            index,
            name,
            offset: range.offset,
            count: range.count,
            element_size,
            byte_size: (range.count as usize) * element_size,
        };
        if range.count != 0 {
            non_empty_tables.push(entry.clone());
        }
        tables.push(entry);
    }

    let mut identity_hex = String::with_capacity(32);
    for b in header.identity {
        let _ = write!(identity_hex, "{b:02x}");
    }

    Ok(ImageInspection {
        file_offset,
        size: header.size,
        format_version: header.format_version,
        form: image.form(),
        stamp: format!("0x{:016x}", header.stamp),
        identity: identity_hex,
        address: header.address,
        code_offset: header.code_offset,
        code_size: header.code_size,
        executable_size: header.executable_size,
        options: header.options,
        heap: header.heap,
        counts: header.counts,
        code_ranges: header.code,
        numbers: header.numbers,
        flags: header.flags,
        sections,
        function_starts_count: function_starts.len(),
        functions_count: functions.count(),
        frames_count: frames.len(),
        frame_maps_words,
        stub_addresses_count: stub_addresses.len(),
        stub_return_sites_count: stub_return_sites.len(),
        method_table_size,
        constant_pool_size,
        program_tables: ProgramTablesSummary {
            magic: pt_header.magic,
            flags: pt_header.flags,
            instance_sizes: pt_header.instance_sizes,
            number_of_shapes: pt_header.number_of_shapes,
            first_environment_shape: pt_header.first_environment_shape,
            number_of_layout_indices: pt_header.number_of_layout_indices,
            number_of_field_table_rows: pt_header.number_of_field_table_rows,
            number_of_field_table_columns: pt_header.number_of_field_table_columns,
            number_of_closure_cells: pt_header.number_of_closure_cells,
            shift_of_type_numbers: pt_header.shift_of_type_numbers,
            table_count: tables.len(),
            non_empty_tables,
            tables,
        },
    })
}

#[cfg(test)]
#[path = "inspect_tests.rs"]
mod tests;
