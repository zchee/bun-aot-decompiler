//! Format-5 `ProgramTables` (`CYPD`, 892 bytes) and bounds checking for all 103 sub-tables.

use std::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable, pod_read_unaligned};
use serde::Serialize;

use crate::error::ImageError;

/// Expected little-endian magic (`"CYPD"`, `0x44505943`).
pub const PROGRAM_TABLES_MAGIC: u32 = 0x4450_5943;

/// Total number of sub-tables indexed by `ProgramTables::ranges`.
pub const NUMBER_OF_PROGRAM_TABLES: usize = 103;

/// 8-byte `JSC::AOT::TableRange`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct TableRange {
    /// Byte offset relative to the start of `ImageSection::ProgramTables`.
    pub offset: u32,
    /// Number of elements in the table.
    pub count: u32,
}

const _: () = assert!(size_of::<TableRange>() == 8);

/// 20-byte `JSC::AOT::InstanceSizes`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct InstanceSizes {
    /// Byte size of the statics region.
    pub size_of_statics: u32,
    /// Number of runtime string cells.
    pub number_of_string_cells: u32,
    /// Number of global binding entries.
    pub number_of_global_bindings: u32,
    /// Number of inline site caches.
    pub number_of_site_caches: u32,
    /// Byte size of the method dispatch table.
    pub size_of_method_table: u32,
}

const _: () = assert!(size_of::<InstanceSizes>() == 20);

/// 12-byte `JSC::AOT::ClosureFunctionRangeData`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ClosureFunctionRangeData {
    /// First closure function ID.
    pub first: u32,
    /// Exclusive end closure function ID.
    pub end: u32,
    /// Count of leading omitted closure words.
    pub omitted_word_count: u32,
}

const _: () = assert!(size_of::<ClosureFunctionRangeData>() == 12);

/// 892-byte `JSC::AOT::ProgramTables` header (`AOTProgramTables.h:174-193`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProgramTablesHeader {
    /// Magic (`0x44505943`, `"CYPD"`).
    pub magic: u32,
    /// Program-level flags (`mayRunInMultipleInstances`, etc.).
    pub flags: u32,
    /// Instance layout sizes (`20` bytes).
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
    /// Bit shift for type numbers.
    pub shift_of_type_numbers: u32,
    /// Closure function ID range (`12` bytes).
    pub closure_functions: ClosureFunctionRangeData,
    /// Ranges for all 103 program sub-tables (`103 * 8 = 824` bytes).
    pub ranges: [TableRange; NUMBER_OF_PROGRAM_TABLES],
}

// SAFETY: `ProgramTablesHeader` is `#[repr(C)]` containing solely `u32`-aligned `Pod` fields
// summing to `892` bytes (`68 + 103 * 8`) with zero padding bytes.
unsafe impl Zeroable for ProgramTablesHeader {}
// SAFETY: All bit patterns are valid for every scalar/array field and no padding exists.
unsafe impl Pod for ProgramTablesHeader {}

const _: () = assert!(size_of::<ProgramTablesHeader>() == 892);
const _: () = assert!(
    offset_of!(ProgramTablesHeader, instance_sizes)
        + offset_of!(InstanceSizes, size_of_method_table)
        == 24
);
const _: () = assert!(offset_of!(ProgramTablesHeader, first_environment_shape) == 32);
const _: () = assert!(offset_of!(ProgramTablesHeader, closure_functions) == 56);
const _: () = assert!(offset_of!(ProgramTablesHeader, ranges) == 68);

/// 16-byte `JSC::AOT::FunctionSources` descriptor (`AOTFunctionData.h:205-211`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct FunctionSources {
    /// Number of `FunctionSourceEntry` records.
    pub number_of_entries: u32,
    /// Offset of `FunctionSourceEntry` array inside `ProgramTables`.
    pub entries_offset: u32,
    /// Offset of UTF-8 source buffer inside `ProgramTables`.
    pub source_offset: u32,
    /// Byte size of UTF-8 source buffer.
    pub source_size: u32,
}

const _: () = assert!(size_of::<FunctionSources>() == 16);

/// 11-byte packed `JSC::AOT::FunctionSourceEntry` (`AOTFunctionData.h:213-218`).
#[repr(C, packed)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct FunctionSourceEntry {
    /// 24-bit little-endian function ID (`Number24`).
    pub function: [u8; 3],
    /// 32-bit little-endian start offset (`Number32`).
    pub start: [u8; 4],
    /// 32-bit little-endian end offset (`Number32`).
    pub end: [u8; 4],
}

const _: () = assert!(size_of::<FunctionSourceEntry>() == 11);

impl FunctionSourceEntry {
    /// Decodes the 24-bit `function` index.
    #[must_use]
    pub const fn function_id(&self) -> u32 {
        (self.function[0] as u32)
            | ((self.function[1] as u32) << 8)
            | ((self.function[2] as u32) << 16)
    }

    /// Decodes the 32-bit `start` offset.
    #[must_use]
    pub const fn start_offset(&self) -> u32 {
        u32::from_le_bytes(self.start)
    }

    /// Decodes the 32-bit `end` offset.
    #[must_use]
    pub const fn end_offset(&self) -> u32 {
        u32::from_le_bytes(self.end)
    }
}

/// 16-byte `JSC::AOT::QuotedSourceGroupData` (`AOTFunctionData.h:220-226`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct QuotedSourceGroupData {
    /// Module ID.
    pub module: u32,
    /// Initial 1-based source line.
    pub line: u32,
    /// Initial source column.
    pub column: u32,
    /// Starting byte offset into `quotedSourceRows`.
    pub offset_of_rows: u32,
}

const _: () = assert!(size_of::<QuotedSourceGroupData>() == 16);

/// Decoded `QuotedSourceRow` from `AOTSchemaPackedRecords.h:246-285`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct QuotedSourceRow {
    /// Whether this entry lies on the same line as the previous entry.
    pub is_on_same_line: bool,
    /// Column increment when `is_on_same_line` is true.
    pub column_change: u32,
    /// Line increment when `is_on_same_line` is false.
    pub line_change: u32,
    /// New column when `is_on_same_line` is false.
    pub column: u32,
    /// Signed delta applied to the byte start offset in `quotedSourceText`.
    pub start_change: i64,
    /// Byte length of the quoted snippet.
    pub length: u32,
}

impl QuotedSourceRow {
    /// Reads one packed `QuotedSourceRow` from `bytes`, advancing `cursor`.
    ///
    /// # Errors
    /// Returns [`ImageError::CorruptedStoredStrings`] if a varint is truncated or overflows 64 bits.
    pub fn read(bytes: &[u8], cursor: &mut usize) -> Result<Self, ImageError> {
        let word = read_varint(bytes, cursor)?;
        let is_on_same_line = (word & 1) != 0;
        let mut column_change = 0u32;
        let mut line_change = 0u32;
        let mut column = 0u32;
        if is_on_same_line {
            column_change = (word >> 1) as u32;
        } else {
            line_change = (word >> 1) as u32;
            column = read_varint(bytes, cursor)? as u32;
        }
        let start_change = zigzag_decode(read_varint(bytes, cursor)?);
        let length = read_varint(bytes, cursor)? as u32;
        Ok(Self {
            is_on_same_line,
            column_change,
            line_change,
            column,
            start_change,
            length,
        })
    }
}

fn read_varint(bytes: &[u8], cursor: &mut usize) -> Result<u64, ImageError> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes
            .get(*cursor)
            .ok_or(ImageError::CorruptedStoredStrings("truncated varint"))?;
        *cursor += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Ok(value);
        }
    }
    Err(ImageError::CorruptedStoredStrings(
        "varint exceeded 10 bytes",
    ))
}

#[inline]
const fn zigzag_decode(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

/// All 103 indices in `JSC::AOT::ProgramTableIndex` (`AOTProgramTables.h:125-164, 418-436, 563-584, 654-691`).
#[allow(non_camel_case_types)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub enum ProgramTableIndex {
    types = 0,
    typeSites = 1,
    layouts = 2,
    classes = 3,
    layoutSets = 4,
    allocationRows = 5,
    allocationForms = 6,
    constructedAllocations = 7,
    shapeSetBits = 8,
    propertyRuns = 9,
    fieldTable = 10,
    fieldRecordIndices = 11,
    classMemberRows = 12,
    classAccessors = 13,
    methodTableDependents = 14,
    classGuardCounts = 15,
    namesOfClassGuards = 16,
    classesBelowWithGuardsOfNames = 17,
    assignedMembers = 18,
    closurePropertyNames = 19,
    addedPrototypeNames = 20,
    fieldGetters = 21,
    returnedCaptures = 22,
    keyedLookups = 23,
    parsedRecordNames = 24,
    parsedRecordStarts = 25,
    parsedRecordShapes = 26,
    functionNames = 27,
    functionNameGroups = 28,
    functionRecordNumbers = 29,
    functionRecords = 30,
    unsharedFunctionRecords = 31,
    sourceFunctions = 32,
    implementedBuiltins = 33,
    closureFactNumbers = 34,
    closureFacts = 35,
    functionsWithLargeCounts = 36,
    closureCells = 37,
    namedCaptures = 38,
    functionSources = 39,
    quotedSourceGroups = 40,
    quotedSourceRows = 41,
    quotedSourceText = 42,
    constructors = 43,
    constructEntrypoints = 44,
    staticsLayout = 45,
    staticsRuns = 46,
    staticsRoots = 47,
    staticsNarrowRoots = 48,
    staticsClearedEachCollection = 49,
    variablesWithViewMirror = 50,
    functionVariables = 51,
    namedVariables = 52,
    identifiersByHash = 53,
    identifiersOfEngineSymbols = 54,
    keyCellIdentifiers = 55,
    bigIntConstants = 56,
    data = 57,
    requests = 58,
    builtinCells = 59,
    eagerBuiltinCells = 60,
    constantAndUnlockedBuiltinMembers = 61,
    namesTakenForAbsent = 62,
    lockedAbsentNames = 63,
    globalBindings = 64,
    entryPoints = 65,
    modules = 66,
    moduleDirectories = 67,
    moduleDisplayPaths = 68,
    moduleRequests = 69,
    linkRequests = 70,
    evaluationRequests = 71,
    groupsLoadedWithGroups = 72,
    entryPointLinkPlan = 73,
    moduleExports = 74,
    indirectExports = 75,
    syntheticExports = 76,
    requiredNames = 77,
    exportStatements = 78,
    ambiguousExports = 79,
    sourceStamps = 80,
    moduleFailures = 81,
    namesOfStatements = 82,
    starsAsWritten = 83,
    writersOfExports = 84,
    modulesByPath = 85,
    modulesByHashOfPath = 86,
    firstModulesByHashOfPath = 87,
    directoriesOfModulesByPath = 88,
    modulesOfUncompiledCode = 89,
    modulesRejectingUncompiledCode = 90,
    modulesWithReadOnlyBuiltins = 91,
    importedModuleAliases = 92,
    modulesThatDependOnMoreThanSource = 93,
    asyncFunctionsWithoutAwait = 94,
    functionsImportingOwnOriginal = 95,
    requestedOriginals = 96,
    importsOfHeldFiles = 97,
    compiledRuntimeModules = 98,
    stateOfLibraryModules = 99,
    compiledRuntimeFunctions = 100,
    moduleStarts = 101,
    moduleStartSteps = 102,
}

impl ProgramTableIndex {
    /// All 103 table descriptors in exact `ProgramTableIndex` order: `(variant, name, element_size)`.
    pub const ALL: [(Self, &'static str, usize); NUMBER_OF_PROGRAM_TABLES] = [
        (Self::types, "types", 4),
        (Self::typeSites, "typeSites", 16),
        (Self::layouts, "layouts", 4),
        (Self::classes, "classes", 4),
        (Self::layoutSets, "layoutSets", 16),
        (Self::allocationRows, "allocationRows", 6),
        (Self::allocationForms, "allocationForms", 10),
        (Self::constructedAllocations, "constructedAllocations", 6),
        (Self::shapeSetBits, "shapeSetBits", 8),
        (Self::propertyRuns, "propertyRuns", 4),
        (Self::fieldTable, "fieldTable", 4),
        (Self::fieldRecordIndices, "fieldRecordIndices", 2),
        (Self::classMemberRows, "classMemberRows", 4),
        (Self::classAccessors, "classAccessors", 8),
        (Self::methodTableDependents, "methodTableDependents", 12),
        (Self::classGuardCounts, "classGuardCounts", 8),
        (Self::namesOfClassGuards, "namesOfClassGuards", 4),
        (
            Self::classesBelowWithGuardsOfNames,
            "classesBelowWithGuardsOfNames",
            8,
        ),
        (Self::assignedMembers, "assignedMembers", 28),
        (Self::closurePropertyNames, "closurePropertyNames", 8),
        (Self::addedPrototypeNames, "addedPrototypeNames", 8),
        (Self::fieldGetters, "fieldGetters", 12),
        (Self::returnedCaptures, "returnedCaptures", 8),
        (Self::keyedLookups, "keyedLookups", 8),
        (Self::parsedRecordNames, "parsedRecordNames", 4),
        (Self::parsedRecordStarts, "parsedRecordStarts", 4),
        (Self::parsedRecordShapes, "parsedRecordShapes", 3),
        (Self::functionNames, "functionNames", 3),
        (Self::functionNameGroups, "functionNameGroups", 4),
        (Self::functionRecordNumbers, "functionRecordNumbers", 1),
        (Self::functionRecords, "functionRecords", 4),
        (Self::unsharedFunctionRecords, "unsharedFunctionRecords", 8),
        (Self::sourceFunctions, "sourceFunctions", 4),
        (Self::implementedBuiltins, "implementedBuiltins", 8),
        (Self::closureFactNumbers, "closureFactNumbers", 2),
        (Self::closureFacts, "closureFacts", 4),
        (
            Self::functionsWithLargeCounts,
            "functionsWithLargeCounts",
            7,
        ),
        (Self::closureCells, "closureCells", 4),
        (Self::namedCaptures, "namedCaptures", 1),
        (Self::functionSources, "functionSources", 16),
        (Self::quotedSourceGroups, "quotedSourceGroups", 16),
        (Self::quotedSourceRows, "quotedSourceRows", 1),
        (Self::quotedSourceText, "quotedSourceText", 1),
        (Self::constructors, "constructors", 8),
        (Self::constructEntrypoints, "constructEntrypoints", 8),
        (Self::staticsLayout, "staticsLayout", 4),
        (Self::staticsRuns, "staticsRuns", 16),
        (Self::staticsRoots, "staticsRoots", 8),
        (Self::staticsNarrowRoots, "staticsNarrowRoots", 8),
        (
            Self::staticsClearedEachCollection,
            "staticsClearedEachCollection",
            8,
        ),
        (Self::variablesWithViewMirror, "variablesWithViewMirror", 8),
        (Self::functionVariables, "functionVariables", 8),
        (Self::namedVariables, "namedVariables", 1),
        (Self::identifiersByHash, "identifiersByHash", 4),
        (
            Self::identifiersOfEngineSymbols,
            "identifiersOfEngineSymbols",
            4,
        ),
        (Self::keyCellIdentifiers, "keyCellIdentifiers", 4),
        (Self::bigIntConstants, "bigIntConstants", 4),
        (Self::data, "data", 8),
        (Self::requests, "requests", 4),
        (Self::builtinCells, "builtinCells", 4),
        (Self::eagerBuiltinCells, "eagerBuiltinCells", 4),
        (
            Self::constantAndUnlockedBuiltinMembers,
            "constantAndUnlockedBuiltinMembers",
            4,
        ),
        (Self::namesTakenForAbsent, "namesTakenForAbsent", 4),
        (Self::lockedAbsentNames, "lockedAbsentNames", 8),
        (Self::globalBindings, "globalBindings", 4),
        (Self::entryPoints, "entryPoints", 4),
        (Self::modules, "modules", 40),
        (Self::moduleDirectories, "moduleDirectories", 6),
        (Self::moduleDisplayPaths, "moduleDisplayPaths", 6),
        (Self::moduleRequests, "moduleRequests", 3),
        (Self::linkRequests, "linkRequests", 2),
        (Self::evaluationRequests, "evaluationRequests", 2),
        (Self::groupsLoadedWithGroups, "groupsLoadedWithGroups", 2),
        (Self::entryPointLinkPlan, "entryPointLinkPlan", 4),
        (Self::moduleExports, "moduleExports", 8),
        (Self::indirectExports, "indirectExports", 8),
        (Self::syntheticExports, "syntheticExports", 8),
        (Self::requiredNames, "requiredNames", 8),
        (Self::exportStatements, "exportStatements", 12),
        (Self::ambiguousExports, "ambiguousExports", 8),
        (Self::sourceStamps, "sourceStamps", 12),
        (Self::moduleFailures, "moduleFailures", 12),
        (Self::namesOfStatements, "namesOfStatements", 8),
        (Self::starsAsWritten, "starsAsWritten", 12),
        (Self::writersOfExports, "writersOfExports", 12),
        (Self::modulesByPath, "modulesByPath", 2),
        (Self::modulesByHashOfPath, "modulesByHashOfPath", 4),
        (
            Self::firstModulesByHashOfPath,
            "firstModulesByHashOfPath",
            2,
        ),
        (
            Self::directoriesOfModulesByPath,
            "directoriesOfModulesByPath",
            4,
        ),
        (Self::modulesOfUncompiledCode, "modulesOfUncompiledCode", 8),
        (
            Self::modulesRejectingUncompiledCode,
            "modulesRejectingUncompiledCode",
            4,
        ),
        (
            Self::modulesWithReadOnlyBuiltins,
            "modulesWithReadOnlyBuiltins",
            4,
        ),
        (Self::importedModuleAliases, "importedModuleAliases", 4),
        (
            Self::modulesThatDependOnMoreThanSource,
            "modulesThatDependOnMoreThanSource",
            4,
        ),
        (
            Self::asyncFunctionsWithoutAwait,
            "asyncFunctionsWithoutAwait",
            4,
        ),
        (
            Self::functionsImportingOwnOriginal,
            "functionsImportingOwnOriginal",
            4,
        ),
        (Self::requestedOriginals, "requestedOriginals", 8),
        (Self::importsOfHeldFiles, "importsOfHeldFiles", 8),
        (Self::compiledRuntimeModules, "compiledRuntimeModules", 8),
        (Self::stateOfLibraryModules, "stateOfLibraryModules", 12),
        (
            Self::compiledRuntimeFunctions,
            "compiledRuntimeFunctions",
            12,
        ),
        (Self::moduleStarts, "moduleStarts", 4),
        (Self::moduleStartSteps, "moduleStartSteps", 4),
    ];

    /// C++ field name of this table inside `ProgramTables`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        Self::ALL[self as usize].1
    }

    /// Byte size of one element in this table.
    #[must_use]
    pub const fn element_size(self) -> usize {
        Self::ALL[self as usize].2
    }
}

/// Zero-copy validated view over `ImageSection::ProgramTables` (`CYPD`).
#[derive(Clone, Debug)]
pub struct ProgramTables<'a> {
    bytes: &'a [u8],
    image_tail: &'a [u8],
    header: ProgramTablesHeader,
}

impl<'a> ProgramTables<'a> {
    /// Parses and bounds-checks the `ProgramTables` header (`892` bytes) and all 103 `TableRange`
    /// extents against `bytes.len()`.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedProgramTables`] if `bytes` is smaller than 892 bytes, the
    /// `CYPD` magic does not match, or any of the 103 `TableRange` spans extends outside `bytes`.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ImageError> {
        Self::parse_in_image(bytes, bytes.len(), None)
    }

    /// Parses and bounds-checks `ProgramTables` inside an `AotImage` where `shapeSetBits` may be
    /// relocated into the code-segment constant pool (`writeRangeOfShapeSets` in `AOTImageBuilder.cpp`).
    ///
    /// `image_tail` begins at `ImageSection::ProgramTables.offset` and runs to the end of the image.
    /// `constants_rel_range`, when present, gives `[start, end)` relative to `image_tail` for the
    /// read-only constant pool.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedProgramTables`] if `section_len` is smaller than 892 bytes,
    /// exceeds `image_tail.len()`, the `CYPD` magic does not match, or any `TableRange` falls out
    /// of bounds.
    pub fn parse_in_image(
        image_tail: &'a [u8],
        section_len: usize,
        constants_rel_range: Option<(u64, u64)>,
    ) -> Result<Self, ImageError> {
        let bytes = image_tail
            .get(..section_len)
            .ok_or(ImageError::MalformedProgramTables(
                "ProgramTables section exceeds image slice",
            ))?;
        if bytes.len() < size_of::<ProgramTablesHeader>() {
            return Err(ImageError::MalformedProgramTables(
                "ProgramTables shorter than 892 bytes",
            ));
        }
        let header: ProgramTablesHeader =
            pod_read_unaligned(&bytes[..size_of::<ProgramTablesHeader>()]);
        if header.magic != PROGRAM_TABLES_MAGIC {
            return Err(ImageError::MalformedProgramTables(
                "ProgramTables magic is not CYPD",
            ));
        }
        for (idx, &(variant, name, elem_size)) in ProgramTableIndex::ALL.iter().enumerate() {
            let range = header.ranges[idx];
            let byte_len = (range.count as u64).checked_mul(elem_size as u64).ok_or(
                ImageError::MalformedProgramTables("TableRange byte length overflow"),
            )?;
            let end = u64::from(range.offset).checked_add(byte_len).ok_or(
                ImageError::MalformedProgramTables("TableRange end overflow"),
            )?;
            let in_section = end <= bytes.len() as u64;
            let in_constants = variant == ProgramTableIndex::shapeSetBits
                && constants_rel_range.is_some_and(|(c_start, c_end)| {
                    u64::from(range.offset) >= c_start
                        && end <= c_end
                        && end <= image_tail.len() as u64
                });
            if !in_section && !in_constants {
                tracing::debug!(
                    table = name,
                    offset = range.offset,
                    count = range.count,
                    "TableRange OOB"
                );
                return Err(ImageError::MalformedProgramTables(
                    "TableRange extends past ProgramTables section",
                ));
            }
        }
        Ok(Self {
            bytes,
            image_tail,
            header,
        })
    }

    /// Underlying raw section bytes.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Parsed 892-byte `ProgramTablesHeader`.
    #[must_use]
    pub const fn header(&self) -> &ProgramTablesHeader {
        &self.header
    }

    /// `TableRange` entry for `index`.
    #[must_use]
    pub const fn table_range(&self, index: ProgramTableIndex) -> TableRange {
        self.header.ranges[index as usize]
    }

    /// Returns the zero-copy byte slice for `index`.
    #[must_use]
    pub fn table_bytes(&self, index: ProgramTableIndex) -> &'a [u8] {
        let range = self.table_range(index);
        let start = range.offset as usize;
        let len = (range.count as usize) * index.element_size();
        let backing = if index == ProgramTableIndex::shapeSetBits {
            self.image_tail
        } else {
            self.bytes
        };
        &backing[start..start + len]
    }
}

#[cfg(test)]
#[path = "program_tables_tests.rs"]
mod tests;
