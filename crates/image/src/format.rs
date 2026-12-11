//! Format-5 AOT image header (`BUNAOT01`), 27 image sections, `FunctionStarts`, `ImageFunctions`,
//! `ImageFrame`, `StubAddressInImage`, `StubReturnSite`, and `hasWellFormedTables` validation.

use std::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable, pod_read_unaligned};
use serde::Serialize;

use crate::error::ImageError;
use crate::program_tables::{ProgramTableIndex, ProgramTables};

/// Little-endian 64-bit magic bytes `"BUNAOT01"` (`0x3130544f414e5542`).
pub const IMAGE_MAGIC: u64 = 0x3130_544f_414e_5542;

/// Magic bytes as an 8-byte slice.
pub const IMAGE_MAGIC_BYTES: &[u8; 8] = b"BUNAOT01";

/// Expected format version for format-5 images.
pub const IMAGE_FORMAT_VERSION: u32 = 5;

/// Minimum image page size (`16 KiB` on Darwin/x86_64/Windows; `64 KiB` on Linux ARM64 is a multiple).
pub const MIN_IMAGE_PAGE_SIZE: u64 = 16 * 1024;

/// Byte alignment of every section inside an AOT image (`16` bytes).
pub const IMAGE_SECTION_ALIGNMENT: usize = 16;

/// Number of sections in format-5 `ImageHeader`.
pub const NUMBER_OF_IMAGE_SECTIONS: usize = 27;

/// Number of `JSC::AOT::Entry` entries in the format-5 runtime table.
pub const NUMBER_OF_RUNTIME_ENTRIES: usize = 651;

/// Number of `u32` words in `ImageHeader::entries_used`.
pub const ENTRIES_USED_WORDS: usize = NUMBER_OF_RUNTIME_ENTRIES.div_ceil(32);

/// Number of `StubFrameKind` enumerators (`20`).
pub const NUMBER_OF_STUB_FRAME_KINDS: usize = 20;

/// Minimum `SideTableCodes::sizeOfPlaces` (`(38 + 1) * 4 = 156` bytes).
pub const SIDE_TABLE_SIZE_OF_PLACES: usize = 39 * size_of::<u32>();

/// Size of `ImageStringHeader` in `ImageForm::Absolute` images (`24` bytes).
pub const SIZE_OF_IMAGE_STRING_HEADER: usize = 24;

/// Size of `ImageStringRecord` in `ImageForm::PositionIndependent` images (`8` bytes).
pub const SIZE_OF_IMAGE_STRING_RECORD: usize = 8;

/// Image form recorded in `RecordedOptions::image_form`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageForm {
    /// Absolute process-address string headers (`ImageStringHeader`, 24 bytes).
    Absolute = 0,
    /// Position-independent string records (`ImageStringRecord`, 8 bytes).
    PositionIndependent = 1,
}

impl ImageForm {
    /// Converts a raw byte from `RecordedOptions::image_form`.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] if the byte is not `0` or `1`.
    pub const fn from_raw(raw: u8) -> Result<Self, ImageError> {
        match raw {
            0 => Ok(Self::Absolute),
            1 => Ok(Self::PositionIndependent),
            _ => Err(ImageError::MalformedTables(
                "invalid RecordedOptions::image_form",
            )),
        }
    }
}

/// 16-byte `JSC::AOT::RecordedOptions`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct RecordedOptions {
    /// Target CPU feature bits (`CPUFeatureSet`).
    pub target_features: u64,
    /// Non-zero when runtime validation checks were enabled.
    pub validates: u8,
    /// Non-zero when function source text was omitted.
    pub omits_function_source: u8,
    /// Target architecture (`0 = ARM64`, `1 = X86_64`).
    pub architecture: u8,
    /// Reference width (`0 = Wide`, `1 = Narrow`).
    pub reference_width: u8,
    /// `AdmittedCode` bitmask.
    pub admitted_code: u8,
    /// `ImageForm` discriminant (`0 = Absolute`, `1 = PositionIndependent`).
    pub image_form: u8,
    /// Non-zero when fast-path answers are verified.
    pub verifies_fast_path_answers: u8,
    /// Reserved byte (`0`).
    pub reserved: u8,
}

const _: () = assert!(size_of::<RecordedOptions>() == 16);

impl RecordedOptions {
    /// Decodes the image form (`Absolute` vs `PositionIndependent`).
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] for unknown discriminants.
    pub const fn form(&self) -> Result<ImageForm, ImageError> {
        ImageForm::from_raw(self.image_form)
    }

    /// Returns `true` when references use 64-bit wide encoding (`reference_width == 0`).
    #[must_use]
    pub const fn uses_wide_references(&self) -> bool {
        self.reference_width == 0
    }
}

/// 16-byte `JSC::AOT::ImageHeapOptions`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize)]
pub struct ImageHeapOptions {
    /// MarkedBlock size class progression factor.
    pub size_class_progression: f64,
    /// Bit shift of the `MarkedBlockCage` (`cell32Shift`).
    pub marked_block_cage_shift: u32,
    /// Reserved alignment field.
    pub reserved: u32,
}

const _: () = assert!(size_of::<ImageHeapOptions>() == 16);

/// 8-byte `JSC::AOT::ImageSectionRange` describing one section inside an AOT image.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageSectionRange {
    /// Byte offset from the start of the `ImageHeader`.
    pub offset: u32,
    /// Byte length of the section.
    pub size: u32,
}

const _: () = assert!(size_of::<ImageSectionRange>() == 8);

/// 8-byte `JSC::AOT::ImageCounts`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageCounts {
    /// Total number of compiled functions in the image.
    pub functions: u32,
    /// Maximum RegExp output capture array size.
    pub max_reg_exp_output_size: u32,
}

const _: () = assert!(size_of::<ImageCounts>() == 8);

/// 40-byte `JSC::AOT::ImageCodeRanges` describing sub-regions within the image code segment.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageCodeRanges {
    /// End offset of compiled JS function machine code (relative to `codeOffset`).
    pub functions_end: u32,
    /// Log2 byte size of each code granule in `CodeGranules`.
    pub code_granule_shift: u32,
    /// Byte size of shared stub code copies.
    pub shared_code_size: u32,
    /// Offset of compiled WebAssembly code (relative to `codeOffset`).
    pub web_assembly_code_offset: u32,
    /// Byte size of compiled WebAssembly code.
    pub web_assembly_code_size: u32,
    /// Offset of compiled FFI stub code (relative to `codeOffset`).
    pub ffi_code_offset: u32,
    /// Byte size of compiled FFI stub code.
    pub ffi_code_size: u32,
    /// Offset of compiled Yarr RegExp code (relative to `codeOffset`).
    pub reg_exp_code_offset: u32,
    /// Offset of the read-only constant pool (relative to `codeOffset`).
    pub constants_offset: u32,
    /// Byte size of the read-only constant pool.
    pub constants_size: u32,
}

const _: () = assert!(size_of::<ImageCodeRanges>() == 40);

/// 28-byte `JSC::AOT::ImageNumberRanges`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageNumberRanges {
    /// Highest shape index in the program tables.
    pub last_shape: u32,
    /// End of closure numbers.
    pub end_of_closure_numbers: u32,
    /// Number of identifier entries (`Identifiers` byte prefix & leading `StringHeaders`).
    pub end_of_identifiers: u32,
    /// Total number of `ImageStringHeader` / `ImageStringRecord` entries.
    pub end_of_string_headers: u32,
    /// Number of `ImageStringWord` entries in `Strings` before `CodedTexts`.
    pub number_of_string_words: u32,
    /// Number of prefix-coded strings in `CodedTexts`.
    pub number_of_coded_texts: u32,
    /// Number of placed string constants at the tail of `StringConstants`.
    pub number_of_placed_constants: u32,
}

const _: () = assert!(size_of::<ImageNumberRanges>() == 28);

/// The 27 sections of a format-5 `BUNAOT01` image (`AOTImageFormat.h:122-155`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub enum ImageSection {
    /// Packed `ImageFunctions` lookup table (`uint32_t`).
    Functions = 0,
    /// Packed `FunctionStarts` offset table (`uint32_t`).
    FunctionStarts = 1,
    /// Coarse code granule index (`uint32_t`).
    CodeGranules = 2,
    /// Inner entry offsets (`ImageInnerEntry`).
    InnerEntries = 3,
    /// Stack frame descriptors (`ImageFrame`).
    Frames = 4,
    /// GC frame map bitmaps (`uint32_t`).
    FrameMaps = 5,
    /// Closure word metadata (`uint64_t`).
    ClosureWords = 6,
    /// Prefix-coded source positions (`uint8_t`).
    Positions = 7,
    /// Fault site table (`uint8_t`).
    FaultSites = 8,
    /// Prefix-coded per-function side tables (`uint8_t`).
    SideTables = 9,
    /// Offsets of shared stub code copies (`uint32_t`).
    SharedCodeCopies = 10,
    /// `ImageStringWord` table followed by `CodedTexts` (`ImageStringWord` / `uint8_t`).
    Strings = 11,
    /// Out-of-line `ImageListedString` ranges (`uint32_t`).
    LongStrings = 12,
    /// Raw Latin1 and UTF-16LE character storage (`uint8_t`).
    Text = 13,
    /// Identifier metadata bytes and `ImageOtherIdentifier` tail (`uint8_t`).
    Identifiers = 14,
    /// String constant table followed by placed constant hashes (`uint32_t`).
    StringConstants = 15,
    /// Site cache property name indices (`uint16_t`).
    NamesOfSites = 16,
    /// `ImageStringHeader` (24 B) or `ImageStringRecord` (8 B) array.
    StringHeaders = 17,
    /// Compiled RegExp descriptors (`ImageRegExp`, 32 B).
    RegExps = 18,
    /// RegExp hash lookup entries (`ImageRegExpHash`, 8 B).
    RegExpHashes = 19,
    /// RegExp character sets and named group payloads (`uint8_t`).
    RegExpDetails = 20,
    /// WebAssembly module directory (`uint8_t`).
    WebAssemblyDirectory = 21,
    /// `ProgramTables` (`CYPD`, 892 B header + 103 sub-tables).
    ProgramTables = 22,
    /// Sorted stub addresses (`StubAddressInImage`, 16 B).
    StubAddresses = 23,
    /// Stub return site descriptors (`StubReturnSite`, 8 B).
    StubReturnSites = 24,
    /// Method dispatch table followed by lookups (`uint32_t`).
    MethodTable = 25,
    /// Slot handler offsets (`uint32_t`).
    SlotHandlers = 26,
}

impl ImageSection {
    /// All 27 sections in header index order (`0..27`).
    pub const ALL: [Self; NUMBER_OF_IMAGE_SECTIONS] = [
        Self::Functions,
        Self::FunctionStarts,
        Self::CodeGranules,
        Self::InnerEntries,
        Self::Frames,
        Self::FrameMaps,
        Self::ClosureWords,
        Self::Positions,
        Self::FaultSites,
        Self::SideTables,
        Self::SharedCodeCopies,
        Self::Strings,
        Self::LongStrings,
        Self::Text,
        Self::Identifiers,
        Self::StringConstants,
        Self::NamesOfSites,
        Self::StringHeaders,
        Self::RegExps,
        Self::RegExpHashes,
        Self::RegExpDetails,
        Self::WebAssemblyDirectory,
        Self::ProgramTables,
        Self::StubAddresses,
        Self::StubReturnSites,
        Self::MethodTable,
        Self::SlotHandlers,
    ];

    /// Canonical C++ section name from `FOR_EACH_AOT_IMAGE_SECTION`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Functions => "Functions",
            Self::FunctionStarts => "FunctionStarts",
            Self::CodeGranules => "CodeGranules",
            Self::InnerEntries => "InnerEntries",
            Self::Frames => "Frames",
            Self::FrameMaps => "FrameMaps",
            Self::ClosureWords => "ClosureWords",
            Self::Positions => "Positions",
            Self::FaultSites => "FaultSites",
            Self::SideTables => "SideTables",
            Self::SharedCodeCopies => "SharedCodeCopies",
            Self::Strings => "Strings",
            Self::LongStrings => "LongStrings",
            Self::Text => "Text",
            Self::Identifiers => "Identifiers",
            Self::StringConstants => "StringConstants",
            Self::NamesOfSites => "NamesOfSites",
            Self::StringHeaders => "StringHeaders",
            Self::RegExps => "RegExps",
            Self::RegExpHashes => "RegExpHashes",
            Self::RegExpDetails => "RegExpDetails",
            Self::WebAssemblyDirectory => "WebAssemblyDirectory",
            Self::ProgramTables => "ProgramTables",
            Self::StubAddresses => "StubAddresses",
            Self::StubReturnSites => "StubReturnSites",
            Self::MethodTable => "MethodTable",
            Self::SlotHandlers => "SlotHandlers",
        }
    }

    /// Element byte size for this section given the image form (`Absolute` vs
    /// `PositionIndependent`).
    #[must_use]
    pub const fn element_size(self, form: ImageForm) -> usize {
        match self {
            Self::Functions
            | Self::FunctionStarts
            | Self::CodeGranules
            | Self::SharedCodeCopies
            | Self::FrameMaps
            | Self::Strings
            | Self::LongStrings
            | Self::StringConstants
            | Self::MethodTable
            | Self::SlotHandlers => 4,
            Self::InnerEntries
            | Self::Frames
            | Self::ClosureWords
            | Self::RegExpHashes
            | Self::StubReturnSites => 8,
            Self::Positions
            | Self::FaultSites
            | Self::SideTables
            | Self::Text
            | Self::Identifiers
            | Self::RegExpDetails
            | Self::WebAssemblyDirectory
            | Self::ProgramTables => 1,
            Self::NamesOfSites => 2,
            Self::StringHeaders => match form {
                ImageForm::Absolute => SIZE_OF_IMAGE_STRING_HEADER,
                ImageForm::PositionIndependent => SIZE_OF_IMAGE_STRING_RECORD,
            },
            Self::RegExps => 32,
            Self::StubAddresses => 16,
        }
    }
}

/// 576-byte `JSC::AOT::ImageHeader` for format-5 AOT images.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize)]
pub struct ImageHeader {
    /// Magic (`0x3130544f414e5542`, `"BUNAOT01"`).
    pub magic: u64,
    /// Build stamp computed from runtime facts, identity, CPU features, and image form.
    pub stamp: u64,
    /// 16-byte executable identity (Mach-O UUID, ELF GNU build-id prefix, or PE CodeView GUID).
    pub identity: [u8; 16],
    /// Total byte size of the AOT image (page-aligned).
    pub size: u64,
    /// Byte offset of the code segment from the start of the image (page-aligned).
    pub code_offset: u64,
    /// Total byte size of the code segment (code + constants + FFI directory).
    pub code_size: u64,
    /// Preferred base virtual address for `Absolute` images (`0` when unrelocated or PIC).
    pub address: u64,
    /// Byte size of the executable part of the code segment (page-aligned).
    pub executable_size: u64,
    /// Image format version (`5`).
    pub format_version: u32,
    /// Byte size of the startup entry stub code.
    pub size_of_code_of_start: u32,
    /// Compile-time options recorded into the image.
    pub options: RecordedOptions,
    /// Heap configuration required by the image.
    pub heap: ImageHeapOptions,
    /// Section directory for all 27 sections (`0..27`).
    pub sections: [ImageSectionRange; NUMBER_OF_IMAGE_SECTIONS],
    /// Function and RegExp counts.
    pub counts: ImageCounts,
    /// Sub-region offsets within the code segment.
    pub code: ImageCodeRanges,
    /// `ImageFlag` bitmask.
    pub flags: u32,
    /// Bitset of `RuntimeTable::Entry` indices referenced by the image (`21 * u32`).
    pub entries_used: [u32; ENTRIES_USED_WORDS],
    /// Shared-code offsets of single-return stub frames (`20 * u32`).
    pub single_return_sites: [u32; NUMBER_OF_STUB_FRAME_KINDS],
    /// Count of leading `StubAddresses` entries sorted by key.
    pub number_of_stubs_found_by_key: u32,
    /// Counts for shapes, closures, identifiers, and strings.
    pub numbers: ImageNumberRanges,
}

const _: () = assert!(size_of::<ImageHeader>() == 576);
const _: () = assert!(offset_of!(ImageHeader, magic) == 0);
const _: () = assert!(offset_of!(ImageHeader, stamp) == 8);
const _: () = assert!(offset_of!(ImageHeader, identity) == 16);
const _: () = assert!(offset_of!(ImageHeader, size) == 32);
const _: () = assert!(offset_of!(ImageHeader, code_offset) == 40);
const _: () = assert!(offset_of!(ImageHeader, code_size) == 48);
const _: () = assert!(offset_of!(ImageHeader, address) == 56);
const _: () = assert!(offset_of!(ImageHeader, executable_size) == 64);
const _: () = assert!(offset_of!(ImageHeader, format_version) == 72);
const _: () = assert!(offset_of!(ImageHeader, options) == 80);
const _: () = assert!(offset_of!(ImageHeader, sections) == 112);
const _: () = assert!(offset_of!(ImageHeader, counts) == 328);
const _: () = assert!(offset_of!(ImageHeader, code) == 336);
const _: () =
    assert!(offset_of!(ImageHeader, code) + offset_of!(ImageCodeRanges, ffi_code_size) == 360);
const _: () =
    assert!(offset_of!(ImageHeader, code) + offset_of!(ImageCodeRanges, constants_offset) == 368);
const _: () =
    assert!(offset_of!(ImageHeader, code) + offset_of!(ImageCodeRanges, constants_size) == 372);
const _: () = assert!(offset_of!(ImageHeader, flags) == 376);
const _: () = assert!(offset_of!(ImageHeader, entries_used) == 380);
const _: () = assert!(offset_of!(ImageHeader, single_return_sites) == 464);
const _: () = assert!(offset_of!(ImageHeader, number_of_stubs_found_by_key) == 544);
const _: () = assert!(offset_of!(ImageHeader, numbers) == 548);

/// Flag bits from `JSC::AOT::ImageFlag`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ImageFlags(pub u32);

impl ImageFlags {
    /// `IsObfuscated` (`1 << 0`).
    pub const IS_OBFUSCATED: u32 = 1 << 0;
    /// `AdmitsUnknownJavaScript` (`1 << 1`).
    pub const ADMITS_UNKNOWN_JAVASCRIPT: u32 = 1 << 1;
    /// `LoadsModulesByName` (`1 << 2`).
    pub const LOADS_MODULES_BY_NAME: u32 = 1 << 2;
    /// `AllowsLibrarySource` (`1 << 3`).
    pub const ALLOWS_LIBRARY_SOURCE: u32 = 1 << 3;
    /// `ShowsWaysBetweenModuleObjects` (`1 << 4`).
    pub const SHOWS_WAYS_BETWEEN_MODULE_OBJECTS: u32 = 1 << 4;
    /// `LoadsCodeOutsideImage` (`1 << 5`).
    pub const LOADS_CODE_OUTSIDE_IMAGE: u32 = 1 << 5;
    /// `IsBuiltWithLibrary` (`1 << 6`).
    pub const IS_BUILT_WITH_LIBRARY: u32 = 1 << 6;
    /// `ShowsEntriesOfRequireCache` (`1 << 7`).
    pub const SHOWS_ENTRIES_OF_REQUIRE_CACHE: u32 = 1 << 7;
    /// `RunsEntryPointsAgain` (`1 << 8`).
    pub const RUNS_ENTRY_POINTS_AGAIN: u32 = 1 << 8;
    /// `LetsGlobalObjectGo` (`1 << 9`).
    pub const LETS_GLOBAL_OBJECT_GO: u32 = 1 << 9;
    /// `SetsMainModulePath` (`1 << 10`).
    pub const SETS_MAIN_MODULE_PATH: u32 = 1 << 10;
    /// `HasReloadableModules` (`1 << 11`).
    pub const HAS_RELOADABLE_MODULES: u32 = 1 << 11;
    /// `RefusesOriginalsBesideMocks` (`1 << 12`).
    pub const REFUSES_ORIGINALS_BESIDE_MOCKS: u32 = 1 << 12;
    /// `RecordsOrder` (`1 << 13`).
    pub const RECORDS_ORDER: u32 = 1 << 13;

    /// Returns human-readable flag names for every set bit in `self.0`.
    #[must_use]
    pub fn names(self) -> Vec<&'static str> {
        let table: &[(u32, &str)] = &[
            (Self::IS_OBFUSCATED, "IsObfuscated"),
            (Self::ADMITS_UNKNOWN_JAVASCRIPT, "AdmitsUnknownJavaScript"),
            (Self::LOADS_MODULES_BY_NAME, "LoadsModulesByName"),
            (Self::ALLOWS_LIBRARY_SOURCE, "AllowsLibrarySource"),
            (
                Self::SHOWS_WAYS_BETWEEN_MODULE_OBJECTS,
                "ShowsWaysBetweenModuleObjects",
            ),
            (Self::LOADS_CODE_OUTSIDE_IMAGE, "LoadsCodeOutsideImage"),
            (Self::IS_BUILT_WITH_LIBRARY, "IsBuiltWithLibrary"),
            (
                Self::SHOWS_ENTRIES_OF_REQUIRE_CACHE,
                "ShowsEntriesOfRequireCache",
            ),
            (Self::RUNS_ENTRY_POINTS_AGAIN, "RunsEntryPointsAgain"),
            (Self::LETS_GLOBAL_OBJECT_GO, "LetsGlobalObjectGo"),
            (Self::SETS_MAIN_MODULE_PATH, "SetsMainModulePath"),
            (Self::HAS_RELOADABLE_MODULES, "HasReloadableModules"),
            (
                Self::REFUSES_ORIGINALS_BESIDE_MOCKS,
                "RefusesOriginalsBesideMocks",
            ),
            (Self::RECORDS_ORDER, "RecordsOrder"),
        ];
        table
            .iter()
            .filter_map(|&(bit, name)| ((self.0 & bit) != 0).then_some(name))
            .collect()
    }
}

/// 8-byte `JSC::AOT::ImageFrame`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageFrame {
    /// Packed callee-save GPR and FPR register bitmask.
    pub callee_save_registers: u32,
    /// Packed callee-save offset and frame property flags.
    pub callee_saves_start: u16,
    /// Frame size in 16-byte stack alignment units.
    pub frame_size_in_units: u16,
}

const _: () = assert!(size_of::<ImageFrame>() == 8);

impl ImageFrame {
    /// Bit indicating no frame record is pushed (`callee_saves_start` bit 15).
    pub const HAS_NO_FRAME_RECORD_BIT: u16 = 1 << 15;
    /// Bit indicating spilled argument registers lie above the frame (`callee_saves_start` bit 14).
    pub const LIES_BELOW_SPILLED_ARGUMENTS_BIT: u16 = 1 << 14;
    /// Bit indicating an empty stub-entry frame (`callee_saves_start` bit 13).
    pub const IS_EMPTY_BIT: u16 = 1 << 13;

    /// Frame size in bytes (`frame_size_in_units * 16`).
    #[must_use]
    pub const fn frame_size_in_bytes(&self) -> u32 {
        (self.frame_size_in_units as u32) * 16
    }

    /// Returns `true` when this frame establishes a standard frame record.
    #[must_use]
    pub const fn has_frame_record(&self) -> bool {
        (self.callee_saves_start & Self::HAS_NO_FRAME_RECORD_BIT) == 0
    }

    /// Returns `true` when this frame lies below spilled argument registers.
    #[must_use]
    pub const fn lies_below_spilled_arguments(&self) -> bool {
        (self.callee_saves_start & Self::LIES_BELOW_SPILLED_ARGUMENTS_BIT) != 0
    }

    /// Returns `true` when this frame is marked empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        (self.callee_saves_start & Self::IS_EMPTY_BIT) != 0
    }

    /// Offset in units where callee-saves start (`callee_saves_start & 0x3f`).
    #[must_use]
    pub const fn start_of_callee_saves(&self) -> u16 {
        self.callee_saves_start & 0x3f
    }

    /// Bytes above the frame record (`((callee_saves_start >> 6) & 0x1f) * 16`).
    #[must_use]
    pub const fn bytes_above_frame_record(&self) -> u32 {
        (((self.callee_saves_start >> 6) & 0x1f) as u32) * 16
    }
}

/// 8-byte `JSC::AOT::ImageInnerEntry`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageInnerEntry {
    /// Code offset relative to the start of the code segment.
    pub code_offset: u32,
    /// Owning function index.
    pub function: u32,
}

const _: () = assert!(size_of::<ImageInnerEntry>() == 8);

/// 16-byte `JSC::AOT::StubAddressInImage`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct StubAddressInImage {
    /// Encoded `StubKey` bits.
    pub key: u64,
    /// Offset within shared stub code (`0xffff_ffff` when absent).
    pub offset: u32,
    /// Non-zero when the stub uses the standard call convention.
    pub uses_call_convention: u32,
}

const _: () = assert!(size_of::<StubAddressInImage>() == 16);

/// 8-byte `JSC::AOT::StubReturnSite` (`AOTStubBlob.h:36-41`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct StubReturnSite {
    /// Offset within shared stub code.
    pub offset: u32,
    /// `StubFrameKind` discriminant (`0..20`).
    pub kind: u8,
    /// Explicit zero padding.
    pub padding: [u8; 3],
}

const _: () = assert!(size_of::<StubReturnSite>() == 8);

/// 32-byte `JSC::AOT::ImageRegExp` (`AOTRegExpRecord.h:25-60`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageRegExp {
    /// Pattern `StringID`.
    pub pattern: u32,
    /// Atom `StringID`.
    pub atom: u32,
    /// Offset of 8-bit JIT code.
    pub code_for_8bit: u32,
    /// Offset of 16-bit JIT code.
    pub code_for_16bit: u32,
    /// Number of capture subpatterns.
    pub num_subpatterns: u32,
    /// Minimum match length in characters.
    pub minimum_size: u32,
    /// Offset into `RegExpDetails`.
    pub details: u32,
    /// Raw `Yarr::Flags` bitmask.
    pub raw_flags: u16,
    /// Packed form and capability bitfields.
    pub bitfields: u8,
    /// Raw `Yarr::SpecificPattern`.
    pub raw_specific_pattern: u8,
}

const _: () = assert!(size_of::<ImageRegExp>() == 32);

/// 8-byte `JSC::AOT::ImageRegExpHash` (`AOTRegExpRecord.h:63-67`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageRegExpHash {
    /// Combined pattern + flags hash.
    pub hash: u32,
    /// Index into `RegExps`.
    pub record: u32,
}

const _: () = assert!(size_of::<ImageRegExpHash>() == 8);

/// Decoder for `ImageSection::FunctionStarts` (`AOTImageFormat.h:55-113`).
pub struct FunctionStarts;

impl FunctionStarts {
    /// Group shift (`5`, i.e. 32 functions per group).
    pub const GROUP_SHIFT: usize = 5;
    /// Number of functions per group (`32`).
    pub const FUNCTIONS_IN_GROUP: usize = 1 << Self::GROUP_SHIFT;
    /// Flag bit on a group word indicating wide 32-bit offsets in a trailing list.
    pub const WIDE_GROUP_BIT: u32 = 1 << 31;

    /// Number of 32-bit words occupied by 16-bit per-function step offsets.
    #[must_use]
    pub const fn number_of_words_of_steps(number_of_functions: usize) -> usize {
        (number_of_functions + 2) / 2
    }

    /// Number of group base words (includes one sentinel group).
    #[must_use]
    pub const fn number_of_groups_for(number_of_functions: usize) -> usize {
        (number_of_functions + Self::FUNCTIONS_IN_GROUP) / Self::FUNCTIONS_IN_GROUP
    }

    /// Minimum number of `u32` words in `FunctionStarts` before any wide-group lists.
    #[must_use]
    pub const fn number_of_words_without_lists(number_of_functions: usize) -> usize {
        Self::number_of_words_of_steps(number_of_functions)
            + Self::number_of_groups_for(number_of_functions)
    }

    /// Decodes all `number_of_functions` code start offsets from `section_bytes`.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] if `section_bytes` is truncated or a wide-group
    /// offset points out of bounds.
    pub fn decode(
        section_bytes: &[u8],
        number_of_functions: usize,
    ) -> Result<Vec<u32>, ImageError> {
        if !section_bytes.len().is_multiple_of(size_of::<u32>()) {
            return Err(ImageError::MalformedTables(
                "FunctionStarts not 4-byte aligned",
            ));
        }
        let words_len = section_bytes.len() / size_of::<u32>();
        let min_words = Self::number_of_words_without_lists(number_of_functions);
        if words_len < min_words {
            return Err(ImageError::MalformedTables("FunctionStarts too short"));
        }

        let words_of_steps = Self::number_of_words_of_steps(number_of_functions);
        let read_word = |idx: usize| -> Result<u32, ImageError> {
            let off = idx
                .checked_mul(4)
                .ok_or(ImageError::MalformedTables("FunctionStarts index overflow"))?;
            let b = section_bytes
                .get(off..off + 4)
                .ok_or(ImageError::MalformedTables("FunctionStarts word OOB"))?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let read_step = |idx: usize| -> Result<u16, ImageError> {
            let off = idx.checked_mul(2).ok_or(ImageError::MalformedTables(
                "FunctionStarts step index overflow",
            ))?;
            let b = section_bytes
                .get(off..off + 2)
                .ok_or(ImageError::MalformedTables("FunctionStarts step OOB"))?;
            Ok(u16::from_le_bytes([b[0], b[1]]))
        };

        let mut starts = Vec::with_capacity(number_of_functions);
        for func in 0..number_of_functions {
            let group_word = read_word(words_of_steps + (func >> Self::GROUP_SHIFT))?;
            let start = if (group_word & Self::WIDE_GROUP_BIT) != 0 {
                let wide_idx = (group_word & !Self::WIDE_GROUP_BIT) as usize
                    + (func % Self::FUNCTIONS_IN_GROUP);
                read_word(words_of_steps + wide_idx)?
            } else {
                group_word.wrapping_add(u32::from(read_step(func)?))
            };
            starts.push(start);
        }
        Ok(starts)
    }
}

/// Decoder for `ImageSection::Functions` (`AOTImageFormat.h:269-318`).
#[derive(Clone, Debug)]
pub struct ImageFunctionsView<'a> {
    bytes: &'a [u8],
    count: usize,
    first_word: u32,
    second_word: u32,
}

impl<'a> ImageFunctionsView<'a> {
    const WORDS_OF_HEAD: usize = 3;
    const FUNCTIONS_IN_GROUP: usize = 32;
    const WORDS_OF_GROUP: usize = 3;
    const IS_LISTED_PLACE: u16 = 1 << 15;
    const HAS_WHOLE_PLACES: u32 = u32::MAX;

    const fn number_of_listed_places(first_word: u32) -> usize {
        if first_word == Self::HAS_WHOLE_PLACES {
            0
        } else {
            first_word as usize
        }
    }

    const fn first_group_word(first_word: u32, count: usize) -> usize {
        Self::WORDS_OF_HEAD
            + if first_word == Self::HAS_WHOLE_PLACES {
                count
            } else {
                count.div_ceil(2)
            }
    }

    const fn first_list_word(first_word: u32, count: usize) -> usize {
        Self::first_group_word(first_word, count)
            + count.div_ceil(Self::FUNCTIONS_IN_GROUP) * Self::WORDS_OF_GROUP
    }

    const fn words_of_numbers(second_word: usize) -> usize {
        (second_word * 3).div_ceil(4)
    }

    /// Validates `bytes` as an `ImageFunctions` table for `count` functions.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] if header counts or total word length mismatch.
    pub fn parse(bytes: &'a [u8], count: usize) -> Result<Self, ImageError> {
        if !bytes.len().is_multiple_of(size_of::<u32>()) {
            return Err(ImageError::MalformedTables(
                "ImageFunctions not 4-byte aligned",
            ));
        }
        let words_len = bytes.len() / size_of::<u32>();
        if words_len < Self::WORDS_OF_HEAD {
            return Err(ImageError::MalformedTables("ImageFunctions header missing"));
        }
        let w0 = read_u32_slice(bytes, 0)?;
        let w1 = read_u32_slice(bytes, 1)?;
        let w2 = read_u32_slice(bytes, 2)?;
        if w2 as usize != count {
            return Err(ImageError::MalformedTables("ImageFunctions count mismatch"));
        }
        let expected_words = Self::first_list_word(w0, count)
            .checked_add(Self::number_of_listed_places(w0))
            .and_then(|v| v.checked_add(Self::words_of_numbers(w1 as usize)))
            .ok_or(ImageError::MalformedTables(
                "ImageFunctions word count overflow",
            ))?;
        if words_len != expected_words {
            return Err(ImageError::MalformedTables(
                "ImageFunctions section length mismatch",
            ));
        }
        Ok(Self {
            bytes,
            count,
            first_word: w0,
            second_word: w1,
        })
    }

    /// Number of functions described.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Returns the byte offset into `SideTables` for `index`.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] if `index >= self.count` or a listed place index
    /// is out of bounds.
    pub fn side_table_of(&self, index: usize) -> Result<u32, ImageError> {
        if index >= self.count {
            return Err(ImageError::MalformedTables("function index out of bounds"));
        }
        if self.first_word == Self::HAS_WHOLE_PLACES {
            return read_u32_slice(self.bytes, Self::WORDS_OF_HEAD + index);
        }
        let step_off = Self::WORDS_OF_HEAD * 4 + index * 2;
        let step_bytes = self
            .bytes
            .get(step_off..step_off + 2)
            .ok_or(ImageError::MalformedTables("ImageFunctions step OOB"))?;
        let step = u16::from_le_bytes([step_bytes[0], step_bytes[1]]);
        if (step & Self::IS_LISTED_PLACE) != 0 {
            let list_idx = (step & !Self::IS_LISTED_PLACE) as usize;
            let first_list = Self::first_list_word(self.first_word, self.count);
            read_u32_slice(self.bytes, first_list + list_idx)
        } else {
            let group_base = Self::first_group_word(self.first_word, self.count)
                + (index / Self::FUNCTIONS_IN_GROUP) * Self::WORDS_OF_GROUP;
            let group_offset = read_u32_slice(self.bytes, group_base + 2)?;
            Ok(group_offset.wrapping_add(u32::from(step)))
        }
    }

    /// Returns the source `FunctionID` for image function `index`.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] if `index >= self.count` or a `Number24` slot
    /// is out of bounds.
    pub fn number_of(&self, index: usize) -> Result<u32, ImageError> {
        if index >= self.count {
            return Err(ImageError::MalformedTables("function index out of bounds"));
        }
        let entry = (index % Self::FUNCTIONS_IN_GROUP) as u32;
        let group_base = Self::first_group_word(self.first_word, self.count)
            + (index / Self::FUNCTIONS_IN_GROUP) * Self::WORDS_OF_GROUP;
        let g0 = read_u32_slice(self.bytes, group_base)?;
        let g1 = read_u32_slice(self.bytes, group_base + 1)?;
        let listed = !g0 & (u32::MAX >> (Self::FUNCTIONS_IN_GROUP as u32 - 1 - entry));
        if listed == 0 {
            return Err(ImageError::MalformedTables(
                "ImageFunctions group has no listed number before entry",
            ));
        }
        let last_listed = (Self::FUNCTIONS_IN_GROUP as u32 - 1) - listed.leading_zeros();
        let num_idx = g1 as usize + listed.count_ones() as usize - 1;
        if num_idx >= self.second_word as usize {
            return Err(ImageError::MalformedTables(
                "ImageFunctions Number24 index OOB",
            ));
        }
        let numbers_byte_base = (Self::first_list_word(self.first_word, self.count)
            + Self::number_of_listed_places(self.first_word))
            * 4;
        let off = numbers_byte_base + num_idx * 3;
        let b = self
            .bytes
            .get(off..off + 3)
            .ok_or(ImageError::MalformedTables("ImageFunctions Number24 OOB"))?;
        let base_num = u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16);
        Ok(base_num + (entry - last_listed))
    }
}

fn read_u32_slice(bytes: &[u8], word_index: usize) -> Result<u32, ImageError> {
    let off = word_index
        .checked_mul(4)
        .ok_or(ImageError::MalformedTables("word index overflow"))?;
    let b = bytes
        .get(off..off + 4)
        .ok_or(ImageError::MalformedTables("word read out of bounds"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Zero-copy view over a validated format-5 `BUNAOT01` AOT image.
#[derive(Clone, Debug)]
pub struct AotImage<'a> {
    bytes: &'a [u8],
    header: ImageHeader,
    form: ImageForm,
    program_tables: ProgramTables<'a>,
}

impl<'a> AotImage<'a> {
    /// Validates and constructs a zero-copy [`AotImage`] from `bytes`, verifying `magic`,
    /// `formatVersion == 5`, all 27 `ImageSection` bounds, code sub-ranges, `ImageFunctions`,
    /// `FunctionStarts`, `CodeGranules`, `SharedCodeCopies`, and `ProgramTables` (`CYPD`) with
    /// all 103 `TableRange` bounds checks (`AOTImage.cpp::hasWellFormedTables`).
    ///
    /// # Errors
    /// Returns [`ImageError::InvalidImageHeader`] if `bytes` is too small or lacks `BUNAOT01`,
    /// [`ImageError::UnsupportedFormatVersion`] if `formatVersion != 5`,
    /// [`ImageError::MalformedTables`] if any section or table invariant fails, or
    /// [`ImageError::MalformedProgramTables`] if `ProgramTables` validation fails.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ImageError> {
        if bytes.len() < size_of::<ImageHeader>() {
            return Err(ImageError::InvalidImageHeader);
        }
        let header: ImageHeader = pod_read_unaligned(&bytes[..size_of::<ImageHeader>()]);
        if header.magic != IMAGE_MAGIC {
            return Err(ImageError::InvalidImageHeader);
        }
        if header.format_version != IMAGE_FORMAT_VERSION {
            return Err(ImageError::UnsupportedFormatVersion {
                found: header.format_version,
            });
        }
        if header.size as usize > bytes.len() {
            return Err(ImageError::MalformedTables(
                "header.size exceeds image slice",
            ));
        }
        let form = header.options.form()?;

        validate_code_ranges(&header)?;
        validate_sections(&header, form)?;

        let image_slice = &bytes[..header.size as usize];
        let section_slice = |s: ImageSection| -> Result<&'a [u8], ImageError> {
            let range = header.sections[s as usize];
            let start = range.offset as usize;
            let end = start + range.size as usize;
            image_slice
                .get(start..end)
                .ok_or(ImageError::MalformedTables("section out of bounds"))
        };

        let num_functions = header.counts.functions as usize;
        if section_slice(ImageSection::SideTables)?.len()
            < if num_functions > 0 {
                SIDE_TABLE_SIZE_OF_PLACES
            } else {
                0
            }
        {
            return Err(ImageError::MalformedTables(
                "SideTables smaller than places header",
            ));
        }

        let _functions =
            ImageFunctionsView::parse(section_slice(ImageSection::Functions)?, num_functions)?;

        let starts_bytes = section_slice(ImageSection::FunctionStarts)?;
        if starts_bytes.len() / size_of::<u32>()
            < FunctionStarts::number_of_words_without_lists(num_functions)
        {
            return Err(ImageError::MalformedTables("FunctionStarts too short"));
        }

        let code = &header.code;
        if u64::from(code.functions_end) > header.code_size || code.code_granule_shift >= 32 {
            return Err(ImageError::MalformedTables(
                "invalid functionsEnd or codeGranuleShift",
            ));
        }
        let granule_size = 1u64 << code.code_granule_shift;
        let expected_granules =
            (u64::from(code.functions_end) + granule_size - 1) >> code.code_granule_shift;
        let granules_count = section_slice(ImageSection::CodeGranules)?.len() / size_of::<u32>();
        if (granules_count as u64) < expected_granules + 1 {
            return Err(ImageError::MalformedTables("CodeGranules too short"));
        }

        let copies_bytes = section_slice(ImageSection::SharedCodeCopies)?;
        let mut end_of_prev_copy = 0u64;
        for &chunk in copies_bytes.as_chunks::<4>().0 {
            let copy = u32::from_le_bytes(chunk);
            if u64::from(copy) < end_of_prev_copy
                || copy > code.functions_end
                || code.shared_code_size > code.functions_end - copy
            {
                return Err(ImageError::MalformedTables(
                    "invalid SharedCodeCopies entry",
                ));
            }
            end_of_prev_copy = u64::from(copy) + u64::from(code.shared_code_size);
        }

        if header.number_of_stubs_found_by_key as usize
            > section_slice(ImageSection::StubAddresses)?.len() / size_of::<StubAddressInImage>()
        {
            return Err(ImageError::MalformedTables(
                "numberOfStubsFoundByKey exceeds StubAddresses",
            ));
        }
        for offset in header.single_return_sites {
            if offset > code.shared_code_size {
                return Err(ImageError::MalformedTables(
                    "singleReturnSites offset exceeds sharedCodeSize",
                ));
            }
        }

        let pt_range = header.sections[ImageSection::ProgramTables as usize];
        let pt_start = pt_range.offset as usize;
        let pt_len = pt_range.size as usize;
        let abs_constants_start = header.code_offset + u64::from(code.constants_offset);
        let constants_rel = abs_constants_start
            .checked_sub(u64::from(pt_range.offset))
            .map(|rel_start| (rel_start, rel_start + u64::from(code.constants_size)));
        let program_tables =
            ProgramTables::parse_in_image(&image_slice[pt_start..], pt_len, constants_rel)?;
        let pt_header = program_tables.header();

        let closures = pt_header.closure_functions;
        if closures.omitted_word_count > closures.first || closures.first > closures.end {
            return Err(ImageError::MalformedTables(
                "invalid ClosureFunctionRangeData",
            ));
        }
        let closure_words_count =
            section_slice(ImageSection::ClosureWords)?.len() / size_of::<u64>();
        if closure_words_count != (closures.end - closures.omitted_word_count) as usize {
            return Err(ImageError::MalformedTables("ClosureWords count mismatch"));
        }

        let inst = pt_header.instance_sizes;
        if header.numbers.number_of_placed_constants > inst.number_of_string_cells {
            return Err(ImageError::MalformedTables(
                "numberOfPlacedConstants exceeds numberOfStringCells",
            ));
        }
        let string_constants_count =
            section_slice(ImageSection::StringConstants)?.len() / size_of::<u32>();
        if string_constants_count
            != (inst.number_of_string_cells as usize)
                + (header.numbers.number_of_placed_constants as usize)
        {
            return Err(ImageError::MalformedTables(
                "StringConstants count mismatch",
            ));
        }
        let names_of_sites_count =
            section_slice(ImageSection::NamesOfSites)?.len() / size_of::<u16>();
        if names_of_sites_count != inst.number_of_site_caches as usize {
            return Err(ImageError::MalformedTables("NamesOfSites count mismatch"));
        }
        let global_bindings_count = program_tables
            .table_range(ProgramTableIndex::globalBindings)
            .count;
        if global_bindings_count != inst.number_of_global_bindings {
            return Err(ImageError::MalformedTables("globalBindings count mismatch"));
        }

        let method_table_range = header.sections[ImageSection::MethodTable as usize];
        if inst.size_of_method_table > method_table_range.size {
            return Err(ImageError::MalformedTables(
                "sizeOfMethodTable exceeds MethodTable section",
            ));
        }
        if inst.size_of_method_table != 0
            && !u64::from(method_table_range.offset).is_multiple_of(MIN_IMAGE_PAGE_SIZE)
        {
            return Err(ImageError::MalformedTables(
                "MethodTable section not page-aligned",
            ));
        }

        if header.numbers.end_of_identifiers > header.numbers.end_of_string_headers {
            return Err(ImageError::MalformedTables(
                "endOfIdentifiers exceeds endOfStringHeaders",
            ));
        }
        let identifiers_size = section_slice(ImageSection::Identifiers)?.len();
        let other_offset = (header.numbers.end_of_identifiers as usize).next_multiple_of(4);
        if identifiers_size < other_offset || !(identifiers_size - other_offset).is_multiple_of(8) {
            return Err(ImageError::MalformedTables(
                "Identifiers section size invalid",
            ));
        }

        let string_words_count = section_slice(ImageSection::Strings)?.len() / size_of::<u32>();
        if string_words_count < header.numbers.number_of_string_words as usize {
            return Err(ImageError::MalformedTables(
                "Strings section shorter than numberOfStringWords",
            ));
        }
        let string_headers_count = section_slice(ImageSection::StringHeaders)?.len()
            / ImageSection::StringHeaders.element_size(form);
        if string_headers_count < header.numbers.end_of_string_headers as usize {
            return Err(ImageError::MalformedTables(
                "StringHeaders section shorter than endOfStringHeaders",
            ));
        }

        Ok(Self {
            bytes: image_slice,
            header,
            form,
            program_tables,
        })
    }

    /// Raw image bytes (`[..header.size]`).
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Parsed 576-byte `ImageHeader`.
    #[must_use]
    pub const fn header(&self) -> &ImageHeader {
        &self.header
    }

    /// Decoded `ImageForm` (`Absolute` or `PositionIndependent`).
    #[must_use]
    pub const fn form(&self) -> ImageForm {
        self.form
    }

    /// Parsed `ProgramTables` view (`CYPD` + 103 table ranges).
    #[must_use]
    pub const fn program_tables(&self) -> &ProgramTables<'a> {
        &self.program_tables
    }

    /// Zero-copy slice for the given `ImageSection`.
    #[must_use]
    pub fn section_bytes(&self, section: ImageSection) -> &'a [u8] {
        let range = self.header.sections[section as usize];
        &self.bytes[range.offset as usize..range.offset as usize + range.size as usize]
    }

    /// Zero-copy slice over the entire code segment (`[code_offset..code_offset + code_size]`).
    #[must_use]
    pub fn code_bytes(&self) -> &'a [u8] {
        let start = self.header.code_offset as usize;
        let end = start + self.header.code_size as usize;
        &self.bytes[start..end]
    }

    /// Zero-copy slice over the read-only constant pool inside the code segment.
    #[must_use]
    pub fn constant_pool(&self) -> &'a [u8] {
        let code = self.code_bytes();
        let start = self.header.code.constants_offset as usize;
        let end = start + self.header.code.constants_size as usize;
        &code[start..end]
    }

    /// Zero-copy slice of the `MethodTable` portion of `ImageSection::MethodTable`.
    #[must_use]
    pub fn method_table_bytes(&self) -> &'a [u8] {
        let size = self
            .program_tables
            .header()
            .instance_sizes
            .size_of_method_table as usize;
        &self.section_bytes(ImageSection::MethodTable)[..size]
    }

    /// Decodes all function code offsets (`FunctionStarts`).
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] if `FunctionStarts` is malformed.
    pub fn decode_function_starts(&self) -> Result<Vec<u32>, ImageError> {
        FunctionStarts::decode(
            self.section_bytes(ImageSection::FunctionStarts),
            self.header.counts.functions as usize,
        )
    }

    /// Returns a view over `ImageSection::Functions`.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedTables`] if `Functions` is malformed.
    pub fn image_functions(&self) -> Result<ImageFunctionsView<'a>, ImageError> {
        ImageFunctionsView::parse(
            self.section_bytes(ImageSection::Functions),
            self.header.counts.functions as usize,
        )
    }

    /// Decodes all `ImageFrame` records in `ImageSection::Frames`.
    #[must_use]
    pub fn frames(&self) -> Vec<ImageFrame> {
        self.section_bytes(ImageSection::Frames)
            .as_chunks::<{ size_of::<ImageFrame>() }>()
            .0
            .iter()
            .map(|chunk| pod_read_unaligned(chunk))
            .collect()
    }

    /// Decodes all `StubAddressInImage` records in `ImageSection::StubAddresses`.
    #[must_use]
    pub fn stub_addresses(&self) -> Vec<StubAddressInImage> {
        self.section_bytes(ImageSection::StubAddresses)
            .as_chunks::<{ size_of::<StubAddressInImage>() }>()
            .0
            .iter()
            .map(|chunk| pod_read_unaligned(chunk))
            .collect()
    }

    /// Decodes all `StubReturnSite` records in `ImageSection::StubReturnSites`.
    #[must_use]
    pub fn stub_return_sites(&self) -> Vec<StubReturnSite> {
        self.section_bytes(ImageSection::StubReturnSites)
            .as_chunks::<{ size_of::<StubReturnSite>() }>()
            .0
            .iter()
            .map(|chunk| pod_read_unaligned(chunk))
            .collect()
    }
}

fn validate_code_ranges(header: &ImageHeader) -> Result<(), ImageError> {
    if !header.size.is_multiple_of(MIN_IMAGE_PAGE_SIZE)
        || !header.code_offset.is_multiple_of(MIN_IMAGE_PAGE_SIZE)
        || header.code_offset > header.size
        || header.code_size > header.size - header.code_offset
        || header.code_size > u64::from(u32::MAX)
        || !header.executable_size.is_multiple_of(MIN_IMAGE_PAGE_SIZE)
        || header.executable_size > header.code_size
    {
        return Err(ImageError::MalformedTables("invalid header code range"));
    }

    let code = &header.code;
    let end_of_constants = u64::from(code.constants_offset) + u64::from(code.constants_size);
    let end_of_wasm =
        u64::from(code.web_assembly_code_offset) + u64::from(code.web_assembly_code_size);
    let end_of_ffi = u64::from(code.ffi_code_offset) + u64::from(code.ffi_code_size);

    let has_valid_constants = header.executable_size <= u64::from(code.constants_offset)
        || (code.ffi_code_size == 0
            && code.ffi_code_offset <= code.constants_offset
            && end_of_constants <= header.executable_size
            && u64::from(code.reg_exp_code_offset) == header.executable_size);

    let has_valid_parts = code.functions_end <= code.web_assembly_code_offset
        && end_of_wasm <= u64::from(code.ffi_code_offset)
        && end_of_ffi <= u64::from(code.reg_exp_code_offset)
        && u64::from(code.reg_exp_code_offset) <= header.executable_size
        && has_valid_constants
        && end_of_constants <= header.code_size
        && (code.ffi_code_size == 0
            || u64::from(code.ffi_code_offset).is_multiple_of(MIN_IMAGE_PAGE_SIZE));

    if !has_valid_parts {
        return Err(ImageError::MalformedTables("invalid ImageCodeRanges"));
    }
    Ok(())
}

fn validate_sections(header: &ImageHeader, form: ImageForm) -> Result<(), ImageError> {
    let mut end = size_of::<ImageHeader>() as u64;
    for section in ImageSection::ALL {
        let range = header.sections[section as usize];
        let range_end = u64::from(range.offset) + u64::from(range.size);
        if !(range.offset as usize).is_multiple_of(IMAGE_SECTION_ALIGNMENT)
            || u64::from(range.offset) < end
            || range_end > header.code_offset
        {
            return Err(ImageError::MalformedTables(
                "section misaligned, overlapping, or past codeOffset",
            ));
        }
        let elem_size = section.element_size(form);
        if !(range.size as usize).is_multiple_of(elem_size) {
            return Err(ImageError::MalformedTables(
                "section size not a multiple of element size",
            ));
        }
        end = range_end;
    }
    Ok(())
}

/// Checks whether `file` at `at` starts with a plausible `BUNAOT01` image header
/// (`AOTStoredStrings.cpp:430-439`).
#[must_use]
pub fn is_image_header_at(file: &[u8], at: usize) -> bool {
    const MIN_ALIGN: usize = 512;
    const HEADER_PREFIX_SIZE: usize = offset_of!(ImageHeader, options);
    if !at.is_multiple_of(MIN_ALIGN) || file.len().saturating_sub(at) < HEADER_PREFIX_SIZE {
        return false;
    }
    if !file[at..].starts_with(IMAGE_MAGIC_BYTES) {
        return false;
    }
    let size = u64::from_le_bytes([
        file[at + 32],
        file[at + 33],
        file[at + 34],
        file[at + 35],
        file[at + 36],
        file[at + 37],
        file[at + 38],
        file[at + 39],
    ]);
    let code_offset = u64::from_le_bytes([
        file[at + 40],
        file[at + 41],
        file[at + 42],
        file[at + 43],
        file[at + 44],
        file[at + 45],
        file[at + 46],
        file[at + 47],
    ]);
    size > 0
        && size.is_multiple_of(MIN_IMAGE_PAGE_SIZE)
        && code_offset > 0
        && code_offset.is_multiple_of(MIN_IMAGE_PAGE_SIZE)
        && code_offset < size
        && size <= (file.len() - at) as u64
}

/// Scans `file` at 512-byte boundaries and returns the offsets of all embedded `BUNAOT01` images.
#[must_use]
pub fn find_image_offsets(file: &[u8]) -> Vec<usize> {
    let mut offsets = Vec::new();
    let mut at = 0usize;
    while at + size_of::<u64>() <= file.len() {
        if is_image_header_at(file, at) {
            offsets.push(at);
        }
        at += 512;
    }
    offsets
}

#[cfg(test)]
#[path = "format_tests.rs"]
mod tests;
