//! Error types for parsing and validating format-5 Bun AOT executables and images.

use thiserror::Error;

/// Errors returned when mapping, validating, or decoding a Bun AOT executable or image.
#[derive(Debug, Error)]
pub enum ImageError {
    /// Underlying filesystem or memory-mapping failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Executable container is not a supported 64-bit Mach-O, ELF, or PE binary.
    #[error("unrecognized or unsupported executable format")]
    UnrecognizedExecutable,

    /// Executable headers, load commands, or section tables are malformed or out of bounds.
    #[error("malformed executable container headers: {0}")]
    MalformedContainer(&'static str),

    /// Expected standalone graph trailer or runtime description section was not found.
    #[error("missing executable section or trailer: {0}")]
    MissingSection(&'static str),

    /// Standalone module graph payload or compiled program record is truncated or corrupt.
    #[error("corrupted standalone module graph: {0}")]
    CorruptedStandaloneGraph(&'static str),

    /// `BUNAOT*` runtime description record is truncated or malformed.
    #[error("malformed runtime description record: {0}")]
    MalformedRuntimeDescription(&'static str),

    /// AOT image magic (`BUNAOT01`) was not found or failed header validation.
    #[error("invalid or missing AOT image header")]
    InvalidImageHeader,

    /// AOT image format version does not match format 5.
    #[error("unsupported AOT image format version {found} (expected 5)")]
    UnsupportedFormatVersion {
        /// Format version stored in the image header.
        found: u32,
    },

    /// AOT image section or code range failed `hasWellFormedTables` invariants.
    #[error("malformed AOT image tables: {0}")]
    MalformedTables(&'static str),

    /// ProgramTables (`CYPD`) header or one of its 103 `TableRange` entries is out of bounds.
    #[error("malformed program tables: {0}")]
    MalformedProgramTables(&'static str),

    /// Prefix code or `CodedTexts` stream is truncated or invalid.
    #[error("corrupted prefix-coded text stream: {0}")]
    CorruptedCodedText(&'static str),

    /// Stored string table or source table entry lies out of bounds.
    #[error("corrupted stored strings: {0}")]
    CorruptedStoredStrings(&'static str),
}
