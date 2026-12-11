//! Error types for symbol, call-target, constant, and disassembly resolution.

use bun_aot_image::ImageError;
use thiserror::Error;

/// Errors returned by `bun-aot-symbols` when cataloging or disassembling an AOT image.
#[derive(Debug, Error)]
pub enum SymbolsError {
    /// Underlying container or `BUNAOT01` image parsing error.
    #[error(transparent)]
    Image(#[from] ImageError),

    /// An image header or section contains out-of-range or inconsistent offsets.
    #[error("invalid symbol table or code range: {0}")]
    InvalidTable(&'static str),

    /// A requested function selector (`--function <name|index|address>`) did not match.
    #[error("function not found: {0}")]
    FunctionNotFound(String),

    /// Multiple functions matched `--function` when only one was expected, or ambiguous address.
    #[error(
        "out-of-bounds function code range [{start:#x}..{end:#x}) for code length {code_len:#x}"
    )]
    CodeRangeOutOfBounds {
        /// Start byte offset within the image code region.
        start: u32,
        /// End byte offset within the image code region.
        end: u32,
        /// Total size of the image code region in bytes.
        code_len: usize,
    },
}
