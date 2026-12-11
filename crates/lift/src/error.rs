//! Error types for CFG lifting, IR structuring, pseudo-JS printing, and evaluation.

use thiserror::Error;

/// Errors returned by `bun-aot-lift`.
#[derive(Debug, Error)]
pub enum LiftError {
    /// Underlying AOT image parsing failed.
    #[error("image error: {0}")]
    Image(#[from] bun_aot_image::ImageError),

    /// Underlying symbol recovery failed.
    #[error("symbols error: {0}")]
    Symbols(#[from] bun_aot_symbols::SymbolsError),

    /// Pattern matching failed.
    #[error("pattern error: {0}")]
    Patterns(#[from] bun_aot_patterns::PatternError),

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Function code offsets exceeded the image code buffer.
    #[error("function code range {start:#x}..{end:#x} out of bounds for code length {code_len:#x}")]
    CodeRangeOutOfBounds {
        /// Function start byte offset.
        start: u32,
        /// Function end byte offset.
        end: u32,
        /// Image code buffer length.
        code_len: usize,
    },

    /// No `BUNAOT01` images were found in the target executable.
    #[error("no BUNAOT01 images found in {0}")]
    NoImages(String),

    /// Failed to read or scan JS/TS source for evaluation.
    #[error("invalid evaluation source: {0}")]
    InvalidEvalSource(String),
}
