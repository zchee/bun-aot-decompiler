//! Error types for pattern recognition and corpus evaluation.

use thiserror::Error;

/// Errors returned by [`crate::matcher`], [`crate::shared_stubs`], and [`crate::eval`].
#[derive(Debug, Error)]
pub enum PatternError {
    /// Underlying AOT image parsing failed.
    #[error("image error: {0}")]
    Image(#[from] bun_aot_image::ImageError),

    /// Underlying symbol recovery failed.
    #[error("symbols error: {0}")]
    Symbols(#[from] bun_aot_symbols::SymbolsError),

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

    /// Filesystem I/O failure during corpus loading or evaluation.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Failed to parse a `testaot` ranges, units, or emit artifact.
    #[error("invalid testaot output in {path}: {detail}")]
    InvalidGroundTruth {
        /// Path or label of the artifact.
        path: String,
        /// Description of the parse failure.
        detail: String,
    },

    /// No `BUNAOT01` images were found in the target executable.
    #[error("no BUNAOT01 images found in {0}")]
    NoImages(String),
}
