//! Zero-copy parser, validator, and inspector for format-5 Bun AOT executables and images.
//!
//! Supported executable containers:
//! - Mach-O 64-bit (`__BUN,__bun`, `__TEXT,__bun_aot`)
//! - ELF 64-bit (`.bun` / `PT_BUN_PAYLOAD`, `.bun_aot`)
//! - PE32+ (`.bun`, `.bunaot`)
//!
//! # Example
//!
//! ```rust
//! use bun_aot_image::coded_texts::CodedTexts;
//!
//! let empty = CodedTexts::parse(&[], 0)?;
//! assert!(empty.is_empty());
//! # Ok::<(), bun_aot_image::error::ImageError>(())
//! ```

pub mod carrier;
pub mod coded_texts;
pub mod error;
pub mod format;
pub mod inspect;
pub mod program_tables;
pub mod runtime_desc;
pub mod standalone;
pub mod stored_strings;

pub use error::ImageError;
pub use format::{AotImage, ImageForm, ImageHeader, ImageSection};
pub use inspect::{InspectReport, MappedExecutable, inspect_bytes, inspect_executable};
pub use stored_strings::{
    StoredStringsSummary, write_all_stored_strings_jsonl, write_image_stored_strings_jsonl,
};
