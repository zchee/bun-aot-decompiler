//! Parsers for `BUNAOT*` runtime description records embedded in `.bun_aot` / `__TEXT,__bun_aot` / `.bunaot`.

use std::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable, pod_read_unaligned};
use serde::Serialize;

use crate::error::ImageError;

/// Magic tag for the engine runtime description record (`"BUNAOTRT"`).
pub const MAGIC_RUNTIME: [u8; 8] = *b"BUNAOTRT";

/// Magic tag for the host revision description record (`"BUNAOTHO"`).
pub const MAGIC_HOST: [u8; 8] = *b"BUNAOTHO";

/// Magic tag for the builtin table hash record (`"BUNAOTTB"`).
pub const MAGIC_BUILTIN_TABLE: [u8; 8] = *b"BUNAOTTB";

/// Magic tag for the left-out build flags record (`"BUNAOTLO"`).
pub const MAGIC_LEFT_OUT: [u8; 8] = *b"BUNAOTLO";

const RECORD_HEADER_SIZE: usize = 12;

/// Fixed 32-byte header of `JSC::AOT::RuntimeDescription` (`BUNAOTRT`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct RuntimeDescriptionHeader {
    /// Magic bytes (`"BUNAOTRT"`, little-endian `0x5452544f414e5542`).
    pub magic: [u8; 8],
    /// Total byte size of the record including all trailing `u32` facts.
    pub size: u32,
    /// Number of `u32` runtime facts following this header.
    pub number_of_facts: u32,
    /// Bitmask of target CPU features (`CPUFeatureSet`).
    pub cpu_features: u64,
    /// Target architecture (`0 = ARM64`, `1 = X86_64`).
    pub architecture: u8,
    /// Target operating system (`BuiltinPlatform`).
    pub platform: u8,
    /// Image form (`0 = Absolute`, `1 = PositionIndependent`).
    pub image_form: u8,
    /// Build checks bitmask (`bit 0 = Assertions`, `bit 1 = AddressSanitizer`).
    pub checks: u8,
    /// Image format version (must be `5` for format-5 images).
    pub image_format_version: u32,
}

const _: () = assert!(size_of::<RuntimeDescriptionHeader>() == 32);
const _: () = assert!(offset_of!(RuntimeDescriptionHeader, image_form) == 26);
const _: () = assert!(offset_of!(RuntimeDescriptionHeader, image_format_version) == 28);

/// Raw 56-byte `HostDescription` record (`BUNAOTHO`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HostDescriptionRaw {
    /// Magic bytes (`"BUNAOTHO"`).
    pub kind: [u8; 8],
    /// Record byte size (`56`).
    pub size: u32,
    /// Reserved field (`0`).
    pub reserved: u32,
    /// NUL-padded Bun git revision string.
    pub revision: [u8; 40],
}

// SAFETY: `HostDescriptionRaw` is `#[repr(C)]` containing `[u8; 8]`, two `u32`s, and `[u8; 40]`
// summing to `56` bytes with zero padding bytes.
unsafe impl Zeroable for HostDescriptionRaw {}
// SAFETY: Every byte pattern is valid for `[u8; N]` and `u32`, and no padding exists.
unsafe impl Pod for HostDescriptionRaw {}

const _: () = assert!(size_of::<HostDescriptionRaw>() == 56);
const _: () = assert!(offset_of!(HostDescriptionRaw, revision) == 16);

/// 24-byte `BuiltinTableDescription` record (`BUNAOTTB`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct BuiltinTableDescription {
    /// Magic bytes (`"BUNAOTTB"`, little-endian `0x4254544f414e5542`).
    pub magic: [u8; 8],
    /// Record byte size (`24`).
    pub size: u32,
    /// Hash of builtin token names in table order.
    pub hash_of_builtin_tokens: u32,
    /// Hash of the builtin table.
    pub hash_of_table: u32,
    /// Hash of host native bindings.
    pub hash_of_host_bindings: u32,
}

const _: () = assert!(size_of::<BuiltinTableDescription>() == 24);

/// 16-byte `DescribedBuild` record (`BUNAOTLO`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct LeftOutDescription {
    /// Magic bytes (`"BUNAOTLO"`).
    pub kind: [u8; 8],
    /// Record byte size (`16`).
    pub size: u32,
    /// Bitmask of omitted features (`bit 0 = foreign calls`, `bit 1 = code from strings`).
    pub left_out: u32,
}

const _: () = assert!(size_of::<LeftOutDescription>() == 16);

/// Parsed `BUNAOTRT` engine runtime description and its trailing facts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct EngineRuntimeDescription {
    /// Fixed 32-byte header.
    pub header: RuntimeDescriptionHeader,
    /// Decoded `u32` runtime facts.
    #[serde(skip_serializing)]
    pub facts: Vec<u32>,
}

/// Parsed `BUNAOTHO` host revision description.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HostDescription {
    /// Bun revision string extracted from the NUL-padded 40-byte field.
    pub revision: String,
    /// Reserved word in the record header.
    pub reserved: u32,
}

/// Parsed `BUNAOTLO` flags indicating omitted runtime capabilities.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LeftOutFlags {
    /// Raw bitmask value.
    pub raw: u32,
    /// Whether foreign calls (FFI) remain enabled in the build.
    pub has_foreign_calls: bool,
    /// Whether dynamic code generation from strings remains enabled in the build.
    pub has_code_from_strings: bool,
}

impl LeftOutFlags {
    const FOREIGN_CALLS_OMITTED: u32 = 1 << 0;
    const CODE_FROM_STRINGS_OMITTED: u32 = 1 << 1;

    /// Constructs `LeftOutFlags` from the raw `left_out` word.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            raw,
            has_foreign_calls: (raw & Self::FOREIGN_CALLS_OMITTED) == 0,
            has_code_from_strings: (raw & Self::CODE_FROM_STRINGS_OMITTED) == 0,
        }
    }
}

/// Unrecognized `BUNAOT*` record preserved for diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UnknownDescriptionRecord {
    /// 8-byte record tag rendered lossily as UTF-8.
    pub kind: String,
    /// Byte size declared by the record header.
    pub size: u32,
}

/// All `BUNAOT*` records parsed from the runtime description section.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RuntimeDescription {
    /// Engine description (`BUNAOTRT`), if present.
    pub engine: Option<EngineRuntimeDescription>,
    /// Host revision (`BUNAOTHO`), if present.
    pub host: Option<HostDescription>,
    /// Builtin table hashes (`BUNAOTTB`), if present.
    pub builtin_table: Option<BuiltinTableDescription>,
    /// Build omission flags (`BUNAOTLO`), if present.
    pub left_out: Option<LeftOutFlags>,
    /// Any additional records with unrecognized `BUNAOT*` tags.
    pub other_records: Vec<UnknownDescriptionRecord>,
}

impl RuntimeDescription {
    /// Parses all 8-byte aligned `BUNAOT*` records from a runtime description section.
    ///
    /// # Errors
    /// Returns [`ImageError::MalformedRuntimeDescription`] if a record header declares a size
    /// smaller than 12 bytes, exceeds the remaining section slice, or has an inconsistent payload
    /// size for a known record type.
    pub fn parse(section: &[u8]) -> Result<Self, ImageError> {
        let mut parsed = Self::default();
        let mut rest = section;

        while rest.len() >= RECORD_HEADER_SIZE {
            // AddressSanitizer can insert 8-byte zero redzones between linker-placed records.
            if rest[..8] == [0; 8] {
                rest = &rest[8..];
                continue;
            }
            let size = u32::from_le_bytes([rest[8], rest[9], rest[10], rest[11]]) as usize;
            if size < RECORD_HEADER_SIZE || size > rest.len() {
                return Err(ImageError::MalformedRuntimeDescription(
                    "record size out of bounds",
                ));
            }
            let record = &rest[..size];
            let kind: [u8; 8] = [
                record[0], record[1], record[2], record[3], record[4], record[5], record[6],
                record[7],
            ];
            match kind {
                MAGIC_RUNTIME => parsed.engine = Some(parse_engine(record)?),
                MAGIC_HOST => parsed.host = Some(parse_host(record)?),
                MAGIC_BUILTIN_TABLE => parsed.builtin_table = Some(parse_builtin_table(record)?),
                MAGIC_LEFT_OUT => parsed.left_out = Some(parse_left_out(record)?),
                _ => parsed.other_records.push(UnknownDescriptionRecord {
                    kind: String::from_utf8_lossy(&kind).into_owned(),
                    size: size as u32,
                }),
            }
            let padded = size.next_multiple_of(8);
            rest = rest.get(padded..).unwrap_or(&[]);
        }

        Ok(parsed)
    }
}

fn parse_engine(record: &[u8]) -> Result<EngineRuntimeDescription, ImageError> {
    if record.len() < size_of::<RuntimeDescriptionHeader>() {
        return Err(ImageError::MalformedRuntimeDescription(
            "BUNAOTRT shorter than 32-byte header",
        ));
    }
    let header: RuntimeDescriptionHeader =
        pod_read_unaligned(&record[..size_of::<RuntimeDescriptionHeader>()]);
    let expected_size = size_of::<RuntimeDescriptionHeader>()
        .checked_add((header.number_of_facts as usize).saturating_mul(size_of::<u32>()))
        .ok_or(ImageError::MalformedRuntimeDescription(
            "BUNAOTRT fact count overflow",
        ))?;
    if record.len() != expected_size {
        return Err(ImageError::MalformedRuntimeDescription(
            "BUNAOTRT size does not match header + number_of_facts",
        ));
    }
    let facts_bytes = &record[size_of::<RuntimeDescriptionHeader>()..];
    let mut facts = Vec::with_capacity(header.number_of_facts as usize);
    for &chunk in facts_bytes.as_chunks::<{ size_of::<u32>() }>().0 {
        facts.push(u32::from_le_bytes(chunk));
    }
    Ok(EngineRuntimeDescription { header, facts })
}

fn parse_host(record: &[u8]) -> Result<HostDescription, ImageError> {
    if record.len() < size_of::<HostDescriptionRaw>() {
        return Err(ImageError::MalformedRuntimeDescription(
            "BUNAOTHO shorter than 56 bytes",
        ));
    }
    let raw: HostDescriptionRaw = pod_read_unaligned(&record[..size_of::<HostDescriptionRaw>()]);
    let end = raw
        .revision
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(raw.revision.len());
    let revision = String::from_utf8_lossy(&raw.revision[..end]).into_owned();
    Ok(HostDescription {
        revision,
        reserved: raw.reserved,
    })
}

fn parse_builtin_table(record: &[u8]) -> Result<BuiltinTableDescription, ImageError> {
    if record.len() < size_of::<BuiltinTableDescription>() {
        return Err(ImageError::MalformedRuntimeDescription(
            "BUNAOTTB shorter than 24 bytes",
        ));
    }
    Ok(pod_read_unaligned(
        &record[..size_of::<BuiltinTableDescription>()],
    ))
}

fn parse_left_out(record: &[u8]) -> Result<LeftOutFlags, ImageError> {
    if record.len() < size_of::<LeftOutDescription>() {
        return Err(ImageError::MalformedRuntimeDescription(
            "BUNAOTLO shorter than 16 bytes",
        ));
    }
    let raw: LeftOutDescription = pod_read_unaligned(&record[..size_of::<LeftOutDescription>()]);
    Ok(LeftOutFlags::from_raw(raw.left_out))
}

#[cfg(test)]
#[path = "runtime_desc_tests.rs"]
mod tests;
