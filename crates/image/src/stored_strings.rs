//! Stored-string table decoding (`ImageStringWord`, `ImageStringRecord`, `ImageStringHeader`,
//! `ImageListedString`, `ImagePlacedString`, `CodedTexts`, `QuotedSourceRow`, and
//! `FunctionSourceEntry`) and deterministic JSONL serialization matching `AOTStoredStrings.cpp`.

use std::collections::HashSet;
use std::io::Write;
use std::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable, pod_read_unaligned};
use serde::Serialize;

use crate::coded_texts::CodedTexts;
use crate::error::ImageError;
use crate::format::{
    AotImage, ImageForm, ImageSection, SIZE_OF_IMAGE_STRING_HEADER, SIZE_OF_IMAGE_STRING_RECORD,
    find_image_offsets,
};
use crate::program_tables::{
    FunctionSourceEntry, FunctionSources, ProgramTableIndex, QuotedSourceGroupData, QuotedSourceRow,
};

const IMAGE_STRING_LENGTH_BITS: u32 = 8;
const IMAGE_STRING_LENGTH_MASK: u32 = (1u32 << IMAGE_STRING_LENGTH_BITS) - 1;
const IMAGE_STRING_HASH_MASK: u32 = (1u32 << 24) - 1;
const IMAGE_STRING_IS_16BIT_FLAG: u32 = 1u32 << 24;
const IMAGE_STRING_IS_ATOM_FLAG: u32 = 1u32 << 25;
const IMAGE_STRING_HAS_IDENTIFIER_NUMBER_FLAG: u32 = 1u32 << 26;
const IMAGE_STRING_HAS_NO_HEADER_FLAG: u32 = 1u32 << 27;
const IMAGE_STRING_HAS_TEXT_FLAG: u32 = 1u32 << 28;
const IMAGE_STRING_HAS_LISTED_HASH_FLAG: u32 = 1u32 << 29;
const IMAGE_STRING_IS_CODED_FLAG: u32 = 1u32 << 31;

const IMAGE_PLACED_STRING_LENGTH_BITS: u32 = 7;
const IMAGE_PLACED_STRING_LENGTH_MASK: u32 = (1u32 << IMAGE_PLACED_STRING_LENGTH_BITS) - 1;

/// `WTF::StringImpl::s_hashFlag8BitBuffer` (`1 << 2`).
const STRING_IMPL_FLAG_IS_8BIT: u32 = 1u32 << 2;

/// 8-byte `JSC::AOT::ImageLongString` range inside `ImageSection::Text`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageLongString {
    /// Byte offset from the start of `ImageSection::Text`.
    pub offset: u32,
    /// Character count (bytes for Latin-1, `u16` code units for UTF-16LE).
    pub length: u32,
}

const _: () = assert!(size_of::<ImageLongString>() == 8);

/// 4-byte `JSC::AOT::ImageStringWord` packing flags and a table index / inline code.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageStringWord {
    /// Packed `ImageStringWord` flags and 24-bit index/hash.
    pub bits: u32,
}

const _: () = assert!(size_of::<ImageStringWord>() == 4);

impl ImageStringWord {
    /// Constructs a synthetic `ImageStringWord` for identifier index `number`.
    #[must_use]
    pub const fn of_identifier(number: u32) -> Self {
        Self {
            bits: IMAGE_STRING_HAS_TEXT_FLAG
                | IMAGE_STRING_IS_ATOM_FLAG
                | IMAGE_STRING_HAS_IDENTIFIER_NUMBER_FLAG
                | number,
        }
    }

    /// Constructs a synthetic `ImageStringWord` for placed string constant index `number`.
    #[must_use]
    pub const fn of_placed_constant(number: u32) -> Self {
        Self {
            bits: IMAGE_STRING_HAS_TEXT_FLAG
                | IMAGE_STRING_HAS_NO_HEADER_FLAG
                | IMAGE_STRING_IS_CODED_FLAG
                | IMAGE_STRING_HAS_LISTED_HASH_FLAG
                | number,
        }
    }

    /// Returns `true` when this word refers to stored string text.
    #[must_use]
    pub const fn has_text(self) -> bool {
        self.bits != 0
    }

    /// Returns `true` when the referenced text uses UTF-16LE code units.
    #[must_use]
    pub const fn is_16_bit(self) -> bool {
        (self.bits & IMAGE_STRING_IS_16BIT_FLAG) != 0
    }

    /// Returns `true` when this word references an entry in `ImageSection::StringHeaders`.
    #[must_use]
    pub const fn has_header(self) -> bool {
        self.has_text() && (self.bits & IMAGE_STRING_HAS_NO_HEADER_FLAG) == 0
    }

    /// 24-bit index into `StringHeaders`, `LongStrings`, or placed constants.
    #[must_use]
    pub const fn number(self) -> u32 {
        self.bits & IMAGE_STRING_HASH_MASK
    }
}

/// 8-byte `JSC::AOT::ImageStringRecord` used when `ImageForm == PositionIndependent`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageStringRecord {
    /// Inline `{ offset << 8 | length }` when `(range_or_index & 0xff) != 0`, or `(index << 8)`
    /// into `ImageSection::LongStrings`.
    pub range_or_index: u32,
    /// Packed `ImageString` flags and 24-bit hash.
    pub hash_and_flags: u32,
}

const _: () = assert!(size_of::<ImageStringRecord>() == SIZE_OF_IMAGE_STRING_RECORD);

impl ImageStringRecord {
    /// Returns `true` when this record carries stored text.
    #[must_use]
    pub const fn has_text(self) -> bool {
        self.hash_and_flags != 0
    }

    /// Returns `true` when characters are UTF-16LE code units.
    #[must_use]
    pub const fn is_16_bit(self) -> bool {
        (self.hash_and_flags & IMAGE_STRING_IS_16BIT_FLAG) != 0
    }
}

/// 24-byte `JSC::AOT::ImageStringHeader` (layout-compatible with `WTF::StringImpl`) used when
/// `ImageForm == Absolute`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize)]
pub struct ImageStringHeader {
    /// Static `StringImpl` reference count bits.
    pub ref_count: u32,
    /// Character count.
    pub length: u32,
    /// Absolute address of character data in the target image's address space.
    pub characters: u64,
    /// `WTF::StringImpl` hash and flag bits.
    pub hash_and_flags: u32,
    /// Trailing padding matching 64-bit `StringImpl`.
    pub unused: u32,
}

const _: () = assert!(size_of::<ImageStringHeader>() == SIZE_OF_IMAGE_STRING_HEADER);
const _: () = assert!(offset_of!(ImageStringHeader, length) == 4);
const _: () = assert!(offset_of!(ImageStringHeader, characters) == 8);
const _: () = assert!(offset_of!(ImageStringHeader, hash_and_flags) == 16);

impl ImageStringHeader {
    /// Returns `true` when characters are stored as Latin-1 bytes (`WTF::StringImpl::is8Bit`).
    #[must_use]
    pub const fn is_8_bit(self) -> bool {
        (self.hash_and_flags & STRING_IMPL_FLAG_IS_8BIT) != 0
    }
}

/// Summary statistics produced while scanning and dumping stored strings from an executable.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct StoredStringsSummary {
    /// Number of `BUNAOT01` images discovered in the executable.
    pub image_count: usize,
    /// Total string entries emitted across all images and sections.
    pub string_count: usize,
    /// Total uncovered gap records emitted.
    pub uncovered_count: usize,
    /// Number of uncovered gaps containing at least one non-zero byte.
    pub non_zero_uncovered_count: usize,
}

/// Scans `file_bytes` for all embedded format-5 `BUNAOT01` images and writes stored-strings JSONL
/// records to `writer` matching `bun --aot-stored-strings-json`.
///
/// # Errors
/// Returns [`ImageError`] if an image header or stored-string table fails validation, or if writing
/// to `writer` fails.
pub fn write_all_stored_strings_jsonl(
    file_bytes: &[u8],
    writer: &mut dyn Write,
) -> Result<StoredStringsSummary, ImageError> {
    let offsets = find_image_offsets(file_bytes);
    let mut summary = StoredStringsSummary {
        image_count: offsets.len(),
        ..StoredStringsSummary::default()
    };

    for (image_index, &image_offset) in offsets.iter().enumerate() {
        let image = AotImage::parse(&file_bytes[image_offset..])?;
        write_image_stored_strings_jsonl(
            &image,
            image_index,
            image_offset as u64,
            writer,
            &mut summary,
        )?;
    }

    Ok(summary)
}

/// Writes stored-strings JSONL lines for a single parsed [`AotImage`] located at `image_offset`
/// within the backing executable file.
///
/// # Errors
/// Returns [`ImageError`] if any string table or `ProgramTables` source entry is out of bounds or
/// malformed, or if `writer` returns an I/O error.
pub fn write_image_stored_strings_jsonl(
    image: &AotImage<'_>,
    image_index: usize,
    image_offset: u64,
    writer: &mut dyn Write,
    summary: &mut StoredStringsSummary,
) -> Result<(), ImageError> {
    let header = image.header();
    let image_bytes = image.bytes();

    writeln!(
        writer,
        "{{\"type\":\"image\",\"image\":{image_index},\"offset\":{image_offset},\"length\":{},\"format\":{}}}",
        header.size, header.format_version
    )?;

    let bytes_of_words = image.section_bytes(ImageSection::Strings);
    let bytes_of_listed = image.section_bytes(ImageSection::LongStrings);
    let bytes_of_headers = image.section_bytes(ImageSection::StringHeaders);
    let bytes_of_constants = image.section_bytes(ImageSection::StringConstants);
    let text = image.section_bytes(ImageSection::Text);

    let number_of_placed = header.numbers.number_of_placed_constants as usize;
    let constants_count = bytes_of_constants.len() / size_of::<u32>();
    if 2 * number_of_placed > constants_count {
        return Err(ImageError::CorruptedStoredStrings(
            "numberOfPlacedConstants exceeds StringConstants",
        ));
    }
    let number_of_constants = constants_count - number_of_placed;

    let number_of_words = header.numbers.number_of_string_words as usize;
    let words_byte_len = number_of_words * size_of::<u32>();
    if words_byte_len > bytes_of_words.len() {
        return Err(ImageError::CorruptedStoredStrings(
            "numberOfStringWords exceeds Strings section",
        ));
    }
    let bytes_of_coded_texts = &bytes_of_words[words_byte_len..];
    let coded_texts = CodedTexts::parse(
        bytes_of_coded_texts,
        header.numbers.number_of_coded_texts as usize,
    )?;

    let has_records = image.form() == ImageForm::PositionIndependent;
    let text_sec_offset = u64::from(header.sections[ImageSection::Text as usize].offset);
    let address_of_text = header.address.wrapping_add(text_sec_offset);
    let text_file_offset = image_offset + text_sec_offset;

    writeln!(
        writer,
        "{{\"type\":\"section\",\"image\":{image_index},\"section\":\"Text\",\"offset\":{text_file_offset},\"length\":{}}}",
        text.len()
    )?;

    let end_of_identifiers = header.numbers.end_of_identifiers as usize;
    let end_of_words = end_of_identifiers + number_of_words;
    let header_elem_size = if has_records {
        SIZE_OF_IMAGE_STRING_RECORD
    } else {
        SIZE_OF_IMAGE_STRING_HEADER
    };
    let header_count = bytes_of_headers.len() / header_elem_size;

    let mut seen_bits = HashSet::with_capacity(end_of_words + number_of_constants);
    let mut text_covered: Vec<(u64, u64)> = Vec::with_capacity(end_of_words + number_of_constants);
    let mut json_buf = String::with_capacity(256);

    for index in 0..(end_of_words + number_of_constants) {
        let is_placed = index >= end_of_words && (index - end_of_words) < number_of_placed;
        let word = if is_placed {
            ImageStringWord::of_placed_constant((index - end_of_words) as u32)
        } else if index < end_of_identifiers {
            ImageStringWord::of_identifier(index as u32)
        } else if index < end_of_words {
            read_string_word(bytes_of_words, index - end_of_identifiers)
        } else {
            read_string_word(bytes_of_constants, index - end_of_words)
        };

        if !word.has_text() || !seen_bits.insert(word.bits) {
            continue;
        }

        let mut is_16_bit = word.is_16_bit();
        let mut range = ImageLongString::default();

        if is_placed {
            let placed_word = read_u32_le(bytes_of_constants, word.number() as usize);
            range = ImageLongString {
                offset: placed_word >> IMAGE_PLACED_STRING_LENGTH_BITS,
                length: placed_word & IMAGE_PLACED_STRING_LENGTH_MASK,
            };
        } else if !word.has_header() {
            range = read_listed_string(bytes_of_listed, word.number() as usize)?;
        } else {
            let num = word.number() as usize;
            if num >= header_count {
                return Err(ImageError::CorruptedStoredStrings(
                    "string header index out of bounds",
                ));
            }
            if has_records {
                let rec_off = num * SIZE_OF_IMAGE_STRING_RECORD;
                let record: ImageStringRecord = pod_read_unaligned(
                    &bytes_of_headers[rec_off..rec_off + SIZE_OF_IMAGE_STRING_RECORD],
                );
                is_16_bit = record.is_16_bit();
                let inline_len = record.range_or_index & IMAGE_STRING_LENGTH_MASK;
                if inline_len != 0 {
                    range = ImageLongString {
                        offset: record.range_or_index >> IMAGE_STRING_LENGTH_BITS,
                        length: inline_len,
                    };
                } else if record.has_text() {
                    range = read_listed_string(
                        bytes_of_listed,
                        (record.range_or_index >> IMAGE_STRING_LENGTH_BITS) as usize,
                    )?;
                }
            } else {
                let hdr_off = num * SIZE_OF_IMAGE_STRING_HEADER;
                let str_hdr: ImageStringHeader = pod_read_unaligned(
                    &bytes_of_headers[hdr_off..hdr_off + SIZE_OF_IMAGE_STRING_HEADER],
                );
                if str_hdr.length != 0 {
                    is_16_bit = !str_hdr.is_8_bit();
                    let rel_off = str_hdr.characters.wrapping_sub(address_of_text);
                    if rel_off > text.len() as u64 {
                        return Err(ImageError::CorruptedStoredStrings(
                            "ImageStringHeader characters pointer outside Text section",
                        ));
                    }
                    range = ImageLongString {
                        offset: rel_off as u32,
                        length: str_hdr.length,
                    };
                }
            }
        }

        let unit_size = if is_16_bit { 2usize } else { 1usize };
        let byte_len = (range.length as usize).checked_mul(unit_size).ok_or(
            ImageError::CorruptedStoredStrings("string byte length overflow"),
        )?;
        let char_end = (range.offset as usize)
            .checked_add(byte_len)
            .ok_or(ImageError::CorruptedStoredStrings("string end overflow"))?;
        let raw_chars =
            text.get(range.offset as usize..char_end)
                .ok_or(ImageError::CorruptedStoredStrings(
                    "string lies outside Text section",
                ))?;
        if range.length == 0 {
            continue;
        }

        text_covered.push((u64::from(range.offset), char_end as u64));
        json_buf.clear();
        if is_16_bit {
            append_quoted_json_utf16le(&mut json_buf, raw_chars);
            writeln!(
                writer,
                "{{\"type\":\"string\",\"image\":{image_index},\"section\":\"Text\",\"offset\":{},\"length\":{byte_len},\"encoding\":\"utf16le\",\"text\":{json_buf}}}",
                text_file_offset + u64::from(range.offset)
            )?;
        } else {
            append_quoted_json_latin1(&mut json_buf, raw_chars);
            writeln!(
                writer,
                "{{\"type\":\"string\",\"image\":{image_index},\"section\":\"Text\",\"offset\":{},\"length\":{byte_len},\"encoding\":\"latin1\",\"text\":{json_buf}}}",
                text_file_offset + u64::from(range.offset)
            )?;
        }
        summary.string_count += 1;
    }

    if !coded_texts.is_empty() {
        let coded_sec_offset = u64::from(header.sections[ImageSection::Strings as usize].offset)
            + (words_byte_len as u64);
        let coded_file_offset = image_offset + coded_sec_offset;
        writeln!(
            writer,
            "{{\"type\":\"section\",\"image\":{image_index},\"section\":\"coded text\",\"offset\":{coded_file_offset},\"length\":{}}}",
            bytes_of_coded_texts.len()
        )?;

        let decoded = coded_texts.decode_all_parallel()?;
        let mut coded_covered: Vec<(u64, u64)> = Vec::with_capacity(coded_texts.group_count());
        let mut last_group_start = u64::MAX;

        for entry in &decoded {
            let start = entry.group_start_in_coded as u64;
            let end = entry.group_end_in_coded as u64;
            if start != last_group_start {
                coded_covered.push((start, end));
                last_group_start = start;
            }
            json_buf.clear();
            append_quoted_json_latin1(&mut json_buf, &entry.bytes);
            writeln!(
                writer,
                "{{\"type\":\"string\",\"image\":{image_index},\"section\":\"coded text\",\"offset\":{},\"length\":{},\"encoding\":\"coded\",\"text\":{json_buf}}}",
                coded_file_offset + start,
                end - start
            )?;
            summary.string_count += 1;
        }

        emit_uncovered_runs(
            writer,
            image_index,
            "coded text",
            coded_file_offset,
            bytes_of_coded_texts,
            &mut coded_covered,
            summary,
        )?;
    }

    emit_uncovered_runs(
        writer,
        image_index,
        "Text",
        text_file_offset,
        text,
        &mut text_covered,
        summary,
    )?;

    emit_program_table_texts(
        image,
        image_index,
        image_offset,
        image_bytes,
        writer,
        &mut json_buf,
        summary,
    )?;

    Ok(())
}

fn emit_program_table_texts(
    image: &AotImage<'_>,
    image_index: usize,
    image_offset: u64,
    _image_bytes: &[u8],
    writer: &mut dyn Write,
    json_buf: &mut String,
    summary: &mut StoredStringsSummary,
) -> Result<(), ImageError> {
    let tables = image.program_tables();
    let pt_bytes = tables.bytes();
    let pt_sec_offset =
        u64::from(image.header().sections[ImageSection::ProgramTables as usize].offset);

    let quoted_text = tables.table_bytes(ProgramTableIndex::quotedSourceText);
    if !quoted_text.is_empty() {
        let quoted_offset = pt_sec_offset
            + u64::from(
                tables
                    .table_range(ProgramTableIndex::quotedSourceText)
                    .offset,
            );
        let quoted_file_offset = image_offset + quoted_offset;
        writeln!(
            writer,
            "{{\"type\":\"section\",\"image\":{image_index},\"section\":\"quoted text\",\"offset\":{quoted_file_offset},\"length\":{}}}",
            quoted_text.len()
        )?;

        let groups_bytes = tables.table_bytes(ProgramTableIndex::quotedSourceGroups);
        let rows_bytes = tables.table_bytes(ProgramTableIndex::quotedSourceRows);
        let group_count = groups_bytes.len() / size_of::<QuotedSourceGroupData>();
        let mut covered = Vec::new();

        for idx in 0..group_count {
            let group: QuotedSourceGroupData = pod_read_unaligned(
                &groups_bytes[idx * size_of::<QuotedSourceGroupData>()
                    ..(idx + 1) * size_of::<QuotedSourceGroupData>()],
            );
            let first = group.offset_of_rows as usize;
            let end = if idx + 1 < group_count {
                let next: QuotedSourceGroupData = pod_read_unaligned(
                    &groups_bytes[(idx + 1) * size_of::<QuotedSourceGroupData>()
                        ..(idx + 2) * size_of::<QuotedSourceGroupData>()],
                );
                next.offset_of_rows as usize
            } else {
                rows_bytes.len()
            };
            if first > end || end > rows_bytes.len() {
                return Err(ImageError::CorruptedStoredStrings(
                    "quoted source rows lie outside table",
                ));
            }
            let mut cursor = first;
            let mut start = 0i64;
            while cursor < end {
                let row = QuotedSourceRow::read(rows_bytes, &mut cursor)?;
                start += row.start_change;
                if start < 0 || (start as u64) + u64::from(row.length) > quoted_text.len() as u64 {
                    return Err(ImageError::CorruptedStoredStrings(
                        "quoted source span lies outside quotedSourceText",
                    ));
                }
                if row.length == 0 {
                    continue;
                }
                let s = start as usize;
                let e = s + (row.length as usize);
                covered.push((s as u64, e as u64));
                json_buf.clear();
                append_quoted_json_latin1(json_buf, &quoted_text[s..e]);
                writeln!(
                    writer,
                    "{{\"type\":\"string\",\"image\":{image_index},\"section\":\"quoted text\",\"offset\":{},\"length\":{},\"encoding\":\"latin1\",\"text\":{json_buf}}}",
                    quoted_file_offset + (s as u64),
                    row.length
                )?;
                summary.string_count += 1;
            }
        }

        emit_uncovered_runs(
            writer,
            image_index,
            "quoted text",
            quoted_file_offset,
            quoted_text,
            &mut covered,
            summary,
        )?;
    }

    let fn_sources_bytes = tables.table_bytes(ProgramTableIndex::functionSources);
    for chunk in fn_sources_bytes
        .as_chunks::<{ size_of::<FunctionSources>() }>()
        .0
    {
        let sources: FunctionSources = pod_read_unaligned(chunk);
        if sources.number_of_entries == 0 {
            continue;
        }
        let entries_start = sources.entries_offset as usize;
        let entries_len = (sources.number_of_entries as usize)
            .checked_mul(size_of::<FunctionSourceEntry>())
            .ok_or(ImageError::CorruptedStoredStrings(
                "function source entries size overflow",
            ))?;
        let entries_slice = pt_bytes
            .get(entries_start..entries_start + entries_len)
            .ok_or(ImageError::CorruptedStoredStrings(
                "function source entries lie outside ProgramTables",
            ))?;

        let entries_chunks = entries_slice
            .as_chunks::<{ size_of::<FunctionSourceEntry>() }>()
            .0;
        let mut max_end = 0u64;
        for entry_bytes in entries_chunks {
            let entry: FunctionSourceEntry = pod_read_unaligned(entry_bytes);
            max_end = max_end.max(u64::from(entry.end_offset()));
        }
        if max_end > u64::from(sources.source_size) {
            return Err(ImageError::CorruptedStoredStrings(
                "function source extent exceeds sourceSize",
            ));
        }
        let src_start = sources.source_offset as usize;
        let src_end =
            src_start
                .checked_add(max_end as usize)
                .ok_or(ImageError::CorruptedStoredStrings(
                    "function source buffer end overflow",
                ))?;
        let src_text =
            pt_bytes
                .get(src_start..src_end)
                .ok_or(ImageError::CorruptedStoredStrings(
                    "function source buffer lies outside ProgramTables",
                ))?;
        let src_file_offset = image_offset + pt_sec_offset + u64::from(sources.source_offset);

        writeln!(
            writer,
            "{{\"type\":\"section\",\"image\":{image_index},\"section\":\"function text\",\"offset\":{src_file_offset},\"length\":{max_end}}}"
        )?;

        let mut covered = Vec::with_capacity(sources.number_of_entries as usize);
        for entry_bytes in entries_chunks {
            let entry: FunctionSourceEntry = pod_read_unaligned(entry_bytes);
            let s = entry.start_offset();
            let e = entry.end_offset();
            if s >= e {
                continue;
            }
            covered.push((u64::from(s), u64::from(e)));
            json_buf.clear();
            append_quoted_json_utf8_lossy(json_buf, &src_text[s as usize..e as usize]);
            writeln!(
                writer,
                "{{\"type\":\"string\",\"image\":{image_index},\"section\":\"function text\",\"offset\":{},\"length\":{},\"encoding\":\"utf8\",\"text\":{json_buf}}}",
                src_file_offset + u64::from(s),
                e - s
            )?;
            summary.string_count += 1;
        }

        emit_uncovered_runs(
            writer,
            image_index,
            "function text",
            src_file_offset,
            src_text,
            &mut covered,
            summary,
        )?;
    }

    Ok(())
}

fn emit_uncovered_runs(
    writer: &mut dyn Write,
    image_index: usize,
    section_name: &str,
    section_file_offset: u64,
    section_bytes: &[u8],
    covered: &mut [(u64, u64)],
    summary: &mut StoredStringsSummary,
) -> Result<(), ImageError> {
    covered.sort_unstable_by_key(|&(begin, _)| begin);
    let mut end = 0u64;
    let total = section_bytes.len() as u64;

    for &(range_begin, range_end) in covered.iter() {
        if end < range_begin {
            let gap_len = range_begin - end;
            let is_zero = section_bytes[end as usize..range_begin as usize]
                .iter()
                .all(|&b| b == 0);
            writeln!(
                writer,
                "{{\"type\":\"uncovered\",\"image\":{image_index},\"section\":\"{section_name}\",\"offset\":{},\"length\":{gap_len},\"isZero\":{is_zero}}}",
                section_file_offset + end
            )?;
            summary.uncovered_count += 1;
            if !is_zero {
                summary.non_zero_uncovered_count += 1;
            }
        }
        end = end.max(range_end);
    }

    if end < total {
        let gap_len = total - end;
        let is_zero = section_bytes[end as usize..total as usize]
            .iter()
            .all(|&b| b == 0);
        writeln!(
            writer,
            "{{\"type\":\"uncovered\",\"image\":{image_index},\"section\":\"{section_name}\",\"offset\":{},\"length\":{gap_len},\"isZero\":{is_zero}}}",
            section_file_offset + end
        )?;
        summary.uncovered_count += 1;
        if !is_zero {
            summary.non_zero_uncovered_count += 1;
        }
    }

    Ok(())
}

fn read_u32_le(bytes: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_string_word(bytes: &[u8], index: usize) -> ImageStringWord {
    ImageStringWord {
        bits: read_u32_le(bytes, index),
    }
}

fn read_listed_string(listed: &[u8], at: usize) -> Result<ImageLongString, ImageError> {
    let words = listed.len() / size_of::<u32>();
    if at >= words {
        return Err(ImageError::CorruptedStoredStrings(
            "listed string index out of bounds",
        ));
    }
    let word0 = read_u32_le(listed, at);
    let inline_len = word0 & IMAGE_STRING_LENGTH_MASK;
    if inline_len != 0 {
        return Ok(ImageLongString {
            offset: word0 >> IMAGE_STRING_LENGTH_BITS,
            length: inline_len,
        });
    }
    if at + 2 >= words {
        return Err(ImageError::CorruptedStoredStrings(
            "long listed string truncated",
        ));
    }
    Ok(ImageLongString {
        offset: read_u32_le(listed, at + 1),
        length: read_u32_le(listed, at + 2),
    })
}

fn push_json_escaped_char(out: &mut String, ch: char) {
    match ch {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\x08' => out.push_str("\\b"),
        '\x09' => out.push_str("\\t"),
        '\x0A' => out.push_str("\\n"),
        '\x0C' => out.push_str("\\f"),
        '\x0D' => out.push_str("\\r"),
        c if (c as u32) < 0x20 => {
            use std::fmt::Write as _;
            let _ = write!(out, "\\u{:04x}", c as u32);
        }
        c => out.push(c),
    }
}

fn append_quoted_json_latin1(out: &mut String, bytes: &[u8]) {
    out.push('"');
    for &b in bytes {
        push_json_escaped_char(out, char::from(b));
    }
    out.push('"');
}

fn append_quoted_json_utf16le(out: &mut String, bytes: &[u8]) {
    out.push('"');
    let iter = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c));
    for decoded in char::decode_utf16(iter) {
        match decoded {
            Ok(ch) => push_json_escaped_char(out, ch),
            Err(err) => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", err.unpaired_surrogate());
            }
        }
    }
    out.push('"');
}

fn append_quoted_json_utf8_lossy(out: &mut String, bytes: &[u8]) {
    out.push('"');
    let text = String::from_utf8_lossy(bytes);
    for ch in text.chars() {
        push_json_escaped_char(out, ch);
    }
    out.push('"');
}

#[cfg(test)]
#[path = "stored_strings_tests.rs"]
mod tests;
