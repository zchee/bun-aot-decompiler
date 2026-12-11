//! Prefix-coded compressed string table (`CodedTexts` and `PrefixCodes<41>`) decoder.

use std::mem::size_of;

use rayon::prelude::*;

use crate::error::ImageError;

/// Number of strings packed per independently decodable group in `CodedTexts`.
pub const TEXTS_IN_GROUP: usize = 8;

/// Number of Huffman/prefix code tables in `CodedTexts` (`0..40` byte predictors + `40` prefix len).
pub const NUMBER_OF_TEXT_CODES: usize = 41;

/// Number of `u32` place entries at the head of `PrefixCodes<41>` (`41 + 1` sentinel).
pub const NUMBER_OF_CODE_PLACES: usize = NUMBER_OF_TEXT_CODES + 1;

/// Byte length of the `places` header inside `PrefixCodes<41>` (`168` bytes).
pub const PREFIX_CODES_HEADER_SIZE: usize = NUMBER_OF_CODE_PLACES * size_of::<u32>();

/// Maximum bit length of a prefix code (`PrefixCode::maxLength`).
pub const MAX_PREFIX_CODE_BITS: usize = 15;

const UPPERCASE_CODE: usize = 26;
const DIGIT_CODE: usize = 27;
const FIRST_PUNCTUATION_CODE: usize = 28;
const OTHER_BYTE_CODE: usize = 39;
const PREFIX_LENGTH_CODE: usize = 40;

const PUNCTUATION: [u8; 11] = [
    0, b'.', b'(', b')', b'_', b'$', b' ', b'"', b'\'', b'[', b']',
];

const CODE_BY_PREV_BYTE: [u8; 256] = {
    let mut table = [OTHER_BYTE_CODE as u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        table[i] = match b {
            b'a'..=b'z' => b - b'a',
            b'A'..=b'Z' => UPPERCASE_CODE as u8,
            b'0'..=b'9' => DIGIT_CODE as u8,
            _ => {
                let mut code = OTHER_BYTE_CODE as u8;
                let mut p = 0usize;
                while p < PUNCTUATION.len() {
                    if PUNCTUATION[p] == b {
                        code = (FIRST_PUNCTUATION_CODE + p) as u8;
                        break;
                    }
                    p += 1;
                }
                code
            }
        };
        i += 1;
    }
    table
};

/// Decoded single string from `CodedTexts` together with its group byte span inside the
/// `CodedTexts` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedCodedText {
    /// Decoded raw byte sequence (Latin-1 bytes for text strings, or ASCII/UTF-8 bytes).
    pub bytes: Vec<u8>,
    /// Start byte offset of this string's group relative to the start of `CodedTexts`.
    pub group_start_in_coded: usize,
    /// Exclusive end byte offset of this string's group relative to the start of `CodedTexts`.
    pub group_end_in_coded: usize,
}

#[derive(Copy, Clone, Debug)]
struct CodeTableRef {
    short_words_offset: usize,
    end_of_short_words: usize,
    shift: u32,
    short_code_bits: u32,
}

/// Zero-copy validated view over a `CodedTexts` byte slice.
#[derive(Clone, Debug)]
pub struct CodedTexts<'a> {
    bytes: &'a [u8],
    number_of_texts: usize,
    tables: [CodeTableRef; NUMBER_OF_TEXT_CODES],
    end_of_codes: usize,
    first_group_offset: usize,
    group_count: usize,
}

impl<'a> CodedTexts<'a> {
    /// Validates the `PrefixCodes<41>` header and group offset index inside `bytes`.
    ///
    /// Returns an empty view when `number_of_texts == 0`.
    ///
    /// # Errors
    /// Returns [`ImageError::CorruptedCodedText`] if `bytes` is truncated, `places` entries
    /// overflow or go backwards, or the group offset table is out of bounds or non-monotonic.
    pub fn parse(bytes: &'a [u8], number_of_texts: usize) -> Result<Self, ImageError> {
        if number_of_texts == 0 {
            return Ok(Self {
                bytes,
                number_of_texts: 0,
                tables: [CodeTableRef {
                    short_words_offset: 0,
                    end_of_short_words: 0,
                    shift: 49,
                    short_code_bits: 15,
                }; NUMBER_OF_TEXT_CODES],
                end_of_codes: 0,
                first_group_offset: 0,
                group_count: 0,
            });
        }

        if bytes.len() < PREFIX_CODES_HEADER_SIZE {
            return Err(ImageError::CorruptedCodedText(
                "CodedTexts shorter than 168-byte PrefixCodes header",
            ));
        }

        let mut places = [0u32; NUMBER_OF_CODE_PLACES];
        for (i, slot) in places.iter_mut().enumerate() {
            let off = i * 4;
            *slot =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        }

        let end_of_codes = (places[NUMBER_OF_TEXT_CODES] >> 6) as usize;
        if end_of_codes > bytes.len() || end_of_codes < PREFIX_CODES_HEADER_SIZE {
            return Err(ImageError::CorruptedCodedText(
                "PrefixCodes end_of_codes out of bounds",
            ));
        }

        let mut tables = [CodeTableRef {
            short_words_offset: 0,
            end_of_short_words: 0,
            shift: 0,
            short_code_bits: 0,
        }; NUMBER_OF_TEXT_CODES];

        for i in 0..NUMBER_OF_TEXT_CODES {
            let place = places[i];
            let short_words_offset = (place >> 6) as usize;
            let shift = place & 63;
            let short_code_bits = 64 - shift;
            if short_code_bits as usize > MAX_PREFIX_CODE_BITS {
                return Err(ImageError::CorruptedCodedText(
                    "PrefixCode short_code_bits exceeds maxLength (15)",
                ));
            }
            let short_bytes_len = 2usize
                .checked_shl(short_code_bits)
                .ok_or(ImageError::CorruptedCodedText("shortWords size overflow"))?;
            let end_of_short_words = short_words_offset
                .checked_add(short_bytes_len)
                .ok_or(ImageError::CorruptedCodedText("shortWords end overflow"))?;
            if short_words_offset < PREFIX_CODES_HEADER_SIZE || end_of_short_words > end_of_codes {
                return Err(ImageError::CorruptedCodedText(
                    "PrefixCode shortWords table outside PrefixCodes",
                ));
            }
            tables[i] = CodeTableRef {
                short_words_offset,
                end_of_short_words,
                shift,
                short_code_bits,
            };
        }

        let group_count = number_of_texts.div_ceil(TEXTS_IN_GROUP);
        let index_bytes = group_count
            .checked_mul(size_of::<u32>())
            .ok_or(ImageError::CorruptedCodedText("group index size overflow"))?;
        let first_group_offset = end_of_codes
            .checked_add(index_bytes)
            .ok_or(ImageError::CorruptedCodedText("group offset overflow"))?;
        if first_group_offset > bytes.len() {
            return Err(ImageError::CorruptedCodedText(
                "CodedTexts group index extends past section",
            ));
        }

        let mut prev_offset = 0usize;
        for g in 0..group_count {
            let off = end_of_codes + g * 4;
            let rel =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as usize;
            let abs = first_group_offset
                .checked_add(rel)
                .ok_or(ImageError::CorruptedCodedText("group end overflow"))?;
            if abs > bytes.len() || rel < prev_offset {
                return Err(ImageError::CorruptedCodedText(
                    "CodedTexts group offset non-monotonic or out of bounds",
                ));
            }
            prev_offset = rel;
        }

        Ok(Self {
            bytes,
            number_of_texts,
            tables,
            end_of_codes,
            first_group_offset,
            group_count,
        })
    }

    /// Number of compressed strings stored in this section.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.number_of_texts
    }

    /// Returns `true` when zero compressed strings are present.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.number_of_texts == 0
    }

    /// Number of 8-string groups.
    #[must_use]
    pub const fn group_count(&self) -> usize {
        self.group_count
    }

    /// Byte offset inside `bytes` where the `PrefixCodes` table ends and the group index starts.
    #[must_use]
    pub const fn end_of_codes(&self) -> usize {
        self.end_of_codes
    }

    /// Byte offset inside `bytes` where the first compressed group payload begins.
    #[must_use]
    pub const fn first_group_offset(&self) -> usize {
        self.first_group_offset
    }

    /// Returns `(start, end)` byte offsets inside `bytes` for group `group_index`.
    ///
    /// # Errors
    /// Returns [`ImageError::CorruptedCodedText`] if `group_index >= self.group_count()`.
    pub fn group_byte_range(&self, group_index: usize) -> Result<(usize, usize), ImageError> {
        if group_index >= self.group_count {
            return Err(ImageError::CorruptedCodedText("group index out of bounds"));
        }
        let read_rel = |idx: usize| -> usize {
            let off = self.end_of_codes + idx * 4;
            u32::from_le_bytes([
                self.bytes[off],
                self.bytes[off + 1],
                self.bytes[off + 2],
                self.bytes[off + 3],
            ]) as usize
        };
        let start = self.first_group_offset + read_rel(group_index);
        let end = if group_index + 1 < self.group_count {
            self.first_group_offset + read_rel(group_index + 1)
        } else {
            self.bytes.len()
        };
        Ok((start, end))
    }

    /// Decodes every compressed string in group `group_index`.
    ///
    /// # Errors
    /// Returns [`ImageError::CorruptedCodedText`] if `group_index` or the compressed bitstream is
    /// malformed.
    pub fn decode_group(&self, group_index: usize) -> Result<Vec<DecodedCodedText>, ImageError> {
        let (group_start, group_end) = self.group_byte_range(group_index)?;
        let count_in_group =
            TEXTS_IN_GROUP.min(self.number_of_texts - group_index * TEXTS_IN_GROUP);
        let mut reader = PrefixCodeReader::new(&self.bytes[group_start..group_end]);
        let mut out = Vec::with_capacity(count_in_group);
        let mut current = Vec::new();

        for i in 0..count_in_group {
            if i == 0 {
                current.clear();
            } else {
                let prefix_len = reader.read(self.bytes, self.tables[PREFIX_LENGTH_CODE])?;
                if prefix_len >= 256 || prefix_len as usize > current.len() {
                    return Err(ImageError::CorruptedCodedText(
                        "prefix length exceeds previous string or EOF",
                    ));
                }
                current.truncate(prefix_len as usize);
            }

            let mut prev = current.last().copied().unwrap_or(0);
            loop {
                let table = self.tables[CODE_BY_PREV_BYTE[prev as usize] as usize];
                let ch = reader.read(self.bytes, table)?;
                if ch == 0 || ch >= 256 {
                    break;
                }
                prev = ch as u8;
                current.push(prev);
            }

            out.push(DecodedCodedText {
                bytes: current.clone(),
                group_start_in_coded: group_start,
                group_end_in_coded: group_end,
            });
        }

        Ok(out)
    }

    /// Decodes a single string at index `index` (`index < self.len()`).
    ///
    /// # Errors
    /// Returns [`ImageError::CorruptedCodedText`] if `index >= self.len()` or decoding fails.
    pub fn decode_at(&self, index: usize) -> Result<Vec<u8>, ImageError> {
        if index >= self.number_of_texts {
            return Err(ImageError::CorruptedCodedText(
                "coded text index out of bounds",
            ));
        }
        let group_index = index / TEXTS_IN_GROUP;
        let offset_in_group = index % TEXTS_IN_GROUP;
        let mut group = self.decode_group(group_index)?;
        Ok(std::mem::take(&mut group[offset_in_group].bytes))
    }

    /// Decodes all `CodedTexts` entries in parallel across 8-string groups via `rayon`, preserving
    /// index order.
    ///
    /// # Errors
    /// Returns [`ImageError::CorruptedCodedText`] if any group fails to decode.
    pub fn decode_all_parallel(&self) -> Result<Vec<DecodedCodedText>, ImageError> {
        if self.number_of_texts == 0 {
            return Ok(Vec::new());
        }
        let groups: Vec<Vec<DecodedCodedText>> = (0..self.group_count)
            .into_par_iter()
            .map(|g| self.decode_group(g))
            .collect::<Result<Vec<_>, _>>()?;

        let mut all = Vec::with_capacity(self.number_of_texts);
        for mut group in groups {
            all.append(&mut group);
        }
        Ok(all)
    }
}

struct PrefixCodeReader<'a> {
    bits: u64,
    number_of_bits: u32,
    cursor: &'a [u8],
}

impl<'a> PrefixCodeReader<'a> {
    const fn new(cursor: &'a [u8]) -> Self {
        Self {
            bits: 0,
            number_of_bits: 0,
            cursor,
        }
    }

    fn fill(&mut self) {
        if self.number_of_bits >= MAX_PREFIX_CODE_BITS as u32 {
            return;
        }
        let next = if self.cursor.len() >= 4 {
            let v = u32::from_be_bytes([
                self.cursor[0],
                self.cursor[1],
                self.cursor[2],
                self.cursor[3],
            ]);
            self.cursor = &self.cursor[4..];
            v
        } else {
            let mut acc = 0xFFFF_FFFFu32;
            let mut shift = 24u32;
            for &b in self.cursor {
                acc ^= u32::from(!b) << shift;
                shift = shift.saturating_sub(8);
            }
            self.cursor = &[];
            acc
        };
        self.bits |= u64::from(next) << (32 - self.number_of_bits);
        self.number_of_bits += 32;
    }

    fn read(&mut self, all_codes: &[u8], table: CodeTableRef) -> Result<u16, ImageError> {
        self.fill();
        let short_idx = (self.bits >> table.shift) as usize;
        let word_off = table.short_words_offset + short_idx * 2;
        let short_word = u16::from_le_bytes([all_codes[word_off], all_codes[word_off + 1]]);
        let length = u32::from(short_word >> 8);
        if length != 0 {
            if length > self.number_of_bits {
                return Err(ImageError::CorruptedCodedText(
                    "prefix code length exceeds buffered bits",
                ));
            }
            self.bits = self.bits.wrapping_shl(length);
            self.number_of_bits -= length;
            return Ok(short_word & 0xff);
        }

        let (long_len, value) = find_long_word(
            all_codes,
            table.end_of_short_words,
            table.short_code_bits,
            (self.bits >> (64 - MAX_PREFIX_CODE_BITS)) as u32,
        )?;
        self.bits = self.bits.wrapping_shl(long_len);
        self.number_of_bits -= long_len;
        Ok(value)
    }
}

fn find_long_word(
    all_codes: &[u8],
    end_of_short_words: usize,
    short_code_bits: u32,
    next_bits: u32,
) -> Result<(u32, u16), ImageError> {
    // LongWords layout: first_word (u16), short_words (u16), numbers_of_words ([u8; 15]), bytes...
    const HEADER_LEN: usize = 4 + MAX_PREFIX_CODE_BITS;
    let header_end = end_of_short_words
        .checked_add(HEADER_LEN)
        .ok_or(ImageError::CorruptedCodedText("LongWords offset overflow"))?;
    if header_end > all_codes.len() {
        return Err(ImageError::CorruptedCodedText(
            "LongWords header extends past PrefixCodes",
        ));
    }

    let mut first_word = u32::from(u16::from_le_bytes([
        all_codes[end_of_short_words],
        all_codes[end_of_short_words + 1],
    ]));
    let short_words_count = usize::from(u16::from_le_bytes([
        all_codes[end_of_short_words + 2],
        all_codes[end_of_short_words + 3],
    ]));
    let numbers_off = end_of_short_words + 4;
    let mut bytes_off =
        header_end
            .checked_add(short_words_count)
            .ok_or(ImageError::CorruptedCodedText(
                "LongWords bytes offset overflow",
            ))?;

    for len in (short_code_bits + 1)..=(MAX_PREFIX_CODE_BITS as u32) {
        let word = next_bits >> (MAX_PREFIX_CODE_BITS as u32 - len);
        let count = u32::from(all_codes[numbers_off + (len as usize - 1)]);
        let diff = word.wrapping_sub(first_word);
        if diff < count {
            let sym_off = bytes_off
                .checked_add(diff as usize)
                .ok_or(ImageError::CorruptedCodedText("LongWords byte overflow"))?;
            let &sym = all_codes
                .get(sym_off)
                .ok_or(ImageError::CorruptedCodedText(
                    "LongWords byte index out of bounds",
                ))?;
            return Ok((len, u16::from(sym)));
        }
        bytes_off = bytes_off
            .checked_add(count as usize)
            .ok_or(ImageError::CorruptedCodedText(
                "LongWords bytes offset overflow",
            ))?;
        first_word = (first_word + count) << 1;
    }

    Ok((0, 256))
}

#[cfg(test)]
#[path = "coded_texts_tests.rs"]
mod tests;
