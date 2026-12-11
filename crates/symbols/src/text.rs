//! String, identifier, coded text, and site-name decoding for `BUNAOT01` images.

use std::sync::OnceLock;

use bun_aot_image::{AotImage, ImageForm, ImageSection, coded_texts::CodedTexts};

use crate::error::SymbolsError;

const LENGTH_BITS_RECORD: u32 = 8;
const LENGTH_MASK_RECORD: u32 = (1 << LENGTH_BITS_RECORD) - 1;
const HASH_MASK: u32 = (1 << 24) - 1;
const IS_16_BIT_FLAG: u32 = 1 << 24;
const IS_ATOM_FLAG: u32 = 1 << 25;
const HAS_IDENTIFIER_NUMBER_FLAG: u32 = 1 << 26;
const HAS_NO_HEADER_FLAG: u32 = 1 << 27;
const HAS_TEXT_FLAG: u32 = 1 << 28;
const HAS_LISTED_HASH_FLAG: u32 = 1 << 29;
const IS_CODED_FLAG: u32 = 1 << 31;

const PLACED_LENGTH_BITS: u32 = 7;
const PLACED_LENGTH_MASK: u32 = (1 << PLACED_LENGTH_BITS) - 1;

const STRING_IMPL_FLAG_IS_8BIT: u32 = 1 << 2;
const NAME_OF_SITE_STANDS_BEHIND: u16 = u16::MAX;

/// Well-known ES symbols matching `WellKnownSymbol` order in `AOTSchemaDeclaredEnums.h`.
const WELL_KNOWN_SYMBOLS: [&str; 15] = [
    "Symbol.asyncIterator",
    "Symbol.hasInstance",
    "Symbol.isConcatSpreadable",
    "Symbol.iterator",
    "Symbol.match",
    "Symbol.matchAll",
    "Symbol.replace",
    "Symbol.search",
    "Symbol.species",
    "Symbol.split",
    "Symbol.toPrimitive",
    "Symbol.toStringTag",
    "Symbol.unscopables",
    "Symbol.dispose",
    "Symbol.asyncDispose",
];

/// Zero-copy string, identifier, string constant, and site-cache property name resolver.
pub struct ImageTextResolver<'a> {
    form: ImageForm,
    end_of_identifiers: u32,
    string_words: &'a [u8],
    coded_texts: Option<CodedTexts<'a>>,
    decoded_coded_texts: OnceLock<Vec<Vec<u8>>>,
    listed_strings: &'a [u8],
    text: &'a [u8],
    identifiers: &'a [u8],
    other_identifiers: &'a [u8],
    string_constants: &'a [u8],
    number_of_placed_constants: u32,
    names_of_sites: &'a [u8],
    string_headers: &'a [u8],
    text_base_address: u64,
}

impl<'a> ImageTextResolver<'a> {
    /// Builds a text resolver from the string/identifier/name sections of `image`.
    pub fn new(image: &'a AotImage<'a>) -> Result<Self, SymbolsError> {
        let header = image.header();
        let form = image.form();
        let numbers = &header.numbers;
        let strings_section = image.section_bytes(ImageSection::Strings);
        let string_words_bytes = (numbers.number_of_string_words as usize)
            .checked_mul(4)
            .ok_or(SymbolsError::InvalidTable("string words size overflow"))?;
        if string_words_bytes > strings_section.len() {
            return Err(SymbolsError::InvalidTable(
                "Strings section shorter than number_of_string_words * 4",
            ));
        }
        let (string_words, coded_slice) = strings_section.split_at(string_words_bytes);
        let coded_texts = if numbers.number_of_coded_texts > 0 {
            Some(CodedTexts::parse(
                coded_slice,
                numbers.number_of_coded_texts as usize,
            )?)
        } else {
            None
        };

        let identifiers_section = image.section_bytes(ImageSection::Identifiers);
        let end_of_identifiers = numbers.end_of_identifiers;
        let id_count = end_of_identifiers as usize;
        if id_count > identifiers_section.len() {
            return Err(SymbolsError::InvalidTable(
                "Identifiers section shorter than end_of_identifiers",
            ));
        }
        let other_offset = (id_count + 3) & !3;
        let other_identifiers = if other_offset <= identifiers_section.len() {
            &identifiers_section[other_offset..]
        } else {
            &[]
        };

        let constants_section = image.section_bytes(ImageSection::StringConstants);
        let placed_hashes_bytes = (numbers.number_of_placed_constants as usize)
            .checked_mul(4)
            .ok_or(SymbolsError::InvalidTable("placed constants overflow"))?;
        if placed_hashes_bytes > constants_section.len() {
            return Err(SymbolsError::InvalidTable(
                "StringConstants section shorter than placed constants hashes",
            ));
        }
        let string_constants = &constants_section[..constants_section.len() - placed_hashes_bytes];
        let text_base_address = header
            .address
            .wrapping_add(header.sections[ImageSection::Text as usize].offset as u64);

        Ok(Self {
            form,
            end_of_identifiers,
            string_words,
            coded_texts,
            decoded_coded_texts: OnceLock::new(),
            listed_strings: image.section_bytes(ImageSection::LongStrings),
            text: image.section_bytes(ImageSection::Text),
            identifiers: &identifiers_section[..id_count],
            other_identifiers,
            string_constants,
            number_of_placed_constants: numbers.number_of_placed_constants,
            names_of_sites: image.section_bytes(ImageSection::NamesOfSites),
            string_headers: image.section_bytes(ImageSection::StringHeaders),
            text_base_address,
        })
    }

    /// Number of identifiers in `ImageSection::Identifiers`.
    pub fn number_of_identifiers(&self) -> u32 {
        self.end_of_identifiers
    }

    /// Number of string constants in `ImageSection::StringConstants`.
    pub fn number_of_string_constants(&self) -> usize {
        self.string_constants.len() / 4
    }

    /// Resolves a `StringID` to a Rust `String`, if it has text in the image.
    pub fn resolve_string(&self, string_id: u32) -> Option<String> {
        let word = self.word_of(string_id);
        self.resolve_word(word)
    }

    /// Resolves an entry from `ImageSection::StringConstants` by index.
    pub fn resolve_string_constant(&self, index: u32) -> Option<String> {
        let count = self.string_constants.len() / 4;
        if (index as usize) >= count {
            return None;
        }
        let word = if index < self.number_of_placed_constants {
            HAS_TEXT_FLAG | HAS_NO_HEADER_FLAG | IS_CODED_FLAG | HAS_LISTED_HASH_FLAG | index
        } else {
            read_u32_le(self.string_constants, (index as usize) * 4)?
        };
        self.resolve_word(word)
    }

    /// Resolves an `Identifier` index to a readable property name.
    pub fn resolve_identifier(&self, id: u32) -> Option<String> {
        let byte = *self.identifiers.get(id as usize)?;
        let kind = byte & 0x7;
        let name_class = byte >> 3;
        match kind {
            // Text identifier: `id == 0` is the empty identifier.
            0 => {
                if id == 0 {
                    Some(String::new())
                } else {
                    self.resolve_string(id)
                }
            }
            // WellKnownSymbol
            3 => WELL_KNOWN_SYMBOLS
                .get(name_class as usize)
                .map(|s| (*s).to_string())
                .or_else(|| Some(format!("Symbol.wellKnown({name_class})"))),
            // EnginePrivateName / PrivateName / CreatedSymbol / ModulePrivateName / RegisteredSymbol
            _ => {
                let text_plus_one = self.text_of_listed_identifier(id)?;
                let base = if text_plus_one == 0 {
                    String::new()
                } else {
                    self.resolve_string(text_plus_one - 1)?
                };
                match kind {
                    2 | 5 => Some(format!("#{base}")),
                    1 | 4 | 6 => Some(format!("Symbol({base})")),
                    _ => Some(base),
                }
            }
        }
    }

    /// Resolves the property identifier attached to site cache index `site_index`.
    pub fn resolve_site_name(&self, site_index: u32) -> Option<String> {
        let idx = site_index as usize;
        let low = read_u16_le(self.names_of_sites, idx * 2)?;
        let id = if low == NAME_OF_SITE_STANDS_BEHIND {
            let lo = read_u16_le(self.names_of_sites, (idx + 1) * 2)? as u32;
            let hi = read_u16_le(self.names_of_sites, (idx + 2) * 2)? as u32;
            lo | (hi << 16)
        } else {
            low as u32
        };
        if id == 0 {
            return None;
        }
        self.resolve_identifier(id)
    }

    fn word_of(&self, string_id: u32) -> u32 {
        if string_id < self.end_of_identifiers {
            if string_id == 0 {
                0
            } else {
                HAS_TEXT_FLAG | IS_ATOM_FLAG | HAS_IDENTIFIER_NUMBER_FLAG | string_id
            }
        } else {
            let word_count = (self.string_words.len() / 4) as u32;
            let end_of_words = self.end_of_identifiers.saturating_add(word_count);
            if string_id < end_of_words {
                let idx = (string_id - self.end_of_identifiers) as usize;
                read_u32_le(self.string_words, idx * 4).unwrap_or(0)
            } else {
                let coded_idx = string_id - end_of_words;
                HAS_TEXT_FLAG | HAS_NO_HEADER_FLAG | IS_CODED_FLAG | coded_idx
            }
        }
    }

    fn resolve_word(&self, word: u32) -> Option<String> {
        if word == 0 || (word & HAS_TEXT_FLAG) == 0 {
            return None;
        }
        let number = word & HASH_MASK;
        let has_header = (word & HAS_NO_HEADER_FLAG) == 0;
        let is_coded = (word & (IS_CODED_FLAG | HAS_LISTED_HASH_FLAG)) == IS_CODED_FLAG;
        let is_placed_constant = (word & (IS_CODED_FLAG | HAS_LISTED_HASH_FLAG))
            == (IS_CODED_FLAG | HAS_LISTED_HASH_FLAG);

        if !has_header {
            if is_coded {
                return self.decode_coded_text(number as usize);
            }
            let (offset, len) = if is_placed_constant {
                let raw = read_u32_le(self.string_constants, (number as usize) * 4)?;
                (raw >> PLACED_LENGTH_BITS, raw & PLACED_LENGTH_MASK)
            } else {
                self.read_listed_string(number as usize)?
            };
            return self.decode_slice(offset, len, (word & IS_16_BIT_FLAG) != 0);
        }

        match self.form {
            ImageForm::PositionIndependent => {
                let off = (number as usize).checked_mul(8)?;
                let range_or_index = read_u32_le(self.string_headers, off)?;
                let hash_and_flags = read_u32_le(self.string_headers, off + 4)?;
                if hash_and_flags == 0 {
                    return None;
                }
                let is_16bit = (hash_and_flags & IS_16_BIT_FLAG) != 0;
                let (offset, len) = if (range_or_index & LENGTH_MASK_RECORD) != 0 {
                    (
                        range_or_index >> LENGTH_BITS_RECORD,
                        range_or_index & LENGTH_MASK_RECORD,
                    )
                } else {
                    self.read_listed_string((range_or_index >> LENGTH_BITS_RECORD) as usize)?
                };
                self.decode_slice(offset, len, is_16bit)
            }
            ImageForm::Absolute => {
                let off = (number as usize).checked_mul(24)?;
                let length = read_u32_le(self.string_headers, off + 4)?;
                if length == 0 {
                    return Some(String::new());
                }
                let characters = read_u64_le(self.string_headers, off + 8)?;
                let hash_and_flags = read_u32_le(self.string_headers, off + 16)?;
                let is_16bit = (hash_and_flags & STRING_IMPL_FLAG_IS_8BIT) == 0;
                let text_offset = characters.checked_sub(self.text_base_address)?;
                let offset = u32::try_from(text_offset).ok()?;
                self.decode_slice(offset, length, is_16bit)
            }
        }
    }

    fn decode_coded_text(&self, index: usize) -> Option<String> {
        let coded = self.coded_texts.as_ref()?;
        let decoded_all = self.decoded_coded_texts.get_or_init(|| {
            coded
                .decode_all_parallel()
                .map(|items| items.into_iter().map(|d| d.bytes).collect())
                .unwrap_or_default()
        });
        if let Some(bytes) = decoded_all.get(index) {
            return Some(bytes.iter().map(|&b| char::from(b)).collect());
        }
        coded
            .decode_at(index)
            .ok()
            .map(|bytes| bytes.into_iter().map(char::from).collect())
    }

    fn read_listed_string(&self, word_index: usize) -> Option<(u32, u32)> {
        let w0 = read_u32_le(self.listed_strings, word_index * 4)?;
        let len = w0 & LENGTH_MASK_RECORD;
        if len != 0 {
            Some((w0 >> LENGTH_BITS_RECORD, len))
        } else {
            let off = read_u32_le(self.listed_strings, (word_index + 1) * 4)?;
            let long_len = read_u32_le(self.listed_strings, (word_index + 2) * 4)?;
            Some((off, long_len))
        }
    }

    fn decode_slice(&self, offset: u32, len: u32, is_16bit: bool) -> Option<String> {
        let start = offset as usize;
        if is_16bit {
            let byte_len = (len as usize).checked_mul(2)?;
            let end = start.checked_add(byte_len)?;
            let slice = self.text.get(start..end)?;
            let units: Vec<u16> = slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Some(String::from_utf16_lossy(&units))
        } else {
            let end = start.checked_add(len as usize)?;
            let slice = self.text.get(start..end)?;
            Some(slice.iter().map(|&b| char::from(b)).collect())
        }
    }

    fn text_of_listed_identifier(&self, number: u32) -> Option<u32> {
        let count = self.other_identifiers.len() / 8;
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let entry_num = read_u32_le(self.other_identifiers, mid * 8)?;
            match entry_num.cmp(&number) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    return read_u32_le(self.other_identifiers, mid * 8 + 4);
                }
            }
        }
        None
    }
}

pub(crate) fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

pub(crate) fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset + 8)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}
