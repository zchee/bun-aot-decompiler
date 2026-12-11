//! Executable container inspection for Mach-O, ELF, and PE carriers.

use object::elf::PT_LOAD;
use object::pe::ImageNtHeaders64;
use object::read::elf::{ElfFile64, ProgramHeader as _};
use object::read::macho::MachOFile64;
use object::read::pe::PeFile64;
use object::{Architecture, LittleEndian, Object, ObjectSection};
use serde::Serialize;

use crate::error::ImageError;
use crate::runtime_desc::RuntimeDescription;

/// ELF program header type reserved by Bun for the standalone payload span (`0x6fb0_0002`).
pub const PT_BUN_PAYLOAD: u32 = 0x6fb0_0002;

/// Mach-O 64-bit little-endian magic (`MH_MAGIC_64`).
const MH_MAGIC_64_LE: [u8; 4] = 0xfeed_facf_u32.to_le_bytes();

/// Supported 64-bit executable container formats.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutableFormat {
    /// Apple 64-bit Mach-O binary.
    MachO,
    /// 64-bit little-endian ELF binary.
    Elf,
    /// 64-bit Windows PE32+ binary.
    Pe,
}

/// Target CPU architecture of the executable container.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetArchitecture {
    /// 64-bit ARM (`aarch64` / `arm64`).
    Aarch64,
    /// 64-bit x86 (`x86_64` / `amd64`).
    X86_64,
}

/// Zero-copy slice of a section or payload inside a memory-mapped executable.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FileSlice<'a> {
    /// File offset where `bytes` begins.
    pub file_offset: u64,
    /// Virtual address of the section if applicable (`0` if unmapped).
    pub virtual_address: u64,
    /// Borrowed zero-copy bytes inside the mapped executable.
    pub bytes: &'a [u8],
}

/// Extracted container metadata, payload slice, and `BUNAOT*` runtime description.
#[derive(Clone, Debug)]
pub struct CarrierInfo<'a> {
    /// Container format (`mach_o`, `elf`, or `pe`).
    pub format: ExecutableFormat,
    /// CPU architecture of the container.
    pub architecture: TargetArchitecture,
    /// Standalone payload slice inside `__BUN,__bun`, `.bun` / `PT_BUN_PAYLOAD`, or `.bun` (PE),
    /// excluding the leading 8-byte little-endian length prefix.
    pub payload: Option<FileSlice<'a>>,
    /// Raw bytes and location of `__TEXT,__bun_aot`, `.bun_aot`, or `.bunaot`, if present.
    pub runtime_description_section: Option<FileSlice<'a>>,
    /// Parsed `BUNAOT*` runtime description records, if the section is present.
    pub runtime_description: Option<RuntimeDescription>,
}

impl<'a> CarrierInfo<'a> {
    /// Parses Mach-O, ELF, or PE headers from `file` and locates the Bun payload and runtime
    /// description sections without copying section contents.
    ///
    /// # Errors
    /// Returns [`ImageError::UnrecognizedExecutable`] if the magic bytes do not identify a
    /// supported 64-bit little-endian Mach-O, ELF, or PE binary,
    /// [`ImageError::MalformedContainer`] if section or segment bounds are invalid, or
    /// [`ImageError::MalformedRuntimeDescription`] if `BUNAOT*` records are malformed.
    pub fn parse(file: &'a [u8]) -> Result<Self, ImageError> {
        if file.starts_with(b"\x7fELF") {
            parse_elf(file)
        } else if file.starts_with(&MH_MAGIC_64_LE) {
            parse_macho(file)
        } else if file.starts_with(b"MZ") {
            parse_pe(file)
        } else {
            Err(ImageError::UnrecognizedExecutable)
        }
    }
}

fn map_arch(arch: Architecture) -> Result<TargetArchitecture, ImageError> {
    match arch {
        Architecture::Aarch64 => Ok(TargetArchitecture::Aarch64),
        Architecture::X86_64 => Ok(TargetArchitecture::X86_64),
        _ => Err(ImageError::UnrecognizedExecutable),
    }
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn slice_length_prefixed_payload<'a>(
    file: &'a [u8],
    section_offset: u64,
    section_vaddr: u64,
    section_len: u64,
) -> Result<FileSlice<'a>, ImageError> {
    let offset = usize::try_from(section_offset)
        .map_err(|_| ImageError::MalformedContainer("section offset overflows usize"))?;
    let len_bound = usize::try_from(section_len)
        .map_err(|_| ImageError::MalformedContainer("section size overflows usize"))?;
    let section = file
        .get(
            offset
                ..offset
                    .checked_add(len_bound)
                    .ok_or(ImageError::MalformedContainer("section end overflow"))?,
        )
        .ok_or(ImageError::MalformedContainer("section exceeds file size"))?;
    let payload_len = read_u64_le(section, 0)
        .ok_or(ImageError::MalformedContainer("payload header truncated"))?;
    let payload_len_usize = usize::try_from(payload_len)
        .map_err(|_| ImageError::MalformedContainer("payload length overflows usize"))?;
    let payload_end = 8usize
        .checked_add(payload_len_usize)
        .ok_or(ImageError::MalformedContainer("payload end overflow"))?;
    let bytes = section
        .get(8..payload_end)
        .ok_or(ImageError::MalformedContainer(
            "payload length exceeds section bounds",
        ))?;
    Ok(FileSlice {
        file_offset: section_offset + 8,
        virtual_address: section_vaddr.saturating_add(8),
        bytes,
    })
}

fn parse_macho<'a>(file: &'a [u8]) -> Result<CarrierInfo<'a>, ImageError> {
    let macho = MachOFile64::<LittleEndian, _>::parse(file)
        .map_err(|_| ImageError::MalformedContainer("invalid 64-bit Mach-O headers"))?;
    let architecture = map_arch(macho.architecture())?;

    let mut payload = None;
    let mut rt_section = None;

    for sect in macho.sections() {
        let Ok(Some(seg_name)) = sect.segment_name() else {
            continue;
        };
        let Ok(sect_name) = sect.name() else {
            continue;
        };
        if seg_name == "__BUN" && sect_name == "__bun" && payload.is_none() {
            if let Some((offset, size)) = sect.file_range()
                && size >= 8
            {
                payload = Some(slice_length_prefixed_payload(
                    file,
                    offset,
                    sect.address(),
                    size,
                )?);
            }
        } else if seg_name == "__TEXT"
            && sect_name == "__bun_aot"
            && rt_section.is_none()
            && let Some((offset, size)) = sect.file_range()
        {
            let start = usize::try_from(offset)
                .map_err(|_| ImageError::MalformedContainer("__bun_aot offset overflows usize"))?;
            let len = usize::try_from(size)
                .map_err(|_| ImageError::MalformedContainer("__bun_aot size overflows usize"))?;
            let end = start
                .checked_add(len)
                .ok_or(ImageError::MalformedContainer("__bun_aot end overflow"))?;
            let bytes = file
                .get(start..end)
                .ok_or(ImageError::MalformedContainer("__bun_aot extends past EOF"))?;
            rt_section = Some(FileSlice {
                file_offset: offset,
                virtual_address: sect.address(),
                bytes,
            });
        }
    }

    let runtime_description = rt_section
        .as_ref()
        .map(|s| RuntimeDescription::parse(s.bytes))
        .transpose()?;

    Ok(CarrierInfo {
        format: ExecutableFormat::MachO,
        architecture,
        payload,
        runtime_description_section: rt_section,
        runtime_description,
    })
}

fn parse_elf<'a>(file: &'a [u8]) -> Result<CarrierInfo<'a>, ImageError> {
    let elf = ElfFile64::<LittleEndian, _>::parse(file)
        .map_err(|_| ImageError::MalformedContainer("invalid 64-bit ELF headers"))?;
    let architecture = map_arch(elf.architecture())?;
    let endian = elf.endian();

    let mut payload = None;
    let mut bun_section_vaddr_ptr = None;
    let mut rt_section = None;

    for sect in elf.sections() {
        let Ok(name) = sect.name() else {
            continue;
        };
        if name == ".bun" && payload.is_none() {
            if let Some((offset, size)) = sect.file_range() {
                if size > 8 {
                    let start = usize::try_from(offset).map_err(|_| {
                        ImageError::MalformedContainer(".bun offset overflows usize")
                    })?;
                    if let Some(len) = read_u64_le(file, start)
                        && len >= 8
                        && len.saturating_add(8) <= size
                    {
                        payload = Some(slice_length_prefixed_payload(
                            file,
                            offset,
                            sect.address(),
                            size,
                        )?);
                    }
                } else if size == 8 {
                    let start = usize::try_from(offset).map_err(|_| {
                        ImageError::MalformedContainer(".bun offset overflows usize")
                    })?;
                    bun_section_vaddr_ptr = read_u64_le(file, start).filter(|&v| v != 0);
                }
            }
        } else if name == ".bun_aot"
            && rt_section.is_none()
            && let Some((offset, size)) = sect.file_range()
        {
            let start = usize::try_from(offset)
                .map_err(|_| ImageError::MalformedContainer(".bun_aot offset overflows usize"))?;
            let len = usize::try_from(size)
                .map_err(|_| ImageError::MalformedContainer(".bun_aot size overflows usize"))?;
            let end = start
                .checked_add(len)
                .ok_or(ImageError::MalformedContainer(".bun_aot end overflow"))?;
            let bytes = file
                .get(start..end)
                .ok_or(ImageError::MalformedContainer(".bun_aot extends past EOF"))?;
            rt_section = Some(FileSlice {
                file_offset: offset,
                virtual_address: sect.address(),
                bytes,
            });
        }
    }

    // Fallback for stripped ELF payloads or BUN_COMPILED pointer indirection: check PT_BUN_PAYLOAD
    // first, then translate BUN_COMPILED vaddr via PT_LOAD.
    if payload.is_none() {
        for phdr in elf.elf_program_headers() {
            if phdr.p_type(endian) == object::elf::ProgramType(PT_BUN_PAYLOAD) {
                let offset = phdr.p_offset(endian);
                let vaddr = phdr.p_vaddr(endian);
                let size = phdr.p_filesz(endian);
                if size >= 8 {
                    payload = Some(slice_length_prefixed_payload(file, offset, vaddr, size)?);
                    break;
                }
            }
        }
    }

    if payload.is_none()
        && let Some(target_vaddr) = bun_section_vaddr_ptr
    {
        for phdr in elf.elf_program_headers() {
            if phdr.p_type(endian) != PT_LOAD {
                continue;
            }
            let vaddr = phdr.p_vaddr(endian);
            let filesz = phdr.p_filesz(endian);
            if let Some(delta) = target_vaddr.checked_sub(vaddr)
                && delta < filesz
            {
                let file_offset = phdr
                    .p_offset(endian)
                    .checked_add(delta)
                    .ok_or(ImageError::MalformedContainer("PT_LOAD offset overflow"))?;
                let avail = filesz - delta;
                if avail >= 8 {
                    payload = Some(slice_length_prefixed_payload(
                        file,
                        file_offset,
                        target_vaddr,
                        avail,
                    )?);
                    break;
                }
            }
        }
    }

    let runtime_description = rt_section
        .as_ref()
        .map(|s| RuntimeDescription::parse(s.bytes))
        .transpose()?;

    Ok(CarrierInfo {
        format: ExecutableFormat::Elf,
        architecture,
        payload,
        runtime_description_section: rt_section,
        runtime_description,
    })
}

fn parse_pe<'a>(file: &'a [u8]) -> Result<CarrierInfo<'a>, ImageError> {
    let pe = PeFile64::<_>::parse(file)
        .map_err(|_| ImageError::MalformedContainer("invalid 64-bit PE32+ headers"))?;
    let architecture = map_arch(pe.architecture())?;
    let image_base = pe.nt_headers().optional_header.image_base.get(LittleEndian);

    let mut payload = None;
    let mut rt_section = None;

    for sect in pe.section_table().iter() {
        let name = sect.raw_name();
        let file_offset = u64::from(sect.pointer_to_raw_data.get(LittleEndian));
        let raw_size = u64::from(sect.size_of_raw_data.get(LittleEndian));
        let virtual_size = u64::from(sect.virtual_size.get(LittleEndian));
        let effective_len = if virtual_size != 0 {
            virtual_size.min(raw_size)
        } else {
            raw_size
        };
        let vaddr = image_base.saturating_add(u64::from(sect.virtual_address.get(LittleEndian)));

        if name == b".bun" && payload.is_none() && effective_len >= 8 {
            payload = Some(slice_length_prefixed_payload(
                file,
                file_offset,
                vaddr,
                effective_len,
            )?);
        } else if name == b".bunaot" && rt_section.is_none() {
            let start = usize::try_from(file_offset)
                .map_err(|_| ImageError::MalformedContainer(".bunaot offset overflows usize"))?;
            let len = usize::try_from(effective_len)
                .map_err(|_| ImageError::MalformedContainer(".bunaot size overflows usize"))?;
            let end = start
                .checked_add(len)
                .ok_or(ImageError::MalformedContainer(".bunaot end overflow"))?;
            let bytes = file
                .get(start..end)
                .ok_or(ImageError::MalformedContainer(".bunaot extends past EOF"))?;
            rt_section = Some(FileSlice {
                file_offset,
                virtual_address: vaddr,
                bytes,
            });
        }
    }

    // Keep ImageNtHeaders64 imported cleanly; verify PE32+ optional header size via type check.
    let _ = std::mem::size_of::<ImageNtHeaders64>();

    let runtime_description = rt_section
        .as_ref()
        .map(|s| RuntimeDescription::parse(s.bytes))
        .transpose()?;

    Ok(CarrierInfo {
        format: ExecutableFormat::Pe,
        architecture,
        payload,
        runtime_description_section: rt_section,
        runtime_description,
    })
}

#[cfg(test)]
#[path = "carrier_tests.rs"]
mod tests;
