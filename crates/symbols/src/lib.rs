//! Symbol recovery, stub/call resolution, constant resolution, and AArch64 disassembly for `BUNAOT01` images.

#![deny(missing_docs)]

pub mod calls;
pub mod catalog;
pub mod constants;
pub mod disasm;
pub mod error;
pub mod host_builtins;
pub mod runtime_entries;
pub mod stub_keys;
pub mod text;

use bun_aot_image::{AotImage, runtime_desc::RuntimeDescription};

pub use calls::{CallResolver, CallTargetKind, CallerRegHints, ResolvedTarget};
pub use catalog::{CatalogFunction, FrameInfo, FunctionCatalog, FunctionKindFlags, ModuleInfo};
pub use constants::{ConstantResolver, InstanceLayoutInfo, decode_jsvalue};
pub use disasm::{DisassembledFunction, DisassembledInstruction, DisassemblyStats};
pub use error::SymbolsError;
pub use stub_keys::{CallerFrame, DecodedStubKey, ImmediateMeaning, StubFamilyInfo, StubLinkage};
pub use text::ImageTextResolver;

/// Loaded symbol, catalog, and constant-resolution context for one `BUNAOT01` image.
pub struct ImageSymbols<'a> {
    image: &'a AotImage<'a>,
    text: ImageTextResolver<'a>,
    catalog: FunctionCatalog,
    constants: ConstantResolver<'a>,
}

impl<'a> ImageSymbols<'a> {
    /// Builds full symbol, module, frame, and constant resolvers for `image`.
    pub fn load(
        image: &'a AotImage<'a>,
        runtime_desc: Option<&RuntimeDescription>,
    ) -> Result<Self, SymbolsError> {
        let text = ImageTextResolver::new(image)?;
        let engine_stamp = runtime_desc.and_then(|r| r.engine.as_ref()).and_then(|e| {
            let lo = *e.facts.get(8)? as u64;
            let hi = *e.facts.get(9)? as u64;
            Some(lo | (hi << 32))
        });
        let catalog = FunctionCatalog::build(image, &text, engine_stamp)?;
        let constants = ConstantResolver::new(image, runtime_desc);
        Ok(Self {
            image,
            text,
            catalog,
            constants,
        })
    }

    /// Returns the underlying `AotImage`.
    pub fn image(&self) -> &'a AotImage<'a> {
        self.image
    }

    /// Returns the image string/identifier/site-name resolver.
    pub fn text(&self) -> &ImageTextResolver<'a> {
        &self.text
    }

    /// Returns the parallelized function & module catalog.
    pub fn catalog(&self) -> &FunctionCatalog {
        &self.catalog
    }

    /// Returns the constant-pool and `x26` (`instanceGPR`) resolver.
    pub fn constants(&self) -> &ConstantResolver<'a> {
        &self.constants
    }

    /// Builds a call/stub/veneer/thunk resolver over the loaded catalog.
    pub fn call_resolver(&self) -> CallResolver<'_> {
        CallResolver::new(self.image, &self.catalog, &self.constants, &self.text)
    }

    /// Disassembles one function by catalog index.
    pub fn disassemble_function(&self, index: u32) -> Result<DisassembledFunction, SymbolsError> {
        let func = self
            .catalog
            .functions
            .get(index as usize)
            .ok_or_else(|| SymbolsError::FunctionNotFound(index.to_string()))?;
        let calls = self.call_resolver();
        disasm::disassemble_function(self.image, func, &calls, &self.constants, &self.text)
    }

    /// Disassembles either functions matching `selector` or the first `default_limit` functions.
    pub fn disassemble_selected(
        &self,
        selector: Option<&str>,
        default_limit: usize,
    ) -> Result<Vec<DisassembledFunction>, SymbolsError> {
        let calls = self.call_resolver();
        let indices: Vec<u32> = match selector {
            Some(sel) => self.catalog.find_by_selector(sel)?,
            None => (0..self.catalog.functions.len().min(default_limit))
                .map(|i| i as u32)
                .collect(),
        };
        indices
            .into_iter()
            .map(|idx| {
                let func = &self.catalog.functions[idx as usize];
                disasm::disassemble_function(self.image, func, &calls, &self.constants, &self.text)
            })
            .collect()
    }

    /// Computes aggregate disassembly and resolution statistics in parallel using `rayon`.
    pub fn compute_stats(&self) -> DisassemblyStats {
        let calls = self.call_resolver();
        disasm::compute_stats(
            self.image,
            &self.catalog,
            &calls,
            &self.constants,
            &self.text,
        )
    }
}

#[cfg(test)]
#[path = "symbols_tests.rs"]
mod symbols_tests;
