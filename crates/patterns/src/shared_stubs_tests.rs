use std::path::Path;

use bun_aot_image::{AotImage, MappedExecutable, inspect_bytes};
use bun_aot_symbols::ImageSymbols;

use super::{SharedStubOrigin, SharedStubTable, map_runtime_op_to_ir};
use crate::ir_ops::{IrOpKind, SpeculationForm};

#[test]
fn maps_core_runtime_ops() {
    assert_eq!(
        map_runtime_op_to_ir("operationAOTGetByVal"),
        Some((IrOpKind::ElemGet, SpeculationForm::Runtime))
    );
    assert_eq!(
        map_runtime_op_to_ir("operationAOTPutByIdStrict"),
        Some((IrOpKind::PropSet, SpeculationForm::Runtime))
    );
    assert_eq!(
        map_runtime_op_to_ir("operationAOTStrcat"),
        Some((IrOpKind::Strcat, SpeculationForm::Runtime))
    );
    assert_eq!(
        map_runtime_op_to_ir("operationAOTNewClosure"),
        Some((IrOpKind::NewClosure, SpeculationForm::Runtime))
    );
    assert_eq!(
        map_runtime_op_to_ir("operationAOTAwait"),
        Some((IrOpKind::Await, SpeculationForm::Runtime))
    );
    assert_eq!(
        map_runtime_op_to_ir("operationAOTCall"),
        Some((IrOpKind::Call, SpeculationForm::Runtime))
    );
}

#[test]
fn identifies_shared_code_stubs_on_train_binary() {
    let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../out/corpus/train/02_props_elems/02_props_elems-aot");
    if !bin_path.is_file() {
        return;
    }

    let mapped = MappedExecutable::open(&bin_path).expect("open binary");
    let report = inspect_bytes("02_props_elems-aot", mapped.bytes()).expect("inspect");
    let img = report.images.first().expect("first image");
    let slice = &mapped.bytes()[img.file_offset as usize..(img.file_offset + img.size) as usize];
    let image = AotImage::parse(slice).expect("parse image");
    let symbols =
        ImageSymbols::load(&image, report.runtime_description.as_ref()).expect("load symbols");
    let calls = symbols.call_resolver();
    let table = SharedStubTable::build(
        &image,
        symbols.catalog(),
        symbols.constants(),
        symbols.text(),
        &calls,
    );

    assert!(!table.is_empty());
    let called_by_code = table
        .iter()
        .filter(|s| {
            matches!(
                s.origin,
                SharedStubOrigin::BodyFingerprint | SharedStubOrigin::RuntimeEntryCall
            )
        })
        .count();
    assert!(
        called_by_code > 0,
        "expected CalledByCode stubs resolved beyond StubAddresses"
    );
}
