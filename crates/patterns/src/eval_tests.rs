use std::path::Path;

use super::{
    discover_corpus_programs, evaluate_corpus, map_webkit_op_to_ir, parse_emit_txt,
    parse_ranges_txt, parse_units_txt,
};
use crate::ir_ops::IrOpKind;

#[test]
fn parses_ranges_and_deduplicates_value_ids() {
    let sample = "\
unit f12:Body
0 16 main FrameSetup Nowhere
16 20 main GetBuiltinValue v2 frame 0 plainBlock
20 28 main Materialize Operation
28 36 main GetBuiltinValue v2 frame 0 plainBlock
36 40 main PropGet v3 frame 0 plainBlock
40 60 rare PropGet v3 frame 0 plainBlock
60 64 main End Return
";
    let units = parse_ranges_txt(sample);
    assert_eq!(units.len(), 1);
    let u = &units[0];
    assert_eq!(u.function_id, 12);
    assert_eq!(u.role, "Body");

    let builtins: Vec<_> = u
        .ops
        .iter()
        .filter(|o| o.kind == Some(IrOpKind::Builtin))
        .collect();
    assert_eq!(builtins.len(), 1);
    assert_eq!(builtins[0].byte_ranges, vec![(16, 20), (28, 36)]);

    let prop_gets: Vec<_> = u
        .ops
        .iter()
        .filter(|o| o.kind == Some(IrOpKind::PropGet))
        .collect();
    assert_eq!(prop_gets.len(), 1);
    assert_eq!(prop_gets[0].byte_ranges, vec![(36, 40), (40, 60)]);

    let rets: Vec<_> = u
        .ops
        .iter()
        .filter(|o| o.kind == Some(IrOpKind::Return))
        .collect();
    assert_eq!(rets.len(), 1);
}

#[test]
fn parses_units_and_emit_summaries() {
    let units_txt = "\
unit f0:Body 640 bytes
unit f1:GenericCallEntry 16 bytes
unit f1:GenericCallEntry fused into f1:Body, 0 bytes
unit f84:CoroutineBody 3684 bytes
";
    let parsed_units = parse_units_txt(units_txt);
    assert_eq!(parsed_units.len(), 3);
    assert_eq!(parsed_units[2].role, "CoroutineBody");
    assert_eq!(parsed_units[2].byte_size, 3684);

    let emit_txt = "\
unit f0:Body
#0: <- #1, only one predecessor
    Int64 @12 = Load(@6, offset = 88, origin = 7)
    Void @13 = Jump() -> #2
#2: <- #0
    Void @14 = Patch(origin = 11)
";
    let parsed_emit = parse_emit_txt(emit_txt);
    assert_eq!(parsed_emit.len(), 1);
    assert_eq!(parsed_emit[0].block_count, 2);
    assert_eq!(parsed_emit[0].origin_op_count, 2);
    assert_eq!(parsed_emit[0].distinct_origins, 2);
}

#[test]
fn maps_scaffolding_to_none_and_semantics_to_some() {
    assert_eq!(map_webkit_op_to_ir("Move"), None);
    assert_eq!(map_webkit_op_to_ir("Materialize"), None);
    assert_eq!(map_webkit_op_to_ir("Reload"), None);
    assert_eq!(map_webkit_op_to_ir("PropGet"), Some(IrOpKind::PropGet));
    assert_eq!(
        map_webkit_op_to_ir("End:TryCallInline"),
        Some(IrOpKind::CallBuiltin)
    );
    assert_eq!(
        map_webkit_op_to_ir("End:ReturnCall"),
        Some(IrOpKind::TailCall)
    );
}

#[test]
fn discovers_and_evaluates_train_split_if_present() {
    let corpus_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out/corpus");
    if !corpus_root.join("manifest.json").is_file() {
        return;
    }
    let train_dirs = discover_corpus_programs(&corpus_root, "train").expect("discover train");
    assert!(!train_dirs.is_empty());
    let report = evaluate_corpus(&corpus_root, "train").expect("eval train");
    assert!(report.matched_units > 0);
}
