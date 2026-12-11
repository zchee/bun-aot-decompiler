use std::collections::HashSet;

use super::{PATTERN_TABLE, rule_by_id, rules_for};
use crate::ir_ops::{IrOpKind, SpeculationForm};

#[test]
fn all_pattern_rules_have_unique_ids_and_valid_emitter_refs() {
    assert!(!PATTERN_TABLE.is_empty());
    let mut ids = HashSet::new();
    for rule in PATTERN_TABLE {
        assert!(ids.insert(rule.id), "duplicate rule id: {}", rule.id);
        assert!(
            !rule.emitter_ref.is_empty(),
            "empty emitter_ref on {}",
            rule.id
        );
        let (file, line) = rule.emitter_ref.split_once(':').unwrap_or_else(|| {
            panic!("missing line separator in emitter_ref {}", rule.emitter_ref)
        });
        assert!(
            file.ends_with(".cpp") || file.ends_with(".h") || file.ends_with(".def"),
            "unexpected emitter_ref file {} on {}",
            file,
            rule.id
        );
        let parsed_line: u32 = line
            .parse()
            .unwrap_or_else(|_| panic!("non-numeric line in emitter_ref {}", rule.emitter_ref));
        assert!(parsed_line > 0, "line must be > 0 on {}", rule.id);
    }
}

#[test]
fn lookup_helpers_find_expected_rules() {
    let prop_closed = rules_for(IrOpKind::PropGet, SpeculationForm::Closed);
    assert!(
        !prop_closed.is_empty(),
        "expected PropGet/Closed rules in PATTERN_TABLE"
    );
    let rule = rule_by_id("frame.setup.arm64").expect("frame setup rule");
    assert_eq!(rule.kind, IrOpKind::FrameSetup);
    assert_eq!(rule.form, SpeculationForm::None);
}
