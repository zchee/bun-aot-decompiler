use super::*;
use crate::runtime_entries::{
    BUILTIN_NAMES, ENGINE_BUILTIN_LIST_STAMP, NUMBER_OF_ENTRIES, NUMBER_OF_RUNTIME_OPERATIONS,
    RUNTIME_ENTRIES, RuntimeEntryKind, builtin_name, entry_by_index, entry_by_table_offset,
};

#[test]
fn runtime_entries_match_651_layout() {
    assert_eq!(NUMBER_OF_ENTRIES, 651);
    assert_eq!(NUMBER_OF_RUNTIME_OPERATIONS, 623);
    assert_eq!(RUNTIME_ENTRIES.len(), 651);
    assert_eq!(RUNTIME_ENTRIES[0].kind, RuntimeEntryKind::SchemaOperation);
    assert_eq!(RUNTIME_ENTRIES[622].kind, RuntimeEntryKind::SchemaOperation);
    assert_eq!(
        RUNTIME_ENTRIES[623].kind,
        RuntimeEntryKind::OutsideSchemaOperation
    );
    assert_eq!(RUNTIME_ENTRIES[628].name, "HandleException");
    assert_eq!(RUNTIME_ENTRIES[628].kind, RuntimeEntryKind::Thunk);
    assert_eq!(RUNTIME_ENTRIES[629].kind, RuntimeEntryKind::Pointer);
    assert_eq!(RUNTIME_ENTRIES[643].name, "RawToString");
    assert_eq!(RUNTIME_ENTRIES[643].kind, RuntimeEntryKind::FrontEndStub);
    assert_eq!(RUNTIME_ENTRIES[650].name, "RawNewArray");

    let entry = entry_by_table_offset(628 * 8).unwrap();
    assert_eq!(entry.name, "HandleException");
    assert!(entry_by_table_offset(13).is_none());
    assert_eq!(entry_by_index(0).unwrap().table_offset, 0);
}

#[test]
fn builtin_names_match_stamp() {
    assert_eq!(BUILTIN_NAMES.len(), 1234);
    assert_eq!(
        builtin_name(0, Some(ENGINE_BUILTIN_LIST_STAMP)),
        Some("AggregateError")
    );
    assert!(builtin_name(0, Some(0xdeadbeef)).is_none());
}

#[test]
fn decode_stub_key_call_operation_with_entry_offset() {
    // family 0 (CallOperation => biased 1), form 0 (ValueWithInstance),
    // caller_frame StubFrame (2), count 3, reg x9 (biased 10), imm 628*8 (HandleException)
    let raw: u64 = (1u64 << 55)
        | (3u64 << 42)
        | (2u64 << 39)
        | (10u64 << 33)
        | (1u64 << 32)
        | ((628 * 8) as u64);
    let decoded = DecodedStubKey::decode(raw);
    assert_eq!(decoded.family_index, Some(0));
    assert_eq!(decoded.family.unwrap().name, "CallOperation");
    assert_eq!(decoded.form_name(), Some("ValueWithInstance"));
    assert_eq!(decoded.caller_frame, Some(CallerFrame::StubFrame));
    assert_eq!(decoded.count, 3);
    assert_eq!(decoded.operand_register, Some(9));
    assert_eq!(decoded.immediate, Some(628 * 8));
    assert_eq!(decoded.runtime_entry_name(), Some("HandleException"));
    assert!(
        decoded
            .to_string()
            .contains("CallOperation.ValueWithInstance(HandleException)")
    );
}
