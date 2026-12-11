use std::mem::{offset_of, size_of};

use bytemuck::{Zeroable, bytes_of};

use super::*;

#[test]
fn program_tables_sizes_and_offsets() {
    assert_eq!(size_of::<TableRange>(), 8);
    assert_eq!(size_of::<InstanceSizes>(), 20);
    assert_eq!(size_of::<ClosureFunctionRangeData>(), 12);
    assert_eq!(size_of::<ProgramTablesHeader>(), 892);
    assert_eq!(
        offset_of!(ProgramTablesHeader, instance_sizes)
            + offset_of!(InstanceSizes, size_of_method_table),
        24
    );
    assert_eq!(offset_of!(ProgramTablesHeader, first_environment_shape), 32);
    assert_eq!(offset_of!(ProgramTablesHeader, closure_functions), 56);
    assert_eq!(offset_of!(ProgramTablesHeader, ranges), 68);
    assert_eq!(size_of::<FunctionSources>(), 16);
    assert_eq!(size_of::<FunctionSourceEntry>(), 11);
    assert_eq!(size_of::<QuotedSourceGroupData>(), 16);

    for (idx, (variant, _, _)) in ProgramTableIndex::ALL.iter().enumerate() {
        assert_eq!(*variant as usize, idx);
    }
}

#[test]
fn rejects_out_of_bounds_table_range() {
    let mut pt = ProgramTablesHeader::zeroed();
    pt.magic = PROGRAM_TABLES_MAGIC;
    pt.ranges[ProgramTableIndex::modules as usize] = TableRange {
        offset: 892,
        count: 1,
    };
    let bytes = bytes_of(&pt);
    assert!(matches!(
        ProgramTables::parse(bytes),
        Err(ImageError::MalformedProgramTables(_))
    ));
}

#[test]
fn accepts_relocated_shape_set_bits_in_constants_pool() {
    let mut tail = vec![0u8; 1024];
    let mut pt = ProgramTablesHeader::zeroed();
    pt.magic = PROGRAM_TABLES_MAGIC;
    pt.ranges[ProgramTableIndex::shapeSetBits as usize] = TableRange {
        offset: 960,
        count: 2,
    };
    tail[..size_of::<ProgramTablesHeader>()].copy_from_slice(bytes_of(&pt));
    tail[960..968].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());

    assert!(ProgramTables::parse(&tail[..892]).is_err());
    let parsed = ProgramTables::parse_in_image(&tail, 892, Some((960, 1024)))
        .expect("shapeSetBits inside constants pool should validate");
    assert_eq!(
        parsed.table_bytes(ProgramTableIndex::shapeSetBits).len(),
        16
    );
}

#[test]
fn parses_quoted_source_row_varints() {
    // Same line: column_change = 5 -> (5 << 1) | 1 = 11
    // start_change = -2 -> zigzag( -2 ) = 3
    // length = 12
    let data = [11u8, 3u8, 12u8];
    let mut cursor = 0;
    let row = QuotedSourceRow::read(&data, &mut cursor).expect("same line row");
    assert!(row.is_on_same_line);
    assert_eq!(row.column_change, 5);
    assert_eq!(row.start_change, -2);
    assert_eq!(row.length, 12);
    assert_eq!(cursor, 3);

    // Different line: line_change = 2 -> (2 << 1) | 0 = 4, column = 9, start_change = 10 -> zigzag 20, length = 7
    let data2 = [4u8, 9u8, 20u8, 7u8];
    let mut cursor2 = 0;
    let row2 = QuotedSourceRow::read(&data2, &mut cursor2).expect("new line row");
    assert!(!row2.is_on_same_line);
    assert_eq!(row2.line_change, 2);
    assert_eq!(row2.column, 9);
    assert_eq!(row2.start_change, 10);
    assert_eq!(row2.length, 7);
    assert_eq!(cursor2, 4);
}
