use bun_aot_image::program_tables::InstanceSizes;

use super::*;

#[test]
fn decode_jsvalue_tags() {
    assert_eq!(decode_jsvalue(0x0a).as_deref(), Some("JSValue::undefined"));
    assert_eq!(decode_jsvalue(0x02).as_deref(), Some("JSValue::null"));
    assert_eq!(decode_jsvalue(0x06).as_deref(), Some("JSValue::false"));
    assert_eq!(decode_jsvalue(0x07).as_deref(), Some("JSValue::true"));
    assert_eq!(decode_jsvalue(0x00).as_deref(), Some("JSValue::empty"));

    // Positive & negative Int32
    assert_eq!(
        decode_jsvalue(0xfffe_0000_0000_002a).as_deref(),
        Some("JSValue::int32(42)")
    );
    assert_eq!(
        decode_jsvalue(0xfffe_0000_ffff_ffff).as_deref(),
        Some("JSValue::int32(-1)")
    );

    // Boxed JSC f64 (raw bits + 2^49)
    let encoded_pi = 3.25f64.to_bits().wrapping_add(1u64 << 49);
    assert_eq!(
        decode_jsvalue(encoded_pi).as_deref(),
        Some("JSValue::f64(3.25)")
    );
}

#[test]
fn instance_layout_darwin_default() {
    let sizes = InstanceSizes {
        size_of_statics: 64,
        number_of_string_cells: 100,
        number_of_global_bindings: 10,
        number_of_site_caches: 20,
        size_of_method_table: 128,
    };
    let layout = InstanceLayoutInfo::new(sizes, None);
    assert_eq!(layout.runtime_table_offset, 0);
    assert_eq!(layout.prefix_builtin_cells, -24);
    assert_eq!(layout.string_cells_start, 384 * 1024);
    assert_eq!(layout.builtin_cells_start, 128 * 1024);
    assert_eq!(layout.global_bindings_start, 384 * 1024 + 100 * 4);
    assert_eq!(layout.method_table_start % (16 * 1024), 0);
    assert!(layout.site_caches_start > layout.method_table_end);
    assert_eq!(layout.statics_start, -(1024 * 1024 + 64 * 1024));
}

#[test]
fn host_builtins_table_resolves_pinned_ids() {
    assert_eq!(
        host_builtins::merged_builtin_name(4726, true),
        Some("ProcessEnv")
    );
    assert_eq!(host_builtins::merged_builtin_name(4726, false), None);
}
