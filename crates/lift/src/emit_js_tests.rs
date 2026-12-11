use bun_aot_patterns::{IrOpKind, SpeculationForm};

use super::emit_js::format_function_pseudo_js;
use super::ir::{Confidence, IrExpr, IrStmt, LiftedFunction, LiftedFunctionFacts, ProvenMeta};

#[test]
fn formats_proven_inferred_and_unrecognized_asm_verbatim() {
    let func = LiftedFunction {
        function_index: 7,
        root_function: 7,
        source_function: 7,
        function_name: "checkItem".to_string(),
        code_start: 0x1000,
        code_end: 0x1040,
        frame_size_bytes: 32,
        module_id: Some(1),
        module_path: Some("src/check.mjs".to_string()),
        is_async: false,
        is_generator: false,
        is_constructor: false,
        params: vec!["arg0".to_string()],
        body: vec![
            IrStmt::Let {
                name: "v0".to_string(),
                value: IrExpr::PropGet {
                    obj: Box::new(IrExpr::Ident("arg0".to_string())),
                    key: "status".to_string(),
                },
                provenance: ProvenMeta {
                    kind: IrOpKind::PropGet,
                    form: SpeculationForm::Closed,
                    pattern_id: "access.prop_get.closed_stub",
                    emitter_ref: "AOTStubsPropertySiteCaches.cpp:1561",
                    start_off: 0x10,
                    end_off: 0x14,
                },
            },
            IrStmt::If {
                cond: IrExpr::Binary {
                    op: "==".to_string(),
                    lhs: Box::new(IrExpr::Ident("v0".to_string())),
                    rhs: Box::new(IrExpr::StringLit("ok".to_string())),
                },
                then_body: vec![IrStmt::Return {
                    value: Some(IrExpr::BoolLit(true)),
                    provenance: ProvenMeta {
                        kind: IrOpKind::Return,
                        form: SpeculationForm::None,
                        pattern_id: "control.return.arm64",
                        emitter_ref: "AOTCallReturns.cpp:399",
                        start_off: 0x20,
                        end_off: 0x24,
                    },
                }],
                else_body: vec![IrStmt::UnrecognizedAsm {
                    start_off: 0x28,
                    end_off: 0x30,
                    lines: vec![
                        "+0x0028: d2800020  mov x0, #0x1".to_string(),
                        "+0x002c: 9b427c02  smulh x2, x0, x2".to_string(),
                    ],
                }],
                confidence: Confidence::Inferred,
            },
        ],
        facts: LiftedFunctionFacts {
            function_index: 7,
            root_function: 7,
            function_name: "checkItem".to_string(),
            module_id: Some(1),
            module_path: Some("src/check.mjs".to_string()),
            is_runtime_module: false,
            string_constants: vec!["ok".to_string()],
            number_constants: vec![],
            call_edges: vec![],
            properties_read: vec!["status".to_string()],
            properties_written: vec![],
            proven_instructions: 6,
            total_instructions: 8,
            inferred_constructs: 2,
            unrecognized_instructions: 2,
        },
    };

    let js = format_function_pseudo_js(&func);
    assert!(js.contains("function checkItem(arg0) {"));
    assert!(js.contains(
        "/* [proven: PropGet @ AOTStubsPropertySiteCaches.cpp:1561 +0x0010..+0x0014] */"
    ));
    assert!(js.contains("if ((v0 == \"ok\")) { /* [inferred: if] */"));
    assert!(js.contains("/* [unrecognized asm +0x0028..+0x0030] */"));
    assert!(js.contains("asm {\n      +0x0028: d2800020  mov x0, #0x1"));
}
