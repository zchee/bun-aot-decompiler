use std::path::PathBuf;

use bun_aot_image::{AotImage, ImageSection, MappedExecutable, inspect_bytes};
use bun_aot_patterns::{IrOpKind, MatchedOp, OpDetail, PatternEngine, SpeculationForm};
use bun_aot_symbols::ImageSymbols;
use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::{InstDecoder, Instruction};

use super::cfg::*;

fn decode_words(words: &[u32]) -> Vec<DecodedCfgInsn> {
    let decoder = InstDecoder::default();
    words
        .iter()
        .enumerate()
        .map(|(i, &raw)| {
            let bytes = raw.to_le_bytes();
            let mut insn = Instruction::default();
            let _ = decoder.decode_into(&mut insn, &mut U8Reader::new(&bytes));
            DecodedCfgInsn {
                func_off: (i * 4) as u32,
                code_off: (i * 4) as u32,
                raw,
                insn,
            }
        })
        .collect()
}

#[test]
fn splits_blocks_and_folds_post_ret_rare_diamond() {
    // +0x00: mov x0, #1
    // +0x04: cbz x0, +0x10 (-> +0x14 rare)
    // +0x08: mov x0, #2
    // +0x0c: ret
    // +0x10: udf #0
    // +0x14: dmb ishst
    // +0x18: b -0x10 (-> +0x08)
    let words = [
        0xd2800020u32,
        0xb4000080u32,
        0xd2800040u32,
        0xd65f03c0u32,
        0x00000000u32,
        0xd5033abfu32,
        0x17fffffcu32,
    ];
    let insns = decode_words(&words);
    let ops = vec![MatchedOp {
        kind: IrOpKind::Return,
        form: SpeculationForm::None,
        byte_ranges: vec![(0x0c, 0x10)],
        detail: OpDetail::None,
        pattern_id: "control.return.arm64",
        emitter_ref: "AOTCallReturns.cpp:399",
    }];
    let cfg = build_cfg_from_insns(0, 0, 28, 28, insns, &ops, Vec::new()).expect("cfg builds");

    assert_eq!(cfg.blocks.len(), 4);
    assert_eq!(cfg.folded_diamonds.len(), 1);
    assert_eq!(cfg.folded_diamonds[0].reason, DiamondReason::OutOfLineRare);
    assert_eq!(cfg.folded_diamonds[0].merge_off, Some(0x08));

    let entry = &cfg.blocks[0];
    let fallthrough_id = cfg.block_at_offset(0x08).expect("fallthrough block");
    assert_eq!(entry.successors, vec![fallthrough_id]);

    let rare_id = cfg.block_at_offset(0x14).expect("rare block");
    assert!(cfg.blocks[rare_id].is_folded_rare);
    // Guard cbz (+0x04 -> insn 1), padding udf (+0x10 -> insn 4), dmb (+0x14 -> insn 5), b (+0x18 -> insn 6) are scaffolding.
    assert!(cfg.scaffolding_insns[1]);
    assert!(cfg.scaffolding_insns[4]);
    assert!(cfg.scaffolding_insns[5]);
    assert!(cfg.scaffolding_insns[6]);
}

#[test]
fn folds_multi_span_matched_op_and_marks_catch_handler() {
    // +0x00: cbz x0, +0x0c (-> +0x0c)
    // +0x04: mov x0, #1
    // +0x08: ret
    // +0x0c: mov x0, #2
    // +0x10: b -0x0c (-> +0x04)
    let words = [
        0xb4000060u32,
        0xd2800020u32,
        0xd65f03c0u32,
        0xd2800040u32,
        0x17fffffdu32,
    ];
    let insns = decode_words(&words);
    let ops = vec![
        MatchedOp {
            kind: IrOpKind::Builtin,
            form: SpeculationForm::Open,
            byte_ranges: vec![(0x00, 0x04), (0x0c, 0x14)],
            detail: OpDetail::BuiltinName {
                name: "TestBuiltin".to_string(),
            },
            pattern_id: "const.builtin.open",
            emitter_ref: "AOTConstantEmitter.cpp:122",
        },
        MatchedOp {
            kind: IrOpKind::Return,
            form: SpeculationForm::None,
            byte_ranges: vec![(0x08, 0x0c)],
            detail: OpDetail::None,
            pattern_id: "control.return.arm64",
            emitter_ref: "AOTCallReturns.cpp:399",
        },
    ];
    let handlers = vec![CatchHandlerSite {
        target_off: 0x04,
        handler_type: 0,
    }];
    let cfg = build_cfg_from_insns(0, 0, 20, 20, insns, &ops, handlers).expect("cfg builds");

    assert_eq!(cfg.folded_diamonds.len(), 1);
    assert_eq!(cfg.folded_diamonds[0].reason, DiamondReason::MatchedOpSpan);
    assert_eq!(cfg.folded_diamonds[0].attached_op_idx, Some(0));
    let catch_block = cfg.block_at_offset(0x04).expect("catch block");
    assert!(cfg.blocks[catch_block].is_catch_handler);
}

#[test]
fn builds_cfg_for_real_held_out_functions() {
    let exe = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../out/corpus/held_out/01_ledger_calc/01_ledger_calc-aot");
    if !exe.is_file() {
        return;
    }
    let mapped = MappedExecutable::open(&exe).expect("open exe");
    let report = inspect_bytes(&exe.display().to_string(), mapped.bytes()).expect("inspect");
    let img_rep = &report.images[0];
    let start = img_rep.file_offset as usize;
    let end = start + img_rep.size as usize;
    let image = AotImage::parse(&mapped.bytes()[start..end]).expect("parse image");
    let symbols = ImageSymbols::load(&image, report.runtime_description.as_ref()).expect("symbols");
    let engine = PatternEngine::new(&image, &symbols);
    let codes = SideTablePrefixCodes::parse(image.section_bytes(ImageSection::SideTables));

    let func = &symbols.catalog().functions[2]; // computeFee
    let match_rep = engine.match_function_index(func.index).expect("match");
    let cfg = build_function_cfg(&image, func, &match_rep, codes.as_ref()).expect("cfg");
    assert!(cfg.blocks.len() >= 4);
    assert!(!cfg.folded_diamonds.is_empty());
}
