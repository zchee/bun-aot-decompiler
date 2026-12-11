//! Emitter-backed ARM64 machine-code pattern table, `SharedCode` stub recognizer,
//! and ground-truth evaluation harness for Bun/WebKit `BUNAOT01` images.

#![deny(missing_docs)]

pub mod error;
pub mod eval;
pub mod ir_ops;
pub mod matcher;
pub mod shared_stubs;
pub mod table;

pub use error::PatternError;
pub use eval::{
    CorpusEvalReport, EmitUnitSummary, GroundTruthOp, OpKindMetrics, ProgramEvalSummary,
    TestaotUnitSize, UnitGroundTruth, discover_corpus_programs, evaluate_corpus,
    map_webkit_op_to_ir, parse_emit_txt, parse_ranges_txt, parse_units_txt,
};
pub use ir_ops::{
    FunctionMatchReport, ImageMatchSummary, IrOpKind, MatchedOp, OpDetail, OpKindSummary,
    SpeculationForm,
};
pub use matcher::{PatternEngine, match_function, summarize_reports};
pub use shared_stubs::{SharedStubInfo, SharedStubOrigin, SharedStubTable, map_runtime_op_to_ir};
pub use table::{PATTERN_TABLE, PatternMatcherKind, PatternRule, rule_by_id, rules_for};

#[cfg(test)]
#[path = "shared_stubs_tests.rs"]
mod shared_stubs_tests;

#[cfg(test)]
#[path = "table_tests.rs"]
mod table_tests;

#[cfg(test)]
#[path = "matcher_tests.rs"]
mod matcher_tests;

#[cfg(test)]
#[path = "eval_tests.rs"]
mod eval_tests;
