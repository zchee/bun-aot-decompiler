//! CFG reconstruction, structured IR lifting, pseudo-JS emission, bounded-memory
//! parallel decompilation, and held-out `.mjs` source evaluation for Bun AOT binaries.

#![deny(missing_docs)]

pub mod cfg;
pub mod emit_js;
pub mod error;
pub mod eval;
pub mod ir;
pub mod pipeline;

pub use cfg::{
    BasicBlock, CatchHandlerSite, DecodedCfgInsn, DiamondReason, FoldedDiamond, FunctionCfg,
    SideTablePrefixCodes, Terminator, build_function_cfg,
};
pub use emit_js::{format_function_pseudo_js, write_function_pseudo_js};
pub use error::LiftError;
pub use eval::{
    AggregateEvalMetrics, EvalSourceFacts, ProgramEvalReport, eval_executable_against_source,
    eval_held_out_corpus, scan_js_source,
};
pub use ir::{
    CallEdge, CallEdgeKind, Confidence, IrExpr, IrStmt, LayoutCatalog, LiftedFunction,
    LiftedFunctionFacts, ProvenMeta, lift_function,
};
pub use pipeline::{DecompileOptions, DecompileReport, decompile_executable};

#[cfg(test)]
#[path = "cfg_tests.rs"]
mod cfg_tests;

#[cfg(test)]
#[path = "ir_tests.rs"]
mod ir_tests;

#[cfg(test)]
#[path = "emit_js_tests.rs"]
mod emit_js_tests;

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod pipeline_tests;

#[cfg(test)]
#[path = "eval_tests.rs"]
mod eval_tests;
