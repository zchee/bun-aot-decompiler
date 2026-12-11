//! Value propagation, structured IR lifting (`If`/`While`/`Let`/stores/calls),
//! and strict separation of `Proven`, `Inferred`, and verbatim `UnrecognizedAsm`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use bun_aot_image::{AotImage, ImageSection, program_tables::ProgramTableIndex};
use bun_aot_patterns::{FunctionMatchReport, IrOpKind, OpDetail, SpeculationForm};
use bun_aot_symbols::{
    CallResolver, CallTargetKind, CallerRegHints, CatalogFunction, ConstantResolver,
    ImageTextResolver, decode_jsvalue,
};
use serde::Serialize;
use yaxpeax_arm::armv8::a64::{Instruction, Opcode, Operand, ShiftStyle, SizeCode};

use crate::cfg::{BasicBlock, DecodedCfgInsn, FunctionCfg, Terminator};

/// Zero-copy view over `ProgramTables` allocation rows, layouts, and field descriptors.
#[derive(Clone, Copy)]
pub struct LayoutCatalog<'a> {
    pt_bytes: &'a [u8],
    allocation_rows: &'a [u8],
    layouts: &'a [u8],
    first_environment_shape: u32,
}

impl<'a> LayoutCatalog<'a> {
    /// Builds a [`LayoutCatalog`] from an `AotImage`.
    pub fn new(image: &'a AotImage<'a>) -> Self {
        let pt = image.program_tables();
        let header = pt.header();
        Self {
            pt_bytes: image.section_bytes(ImageSection::ProgramTables),
            allocation_rows: pt.table_bytes(ProgramTableIndex::allocationRows),
            layouts: pt.table_bytes(ProgramTableIndex::layouts),
            first_environment_shape: header.first_environment_shape,
        }
    }

    /// Resolves `alloc_idx` (`x9` passed to `AllocateCell` / `AllocateInstance`) into `(shape, field_names)`.
    pub fn allocation_fields(
        &self,
        alloc_idx: u32,
        text: &ImageTextResolver<'_>,
    ) -> Option<(u32, Vec<(u32, String)>)> {
        let row_off = (alloc_idx as usize).checked_mul(6)?;
        let row = self.allocation_rows.get(row_off..row_off + 6)?;
        let shape = u32::from(row[0]) | (u32::from(row[1]) << 8) | (u32::from(row[2]) << 16);
        let fields = self.shape_fields(shape, text)?;
        Some((shape, fields))
    }

    /// Resolves all `(slot_offset, property_name)` fields of `shape`.
    pub fn shape_fields(
        &self,
        shape: u32,
        text: &ImageTextResolver<'_>,
    ) -> Option<Vec<(u32, String)>> {
        if shape >= self.first_environment_shape {
            return None;
        }
        let off_bytes = self
            .layouts
            .get((shape as usize) * 4..(shape as usize) * 4 + 4)?;
        let layout_off =
            u32::from_le_bytes([off_bytes[0], off_bytes[1], off_bytes[2], off_bytes[3]]) as usize;
        if layout_off == 0 || layout_off + 32 > self.pt_bytes.len() {
            return None;
        }
        let num_fields = u16::from_le_bytes([
            self.pt_bytes[layout_off + 16],
            self.pt_bytes[layout_off + 17],
        ]) as usize;
        let fields_start = layout_off + 32;
        let mut out = Vec::with_capacity(num_fields.min(64));
        for f in 0..num_fields.min(128) {
            let f_off = fields_start + f * 12;
            let rec = self.pt_bytes.get(f_off..f_off + 12)?;
            let ident_id = u32::from(rec[0]) | (u32::from(rec[1]) << 8) | (u32::from(rec[2]) << 16);
            let slot_off =
                u32::from(rec[8]) | (u32::from(rec[9]) << 8) | (u32::from(rec[10]) << 16);
            if let Some(name) = text.resolve_identifier(ident_id)
                && !name.is_empty()
            {
                out.push((slot_off, name));
            }
        }
        Some(out)
    }

    /// Resolves a slot byte offset inside `shape` to a property name.
    pub fn field_at_offset(
        &self,
        shape: u32,
        slot_offset: u32,
        text: &ImageTextResolver<'_>,
    ) -> Option<String> {
        let fields = self.shape_fields(shape, text)?;
        fields
            .into_iter()
            .find(|(off, _)| *off == slot_offset)
            .map(|(_, name)| name)
    }
}

/// Provenance classification for lifted constructs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// Directly backed by a pattern-matched emitter span (`MatchedOp`).
    Proven,
    /// Reconstructed by CFG control structuring or register/phi/arg propagation.
    Inferred,
}

/// Exact pattern/emitter provenance attached to every non-ASM lifted statement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProvenMeta {
    /// Semantic IR operation kind from `bun-aot-patterns`.
    pub kind: IrOpKind,
    /// Speculation form (`Open`, `Closed`, `Runtime`, `None`).
    pub form: SpeculationForm,
    /// Rule identifier in `PATTERN_TABLE`.
    pub pattern_id: &'static str,
    /// Exact C++ emitter source citation (`file:line`).
    pub emitter_ref: &'static str,
    /// Primary start offset relative to `func.code_start`.
    pub start_off: u32,
    /// Primary end offset relative to `func.code_start`.
    pub end_off: u32,
}

/// Classification of a recovered call graph edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CallEdgeKind {
    /// Direct intra-program JS function or inner-entry call (`BL`).
    Direct,
    /// Tail-position call (`B`).
    Tail,
    /// Constructor invocation (`new ...`).
    Construct,
    /// Engine builtin call (`CallBuiltin`).
    Builtin,
    /// Runtime helper call (`operationAOT*`).
    Runtime,
    /// Closed/indirect dynamic call (`CallValue`, `CallMethodAtSite`, etc.).
    Indirect,
}

/// One call edge emitted from a lifted function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CallEdge {
    /// Caller function catalog index.
    pub caller_index: u32,
    /// Caller function name.
    pub caller_name: String,
    /// Resolved callee name (or descriptive target).
    pub target_name: String,
    /// Target function catalog index when intra-program.
    pub target_function_index: Option<u32>,
    /// Call edge kind.
    pub kind: CallEdgeKind,
    /// Provenance confidence.
    pub confidence: Confidence,
}

/// Lifted pseudo-JavaScript expression.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "expr_kind", rename_all = "snake_case")]
pub enum IrExpr {
    /// Identifier (`this`, `arg0`, `v0`, etc.).
    Ident(String),
    /// String literal.
    StringLit(String),
    /// Numeric literal.
    NumberLit(f64),
    /// Boolean literal.
    BoolLit(bool),
    /// `null`.
    Null,
    /// `undefined`.
    Undefined,
    /// Engine builtin reference.
    Builtin(String),
    /// Global or module binding reference.
    Global(String),
    /// Closure capture / environment slot reference.
    Capture(String),
    /// Named property read (`obj.key`).
    PropGet {
        /// Base object expression.
        obj: Box<IrExpr>,
        /// Property key name.
        key: String,
    },
    /// Indexed element read (`obj[index]`).
    ElemGet {
        /// Base object/array expression.
        obj: Box<IrExpr>,
        /// Index expression.
        index: Box<IrExpr>,
    },
    /// Property existence check (`key in obj`).
    PropHas {
        /// Base object expression.
        obj: Box<IrExpr>,
        /// Property key name.
        key: String,
    },
    /// Indexed element existence check (`index in obj`).
    ElemHas {
        /// Base object expression.
        obj: Box<IrExpr>,
        /// Index expression.
        index: Box<IrExpr>,
    },
    /// Property deletion (`delete obj.key`).
    PropDelete {
        /// Base object expression.
        obj: Box<IrExpr>,
        /// Property key name.
        key: String,
    },
    /// Indexed element deletion (`delete obj[index]`).
    ElemDelete {
        /// Base object expression.
        obj: Box<IrExpr>,
        /// Index expression.
        index: Box<IrExpr>,
    },
    /// Function or method invocation.
    Call {
        /// Callee expression.
        callee: Box<IrExpr>,
        /// Inferred argument list.
        args: Vec<IrExpr>,
    },
    /// Constructor invocation (`new Callee(args...)`).
    Construct {
        /// Constructor expression.
        callee: Box<IrExpr>,
        /// Inferred argument list.
        args: Vec<IrExpr>,
    },
    /// Engine builtin invocation.
    CallBuiltin {
        /// Builtin name.
        name: String,
        /// Inferred argument list.
        args: Vec<IrExpr>,
    },
    /// Object or specialized cell allocation.
    NewObject {
        /// Shape/cell kind.
        shape: String,
    },
    /// Array allocation.
    NewArray {
        /// Optional known length hint.
        len_hint: Option<usize>,
    },
    /// Closure allocation.
    NewClosure {
        /// Closure descriptor/name.
        name: String,
    },
    /// Class creation.
    NewClass {
        /// Class descriptor/name.
        name: String,
    },
    /// Unary operation.
    Unary {
        /// Operator string (`!`, `~`, `-`, `typeof`, etc.).
        op: String,
        /// Operand expression.
        arg: Box<IrExpr>,
    },
    /// Binary arithmetic, bitwise, or comparison operation.
    Binary {
        /// Operator string (`+`, `-`, `*`, `/`, `&`, `<`, `===`, etc.).
        op: String,
        /// Left-hand side.
        lhs: Box<IrExpr>,
        /// Right-hand side.
        rhs: Box<IrExpr>,
    },
    /// String concatenation (`a + b + ...`).
    Strcat {
        /// Concatenated parts.
        parts: Vec<IrExpr>,
    },
    /// Runtime type or shape guard expression.
    TypeTest {
        /// Tested value.
        value: Box<IrExpr>,
        /// Guard description.
        tested: String,
    },
    /// Value conversion or coercion.
    Convert {
        /// Conversion kind.
        kind: String,
        /// Source value.
        value: Box<IrExpr>,
    },
    /// Branch condition derived from comparison or ARM64 flags.
    Cond {
        /// Condition mnemonic or description.
        raw_cond: String,
        /// Left operand if available.
        lhs: Option<Box<IrExpr>>,
        /// Right operand if available.
        rhs: Option<Box<IrExpr>>,
    },
    /// Opaque unresolved operand.
    Opaque {
        /// Register or slot label.
        label: String,
    },
}

/// Structured lifted statement (with mandatory verbatim `UnrecognizedAsm` separation).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "stmt_kind", rename_all = "snake_case")]
pub enum IrStmt {
    /// Temporary binding `const vN = <expr>;`.
    Let {
        /// Variable name.
        name: String,
        /// Bound expression.
        value: IrExpr,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Property store `target.key = value;`.
    PropStore {
        /// Receiver object.
        target: IrExpr,
        /// Property key name.
        key: String,
        /// Stored value.
        value: IrExpr,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Indexed element store `target[index] = value;`.
    ElemStore {
        /// Receiver object/array.
        target: IrExpr,
        /// Element index.
        index: IrExpr,
        /// Stored value.
        value: IrExpr,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Global or module variable store.
    GlobalStore {
        /// Global or static slot name.
        slot: String,
        /// Stored value.
        value: IrExpr,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Closure capture/environment slot store.
    CaptureStore {
        /// Capture slot name.
        slot: String,
        /// Stored value.
        value: IrExpr,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Standalone side-effecting expression statement.
    Expr {
        /// Evaluated expression.
        expr: IrExpr,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Structured conditional (`if (...) { ... } else { ... }`).
    If {
        /// Branch condition.
        cond: IrExpr,
        /// Statements when condition holds.
        then_body: Vec<IrStmt>,
        /// Statements when condition fails.
        else_body: Vec<IrStmt>,
        /// Structuring confidence (`Inferred`).
        confidence: Confidence,
    },
    /// Structured loop (`while (...) { ... }`).
    While {
        /// Loop continuation condition.
        cond: IrExpr,
        /// Loop body statements.
        body: Vec<IrStmt>,
        /// Structuring confidence (`Inferred`).
        confidence: Confidence,
    },
    /// Return statement (`return value;`).
    Return {
        /// Optional returned expression.
        value: Option<IrExpr>,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Exception throw (`throw value;`).
    Throw {
        /// Optional thrown expression.
        value: Option<IrExpr>,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Async suspension (`const dst = await promise;`).
    Await {
        /// Optional destination temp name.
        dst: Option<String>,
        /// Awaited promise expression.
        promise: IrExpr,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Generator yield (`const dst = yield value;`).
    Yield {
        /// Optional destination temp name.
        dst: Option<String>,
        /// Yielded expression.
        value: Option<IrExpr>,
        /// Backing matched operation provenance.
        provenance: ProvenMeta,
    },
    /// Verbatim ARM64 instructions not covered by any `MatchedOp` byte span.
    UnrecognizedAsm {
        /// Start byte offset relative to `func.code_start`.
        start_off: u32,
        /// Exclusive end byte offset relative to `func.code_start`.
        end_off: u32,
        /// Formatted annotated instruction lines.
        lines: Vec<String>,
    },
}

/// Extracted semantic facts and provenance counts for one lifted function.
#[derive(Debug, Clone, Serialize)]
pub struct LiftedFunctionFacts {
    /// Function catalog index.
    pub function_index: u32,
    /// Root function ID.
    pub root_function: u32,
    /// Function name.
    pub function_name: String,
    /// Owning module ID, if mapped.
    pub module_id: Option<u32>,
    /// Owning module path, if mapped.
    pub module_path: Option<String>,
    /// True if `FunctionKindData::isInRuntimeModule` or `isOfRuntimeFunction` or `implements_builtin` is set.
    pub is_runtime_module: bool,
    /// Unique string constants recovered in this function.
    pub string_constants: Vec<String>,
    /// Unique numeric constants recovered in this function.
    pub number_constants: Vec<f64>,
    /// Call edges originating from this function.
    pub call_edges: Vec<CallEdge>,
    /// Unique property names read.
    pub properties_read: Vec<String>,
    /// Unique property names written.
    pub properties_written: Vec<String>,
    /// Instructions covered by at least one `MatchedOp` (`Proven`).
    pub proven_instructions: u64,
    /// Total 4-byte instructions in the function body.
    pub total_instructions: u64,
    /// Count of inferred control/naming constructs (`If`, `While`, temps, inferred args).
    pub inferred_constructs: usize,
    /// Count of uncovered non-scaffolding instructions emitted as `UnrecognizedAsm`.
    pub unrecognized_instructions: u64,
}

/// Complete lifted representation of one function.
#[derive(Debug, Clone, Serialize)]
pub struct LiftedFunction {
    /// Function catalog index.
    pub function_index: u32,
    /// Root function ID.
    pub root_function: u32,
    /// Source function ID.
    pub source_function: u32,
    /// Function name.
    pub function_name: String,
    /// Code start offset in the image code section.
    pub code_start: u32,
    /// Code end offset in the image code section.
    pub code_end: u32,
    /// Frame size in bytes.
    pub frame_size_bytes: u32,
    /// Owning module ID, if known.
    pub module_id: Option<u32>,
    /// Owning module path, if known.
    pub module_path: Option<String>,
    /// True if async function.
    pub is_async: bool,
    /// True if generator function.
    pub is_generator: bool,
    /// True if constructor function.
    pub is_constructor: bool,
    /// Inferred parameter names.
    pub params: Vec<String>,
    /// Structured IR statements.
    pub body: Vec<IrStmt>,
    /// Extracted facts and provenance metrics.
    pub facts: LiftedFunctionFacts,
}

#[derive(Debug, Clone, Default)]
struct RegState {
    expr: Option<IrExpr>,
    raw_imm: Option<u64>,
    pc_addr: Option<i64>,
    x26_off: Option<i64>,
    object_shape: Option<u32>,
    is_single_char_strings: bool,
    is_closure_ptr: bool,
    is_rt_table: bool,
    written_since_call: bool,
}

#[derive(Debug, Clone)]
struct CmpInfo {
    lhs: IrExpr,
    rhs: IrExpr,
}

#[derive(Debug, Clone)]
struct BlockEnv {
    regs: [RegState; 31],
    f_regs: [RegState; 32],
    stack_slots: HashMap<i64, RegState>,
    last_cmp: Option<CmpInfo>,
    last_ret_is_float: bool,
}

impl BlockEnv {
    fn at_entry() -> Self {
        let mut regs: [RegState; 31] = std::array::from_fn(|_| RegState::default());
        for (i, r) in regs.iter_mut().enumerate().take(8) {
            r.expr = Some(IrExpr::Ident(format!("arg{i}")));
        }
        regs[8].expr = Some(IrExpr::Ident("this".to_string()));
        regs[9].expr = Some(IrExpr::Ident("argc".to_string()));
        regs[10].expr = Some(IrExpr::Ident("callee".to_string()));
        regs[10].is_closure_ptr = true;

        let mut f_regs: [RegState; 32] = std::array::from_fn(|_| RegState::default());
        for (i, r) in f_regs.iter_mut().enumerate().take(8) {
            r.expr = Some(IrExpr::Ident(format!("arg{i}")));
        }

        Self {
            regs,
            f_regs,
            stack_slots: HashMap::new(),
            last_cmp: None,
            last_ret_is_float: false,
        }
    }

    fn caller_hints(&self) -> CallerRegHints {
        let mut imms = [None; 31];
        for (i, r) in self.regs.iter().enumerate() {
            imms[i] = r.raw_imm;
        }
        CallerRegHints { imms }
    }

    fn clear_caller_saved_after_call(&mut self) {
        for r in self.regs.iter_mut().take(19) {
            *r = RegState::default();
        }
        for r in self.f_regs.iter_mut().take(8) {
            *r = RegState::default();
        }
        for r in self.f_regs.iter_mut().skip(16) {
            *r = RegState::default();
        }
        self.last_cmp = None;
    }

    fn infer_call_args(&self, max_regs: usize) -> Vec<IrExpr> {
        let count = self.regs[9]
            .raw_imm
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&c| c > 0 && c <= 8)
            .unwrap_or(max_regs);
        let mut args = Vec::new();
        for i in 0..count.min(8) {
            if self.regs[i].written_since_call {
                if let Some(expr) = &self.regs[i].expr {
                    args.push(expr.clone());
                }
            } else if self.f_regs[i].written_since_call {
                if let Some(expr) = &self.f_regs[i].expr {
                    args.push(expr.clone());
                }
            } else if !args.is_empty() {
                break;
            }
        }
        args
    }
}

struct LiftContext<'a> {
    func: &'a CatalogFunction,
    cfg: &'a FunctionCfg,
    match_report: &'a FunctionMatchReport,
    calls: &'a CallResolver<'a>,
    constants: &'a ConstantResolver<'a>,
    text: &'a ImageTextResolver<'a>,
    layouts: LayoutCatalog<'a>,
    next_temp: usize,
    max_param_seen: usize,
    inferred_constructs: usize,
    unrecognized_instructions: u64,
    strings: Vec<String>,
    string_seen: HashSet<String>,
    numbers: Vec<f64>,
    number_keys: HashSet<u64>,
    call_edges: Vec<CallEdge>,
    props_read: Vec<String>,
    props_read_seen: HashSet<String>,
    props_written: Vec<String>,
    props_written_seen: HashSet<String>,
}

impl<'a> LiftContext<'a> {
    fn new(
        func: &'a CatalogFunction,
        cfg: &'a FunctionCfg,
        match_report: &'a FunctionMatchReport,
        calls: &'a CallResolver<'a>,
        constants: &'a ConstantResolver<'a>,
        text: &'a ImageTextResolver<'a>,
        layouts: LayoutCatalog<'a>,
    ) -> Self {
        Self {
            func,
            cfg,
            match_report,
            calls,
            constants,
            text,
            layouts,
            next_temp: 0,
            max_param_seen: 0,
            inferred_constructs: 0,
            unrecognized_instructions: 0,
            strings: Vec::new(),
            string_seen: HashSet::new(),
            numbers: Vec::new(),
            number_keys: HashSet::new(),
            call_edges: Vec::new(),
            props_read: Vec::new(),
            props_read_seen: HashSet::new(),
            props_written: Vec::new(),
            props_written_seen: HashSet::new(),
        }
    }

    fn fresh_temp(&mut self) -> String {
        let name = format!("v{}", self.next_temp);
        self.next_temp += 1;
        self.inferred_constructs += 1;
        name
    }

    fn note_expr(&mut self, expr: &IrExpr) {
        match expr {
            IrExpr::Ident(name) => {
                if let Some(rest) = name.strip_prefix("arg")
                    && let Ok(idx) = rest.parse::<usize>()
                {
                    self.max_param_seen = self.max_param_seen.max(idx + 1);
                }
            }
            IrExpr::StringLit(s) => self.record_string(s),
            IrExpr::NumberLit(n) => self.record_number(*n),
            IrExpr::PropGet { obj, key } => {
                self.note_expr(obj);
                self.record_prop_read(key);
            }
            IrExpr::PropHas { obj, key } | IrExpr::PropDelete { obj, key } => {
                self.note_expr(obj);
                self.record_prop_read(key);
            }
            IrExpr::ElemGet { obj, index }
            | IrExpr::ElemHas { obj, index }
            | IrExpr::ElemDelete { obj, index } => {
                self.note_expr(obj);
                self.note_expr(index);
            }
            IrExpr::Call { callee, args } | IrExpr::Construct { callee, args } => {
                self.note_expr(callee);
                for a in args {
                    self.note_expr(a);
                }
            }
            IrExpr::CallBuiltin { args, .. } | IrExpr::Strcat { parts: args } => {
                for a in args {
                    self.note_expr(a);
                }
            }
            IrExpr::Unary { arg, .. }
            | IrExpr::TypeTest { value: arg, .. }
            | IrExpr::Convert { value: arg, .. } => self.note_expr(arg),
            IrExpr::Binary { lhs, rhs, .. } => {
                self.note_expr(lhs);
                self.note_expr(rhs);
            }
            IrExpr::Cond { lhs, rhs, .. } => {
                if let Some(l) = lhs {
                    self.note_expr(l);
                }
                if let Some(r) = rhs {
                    self.note_expr(r);
                }
            }
            _ => {}
        }
    }

    fn record_string(&mut self, s: &str) {
        if self.string_seen.insert(s.to_string()) {
            self.strings.push(s.to_string());
        }
    }

    fn record_number(&mut self, n: f64) {
        if !n.is_finite() {
            return;
        }
        let norm = if n == 0.0 { 0.0 } else { n };
        let key = norm.to_bits();
        if self.number_keys.insert(key) {
            self.numbers.push(norm);
        }
    }

    fn record_prop_read(&mut self, raw_key: &str) {
        let key = normalize_prop_key(raw_key);
        if !key.is_empty() && self.props_read_seen.insert(key.clone()) {
            self.props_read.push(key);
        }
    }

    fn record_prop_write(&mut self, raw_key: &str) {
        let key = normalize_prop_key(raw_key);
        if !key.is_empty() && self.props_written_seen.insert(key.clone()) {
            self.props_written.push(key);
        }
    }

    fn record_call_edge(
        &mut self,
        target_name: String,
        target_function_index: Option<u32>,
        kind: CallEdgeKind,
        confidence: Confidence,
    ) {
        self.call_edges.push(CallEdge {
            caller_index: self.func.index,
            caller_name: self.func.name.clone(),
            target_name,
            target_function_index,
            kind,
            confidence,
        });
    }
}

/// Lifts a single [`CatalogFunction`] using its [`FunctionCfg`] and [`FunctionMatchReport`].
pub fn lift_function(
    func: &CatalogFunction,
    cfg: &FunctionCfg,
    match_report: &FunctionMatchReport,
    calls: &CallResolver<'_>,
    constants: &ConstantResolver<'_>,
    text: &ImageTextResolver<'_>,
    layouts: LayoutCatalog<'_>,
) -> LiftedFunction {
    let mut ctx = LiftContext::new(func, cfg, match_report, calls, constants, text, layouts);

    let block_count = cfg.blocks.len();
    let mut block_stmts: Vec<Vec<IrStmt>> = Vec::with_capacity(block_count);
    let mut block_conds: Vec<Option<IrExpr>> = Vec::with_capacity(block_count);
    let mut block_out_envs: Vec<Option<BlockEnv>> = vec![None; block_count];

    // Lift each block in ascending order, propagating BlockEnv along forward edges when single-predecessor
    // or starting from the entry env / predecessor merge.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); block_count];
    for b in &cfg.blocks {
        if b.is_folded_rare {
            continue;
        }
        for &s in &b.successors {
            if s < block_count {
                preds[s].push(b.id);
            }
        }
    }

    // Track highest forward consumer of each block's out-env so we can drop old BlockEnvs eagerly.
    let mut last_consumer: Vec<usize> = vec![0; block_count];
    for (s_id, pred_list) in preds.iter().enumerate() {
        for &p in pred_list {
            if p < s_id {
                last_consumer[p] = last_consumer[p].max(s_id);
            }
        }
    }

    for b_id in 0..block_count {
        let block = &cfg.blocks[b_id];
        if block.is_folded_rare {
            block_stmts.push(Vec::new());
            block_conds.push(None);
            continue;
        }

        let mut env = if b_id == 0 {
            BlockEnv::at_entry()
        } else if let Some(pred_env) = preds[b_id]
            .iter()
            .filter(|&&p| p < b_id)
            .find_map(|&p| block_out_envs[p].as_ref())
        {
            let mut cloned = pred_env.clone();
            if preds[b_id].len() > 1 {
                // At merge blocks, reset volatile caller-saved registers unless preserved across the diamond.
                for r in &mut cloned.regs[0..=18] {
                    r.written_since_call = false;
                }
                cloned.last_cmp = None;
            }
            cloned
        } else {
            BlockEnv::at_entry()
        };

        for &p in &preds[b_id] {
            if p < b_id && last_consumer[p] <= b_id {
                block_out_envs[p] = None;
            }
        }

        let (stmts, cond) = lift_block(block, &mut env, &mut ctx);
        block_stmts.push(stmts);
        block_conds.push(cond);
        if last_consumer[b_id] > b_id {
            block_out_envs[b_id] = Some(env);
        }
    }

    // Also capture any uncovered non-scaffolding instructions from folded rare blocks so none are lost.
    for b_id in 0..block_count {
        let block = &cfg.blocks[b_id];
        if !block.is_folded_rare {
            continue;
        }
        let mut env = BlockEnv::at_entry();
        let unrec = collect_unrecognized_in_block(block, &mut env, &mut ctx);
        if !unrec.is_empty() {
            let target_id = cfg
                .folded_diamonds
                .iter()
                .find(|d| d.rare_block_id == b_id)
                .map_or(0, |d| d.branch_block_id);
            if target_id < block_stmts.len() {
                block_stmts[target_id].extend(unrec);
            }
        }
    }

    let body = structure_cfg(cfg, &mut block_stmts, &block_conds, &mut ctx);

    let params = (0..ctx.max_param_seen).map(|i| format!("arg{i}")).collect();
    let proven_instructions = cfg.covered_by_op.iter().filter(|c| c.is_some()).count() as u64;
    let total_instructions = cfg.insns.len() as u64;

    let is_runtime_module =
        (func.kind.kind_raw & ((1 << 8) | (1 << 2))) != 0 || func.kind.implements_builtin;

    let facts = LiftedFunctionFacts {
        function_index: func.index,
        root_function: func.root_function,
        function_name: func.name.clone(),
        module_id: func.module_id,
        module_path: func.module_path.clone(),
        is_runtime_module,
        string_constants: ctx.strings,
        number_constants: ctx.numbers,
        call_edges: ctx.call_edges,
        properties_read: ctx.props_read,
        properties_written: ctx.props_written,
        proven_instructions,
        total_instructions,
        inferred_constructs: ctx.inferred_constructs,
        unrecognized_instructions: ctx.unrecognized_instructions,
    };

    LiftedFunction {
        function_index: func.index,
        root_function: func.root_function,
        source_function: func.source_function,
        function_name: func.name.clone(),
        code_start: func.code_start,
        code_end: func.code_end,
        frame_size_bytes: func.frame.frame_size_bytes,
        module_id: func.module_id,
        module_path: func.module_path.clone(),
        is_async: func.kind.is_async,
        is_generator: func.kind.is_generator,
        is_constructor: func.kind.is_constructor,
        params,
        body,
        facts,
    }
}

fn collect_unrecognized_in_block(
    block: &BasicBlock,
    env: &mut BlockEnv,
    ctx: &mut LiftContext<'_>,
) -> Vec<IrStmt> {
    let mut out = Vec::new();
    let mut pending_start: Option<u32> = None;
    let mut pending_end: u32 = 0;
    let mut pending_lines: Vec<String> = Vec::new();

    for idx in block.insn_indices.clone() {
        let di = &ctx.cfg.insns[idx];
        let covered = ctx.cfg.covered_by_op[idx].is_some() || ctx.cfg.scaffolding_insns[idx];
        if !covered {
            let line = format_annotated_insn(di, env, ctx);
            if pending_start.is_none() {
                pending_start = Some(di.func_off);
            }
            pending_end = di.func_off + 4;
            pending_lines.push(line);
            ctx.unrecognized_instructions += 1;
        } else if let Some(s) = pending_start.take() {
            out.push(IrStmt::UnrecognizedAsm {
                start_off: s,
                end_off: pending_end,
                lines: std::mem::take(&mut pending_lines),
            });
        }
        step_reg_env(di, idx, env, ctx);
    }

    if let Some(s) = pending_start.take() {
        out.push(IrStmt::UnrecognizedAsm {
            start_off: s,
            end_off: pending_end,
            lines: pending_lines,
        });
    }
    out
}

fn lift_block(
    block: &BasicBlock,
    env: &mut BlockEnv,
    ctx: &mut LiftContext<'_>,
) -> (Vec<IrStmt>, Option<IrExpr>) {
    let mut stmts = Vec::new();
    let mut ops_by_start: HashMap<u32, Vec<usize>> = HashMap::new();
    for &op_idx in &block.op_indices {
        let op = &ctx.match_report.ops[op_idx];
        if let Some(&(s, _)) = op.byte_ranges.first() {
            ops_by_start.entry(s).or_default().push(op_idx);
        }
    }

    let mut pending_start: Option<u32> = None;
    let mut pending_end: u32 = 0;
    let mut pending_lines: Vec<String> = Vec::new();
    let mut block_cond: Option<IrExpr> = None;

    let flush_unrecognized = |stmts: &mut Vec<IrStmt>,
                              pending_start: &mut Option<u32>,
                              pending_end: u32,
                              pending_lines: &mut Vec<String>| {
        if let Some(s) = pending_start.take() {
            stmts.push(IrStmt::UnrecognizedAsm {
                start_off: s,
                end_off: pending_end,
                lines: std::mem::take(pending_lines),
            });
        }
    };

    for idx in block.insn_indices.clone() {
        let di = &ctx.cfg.insns[idx];

        if let Some(op_list) = ops_by_start.get(&di.func_off) {
            flush_unrecognized(
                &mut stmts,
                &mut pending_start,
                pending_end,
                &mut pending_lines,
            );
            for &op_idx in op_list {
                let (mut emitted, maybe_cond) = emit_matched_op(op_idx, di, env, ctx);
                if maybe_cond.is_some() {
                    block_cond = maybe_cond;
                }
                stmts.append(&mut emitted);
            }
        }

        let is_covered = ctx.cfg.covered_by_op[idx].is_some() || ctx.cfg.scaffolding_insns[idx];
        if !is_covered {
            let line = format_annotated_insn(di, env, ctx);
            if pending_start.is_none() {
                pending_start = Some(di.func_off);
            }
            pending_end = di.func_off + 4;
            pending_lines.push(line);
            ctx.unrecognized_instructions += 1;
        } else {
            flush_unrecognized(
                &mut stmts,
                &mut pending_start,
                pending_end,
                &mut pending_lines,
            );
        }

        step_reg_env(di, idx, env, ctx);
    }

    flush_unrecognized(
        &mut stmts,
        &mut pending_start,
        pending_end,
        &mut pending_lines,
    );

    if block_cond.is_none()
        && let Terminator::CondBranch { cond, .. } = &block.terminator
    {
        block_cond = Some(build_branch_cond(cond, env, ctx));
    }

    (stmts, block_cond)
}

fn emit_matched_op(
    op_idx: usize,
    di: &DecodedCfgInsn,
    env: &mut BlockEnv,
    ctx: &mut LiftContext<'_>,
) -> (Vec<IrStmt>, Option<IrExpr>) {
    let op = &ctx.match_report.ops[op_idx];
    let (start_off, end_off) = op
        .byte_ranges
        .first()
        .copied()
        .unwrap_or((di.func_off, di.func_off + 4));
    let provenance = ProvenMeta {
        kind: op.kind,
        form: op.form,
        pattern_id: op.pattern_id,
        emitter_ref: op.emitter_ref,
        start_off,
        end_off,
    };

    let mut out = Vec::new();
    let mut cond_out = None;

    match op.kind {
        IrOpKind::FrameSetup
        | IrOpKind::FrameTeardown
        | IrOpKind::Poll
        | IrOpKind::WriteBarrier
        | IrOpKind::Jump => {}
        IrOpKind::Branch => {
            if let Some(cmp) = &env.last_cmp {
                let expr = IrExpr::Cond {
                    raw_cond: "branch".to_string(),
                    lhs: Some(Box::new(cmp.lhs.clone())),
                    rhs: Some(Box::new(cmp.rhs.clone())),
                };
                ctx.note_expr(&expr);
                cond_out = Some(expr);
            }
        }
        IrOpKind::Return => {
            let ret_val = if env.last_ret_is_float {
                env.f_regs[0].expr.clone()
            } else {
                env.regs[0].expr.clone()
            };
            if let Some(ref v) = ret_val {
                ctx.note_expr(v);
            }
            out.push(IrStmt::Return {
                value: ret_val,
                provenance,
            });
        }
        IrOpKind::Throw => {
            let val = if env.regs[0].written_since_call {
                env.regs[0].expr.clone()
            } else {
                None
            };
            if let Some(ref v) = val {
                ctx.note_expr(v);
            }
            out.push(IrStmt::Throw {
                value: val,
                provenance,
            });
        }
        IrOpKind::String => {
            let resolved = match &op.detail {
                OpDetail::StringValue { value } => Some(value.clone()),
                _ => [9usize, 0, 12, 1, 2, 3, 4, 5, 6, 7, 11]
                    .iter()
                    .find_map(|&r| {
                        env.regs[r]
                            .raw_imm
                            .and_then(|v| u32::try_from(v).ok())
                            .and_then(|idx| ctx.text.resolve_string_constant(idx))
                    })
                    .or_else(|| {
                        if let Some(IrExpr::StringLit(s)) = &env.regs[0].expr {
                            Some(s.clone())
                        } else {
                            None
                        }
                    }),
            };
            let expr = match resolved {
                Some(s) => {
                    ctx.record_string(&s);
                    IrExpr::StringLit(s)
                }
                None => IrExpr::Opaque {
                    label: "string_const".to_string(),
                },
            };
            bind_result_reg(op.form, di, expr, env, ctx, &mut out, provenance);
        }
        IrOpKind::Integer | IrOpKind::Double | IrOpKind::Constant => {
            let expr = match &op.detail {
                OpDetail::NumberValue { value } => parse_number_detail(value)
                    .map(IrExpr::NumberLit)
                    .unwrap_or_else(|| IrExpr::Opaque {
                        label: value.clone(),
                    }),
                OpDetail::StringValue { value } => IrExpr::StringLit(value.clone()),
                _ => env.regs[0]
                    .raw_imm
                    .and_then(decode_jsvalue_expr)
                    .unwrap_or_else(|| IrExpr::Opaque {
                        label: "const".to_string(),
                    }),
            };
            ctx.note_expr(&expr);
            bind_result_reg(op.form, di, expr, env, ctx, &mut out, provenance);
        }
        IrOpKind::Boolean => {
            let val = match op.detail {
                OpDetail::BooleanValue { value } => value,
                _ => false,
            };
            bind_result_reg(
                op.form,
                di,
                IrExpr::BoolLit(val),
                env,
                ctx,
                &mut out,
                provenance,
            );
        }
        IrOpKind::Null => {
            bind_result_reg(op.form, di, IrExpr::Null, env, ctx, &mut out, provenance);
        }
        IrOpKind::Undefined => {
            bind_result_reg(
                op.form,
                di,
                IrExpr::Undefined,
                env,
                ctx,
                &mut out,
                provenance,
            );
        }
        IrOpKind::Builtin => {
            let name = match &op.detail {
                OpDetail::BuiltinName { name } => normalize_builtin_name(name),
                OpDetail::RuntimeOp { name } => name.clone(),
                _ => env.regs[9]
                    .raw_imm
                    .and_then(|v| u32::try_from(v).ok())
                    .and_then(|cell| {
                        ctx.constants
                            .resolve_builtin_cell_number(cell)
                            .map(|(_, id, opt)| {
                                opt.map(ToString::to_string)
                                    .unwrap_or_else(|| format!("host_builtin#{id}"))
                            })
                            .or_else(|| {
                                ctx.constants.resolve_builtin(cell).map(ToString::to_string)
                            })
                    })
                    .unwrap_or_else(|| "builtin".to_string()),
            };
            let normalized = if name == "ProcessEnv" {
                ctx.record_prop_read("env");
                "process.env".to_string()
            } else {
                name
            };
            let expr = IrExpr::Builtin(normalized);
            let target_reg = find_builtin_result_reg(ctx.cfg, start_off, end_off);
            if let Some(rd) = target_reg
                && (rd as usize) < 31
            {
                let dst = ctx.fresh_temp();
                out.push(IrStmt::Let {
                    name: dst.clone(),
                    value: expr.clone(),
                    provenance,
                });
                let _ = dst;
                env.regs[rd as usize].expr = Some(expr);
                env.regs[rd as usize].written_since_call = true;
                env.last_ret_is_float = false;
            } else {
                bind_result_reg(op.form, di, expr, env, ctx, &mut out, provenance);
            }
        }
        IrOpKind::PropGet => {
            let raw_key = match &op.detail {
                OpDetail::PropertyKey { key } => Some(key.clone()),
                _ => env.regs[9]
                    .raw_imm
                    .map(|v| (v as u32) as i64)
                    .or(env.regs[9].x26_off)
                    .and_then(|dist| ctx.constants.resolve_site_distance(dist, ctx.text))
                    .map(|(_, k)| k)
                    .or_else(|| {
                        if op.form == SpeculationForm::Open
                            && let Some((base, disp)) = mem_base_disp(&di.insn.operands[1])
                            && (base as usize) < 31
                            && let Some(shape) = env.regs[base as usize].object_shape
                            && let Ok(off) = u32::try_from(disp)
                        {
                            ctx.layouts.field_at_offset(shape, off, ctx.text)
                        } else {
                            None
                        }
                    }),
            };
            let key = raw_key
                .map(|k| normalize_prop_key(&k))
                .unwrap_or_else(|| format!("slot_{start_off:#x}"));
            if !key.starts_with("slot_") {
                ctx.record_prop_read(&key);
            }
            let obj = resolve_receiver_for_op(op.form, di, env);
            ctx.note_expr(&obj);
            let expr = IrExpr::PropGet {
                obj: Box::new(obj),
                key,
            };
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: expr,
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::PropSet => {
            let raw_key = match &op.detail {
                OpDetail::PropertyKey { key } => Some(key.clone()),
                _ => env.regs[9]
                    .raw_imm
                    .map(|v| (v as u32) as i64)
                    .or(env.regs[9].x26_off)
                    .and_then(|dist| ctx.constants.resolve_site_distance(dist, ctx.text))
                    .map(|(_, k)| k)
                    .or_else(|| {
                        if op.form == SpeculationForm::Open
                            && let Some((base, disp)) = mem_base_disp(&di.insn.operands[1])
                            && (base as usize) < 31
                            && let Some(shape) = env.regs[base as usize].object_shape
                            && let Ok(off) = u32::try_from(disp)
                        {
                            ctx.layouts.field_at_offset(shape, off, ctx.text)
                        } else {
                            None
                        }
                    }),
            };
            let key = raw_key
                .map(|k| normalize_prop_key(&k))
                .unwrap_or_else(|| format!("slot_{start_off:#x}"));
            if !key.starts_with("slot_") {
                ctx.record_prop_write(&key);
            }
            let (target, value) = if op.form == SpeculationForm::Open {
                let base = mem_base_disp(&di.insn.operands[1])
                    .map(|(b, _)| reg_expr(b, env))
                    .unwrap_or_else(|| IrExpr::Ident("obj".to_string()));
                let val = reg_index(&di.insn.operands[0])
                    .map(|r| reg_expr(r, env))
                    .unwrap_or_else(|| IrExpr::Ident("val".to_string()));
                (base, val)
            } else {
                let base = env.regs[0]
                    .expr
                    .clone()
                    .unwrap_or_else(|| IrExpr::Ident("obj".to_string()));
                let val = if env.regs[2].written_since_call {
                    env.regs[2].expr.clone()
                } else {
                    env.regs[1].expr.clone()
                }
                .unwrap_or_else(|| IrExpr::Ident("val".to_string()));
                (base, val)
            };
            ctx.note_expr(&target);
            ctx.note_expr(&value);
            out.push(IrStmt::PropStore {
                target,
                key,
                value,
                provenance,
            });
        }
        IrOpKind::PropHas => {
            let key = match &op.detail {
                OpDetail::PropertyKey { key } => normalize_prop_key(key),
                _ => "prop".to_string(),
            };
            ctx.record_prop_read(&key);
            let obj = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("obj".to_string()));
            ctx.note_expr(&obj);
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::PropHas {
                    obj: Box::new(obj),
                    key,
                },
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::PropDelete => {
            let key = match &op.detail {
                OpDetail::PropertyKey { key } => normalize_prop_key(key),
                _ => "prop".to_string(),
            };
            ctx.record_prop_write(&key);
            let obj = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("obj".to_string()));
            ctx.note_expr(&obj);
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::PropDelete {
                    obj: Box::new(obj),
                    key,
                },
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::ElemGet => {
            let obj = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("arr".to_string()));
            let index = env.regs[1]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("idx".to_string()));
            ctx.note_expr(&obj);
            ctx.note_expr(&index);
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::ElemGet {
                    obj: Box::new(obj),
                    index: Box::new(index),
                },
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::ElemSet => {
            let target = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("arr".to_string()));
            let index = env.regs[1]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("idx".to_string()));
            let value = env.regs[2]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("val".to_string()));
            ctx.note_expr(&target);
            ctx.note_expr(&index);
            ctx.note_expr(&value);
            out.push(IrStmt::ElemStore {
                target,
                index,
                value,
                provenance,
            });
        }
        IrOpKind::ElemHas => {
            let obj = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("obj".to_string()));
            let index = env.regs[1]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("key".to_string()));
            ctx.note_expr(&obj);
            ctx.note_expr(&index);
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::ElemHas {
                    obj: Box::new(obj),
                    index: Box::new(index),
                },
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::ElemDelete => {
            let obj = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("obj".to_string()));
            let index = env.regs[1]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("key".to_string()));
            ctx.note_expr(&obj);
            ctx.note_expr(&index);
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::ElemDelete {
                    obj: Box::new(obj),
                    index: Box::new(index),
                },
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::Call | IrOpKind::Construct | IrOpKind::CallBuiltin | IrOpKind::TailCall => {
            let args = env.infer_call_args(4);
            for a in &args {
                ctx.note_expr(a);
            }
            let (expr, is_tail) = match op.kind {
                IrOpKind::CallBuiltin => {
                    let bname = match &op.detail {
                        OpDetail::BuiltinName { name } => normalize_builtin_name(name),
                        OpDetail::RuntimeOp { name } => name.clone(),
                        _ => env.regs[10]
                            .expr
                            .as_ref()
                            .and_then(extract_callee_name)
                            .unwrap_or_else(|| "builtin".to_string()),
                    };
                    ctx.record_call_edge(
                        bname.clone(),
                        None,
                        CallEdgeKind::Builtin,
                        Confidence::Proven,
                    );
                    (IrExpr::CallBuiltin { name: bname, args }, false)
                }
                IrOpKind::Construct => {
                    let (callee, t_name, t_idx, edge_kind) = resolve_call_target(&op.detail, env);
                    ctx.record_call_edge(t_name, t_idx, edge_kind, Confidence::Proven);
                    (
                        IrExpr::Construct {
                            callee: Box::new(callee),
                            args,
                        },
                        false,
                    )
                }
                IrOpKind::TailCall => {
                    let (callee, t_name, t_idx, _) = resolve_call_target(&op.detail, env);
                    ctx.record_call_edge(t_name, t_idx, CallEdgeKind::Tail, Confidence::Proven);
                    (
                        IrExpr::Call {
                            callee: Box::new(callee),
                            args,
                        },
                        true,
                    )
                }
                _ => {
                    let (callee, t_name, t_idx, edge_kind) = resolve_call_target(&op.detail, env);
                    if let IrExpr::PropGet { key, .. } = &callee {
                        ctx.record_prop_read(key);
                    }
                    let conf = if t_idx.is_some()
                        || matches!(
                            op.detail,
                            OpDetail::RuntimeOp { .. } | OpDetail::PropertyKey { .. }
                        ) {
                        Confidence::Proven
                    } else {
                        Confidence::Inferred
                    };
                    ctx.record_call_edge(t_name, t_idx, edge_kind, conf);
                    (
                        IrExpr::Call {
                            callee: Box::new(callee),
                            args,
                        },
                        false,
                    )
                }
            };
            if is_tail {
                out.push(IrStmt::Return {
                    value: Some(expr),
                    provenance,
                });
            } else {
                let dst = ctx.fresh_temp();
                out.push(IrStmt::Let {
                    name: dst.clone(),
                    value: expr,
                    provenance,
                });
                env.clear_caller_saved_after_call();
                env.regs[0].expr = Some(IrExpr::Ident(dst));
                env.regs[0].written_since_call = true;
                env.last_ret_is_float = false;
            }
        }
        IrOpKind::NewObject | IrOpKind::NewDictionary => {
            let alloc_info = env.regs[9]
                .raw_imm
                .and_then(|v| u32::try_from(v & 0xffff_ffff).ok())
                .and_then(|alloc_idx| ctx.layouts.allocation_fields(alloc_idx, ctx.text));
            let mut shape_id = None;
            let shape = if let Some((s_id, fields)) = alloc_info {
                shape_id = Some(s_id);
                let names: Vec<String> = fields
                    .into_iter()
                    .map(|(_, name)| {
                        ctx.record_prop_write(&name);
                        name
                    })
                    .collect();
                if names.is_empty() {
                    format!("shape_{s_id}")
                } else {
                    names.join(", ")
                }
            } else {
                match &op.detail {
                    OpDetail::AllocShape { shape } => shape.clone(),
                    _ => if op.kind == IrOpKind::NewDictionary {
                        "Dictionary"
                    } else {
                        "Object"
                    }
                    .to_string(),
                }
            };
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::NewObject { shape },
                provenance,
            });
            env.clear_caller_saved_after_call();
            env.regs[0].expr = Some(IrExpr::Ident(dst));
            env.regs[0].object_shape = shape_id;
            env.regs[0].written_since_call = true;
        }
        IrOpKind::NewArray => {
            let len_hint = env.regs[0].raw_imm.and_then(|v| usize::try_from(v).ok());
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::NewArray { len_hint },
                provenance,
            });
            env.clear_caller_saved_after_call();
            env.regs[0].expr = Some(IrExpr::Ident(dst));
            env.regs[0].written_since_call = true;
        }
        IrOpKind::NewClosure => {
            let name = match &op.detail {
                OpDetail::FunctionTarget { name, .. } => name.clone(),
                OpDetail::AllocShape { shape } => shape.clone(),
                _ => "closure".to_string(),
            };
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::NewClosure { name },
                provenance,
            });
            env.clear_caller_saved_after_call();
            env.regs[0].expr = Some(IrExpr::Ident(dst));
            env.regs[0].written_since_call = true;
        }
        IrOpKind::NewClass => {
            let name = match &op.detail {
                OpDetail::AllocShape { shape } => shape.clone(),
                _ => "class".to_string(),
            };
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::NewClass { name },
                provenance,
            });
            env.clear_caller_saved_after_call();
            env.regs[0].expr = Some(IrExpr::Ident(dst));
            env.regs[0].written_since_call = true;
        }
        IrOpKind::GlobalGet => {
            let slot = match &op.detail {
                OpDetail::BindingSlot { slot } => normalize_binding_slot(slot),
                OpDetail::PropertyKey { key } => normalize_prop_key(key),
                _ => "global".to_string(),
            };
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::Global(slot),
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::GlobalSet => {
            let slot = match &op.detail {
                OpDetail::BindingSlot { slot } => normalize_binding_slot(slot),
                OpDetail::PropertyKey { key } => normalize_prop_key(key),
                _ => "global".to_string(),
            };
            let value = if op.form == SpeculationForm::Open {
                reg_index(&di.insn.operands[0])
                    .map(|r| reg_expr(r, env))
                    .unwrap_or_else(|| IrExpr::Ident("val".to_string()))
            } else {
                env.regs[0]
                    .expr
                    .clone()
                    .unwrap_or_else(|| IrExpr::Ident("val".to_string()))
            };
            ctx.note_expr(&value);
            out.push(IrStmt::GlobalStore {
                slot,
                value,
                provenance,
            });
        }
        IrOpKind::CaptureGet => {
            let slot = match &op.detail {
                OpDetail::BindingSlot { slot } => slot.clone(),
                _ => "capture".to_string(),
            };
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::Capture(slot),
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::CaptureSet => {
            let slot = match &op.detail {
                OpDetail::BindingSlot { slot } => slot.clone(),
                _ => "capture".to_string(),
            };
            let value = reg_index(&di.insn.operands[0])
                .map(|r| reg_expr(r, env))
                .unwrap_or_else(|| IrExpr::Ident("val".to_string()));
            ctx.note_expr(&value);
            out.push(IrStmt::CaptureStore {
                slot,
                value,
                provenance,
            });
        }
        IrOpKind::Arith | IrOpKind::Bitwise => {
            let op_sym = match &op.detail {
                OpDetail::ArithOp { op } => map_arith_symbol(op),
                _ => "+",
            };
            let expr = if op.form == SpeculationForm::Open {
                build_inline_arith_expr(op_sym, di, env)
            } else {
                let lhs = env.regs[0]
                    .expr
                    .clone()
                    .unwrap_or_else(|| IrExpr::Ident("lhs".to_string()));
                let rhs = env.regs[1]
                    .expr
                    .clone()
                    .unwrap_or_else(|| IrExpr::Ident("rhs".to_string()));
                IrExpr::Binary {
                    op: op_sym.to_string(),
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                }
            };
            ctx.note_expr(&expr);
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: expr,
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::Compare => {
            let expr = if op.form == SpeculationForm::Open {
                let (lhs, rhs) = extract_cmp_operands(di, env);
                env.last_cmp = Some(CmpInfo {
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                });
                let op_sym = match &op.detail {
                    OpDetail::CompareOp { op } => map_compare_symbol(op),
                    _ => "==",
                };
                IrExpr::Binary {
                    op: op_sym.to_string(),
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                }
            } else {
                let op_sym = match &op.detail {
                    OpDetail::CompareOp { op } => map_compare_symbol(op),
                    _ => "===",
                };
                let lhs = env.regs[0]
                    .expr
                    .clone()
                    .unwrap_or_else(|| IrExpr::Ident("lhs".to_string()));
                let rhs = env.regs[1]
                    .expr
                    .clone()
                    .unwrap_or_else(|| IrExpr::Ident("rhs".to_string()));
                env.last_cmp = Some(CmpInfo {
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                });
                IrExpr::Binary {
                    op: op_sym.to_string(),
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                }
            };
            ctx.note_expr(&expr);
            cond_out = Some(expr.clone());
            // Emit `Let` only when result goes into a general register (`cset` or stub call), not flags-only `cmp; b.cc`.
            let sets_reg = op.form != SpeculationForm::Open
                || (di.func_off + 4 < end_off
                    && !matches!(
                        di.insn.opcode,
                        Opcode::SUBS | Opcode::ADDS | Opcode::ANDS | Opcode::FCMP | Opcode::FCMPE
                    ));
            if sets_reg {
                let dst = ctx.fresh_temp();
                out.push(IrStmt::Let {
                    name: dst.clone(),
                    value: expr,
                    provenance,
                });
                set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
            }
        }
        IrOpKind::TypeTest => {
            let tested = match &op.detail {
                OpDetail::TypeGuard { tested } => tested.clone(),
                _ => "Type".to_string(),
            };
            let val = reg_index(&di.insn.operands[1])
                .or_else(|| reg_index(&di.insn.operands[0]))
                .map(|r| reg_expr(r, env))
                .or_else(|| env.regs[0].expr.clone())
                .unwrap_or_else(|| IrExpr::Ident("val".to_string()));
            ctx.note_expr(&val);
            let expr = IrExpr::TypeTest {
                value: Box::new(val),
                tested,
            };
            cond_out = Some(expr.clone());
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: expr,
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::Convert => {
            let val = reg_index(&di.insn.operands[1])
                .map(|r| reg_expr(r, env))
                .or_else(|| simd_reg_index(&di.insn.operands[1]).map(|s| f_reg_expr(s, env)))
                .or_else(|| env.regs[0].expr.clone())
                .unwrap_or_else(|| IrExpr::Ident("val".to_string()));
            ctx.note_expr(&val);
            let expr = IrExpr::Convert {
                kind: match di.insn.opcode {
                    Opcode::SCVTF | Opcode::UCVTF => "toNumber".to_string(),
                    Opcode::FCVTZS | Opcode::FCVTZU | Opcode::FJCVTZS => "toInt32".to_string(),
                    _ => "convert".to_string(),
                },
                value: Box::new(val),
            };
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: expr,
                provenance,
            });
            set_dst_reg(op.form, di, IrExpr::Ident(dst), env);
        }
        IrOpKind::Strcat => {
            let mut parts = env.infer_call_args(3);
            if parts.is_empty()
                && let Some(e) = &env.regs[12].expr
            {
                parts.push(e.clone());
            }
            if parts.is_empty() {
                parts.push(IrExpr::Ident("str".to_string()));
            }
            for p in &parts {
                ctx.note_expr(p);
            }
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Let {
                name: dst.clone(),
                value: IrExpr::Strcat { parts },
                provenance,
            });
            env.clear_caller_saved_after_call();
            env.regs[0].expr = Some(IrExpr::Ident(dst));
            env.regs[0].written_since_call = true;
        }
        IrOpKind::Await => {
            let promise = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("promise".to_string()));
            ctx.note_expr(&promise);
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Await {
                dst: Some(dst.clone()),
                promise,
                provenance,
            });
            env.clear_caller_saved_after_call();
            env.regs[0].expr = Some(IrExpr::Ident(dst));
            env.regs[0].written_since_call = true;
        }
        IrOpKind::Yield => {
            let value = if env.regs[0].written_since_call {
                env.regs[0].expr.clone()
            } else {
                None
            };
            if let Some(ref v) = value {
                ctx.note_expr(v);
            }
            let dst = ctx.fresh_temp();
            out.push(IrStmt::Yield {
                dst: Some(dst.clone()),
                value,
                provenance,
            });
            env.clear_caller_saved_after_call();
            env.regs[0].expr = Some(IrExpr::Ident(dst));
            env.regs[0].written_since_call = true;
        }
    }

    (out, cond_out)
}

fn bind_result_reg(
    form: SpeculationForm,
    di: &DecodedCfgInsn,
    expr: IrExpr,
    env: &mut BlockEnv,
    ctx: &mut LiftContext<'_>,
    out: &mut Vec<IrStmt>,
    provenance: ProvenMeta,
) {
    let dst = ctx.fresh_temp();
    out.push(IrStmt::Let {
        name: dst.clone(),
        value: expr.clone(),
        provenance,
    });
    if form == SpeculationForm::Open {
        set_dst_reg(form, di, expr, env);
    } else {
        env.clear_caller_saved_after_call();
        env.regs[0].expr = Some(expr);
        env.regs[0].written_since_call = true;
    }
    let _ = dst;
}

fn set_dst_reg(form: SpeculationForm, di: &DecodedCfgInsn, expr: IrExpr, env: &mut BlockEnv) {
    if form != SpeculationForm::Open || matches!(di.insn.opcode, Opcode::BL | Opcode::BLR) {
        env.clear_caller_saved_after_call();
        env.regs[0].expr = Some(expr);
        env.regs[0].written_since_call = true;
        env.last_ret_is_float = false;
        return;
    }
    if let Some(rd) = reg_index(&di.insn.operands[0])
        && (rd as usize) < 31
    {
        env.regs[rd as usize].expr = Some(expr);
        env.regs[rd as usize].written_since_call = true;
        if rd == 0 {
            env.last_ret_is_float = false;
        }
    } else if let Some(sd) = simd_reg_index(&di.insn.operands[0])
        && (sd as usize) < 32
    {
        env.f_regs[sd as usize].expr = Some(expr);
        env.f_regs[sd as usize].written_since_call = true;
        if sd == 0 {
            env.last_ret_is_float = true;
        }
    }
}

fn step_reg_env(di: &DecodedCfgInsn, idx: usize, env: &mut BlockEnv, ctx: &mut LiftContext<'_>) {
    let insn = &di.insn;
    let l = ctx.constants.layout();
    match insn.opcode {
        Opcode::MOVZ => {
            if let Some((rd, val)) = decode_movz(insn)
                && (rd as usize) < 31
            {
                let mut st = RegState {
                    raw_imm: Some(val),
                    written_since_call: true,
                    ..Default::default()
                };
                if matches!(insn.operands[0], Operand::Register(SizeCode::X, _))
                    && let Some(jsv) = decode_jsvalue_expr(val)
                {
                    st.expr = Some(jsv);
                } else {
                    st.expr = Some(IrExpr::NumberLit((val as i64) as f64));
                }
                env.regs[rd as usize] = st;
                if rd == 0 {
                    env.last_ret_is_float = false;
                }
            }
        }
        Opcode::MOVN => {
            if let Some((rd, val)) = decode_movn(insn)
                && (rd as usize) < 31
            {
                env.regs[rd as usize] = RegState {
                    raw_imm: Some(val),
                    expr: Some(IrExpr::NumberLit((val as i64) as f64)),
                    written_since_call: true,
                    ..Default::default()
                };
            }
        }
        Opcode::MOVK => {
            if let Some((rd, shift, imm16)) = decode_movk(insn)
                && (rd as usize) < 31
                && let Some(prev) = env.regs[rd as usize].raw_imm
            {
                let next = (prev & !(0xffffu64 << shift)) | ((imm16 as u64) << shift);
                env.regs[rd as usize].raw_imm = Some(next);
                if shift == 48 {
                    let is_mul_magic =
                        ctx.cfg.insns.get(idx + 1).is_some_and(|n| {
                            matches!(n.insn.opcode, Opcode::SMULH | Opcode::UMULH)
                        });
                    if !is_mul_magic && let Some(expr) = decode_jsvalue_expr(next) {
                        ctx.note_expr(&expr);
                        env.regs[rd as usize].expr = Some(expr);
                    }
                } else if shift == 16 && (next >> 32) == 0 {
                    // 32-bit immediate (e.g., stub site/string index in x9/w9 or integer).
                    env.regs[rd as usize].expr = Some(IrExpr::NumberLit(next as f64));
                }
            }
        }
        Opcode::FMOV => {
            if let Some(sd) = simd_reg_index(&insn.operands[0])
                && (sd as usize) < 32
            {
                let val_opt = match insn.operands[1] {
                    Operand::ImmediateDouble(v) => Some(v),
                    Operand::Register(_, rn) if (rn as usize) < 31 => {
                        env.regs[rn as usize].raw_imm.and_then(|bits| {
                            if bits == 0x8000_0000_0000_0000 {
                                None
                            } else {
                                let v = f64::from_bits(bits);
                                v.is_finite().then_some(v)
                            }
                        })
                    }
                    Operand::SIMDRegister(_, sn) if (sn as usize) < 32 => {
                        env.f_regs[sn as usize].expr.as_ref().and_then(|e| {
                            if let IrExpr::NumberLit(v) = e {
                                Some(*v)
                            } else {
                                None
                            }
                        })
                    }
                    _ => None,
                };
                if let Some(v) = val_opt {
                    ctx.record_number(v);
                    env.f_regs[sd as usize] = RegState {
                        expr: Some(IrExpr::NumberLit(v)),
                        written_since_call: true,
                        ..Default::default()
                    };
                    if sd == 0 {
                        env.last_ret_is_float = true;
                    }
                } else if let Some(rn) = reg_index(&insn.operands[1])
                    && (rn as usize) < 31
                {
                    env.f_regs[sd as usize] = env.regs[rn as usize].clone();
                } else if let Some(sn) = simd_reg_index(&insn.operands[1])
                    && (sn as usize) < 32
                {
                    env.f_regs[sd as usize] = env.f_regs[sn as usize].clone();
                }
            } else if let Some(rd) = reg_index(&insn.operands[0])
                && (rd as usize) < 31
                && let Some(sn) = simd_reg_index(&insn.operands[1])
                && (sn as usize) < 32
            {
                env.regs[rd as usize] = env.f_regs[sn as usize].clone();
                env.regs[rd as usize].written_since_call = true;
            }
        }
        Opcode::ADR | Opcode::ADRP => {
            if let (Some(rd), Operand::PCOffset(delta)) =
                (reg_index(&insn.operands[0]), &insn.operands[1])
                && (rd as usize) < 31
            {
                let pc_addr = if matches!(insn.opcode, Opcode::ADRP) {
                    ((di.code_off as i64) & !0xfff).checked_add(*delta)
                } else {
                    (di.code_off as i64).checked_add(*delta)
                };
                env.regs[rd as usize] = RegState {
                    pc_addr,
                    ..Default::default()
                };
            }
        }
        Opcode::ORR => {
            let hints = env.caller_hints();
            if let Some((rd, val)) = decode_orr_mov(insn, &hints)
                && (rd as usize) < 31
            {
                let expr =
                    decode_jsvalue_expr(val).unwrap_or(IrExpr::NumberLit((val as i64) as f64));
                ctx.note_expr(&expr);
                env.regs[rd as usize] = RegState {
                    raw_imm: Some(val),
                    expr: Some(expr),
                    written_since_call: true,
                    ..Default::default()
                };
            } else if reg_index(&insn.operands[1]) == Some(31)
                && let Some(rd) = reg_index(&insn.operands[0])
                && let Some(rm) = reg_index(&insn.operands[2])
                && (rd as usize) < 31
                && (rm as usize) < 31
            {
                env.regs[rd as usize] = env.regs[rm as usize].clone();
                env.regs[rd as usize].written_since_call = true;
            }
        }
        Opcode::ADD | Opcode::ADDS | Opcode::SUB | Opcode::SUBS => {
            let is_sub = matches!(insn.opcode, Opcode::SUB | Opcode::SUBS);
            let rd = reg_index(&insn.operands[0]);
            if rd == Some(31) && matches!(insn.opcode, Opcode::SUBS | Opcode::ADDS) {
                let (lhs, rhs) = extract_cmp_operands(di, env);
                env.last_cmp = Some(CmpInfo { lhs, rhs });
                return;
            }
            if let Some(rd) = rd
                && (rd as usize) < 31
                && rd != 29
            {
                let rn = reg_index(&insn.operands[1]);
                let imm = imm_operand(&insn.operands[2]);
                if let (Some(rn), Some(imm)) = (rn, imm) {
                    let simm = if is_sub { -(imm as i64) } else { imm as i64 };
                    if rn == 26 {
                        env.regs[rd as usize] = RegState {
                            x26_off: Some(simm),
                            ..Default::default()
                        };
                        return;
                    }
                    if (rn as usize) < 31 {
                        if let Some(xo) = env.regs[rn as usize].x26_off {
                            env.regs[rd as usize] = RegState {
                                x26_off: Some(xo.wrapping_add(simm)),
                                ..Default::default()
                            };
                            return;
                        }
                        if let Some(p) = env.regs[rn as usize].pc_addr {
                            env.regs[rd as usize] = RegState {
                                pc_addr: Some(p.wrapping_add(simm)),
                                ..Default::default()
                            };
                            return;
                        }
                        if let Some(v) = env.regs[rn as usize].raw_imm {
                            let next = v.wrapping_add(simm as u64);
                            env.regs[rd as usize] = RegState {
                                raw_imm: Some(next),
                                expr: Some(IrExpr::NumberLit((next as i64) as f64)),
                                written_since_call: true,
                                ..Default::default()
                            };
                        }
                    }
                }
            }
        }
        Opcode::FCMP | Opcode::FCMPE => {
            let (lhs, rhs) = extract_cmp_operands(di, env);
            env.last_cmp = Some(CmpInfo { lhs, rhs });
        }
        Opcode::LDR
        | Opcode::LDUR
        | Opcode::LDRB
        | Opcode::LDRH
        | Opcode::LDRSW
        | Opcode::LDRSH
        | Opcode::LDRSB
        | Opcode::LDURB
        | Opcode::LDURH => {
            if let Operand::PCOffset(delta) = insn.operands[1]
                && let Some(target) = (di.code_off as i64).checked_add(delta)
                && target >= 0
                && ctx.constants.is_in_constant_pool(target as u32)
            {
                if let Some(sd) = simd_reg_index(&insn.operands[0])
                    && (sd as usize) < 32
                    && let Some(bits) = ctx.constants.read_literal_u64(target as u32)
                {
                    let val = f64::from_bits(bits);
                    if val.is_finite() {
                        ctx.record_number(val);
                        env.f_regs[sd as usize] = RegState {
                            expr: Some(IrExpr::NumberLit(val)),
                            written_since_call: true,
                            ..Default::default()
                        };
                    }
                } else if let Some(rd) = reg_index(&insn.operands[0])
                    && (rd as usize) < 31
                    && let Some(bits) = ctx.constants.read_literal_u64(target as u32)
                {
                    let expr = decode_jsvalue_expr(bits)
                        .unwrap_or_else(|| IrExpr::NumberLit(f64::from_bits(bits)));
                    ctx.note_expr(&expr);
                    env.regs[rd as usize] = RegState {
                        raw_imm: Some(bits),
                        expr: Some(expr),
                        written_since_call: true,
                        ..Default::default()
                    };
                }
                return;
            }
            if let Some((base, disp)) = mem_base_disp(&insn.operands[1]) {
                // Stack argument load: `[x29, #16 + 8*k]`.
                if base == 29 && disp >= 16 && (disp - 16) % 8 == 0 {
                    let arg_idx = 8 + ((disp - 16) / 8) as usize;
                    ctx.max_param_seen = ctx.max_param_seen.max(arg_idx + 1);
                    let expr = IrExpr::Ident(format!("arg{arg_idx}"));
                    if let Some(rd) = reg_index(&insn.operands[0])
                        && (rd as usize) < 31
                    {
                        env.regs[rd as usize] = RegState {
                            expr: Some(expr),
                            written_since_call: true,
                            ..Default::default()
                        };
                    }
                    return;
                }
                // Local stack slot restore: `[sp, #off]` or `[x29, #-off]`.
                if base == 31 || base == 29 {
                    let slot_key = encode_stack_slot(base, disp);
                    if let Some(saved) = env.stack_slots.get(&slot_key).cloned() {
                        if let Some(rd) = reg_index(&insn.operands[0])
                            && (rd as usize) < 31
                        {
                            env.regs[rd as usize] = saved;
                        } else if let Some(sd) = simd_reg_index(&insn.operands[0])
                            && (sd as usize) < 32
                        {
                            env.f_regs[sd as usize] = saved;
                        }
                    }
                    return;
                }
                // `singleCharacterStrings` lookup: `ldr xD, [xS, #ascii*8]`.
                if (base as usize) < 31
                    && env.regs[base as usize].is_single_char_strings
                    && disp >= 0
                    && disp % 8 == 0
                    && disp / 8 < 128
                {
                    let ch = char::from((disp / 8) as u8);
                    let s = ch.to_string();
                    ctx.record_string(&s);
                    if let Some(rd) = reg_index(&insn.operands[0])
                        && (rd as usize) < 31
                    {
                        env.regs[rd as usize] = RegState {
                            expr: Some(IrExpr::StringLit(s)),
                            written_since_call: true,
                            ..Default::default()
                        };
                    }
                    return;
                }
                // `x26` relative tracking.
                let total_x26 = if base == 26 {
                    Some(disp)
                } else if (base as usize) < 31 {
                    env.regs[base as usize]
                        .x26_off
                        .map(|xo| xo.wrapping_add(disp))
                } else {
                    None
                };
                if let Some(x26_off) = total_x26
                    && let Some(rd) = reg_index(&insn.operands[0])
                    && (rd as usize) < 31
                {
                    let mut st = RegState::default();
                    if x26_off == 0x58 {
                        st.is_single_char_strings = true;
                    } else if x26_off == l.runtime_table_offset {
                        st.is_rt_table = true;
                    } else if x26_off >= l.string_cells_start && x26_off < l.string_cells_end {
                        let str_idx = ((x26_off - l.string_cells_start) / 4) as u32;
                        if let Some(s) = ctx.text.resolve_string_constant(str_idx) {
                            ctx.record_string(&s);
                            st.expr = Some(IrExpr::StringLit(s));
                            st.written_since_call = true;
                        }
                    }
                    env.regs[rd as usize] = st;
                    return;
                }
                // `pc_addr` constant pool load.
                if (base as usize) < 31
                    && let Some(p) = env.regs[base as usize].pc_addr
                    && let Ok(addr) = u32::try_from(p.wrapping_add(disp))
                    && ctx.constants.is_in_constant_pool(addr)
                    && let Some(bits) = ctx.constants.read_literal_u64(addr)
                {
                    if let Some(sd) = simd_reg_index(&insn.operands[0])
                        && (sd as usize) < 32
                    {
                        let val = f64::from_bits(bits);
                        if val.is_finite() {
                            ctx.record_number(val);
                            env.f_regs[sd as usize] = RegState {
                                expr: Some(IrExpr::NumberLit(val)),
                                written_since_call: true,
                                ..Default::default()
                            };
                        }
                    } else if let Some(rd) = reg_index(&insn.operands[0])
                        && (rd as usize) < 31
                    {
                        let expr = decode_jsvalue_expr(bits)
                            .unwrap_or_else(|| IrExpr::NumberLit(f64::from_bits(bits)));
                        ctx.note_expr(&expr);
                        env.regs[rd as usize] = RegState {
                            raw_imm: Some(bits),
                            expr: Some(expr),
                            written_since_call: true,
                            ..Default::default()
                        };
                    }
                }
            }
        }
        Opcode::STR | Opcode::STUR => {
            if let Some((base, disp)) = mem_base_disp(&insn.operands[1])
                && (base == 31 || base == 29)
            {
                let slot_key = encode_stack_slot(base, disp);
                if let Some(rt) = reg_index(&insn.operands[0])
                    && (rt as usize) < 31
                {
                    env.stack_slots
                        .insert(slot_key, env.regs[rt as usize].clone());
                } else if let Some(st) = simd_reg_index(&insn.operands[0])
                    && (st as usize) < 32
                {
                    env.stack_slots
                        .insert(slot_key, env.f_regs[st as usize].clone());
                }
            }
        }
        Opcode::STP => {
            if let Some((base, disp)) = mem_base_disp(&insn.operands[2])
                && (base == 31 || base == 29)
            {
                if let Some(r0) = reg_index(&insn.operands[0])
                    && (r0 as usize) < 31
                {
                    env.stack_slots
                        .insert(encode_stack_slot(base, disp), env.regs[r0 as usize].clone());
                }
                if let Some(r1) = reg_index(&insn.operands[1])
                    && (r1 as usize) < 31
                {
                    env.stack_slots.insert(
                        encode_stack_slot(base, disp + 8),
                        env.regs[r1 as usize].clone(),
                    );
                }
            }
        }
        Opcode::LDP => {
            if let Some((base, disp)) = mem_base_disp(&insn.operands[2])
                && (base == 31 || base == 29)
            {
                if let Some(r0) = reg_index(&insn.operands[0])
                    && (r0 as usize) < 31
                    && let Some(saved) =
                        env.stack_slots.get(&encode_stack_slot(base, disp)).cloned()
                {
                    env.regs[r0 as usize] = saved;
                }
                if let Some(r1) = reg_index(&insn.operands[1])
                    && (r1 as usize) < 31
                    && let Some(saved) = env
                        .stack_slots
                        .get(&encode_stack_slot(base, disp + 8))
                        .cloned()
                {
                    env.regs[r1 as usize] = saved;
                }
            }
        }
        Opcode::BL => {
            if let Operand::PCOffset(delta) = di.insn.operands[0]
                && let Some(target) = (di.code_off as i64).checked_add(delta)
                && target >= 0
            {
                let hints = env.caller_hints();
                let resolved = ctx.calls.resolve_target(target as u32, Some(&hints));
                if let CallTargetKind::SharedCodeStub { label, .. } = &resolved.kind
                    && let Some(rest) = label.strip_prefix("StringConstant(")
                    && let Some(inner) = rest.strip_suffix(')')
                    && let Ok(parsed) = serde_json::from_str::<String>(inner)
                {
                    ctx.record_string(&parsed);
                    env.clear_caller_saved_after_call();
                    env.regs[0].expr = Some(IrExpr::StringLit(parsed));
                    env.regs[0].written_since_call = true;
                    return;
                }
            }
            env.clear_caller_saved_after_call();
        }
        _ => {}
    }
}

fn encode_stack_slot(base: u16, disp: i64) -> i64 {
    ((base as i64) << 48) ^ disp
}

fn format_annotated_insn(di: &DecodedCfgInsn, env: &BlockEnv, ctx: &LiftContext<'_>) -> String {
    let mut line = format!("+{:#06x}: {:08x}  {}", di.func_off, di.raw, di.insn);
    let mut notes = Vec::new();
    match di.insn.opcode {
        Opcode::BL | Opcode::B => {
            if let Operand::PCOffset(delta) = di.insn.operands[0]
                && let Some(target) = (di.code_off as i64).checked_add(delta)
                && target >= 0
            {
                let target_u32 = target as u32;
                if target_u32 < ctx.func.code_start || target_u32 >= ctx.func.code_end {
                    let hints = env.caller_hints();
                    let resolved = ctx.calls.resolve_target(target_u32, Some(&hints));
                    if resolved.is_resolved() {
                        notes.push(resolved.format_annotation());
                    }
                } else {
                    notes.push(format!("-> +{:#x}", target_u32 - ctx.func.code_start));
                }
            }
        }
        Opcode::LDR | Opcode::LDUR | Opcode::STR | Opcode::STUR => {
            if let Some((base, disp)) = mem_base_disp(&di.insn.operands[1])
                && base == 26
                && let Some(desc) = ctx.constants.describe_instance_offset(disp, ctx.text)
            {
                notes.push(desc);
            }
        }
        _ => {}
    }
    if !notes.is_empty() {
        let _ = write!(line, " ; {}", notes.join(" | "));
    }
    line
}

fn structure_cfg(
    cfg: &FunctionCfg,
    block_stmts: &mut [Vec<IrStmt>],
    block_conds: &[Option<IrExpr>],
    ctx: &mut LiftContext<'_>,
) -> Vec<IrStmt> {
    if cfg.blocks.is_empty() {
        return Vec::new();
    }

    // Compute RPO order from block 0 to detect back-edges (natural loops).
    let rpo = compute_rpo(cfg);
    let mut rpo_pos = vec![usize::MAX; cfg.blocks.len()];
    for (pos, &b_id) in rpo.iter().enumerate() {
        rpo_pos[b_id] = pos;
    }

    let mut loop_headers = HashSet::new();
    for b in &cfg.blocks {
        if b.is_folded_rare || rpo_pos[b.id] == usize::MAX {
            continue;
        }
        for &s in &b.successors {
            if s < cfg.blocks.len() && rpo_pos[s] <= rpo_pos[b.id] {
                loop_headers.insert(s);
            }
        }
    }

    let mut emitted = vec![false; cfg.blocks.len()];
    let mut result = emit_region(
        0,
        None,
        cfg,
        block_stmts,
        block_conds,
        &loop_headers,
        &mut emitted,
        ctx,
        0,
    );

    // Emit any remaining non-folded blocks (e.g., catch handlers or unreachable blocks).
    for b_id in 0..cfg.blocks.len() {
        if emitted[b_id] || cfg.blocks[b_id].is_folded_rare {
            continue;
        }
        let tail = emit_region(
            b_id,
            None,
            cfg,
            block_stmts,
            block_conds,
            &loop_headers,
            &mut emitted,
            ctx,
            0,
        );
        result.extend(tail);
    }

    result
}

#[allow(clippy::too_many_arguments)]
fn emit_region(
    start_b: usize,
    stop_at: Option<usize>,
    cfg: &FunctionCfg,
    block_stmts: &mut [Vec<IrStmt>],
    block_conds: &[Option<IrExpr>],
    loop_headers: &HashSet<usize>,
    emitted: &mut [bool],
    ctx: &mut LiftContext<'_>,
    depth: usize,
) -> Vec<IrStmt> {
    let mut out = Vec::new();
    if depth > 64 {
        return out;
    }
    let mut cur = Some(start_b);
    while let Some(b_id) = cur {
        if Some(b_id) == stop_at || b_id >= cfg.blocks.len() || emitted[b_id] {
            break;
        }
        let block = &cfg.blocks[b_id];
        if block.is_folded_rare {
            break;
        }
        emitted[b_id] = true;
        out.append(&mut block_stmts[b_id]);

        if block.successors.is_empty() {
            break;
        }
        if block.successors.len() == 1 {
            let next = block.successors[0];
            if Some(next) == stop_at || emitted[next] {
                break;
            }
            cur = Some(next);
            continue;
        }

        // Conditional branch (`block.successors` = `[false_id, true_id]`).
        let false_id = block.successors[0];
        let true_id = block.successors[1];
        let cond = block_conds[b_id].clone().unwrap_or_else(|| IrExpr::Opaque {
            label: "cond".to_string(),
        });

        if loop_headers.contains(&b_id) {
            ctx.inferred_constructs += 1;
            let body = if !emitted[false_id] {
                emit_region(
                    false_id,
                    Some(b_id),
                    cfg,
                    block_stmts,
                    block_conds,
                    loop_headers,
                    emitted,
                    ctx,
                    depth + 1,
                )
            } else {
                Vec::new()
            };
            out.push(IrStmt::While {
                cond: invert_cond_expr(cond),
                body,
                confidence: Confidence::Inferred,
            });
            cur = if !emitted[true_id] && Some(true_id) != stop_at {
                Some(true_id)
            } else {
                None
            };
            continue;
        }

        let merge_id = find_merge_block(cfg, false_id, true_id, stop_at);
        ctx.inferred_constructs += 1;

        // In ARM64 `b.<cond> true_id`, falling through to `false_id` means `!cond` holds.
        let then_body = if Some(false_id) != merge_id && !emitted[false_id] {
            emit_region(
                false_id,
                merge_id.or(stop_at),
                cfg,
                block_stmts,
                block_conds,
                loop_headers,
                emitted,
                ctx,
                depth + 1,
            )
        } else {
            Vec::new()
        };
        let else_body = if Some(true_id) != merge_id && !emitted[true_id] {
            emit_region(
                true_id,
                merge_id.or(stop_at),
                cfg,
                block_stmts,
                block_conds,
                loop_headers,
                emitted,
                ctx,
                depth + 1,
            )
        } else {
            Vec::new()
        };

        out.push(IrStmt::If {
            cond: invert_cond_expr(cond),
            then_body,
            else_body,
            confidence: Confidence::Inferred,
        });

        cur = merge_id.filter(|&m| !emitted[m] && Some(m) != stop_at);
    }
    out
}

fn compute_rpo(cfg: &FunctionCfg) -> Vec<usize> {
    let mut visited = vec![false; cfg.blocks.len()];
    let mut post = Vec::new();
    fn dfs(cfg: &FunctionCfg, b: usize, visited: &mut [bool], post: &mut Vec<usize>) {
        if b >= cfg.blocks.len() || visited[b] || cfg.blocks[b].is_folded_rare {
            return;
        }
        visited[b] = true;
        for &s in &cfg.blocks[b].successors {
            dfs(cfg, s, visited, post);
        }
        post.push(b);
    }
    dfs(cfg, 0, &mut visited, &mut post);
    post.reverse();
    post
}

fn find_merge_block(
    cfg: &FunctionCfg,
    a: usize,
    b: usize,
    stop_at: Option<usize>,
) -> Option<usize> {
    const MAX_MERGE_VISITS: usize = 64;
    let reach_a = reachable_within(cfg, a, stop_at, MAX_MERGE_VISITS);
    let mut queue = std::collections::VecDeque::new();
    let mut seen = HashSet::new();
    queue.push_back(b);
    seen.insert(b);
    while let Some(cur) = queue.pop_front() {
        if Some(cur) == stop_at || seen.len() > MAX_MERGE_VISITS {
            continue;
        }
        if reach_a.contains(&cur) {
            return Some(cur);
        }
        if let Some(blk) = cfg.blocks.get(cur) {
            for &s in &blk.successors {
                if seen.insert(s) {
                    queue.push_back(s);
                }
            }
        }
    }
    None
}

fn reachable_within(
    cfg: &FunctionCfg,
    start: usize,
    stop_at: Option<usize>,
    limit: usize,
) -> HashSet<usize> {
    let mut seen = HashSet::new();
    let mut stack = vec![start];
    while let Some(cur) = stack.pop() {
        if Some(cur) == stop_at || seen.len() >= limit || !seen.insert(cur) {
            continue;
        }
        if let Some(blk) = cfg.blocks.get(cur) {
            for &s in &blk.successors {
                stack.push(s);
            }
        }
    }
    seen
}

fn invert_cond_expr(expr: IrExpr) -> IrExpr {
    match expr {
        IrExpr::Binary { op, lhs, rhs } => {
            let inv = match op.as_str() {
                "==" | "===" => "!=",
                "!=" | "!==" => "==",
                "<" => ">=",
                "<=" => ">",
                ">" => "<=",
                ">=" => "<",
                _ => {
                    return IrExpr::Unary {
                        op: "!".to_string(),
                        arg: Box::new(IrExpr::Binary { op, lhs, rhs }),
                    };
                }
            };
            IrExpr::Binary {
                op: inv.to_string(),
                lhs,
                rhs,
            }
        }
        IrExpr::Cond { raw_cond, lhs, rhs } => {
            let inv = match raw_cond.as_str() {
                "eq" => "ne",
                "ne" => "eq",
                "lt" => "ge",
                "le" => "gt",
                "gt" => "le",
                "ge" => "lt",
                "hi" => "ls",
                "ls" => "hi",
                "hs" => "lo",
                "lo" => "hs",
                _ => {
                    return IrExpr::Unary {
                        op: "!".to_string(),
                        arg: Box::new(IrExpr::Cond { raw_cond, lhs, rhs }),
                    };
                }
            };
            if let (Some(l), Some(r)) = (&lhs, &rhs)
                && let Some(sym) = cond_mnemonic_to_op(inv)
            {
                return IrExpr::Binary {
                    op: sym.to_string(),
                    lhs: l.clone(),
                    rhs: r.clone(),
                };
            }
            IrExpr::Cond {
                raw_cond: inv.to_string(),
                lhs,
                rhs,
            }
        }
        other => IrExpr::Unary {
            op: "!".to_string(),
            arg: Box::new(other),
        },
    }
}

fn build_branch_cond(cond: &str, env: &BlockEnv, ctx: &mut LiftContext<'_>) -> IrExpr {
    if let Some(cmp) = &env.last_cmp
        && let Some(sym) = cond_mnemonic_to_op(cond)
    {
        let expr = IrExpr::Binary {
            op: sym.to_string(),
            lhs: Box::new(cmp.lhs.clone()),
            rhs: Box::new(cmp.rhs.clone()),
        };
        ctx.note_expr(&expr);
        return expr;
    }
    if let Some(rest) = cond
        .strip_prefix("cbz ")
        .or_else(|| cond.strip_prefix("cbnz "))
    {
        let reg_name = rest.trim();
        let lhs = parse_reg_name(reg_name)
            .and_then(|r| env.regs.get(r).and_then(|s| s.expr.clone()))
            .unwrap_or_else(|| IrExpr::Ident(reg_name.to_string()));
        ctx.note_expr(&lhs);
        return IrExpr::Binary {
            op: if cond.starts_with("cbz ") { "==" } else { "!=" }.to_string(),
            lhs: Box::new(lhs),
            rhs: Box::new(IrExpr::NumberLit(0.0)),
        };
    }
    if let Some((op_word, rest)) = cond.split_once(' ')
        && (op_word == "tbz" || op_word == "tbnz")
        && let Some((reg_str, bit_str)) = rest.split_once(',')
    {
        let reg_name = reg_str.trim();
        let lhs = parse_reg_name(reg_name)
            .and_then(|r| env.regs.get(r).and_then(|s| s.expr.clone()))
            .unwrap_or_else(|| IrExpr::Ident(reg_name.to_string()));
        ctx.note_expr(&lhs);
        let bit_trim = bit_str.trim();
        if bit_trim == "#0x3f" || bit_trim == "#63" {
            return IrExpr::Binary {
                op: if op_word == "tbnz" { "<" } else { ">=" }.to_string(),
                lhs: Box::new(lhs),
                rhs: Box::new(IrExpr::NumberLit(0.0)),
            };
        }
        return IrExpr::Cond {
            raw_cond: cond.to_string(),
            lhs: Some(Box::new(lhs)),
            rhs: None,
        };
    }
    IrExpr::Cond {
        raw_cond: cond.to_string(),
        lhs: env.last_cmp.as_ref().map(|c| Box::new(c.lhs.clone())),
        rhs: env.last_cmp.as_ref().map(|c| Box::new(c.rhs.clone())),
    }
}

fn cond_mnemonic_to_op(cond: &str) -> Option<&'static str> {
    match cond {
        "eq" => Some("=="),
        "ne" => Some("!="),
        "lt" | "lo" | "mi" => Some("<"),
        "le" | "ls" => Some("<="),
        "gt" | "hi" => Some(">"),
        "ge" | "hs" | "pl" => Some(">="),
        _ => None,
    }
}

fn parse_reg_name(name: &str) -> Option<usize> {
    let rest = name.strip_prefix('x').or_else(|| name.strip_prefix('w'))?;
    let idx = rest.parse::<usize>().ok()?;
    (idx < 31).then_some(idx)
}

fn resolve_call_target(
    detail: &OpDetail,
    env: &BlockEnv,
) -> (IrExpr, String, Option<u32>, CallEdgeKind) {
    match detail {
        OpDetail::FunctionTarget {
            name,
            function_index,
        } => (
            IrExpr::Ident(name.clone()),
            name.clone(),
            *function_index,
            CallEdgeKind::Direct,
        ),
        OpDetail::RuntimeOp { name } => (
            IrExpr::Ident(name.clone()),
            name.clone(),
            None,
            CallEdgeKind::Runtime,
        ),
        OpDetail::BuiltinName { name } => {
            let norm = normalize_builtin_name(name);
            (
                IrExpr::Builtin(norm.clone()),
                norm,
                None,
                CallEdgeKind::Builtin,
            )
        }
        OpDetail::PropertyKey { key } => {
            let method = normalize_prop_key(key);
            let recv = env.regs[0]
                .expr
                .clone()
                .unwrap_or_else(|| IrExpr::Ident("obj".to_string()));
            (
                IrExpr::PropGet {
                    obj: Box::new(recv),
                    key: method.clone(),
                },
                method,
                None,
                CallEdgeKind::Direct,
            )
        }
        _ => {
            if let Some(expr) = &env.regs[10].expr {
                let tname = extract_callee_name(expr).unwrap_or_else(|| "callee".to_string());
                return (expr.clone(), tname, None, CallEdgeKind::Indirect);
            }
            if let Some(expr) = &env.regs[0].expr {
                let tname = extract_callee_name(expr).unwrap_or_else(|| "callee".to_string());
                return (expr.clone(), tname, None, CallEdgeKind::Indirect);
            }
            (
                IrExpr::Ident("callee".to_string()),
                "indirect".to_string(),
                None,
                CallEdgeKind::Indirect,
            )
        }
    }
}

fn extract_callee_name(expr: &IrExpr) -> Option<String> {
    match expr {
        IrExpr::Ident(s) | IrExpr::Builtin(s) | IrExpr::Global(s) => Some(s.clone()),
        IrExpr::PropGet { key, .. } => Some(key.clone()),
        _ => None,
    }
}

fn find_builtin_result_reg(cfg: &FunctionCfg, start_off: u32, end_off: u32) -> Option<u16> {
    let mut last_ldr = None;
    for insn in &cfg.insns {
        if insn.func_off < start_off || insn.func_off >= end_off {
            continue;
        }
        if matches!(insn.insn.opcode, Opcode::LDR | Opcode::LDUR)
            && matches!(insn.insn.operands[0], Operand::Register(SizeCode::X, _))
        {
            last_ldr = reg_index(&insn.insn.operands[0]);
        }
    }
    last_ldr
}

fn resolve_receiver_for_op(form: SpeculationForm, di: &DecodedCfgInsn, env: &BlockEnv) -> IrExpr {
    if form == SpeculationForm::Open
        && let Some((base, _)) = mem_base_disp(&di.insn.operands[1])
        && base != 26
    {
        return reg_expr(base, env);
    }
    if let Some(expr) = &env.regs[0].expr
        && env.regs[0].written_since_call
        && !matches!(
            expr,
            IrExpr::StringLit(_) | IrExpr::NumberLit(_) | IrExpr::BoolLit(_)
        )
    {
        return expr.clone();
    }
    for r in [2usize, 1, 3, 4, 5, 6, 7] {
        if let Some(IrExpr::Builtin(b)) = &env.regs[r].expr {
            return IrExpr::Builtin(b.clone());
        }
    }
    env.regs[0]
        .expr
        .clone()
        .unwrap_or_else(|| IrExpr::Ident("obj".to_string()))
}

fn build_inline_arith_expr(op_sym: &str, di: &DecodedCfgInsn, env: &BlockEnv) -> IrExpr {
    if matches!(di.insn.opcode, Opcode::FNEG) {
        let arg = operand_expr(&di.insn.operands[1], env);
        return IrExpr::Unary {
            op: "-".to_string(),
            arg: Box::new(arg),
        };
    }
    let lhs = operand_expr(&di.insn.operands[1], env);
    let rhs = operand_expr(&di.insn.operands[2], env);
    IrExpr::Binary {
        op: op_sym.to_string(),
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

fn extract_cmp_operands(di: &DecodedCfgInsn, env: &BlockEnv) -> (IrExpr, IrExpr) {
    if matches!(di.insn.opcode, Opcode::FCMP | Opcode::FCMPE) {
        return (
            operand_expr(&di.insn.operands[0], env),
            operand_expr(&di.insn.operands[1], env),
        );
    }
    (
        operand_expr(&di.insn.operands[1], env),
        operand_expr(&di.insn.operands[2], env),
    )
}

fn operand_expr(op: &Operand, env: &BlockEnv) -> IrExpr {
    match *op {
        Operand::Register(_, 31) => IrExpr::NumberLit(0.0),
        Operand::Register(_, r) | Operand::RegisterOrSP(_, r) => reg_expr(r, env),
        Operand::SIMDRegister(_, s) => f_reg_expr(s, env),
        Operand::RegShift(_, _, _, r) => reg_expr(r, env),
        Operand::Immediate(v) => IrExpr::NumberLit(v as f64),
        Operand::Imm64(v) => IrExpr::NumberLit((v as i64) as f64),
        Operand::Imm16(v) => IrExpr::NumberLit(v as f64),
        Operand::ImmediateDouble(v) => IrExpr::NumberLit(v),
        Operand::ImmShift(imm, shift) | Operand::ImmShiftMSL(imm, shift) => {
            IrExpr::NumberLit(((imm as u64) << shift) as f64)
        }
        _ => IrExpr::Opaque {
            label: format!("{op}"),
        },
    }
}

fn reg_expr(r: u16, env: &BlockEnv) -> IrExpr {
    if (r as usize) < 31 {
        env.regs[r as usize]
            .expr
            .clone()
            .unwrap_or_else(|| IrExpr::Ident(format!("x{r}")))
    } else if r == 31 {
        IrExpr::NumberLit(0.0)
    } else {
        IrExpr::Ident(format!("x{r}"))
    }
}

fn f_reg_expr(s: u16, env: &BlockEnv) -> IrExpr {
    if (s as usize) < 32 {
        env.f_regs[s as usize]
            .expr
            .clone()
            .unwrap_or_else(|| IrExpr::Ident(format!("d{s}")))
    } else {
        IrExpr::Ident(format!("d{s}"))
    }
}

fn decode_jsvalue_expr(val: u64) -> Option<IrExpr> {
    match val {
        0x02 => Some(IrExpr::Null),
        0x06 => Some(IrExpr::BoolLit(false)),
        0x07 => Some(IrExpr::BoolLit(true)),
        0x0a => Some(IrExpr::Undefined),
        _ => {
            let desc = decode_jsvalue(val)?;
            if let Some(rest) = desc.strip_prefix("JSValue::int32(")
                && let Some(num_str) = rest.strip_suffix(')')
                && let Ok(i) = num_str.parse::<i32>()
            {
                return Some(IrExpr::NumberLit(i as f64));
            }
            if let Some(rest) = desc.strip_prefix("JSValue::f64(")
                && let Some(num_str) = rest.strip_suffix(')')
                && let Ok(f) = num_str.parse::<f64>()
            {
                return Some(IrExpr::NumberLit(f));
            }
            None
        }
    }
}

fn parse_number_detail(s: &str) -> Option<f64> {
    if let Some(rest) = s.strip_prefix("const f64 = ") {
        let tok = rest.split_whitespace().next()?;
        return tok.parse::<f64>().ok();
    }
    if let Some(rest) = s.strip_prefix("const f32 = ") {
        let tok = rest.split_whitespace().next()?;
        return tok.parse::<f64>().ok();
    }
    if let Some(idx) = s.find("JSValue::int32(") {
        let tail = &s[idx + "JSValue::int32(".len()..];
        let num = tail.split(')').next()?;
        return num.parse::<i32>().ok().map(|i| i as f64);
    }
    if let Some(idx) = s.find("JSValue::f64(") {
        let tail = &s[idx + "JSValue::f64(".len()..];
        let num = tail.split(')').next()?;
        return num.parse::<f64>().ok();
    }
    s.trim().parse::<f64>().ok()
}

fn normalize_prop_key(raw: &str) -> String {
    if let Some(idx) = raw.find("`.")
        && let Some(end) = raw[idx + 2..].find('`')
    {
        return raw[idx + 2..idx + 2 + end].to_string();
    }
    raw.trim().to_string()
}

fn normalize_binding_slot(raw: &str) -> String {
    if let Some(idx) = raw.find('`')
        && let Some(end) = raw[idx + 1..].find('`')
    {
        return raw[idx + 1..idx + 1 + end].to_string();
    }
    raw.trim().to_string()
}

fn normalize_builtin_name(raw: &str) -> String {
    if let Some((_, rhs)) = raw.split_once(" = ") {
        return rhs.trim().to_string();
    }
    raw.trim().to_string()
}

fn map_arith_symbol(op: &str) -> &'static str {
    match op {
        "Add" => "+",
        "Sub" => "-",
        "Mul" => "*",
        "Div" => "/",
        "Mod" => "%",
        "Pow" => "**",
        "BitAnd" => "&",
        "BitOr" => "|",
        "BitXor" => "^",
        "LShift" => "<<",
        "RShift" => ">>",
        "URShift" => ">>>",
        _ => "+",
    }
}

fn map_compare_symbol(op: &str) -> &'static str {
    match op {
        "Less" => "<",
        "LessEq" => "<=",
        "Greater" => ">",
        "GreaterEq" => ">=",
        "Eq" => "==",
        "StrictEq" => "===",
        _ => "==",
    }
}

fn reg_index(op: &Operand) -> Option<u16> {
    match *op {
        Operand::Register(_, r)
        | Operand::RegisterOrSP(_, r)
        | Operand::RegShift(ShiftStyle::LSL, 0, _, r) => Some(r),
        _ => None,
    }
}

fn simd_reg_index(op: &Operand) -> Option<u16> {
    match *op {
        Operand::SIMDRegister(_, r) => Some(r),
        _ => None,
    }
}

fn imm_operand(op: &Operand) -> Option<u64> {
    match *op {
        Operand::Immediate(v) => Some(v as u64),
        Operand::Imm64(v) => Some(v),
        Operand::Imm16(v) => Some(v as u64),
        Operand::ImmShift(imm, shift) | Operand::ImmShiftMSL(imm, shift) => {
            Some((imm as u64) << shift)
        }
        _ => None,
    }
}

fn mem_base_disp(op: &Operand) -> Option<(u16, i64)> {
    match *op {
        Operand::RegPreIndex(base, disp, _) | Operand::RegPostIndex(base, disp) => {
            Some((base, disp as i64))
        }
        _ => None,
    }
}

fn decode_movz(insn: &Instruction) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let val = imm_operand(&insn.operands[1])?;
    Some((
        rd,
        match sz {
            SizeCode::W => (val as u32) as u64,
            SizeCode::X => val,
        },
    ))
}

fn decode_movn(insn: &Instruction) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let raw = imm_operand(&insn.operands[1])?;
    let val = match sz {
        SizeCode::W => (!raw as u32) as u64,
        SizeCode::X => !raw,
    };
    Some((rd, val))
}

fn decode_movk(insn: &Instruction) -> Option<(u16, u8, u16)> {
    let Operand::Register(_, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    match insn.operands[1] {
        Operand::ImmShift(imm, shift) => Some((rd, shift, imm)),
        _ => None,
    }
}

fn decode_orr_mov(insn: &Instruction, hints: &CallerRegHints) -> Option<(u16, u64)> {
    let Operand::Register(sz, rd) = insn.operands[0] else {
        return None;
    };
    if rd == 31 {
        return None;
    }
    let Operand::Register(_, rn) = insn.operands[1] else {
        return None;
    };
    if rn != 31 {
        return None;
    }
    if let Some(imm) = imm_operand(&insn.operands[2]) {
        return Some((
            rd,
            match sz {
                SizeCode::W => (imm as u32) as u64,
                SizeCode::X => imm,
            },
        ));
    }
    let rm = match insn.operands[2] {
        Operand::Register(_, rm) | Operand::RegShift(ShiftStyle::LSL, 0, _, rm) => Some(rm),
        _ => None,
    }?;
    if rm == 31 {
        return Some((rd, 0));
    }
    hints.get(rm).map(|v| {
        (
            rd,
            match sz {
                SizeCode::W => (v as u32) as u64,
                SizeCode::X => v,
            },
        )
    })
}
