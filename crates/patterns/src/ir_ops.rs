//! Semantic IR operation kinds, speculation forms, operands, and matched operation spans.

use serde::Serialize;

/// High-level semantic IR operation kind matching WebKit AOT `ir/schema/*.def`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum IrOpKind {
    /// Generic constant or key constant (`KeyConstant`, `Data`, `LinkTimeConstant`).
    Constant,
    /// String constant load (`String`).
    String,
    /// 32-bit/64-bit integer constant (`Integer`).
    Integer,
    /// IEEE-754 double constant (`Double`).
    Double,
    /// Boolean constant (`Boolean`).
    Boolean,
    /// JS `null` constant (`Null`).
    Null,
    /// JS `undefined` constant (`Undefined`).
    Undefined,
    /// Engine builtin value or cell lookup (`Builtin`, `GetBuiltinValue`, `InitializeBuiltin`).
    Builtin,
    /// Named property read (`PropGet`, `GetSlot`, `GetArrayLength`, `GetStringLength`).
    PropGet,
    /// Named property write or definition (`PropSet`, `PropDefine`, `PutSlot`, `PutSlotOrAdd`).
    PropSet,
    /// Property existence check (`PropHas`, `PropHasOwn`, `IsSlotFilled`).
    PropHas,
    /// Property deletion (`PropDelete`).
    PropDelete,
    /// Indexed/computed element read (`ElemGet`, `GetArrayElement`, `GetTypedArrayElement`).
    ElemGet,
    /// Indexed/computed element write (`ElemSet`, `PutArrayElement`, `PutTypedArrayElement`).
    ElemSet,
    /// Indexed/computed element existence check (`ElemHas`, `HasArrayElement`).
    ElemHas,
    /// Indexed/computed element deletion (`ElemDelete`).
    ElemDelete,
    /// Function or method call (`Call`, `CallDirect`, `CallList`, `CallResolved`).
    Call,
    /// Constructor invocation (`Construct`, `ConstructList`, `SuperConstruct`).
    Construct,
    /// Builtin call (`CallBuiltin`, `CallInline`, `TryCallInline`).
    CallBuiltin,
    /// Tail-position call (`ReturnCall`).
    TailCall,
    /// Object or specialized cell allocation (`NewObject`, `NewRegExp`, `NewPromise`, `NewGenerator`).
    NewObject,
    /// Dictionary-mode object allocation (`NewDictionary`).
    NewDictionary,
    /// Array allocation (`NewArray`, `CreateRest`, `NewArrayOfGiven`).
    NewArray,
    /// Closure allocation (`NewClosure`).
    NewClosure,
    /// Class constructor creation (`NewClass`).
    NewClass,
    /// Global or module variable read (`GetGlobalBinding`, `GetModuleVariable`).
    GlobalGet,
    /// Global or module variable write (`SetGlobalBinding`, `PutModuleVariable`).
    GlobalSet,
    /// Closure capture or environment field read (`GetEnvironmentField`, `GetCapture`).
    CaptureGet,
    /// Closure capture or environment field write (`PutEnvironmentField`, `PutHeapFrameWord`).
    CaptureSet,
    /// Arithmetic operation (`Add`, `Sub`, `Mul`, `Div`, `Mod`, `Pow`, `Negate`, `Increment`, `Decrement`).
    Arith,
    /// Bitwise operation (`BitAnd`, `BitOr`, `BitXor`, `LShift`, `RShift`, `URShift`, `BitNot`).
    Bitwise,
    /// Value comparison (`Less`, `LessEq`, `Greater`, `GreaterEq`, `Eq`, `StrictEq`, `StringEqualsLiteral`).
    Compare,
    /// Runtime type or shape guard (`TypeTest`, `ShapeTest`, `InstanceOf`, `TypeOf`, `IsPristine`).
    TypeTest,
    /// Value conversion or coercion (`ToBoolean`, `ToNumber`, `ToString`, `ToPropertyKey`, `Substring`).
    Convert,
    /// String concatenation (`Strcat`, `StackStringBuilder*`).
    Strcat,
    /// Async suspension (`Await`, `AwaitBySavingFrame`, `AwaitCallBySavingFrame`).
    Await,
    /// Generator suspension or step (`Yield`, `YieldBySavingFrame`, `AsyncGeneratorYield`, `StepAsyncGenerator`).
    Yield,
    /// Conditional control transfer (`Branch`, `TestAndBranch`, `Switch`, `SwitchString`).
    Branch,
    /// Unconditional control transfer (`Jump`).
    Jump,
    /// Function return (`Return`, `ReturnAsyncResult`).
    Return,
    /// Exception throw or rethrow (`Throw`, `Rethrow`, `ThrowNewError`).
    Throw,
    /// Prologue frame setup (`FrameSetup`).
    FrameSetup,
    /// Epilogue frame teardown (`FrameTeardown`).
    FrameTeardown,
    /// Loop or prologue safepoint poll (`LoopHint`, `PollAtPrologue`).
    Poll,
    /// GC write barrier (`WriteBarrier`, `RememberElement`).
    WriteBarrier,
}

impl IrOpKind {
    /// All variants in canonical table display order.
    pub const ALL: [Self; 45] = [
        Self::Constant,
        Self::String,
        Self::Integer,
        Self::Double,
        Self::Boolean,
        Self::Null,
        Self::Undefined,
        Self::Builtin,
        Self::PropGet,
        Self::PropSet,
        Self::PropHas,
        Self::PropDelete,
        Self::ElemGet,
        Self::ElemSet,
        Self::ElemHas,
        Self::ElemDelete,
        Self::Call,
        Self::Construct,
        Self::CallBuiltin,
        Self::TailCall,
        Self::NewObject,
        Self::NewDictionary,
        Self::NewArray,
        Self::NewClosure,
        Self::NewClass,
        Self::GlobalGet,
        Self::GlobalSet,
        Self::CaptureGet,
        Self::CaptureSet,
        Self::Arith,
        Self::Bitwise,
        Self::Compare,
        Self::TypeTest,
        Self::Convert,
        Self::Strcat,
        Self::Await,
        Self::Yield,
        Self::Branch,
        Self::Jump,
        Self::Return,
        Self::Throw,
        Self::FrameSetup,
        Self::FrameTeardown,
        Self::Poll,
        Self::WriteBarrier,
    ];

    /// Short canonical display name for tables and reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Constant => "Constant",
            Self::String => "String",
            Self::Integer => "Integer",
            Self::Double => "Double",
            Self::Boolean => "Boolean",
            Self::Null => "Null",
            Self::Undefined => "Undefined",
            Self::Builtin => "Builtin",
            Self::PropGet => "PropGet",
            Self::PropSet => "PropSet",
            Self::PropHas => "PropHas",
            Self::PropDelete => "PropDelete",
            Self::ElemGet => "ElemGet",
            Self::ElemSet => "ElemSet",
            Self::ElemHas => "ElemHas",
            Self::ElemDelete => "ElemDelete",
            Self::Call => "Call",
            Self::Construct => "Construct",
            Self::CallBuiltin => "CallBuiltin",
            Self::TailCall => "TailCall",
            Self::NewObject => "NewObject",
            Self::NewDictionary => "NewDictionary",
            Self::NewArray => "NewArray",
            Self::NewClosure => "NewClosure",
            Self::NewClass => "NewClass",
            Self::GlobalGet => "GlobalGet",
            Self::GlobalSet => "GlobalSet",
            Self::CaptureGet => "CaptureGet",
            Self::CaptureSet => "CaptureSet",
            Self::Arith => "Arith",
            Self::Bitwise => "Bitwise",
            Self::Compare => "Compare",
            Self::TypeTest => "TypeTest",
            Self::Convert => "Convert",
            Self::Strcat => "Strcat",
            Self::Await => "Await",
            Self::Yield => "Yield",
            Self::Branch => "Branch",
            Self::Jump => "Jump",
            Self::Return => "Return",
            Self::Throw => "Throw",
            Self::FrameSetup => "FrameSetup",
            Self::FrameTeardown => "FrameTeardown",
            Self::Poll => "Poll",
            Self::WriteBarrier => "WriteBarrier",
        }
    }

    /// Returns true if this operation carries primary JS program semantics
    /// (excluding frame setup/teardown, polls, write barriers, and raw branch/jump control).
    pub const fn is_core_semantic(self) -> bool {
        !matches!(
            self,
            Self::FrameSetup
                | Self::FrameTeardown
                | Self::Poll
                | Self::WriteBarrier
                | Self::Branch
                | Self::Jump
        )
    }
}

/// Code-generation speculation form matching WebKit `ir/schema/operations.def`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum SpeculationForm {
    /// Inline fast code emitted directly in the function body.
    Open,
    /// Shared stub call with cached/fast path in `SharedCode`.
    Closed,
    /// Direct runtime operation call (`Entry::operationAOT*`).
    Runtime,
    /// Control or structural operation with no speculation form (`FrameSetup`, `Return`, etc.).
    None,
}

impl SpeculationForm {
    /// Canonical lowercase form label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Open => "Open",
            Self::Closed => "Closed",
            Self::Runtime => "Runtime",
            Self::None => "None",
        }
    }
}

/// Extracted operand or semantic metadata for a matched IR operation.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "detail_kind", rename_all = "snake_case")]
pub enum OpDetail {
    /// No additional operand detail.
    None,
    /// Property key name (from `SiteCache`, `NamesOfSites`, or `KeyCell`).
    PropertyKey {
        /// Property key name.
        key: String,
    },
    /// String literal value (from `StringConstants` / `stringCell`).
    StringValue {
        /// Decoded string value.
        value: String,
    },
    /// Numeric literal value (from `JSValue` or constant pool).
    NumberValue {
        /// Formatted numeric value (`i64` or `f64`).
        value: String,
    },
    /// Boolean literal value.
    BooleanValue {
        /// Boolean value.
        value: bool,
    },
    /// Target JS function or inner entry called directly.
    FunctionTarget {
        /// Callee function name.
        name: String,
        /// Function catalog index if known.
        function_index: Option<u32>,
    },
    /// Runtime `Entry::operationAOT*` symbol.
    RuntimeOp {
        /// Runtime entry name.
        name: String,
    },
    /// Engine builtin name (`ConsoleLog`, `ProcessEnv`, etc.).
    BuiltinName {
        /// Builtin name.
        name: String,
    },
    /// Arithmetic or bitwise operator name (`Add`, `Sub`, `BitAnd`, etc.).
    ArithOp {
        /// Operator name.
        op: String,
    },
    /// Comparison operator name (`Less`, `StrictEq`, `Equal`, etc.).
    CompareOp {
        /// Comparison operator name.
        op: String,
    },
    /// Allocation shape or container kind (`Object`, `Array`, `Closure`, `Class`, `Dictionary`).
    AllocShape {
        /// Shape or allocation description.
        shape: String,
    },
    /// Global/module variable or capture slot identifier.
    BindingSlot {
        /// Slot or variable description.
        slot: String,
    },
    /// Type test target (`NullOrUndefined`, `Cell`, `Number`, `String`, `Shape`, etc.).
    TypeGuard {
        /// Tested type description.
        tested: String,
    },
}

/// One recognized IR operation in a compiled function, potentially spanning folded main + rare blocks.
#[derive(Debug, Clone, Serialize)]
pub struct MatchedOp {
    /// Semantic IR operation kind.
    pub kind: IrOpKind,
    /// Speculation form (`Open`, `Closed`, `Runtime`, `None`).
    pub form: SpeculationForm,
    /// Disjoint `[start, end)` byte intervals relative to `func.code_start`
    /// (primary main-path span first, followed by any folded rare slow-path spans).
    pub byte_ranges: Vec<(u32, u32)>,
    /// Extracted semantic operand details.
    pub detail: OpDetail,
    /// Identifier of the matching rule in [`crate::table::PATTERN_TABLE`].
    pub pattern_id: &'static str,
    /// Exact C++ emitter source citation (`file:line`) in `WebKit/Source/JavaScriptCore/aot/`.
    pub emitter_ref: &'static str,
}

impl MatchedOp {
    /// Total matched machine-code bytes across all spans of this operation.
    pub fn total_bytes(&self) -> u32 {
        self.byte_ranges
            .iter()
            .map(|&(s, e)| e.saturating_sub(s))
            .sum()
    }
}

/// Per-function pattern matching result.
#[derive(Debug, Clone, Serialize)]
pub struct FunctionMatchReport {
    /// Function index in `FunctionCatalog`.
    pub function_index: u32,
    /// Root function ID (`ImageSection::Functions`).
    pub root_function: u32,
    /// Recovered function name.
    pub function_name: String,
    /// Total function body byte size (`code_end - code_start`).
    pub body_bytes: u32,
    /// Total 4-byte instructions in the function body.
    pub total_instructions: u64,
    /// Number of instructions covered by at least one matched pattern span.
    pub covered_instructions: u64,
    /// Ordered list of recognized operations.
    pub ops: Vec<MatchedOp>,
}

/// Aggregate pattern matching summary across an entire `BUNAOT01` image.
#[derive(Debug, Clone, Serialize)]
pub struct ImageMatchSummary {
    /// Total functions scanned.
    pub total_functions: usize,
    /// Total instructions across all functions.
    pub total_instructions: u64,
    /// Instructions covered by at least one matched operation.
    pub covered_instructions: u64,
    /// Instruction coverage percentage (`0.0..=100.0`).
    pub instruction_coverage_pct: f64,
    /// Total matched operations across all functions.
    pub total_matched_ops: usize,
    /// Per-`IrOpKind` counts (`(kind_name, total_count, open_count, closed_count, runtime_count, none_count)`).
    pub by_op_kind: Vec<OpKindSummary>,
    /// Elapsed wall time in milliseconds.
    pub elapsed_ms: u64,
}

/// Per-`IrOpKind` breakdown in [`ImageMatchSummary`].
#[derive(Debug, Clone, Serialize)]
pub struct OpKindSummary {
    /// Operation kind name.
    pub kind: &'static str,
    /// Total matched count.
    pub total: usize,
    /// `Open` form count.
    pub open: usize,
    /// `Closed` form count.
    pub closed: usize,
    /// `Runtime` form count.
    pub runtime: usize,
    /// `None` form count.
    pub none: usize,
}
