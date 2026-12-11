//! Emitter-backed machine-code pattern table keyed by `(IrOpKind, SpeculationForm)`.

use crate::ir_ops::{IrOpKind, SpeculationForm};

/// Structural strategy used by [`crate::matcher`] to recognize an IR operation in ARM64 machine code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PatternMatcherKind {
    /// Function prologue (`pacibsp`/`stp x29, x30, [sp, #-N]!`/`mov x29, sp`/callee saves/stack alloc).
    FrameSetupPrologue,
    /// Function epilogue (`ldp x29, x30, [sp], #N` + callee-save restores).
    FrameTeardownEpilogue,
    /// Return instruction (`ret`).
    ReturnInsn,
    /// `BL` or external `B` to a cataloged JS function or `InnerEntry`.
    DirectFunctionCall,
    /// `BL` to a `SharedCode` stub (`CalledByCode` or `StubAddresses`).
    SharedStubCall,
    /// `BLR`/`BR` through `Instance.runtimeTable` (`[x26, #rt_off]`).
    IndirectRuntimeCall,
    /// External `B` tail call (`ReturnCall`).
    TailBranchCall,
    /// Inline `x26` `statics` load (`GetModuleVariable`).
    InlineModuleVarGet,
    /// Inline `x26` `statics` store + optional card mark (`PutModuleVariable`).
    InlineModuleVarSet,
    /// Inline `x26` `builtins` table load + `cbz` slow-path `FillBuiltinValue` (`GetBuiltinValue`).
    InlineBuiltinLoad,
    /// Inline `x26` `siteCaches`/`siteAnswers` lookup (`readWithInlineSiteCheck`).
    InlineSiteCacheRead,
    /// Inline `JSCell::structureID` / shape check + field load (`GetSlot`).
    InlineSlotRead,
    /// Inline object field store + optional barrier check (`PutSlot` / `PutSlotOrAdd`).
    InlineSlotWrite,
    /// Inline `butterfly` / `StringImpl` length read (`GetArrayLength` / `GetStringLength`).
    InlineLengthRead,
    /// Inline `butterfly` / `TypedArray` indexed element load (`GetArrayElement` / `GetTypedArrayElement`).
    InlineElemRead,
    /// Inline `butterfly` / `TypedArray` indexed element store (`PutArrayElement` / `PutTypedArrayElement`).
    InlineElemWrite,
    /// Inline `x26` `environment` / `closure` capture slot load (`GetEnvironmentField` / `GetCapture`).
    InlineCaptureRead,
    /// Inline `x26` `environment` / `closure` capture slot store (`PutEnvironmentField`).
    InlineCaptureWrite,
    /// Inline `x26` `stringCells` / constant-pool / `JSValue` tagged immediate (`String`/`Integer`/`Double`/`Boolean`/`Null`/`Undefined`/`Constant`).
    InlineConstantMaterialize,
    /// Inline `and xT, xV, #~8; cmp xT, #2` or tag/cell-type guard (`TypeTest` / `ShapeTest`).
    InlineTypeGuard,
    /// Inline integer/double arithmetic (`add`/`sub`/`mul`/`sdiv`/`fadd`/`fsub`/`fmul`/`fdiv`/`neg`/`fneg`).
    InlineArithmetic,
    /// Inline bitwise operations (`and`/`orr`/`eor`/`lsl`/`lsr`/`asr`/`mvn`).
    InlineBitwise,
    /// Inline comparison (`cmp`/`cmn`/`fcmp` + `cset` or conditional branch).
    InlineComparison,
    /// Inline numeric/int conversion (`scvtf`/`fcvtzs`/`sxtw`/`uxtw`/`ubfx`/`sbfx`).
    InlineConversion,
    /// Inline GC write barrier check (`ldr xT, [x26, #128]` / `ldurb [x26, #60]` + `dmb`/`bl WriteBarrier`).
    InlineWriteBarrier,
    /// Inline safepoint loop poll (`ldur xzr, [x26, #poll_off]` or `stackMirror` check + `PollSlow`).
    InlineLoopPoll,
    /// Conditional branch (`cbz`/`cbnz`/`tbz`/`tbnz`/`b.cc`).
    InlineBranch,
    /// Unconditional internal jump (`b`).
    InlineJump,
    /// Inline trap (`brk`) or explicit `Throw` stub.
    InlineThrow,
}

/// One rule in the emitter-backed machine-code pattern table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatternRule {
    /// Stable rule identifier.
    pub id: &'static str,
    /// Semantic IR operation kind produced by this rule.
    pub kind: IrOpKind,
    /// Speculation form (`Open`, `Closed`, `Runtime`, `None`).
    pub form: SpeculationForm,
    /// Matching strategy.
    pub matcher: PatternMatcherKind,
    /// Exact C++ emitter source citation (`file:line`) in `out/vendor/WebKit/Source/JavaScriptCore/aot/`.
    pub emitter_ref: &'static str,
    /// Concise ARM64 sequence or stub summary.
    pub description: &'static str,
}

/// Master emitter-backed pattern table traced to `WebKit/Source/JavaScriptCore/aot/`.
pub const PATTERN_TABLE: &[PatternRule] = &[
    // --- Frame & Control ---
    PatternRule {
        id: "frame.setup.arm64",
        kind: IrOpKind::FrameSetup,
        form: SpeculationForm::None,
        matcher: PatternMatcherKind::FrameSetupPrologue,
        emitter_ref: "AOTMachineFrameEmissionARM64.cpp:84",
        description: "stp x29, x30, [sp, #-N]!; mov x29, sp; sub sp; callee saves",
    },
    PatternRule {
        id: "frame.teardown.arm64",
        kind: IrOpKind::FrameTeardown,
        form: SpeculationForm::None,
        matcher: PatternMatcherKind::FrameTeardownEpilogue,
        emitter_ref: "AOTMachineFrameEmissionARM64.cpp:155",
        description: "callee restores; mov sp, x29; ldp x29, x30, [sp], #N",
    },
    PatternRule {
        id: "control.return.arm64",
        kind: IrOpKind::Return,
        form: SpeculationForm::None,
        matcher: PatternMatcherKind::ReturnInsn,
        emitter_ref: "AOTCallReturns.cpp:399",
        description: "ret",
    },
    PatternRule {
        id: "control.return_async.closed",
        kind: IrOpKind::Return,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsCoroutinePromises.cpp:755",
        description: "bl ReturnAsyncResult / ResolvePromise",
    },
    PatternRule {
        id: "control.branch.arm64",
        kind: IrOpKind::Branch,
        form: SpeculationForm::None,
        matcher: PatternMatcherKind::InlineBranch,
        emitter_ref: "AOTControlEmitter.h:27",
        description: "cbz / cbnz / tbz / tbnz / b.cc internal conditional branch",
    },
    PatternRule {
        id: "control.jump.arm64",
        kind: IrOpKind::Jump,
        form: SpeculationForm::None,
        matcher: PatternMatcherKind::InlineJump,
        emitter_ref: "AOTControlEmitter.h:26",
        description: "b internal unconditional branch (non-diamond)",
    },
    PatternRule {
        id: "control.throw.runtime",
        kind: IrOpKind::Throw,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTExceptionEmitter.cpp:396",
        description: "bl ThrowAtSite / operationAOTThrow* / operationAOTStop*",
    },
    PatternRule {
        id: "control.throw.inline",
        kind: IrOpKind::Throw,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineThrow,
        emitter_ref: "AOTThrowEmitter.cpp:209",
        description: "brk trap guard",
    },
    PatternRule {
        id: "hint.poll.open",
        kind: IrOpKind::Poll,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineLoopPoll,
        emitter_ref: "AOTHintEmitter.cpp:38",
        description: "ldur xzr, [x26, #poll_off] / stackMirror check + bl PollAtPrologue",
    },
    PatternRule {
        id: "barrier.write.closed",
        kind: IrOpKind::WriteBarrier,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::InlineWriteBarrier,
        emitter_ref: "AOTBarrierEmitter.cpp:143",
        description: "ldr xT, [x26, #128] / cmp + b.lo WriteBarrier / RememberElement",
    },
    // --- Constants ---
    PatternRule {
        id: "const.string.closed",
        kind: IrOpKind::String,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsConstants.cpp:540",
        description: "mov xD, #str_idx; bl CreateConstant.String / CreateConstantAtSite.String",
    },
    PatternRule {
        id: "const.string.runtime",
        kind: IrOpKind::String,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsConstants.cpp:545",
        description: "bl operationAOTStringConstant",
    },
    PatternRule {
        id: "const.integer.open",
        kind: IrOpKind::Integer,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineConstantMaterialize,
        emitter_ref: "AOTConstantEmitter.cpp:104",
        description: "movz/movk 0xfffe_0000_0000_xxxx boxed Int32 JSValue",
    },
    PatternRule {
        id: "const.double.open",
        kind: IrOpKind::Double,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineConstantMaterialize,
        emitter_ref: "AOTConstantEmitter.cpp:111",
        description: "ldr dD, [pc+pool] / movz+movk boxed f64 JSValue",
    },
    PatternRule {
        id: "const.boolean.open",
        kind: IrOpKind::Boolean,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineConstantMaterialize,
        emitter_ref: "AOTConstantEmitter.cpp:36",
        description: "mov xD, #0x6 (false) or #0x7 (true)",
    },
    PatternRule {
        id: "const.null.open",
        kind: IrOpKind::Null,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineConstantMaterialize,
        emitter_ref: "AOTConstantEmitter.cpp:42",
        description: "mov xD, #0x2 (JSValue::ValueNull)",
    },
    PatternRule {
        id: "const.undefined.open",
        kind: IrOpKind::Undefined,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineConstantMaterialize,
        emitter_ref: "AOTConstantEmitter.cpp:40",
        description: "mov xD, #0xa (JSValue::ValueUndefined)",
    },
    PatternRule {
        id: "const.key.closed",
        kind: IrOpKind::Constant,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTConstantEmitter.cpp:236",
        description: "bl CreateConstant.Key / constant pool u64",
    },
    PatternRule {
        id: "const.builtin.open",
        kind: IrOpKind::Builtin,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineBuiltinLoad,
        emitter_ref: "AOTConstantEmitter.cpp:122",
        description: "ldr xB, [x26, #builtins]; mov xI, #id; ldr xR, [xB, xI, lsl #3]; cbz slow(FillBuiltinValue)",
    },
    PatternRule {
        id: "const.builtin.closed",
        kind: IrOpKind::Builtin,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsConstants.cpp:566",
        description: "bl BuiltinCell / CreateConstantAtSite.BuiltinCell",
    },
    // --- Property & Slot Access ---
    PatternRule {
        id: "access.prop_get.open_slot",
        kind: IrOpKind::PropGet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineSlotRead,
        emitter_ref: "AOTSlotAccessEmitter.cpp:106",
        description: "ldur wT, [xObj, #0] (structureID/shape) + ldr/ldur [xObj/butterfly, #slot]",
    },
    PatternRule {
        id: "access.prop_get.open_length",
        kind: IrOpKind::PropGet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineLengthRead,
        emitter_ref: "AOTElementAccessEmitter.cpp:168",
        description: "ldr butterfly, [xArr, #8]; ldur wL, [butterfly, #-8] (GetArrayLength/GetStringLength)",
    },
    PatternRule {
        id: "access.prop_get.closed_inline_site",
        kind: IrOpKind::PropGet,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::InlineSiteCacheRead,
        emitter_ref: "AOTAccessEmitter.cpp:225",
        description: "inline siteAnswers check + fallback ReadAtSite*",
    },
    PatternRule {
        id: "access.prop_get.closed_stub",
        kind: IrOpKind::PropGet,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsPropertySiteCaches.cpp:1561",
        description: "mov x9, #site; bl ReadAtSiteAskingStructureFirst / ReadAtSite / GetById*",
    },
    PatternRule {
        id: "access.prop_get.runtime",
        kind: IrOpKind::PropGet,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::IndirectRuntimeCall,
        emitter_ref: "AOTAccessEmitter.cpp:281",
        description: "operationAOTGetById* / operationAOTSuperGet* / operationAOTGetSuperBase",
    },
    PatternRule {
        id: "access.prop_set.open_slot",
        kind: IrOpKind::PropSet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineSlotWrite,
        emitter_ref: "AOTSlotAccessEmitter.cpp:106",
        description: "str/stur xV, [xObj/butterfly, #slot] (+ optional barrier)",
    },
    PatternRule {
        id: "access.prop_set.closed_stub",
        kind: IrOpKind::PropSet,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsPropertyStore.cpp:65",
        description: "bl PutById* / PutKnownField* / StoreSlot",
    },
    PatternRule {
        id: "access.prop_set.runtime",
        kind: IrOpKind::PropSet,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::IndirectRuntimeCall,
        emitter_ref: "AOTAccessEmitterDefinitions.cpp:75",
        description: "operationAOTPutById* / DefineById* / DefineOwnProperty / DefineAccessors / SetLiteralPrototype",
    },
    PatternRule {
        id: "access.prop_has.closed",
        kind: IrOpKind::PropHas,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsPropertyProbes.cpp:64",
        description: "bl FindsNameAtSite / InById / IsSlotFilled",
    },
    PatternRule {
        id: "access.prop_delete.closed",
        kind: IrOpKind::PropDelete,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsKeyedAccess.cpp:2145",
        description: "bl DeleteByIdCached / operationAOTDeleteById*",
    },
    // --- Element Access ---
    PatternRule {
        id: "access.elem_get.open",
        kind: IrOpKind::ElemGet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineElemRead,
        emitter_ref: "AOTElementAccessEmitter.cpp:695",
        description: "butterfly bounds check + indexed element ldr",
    },
    PatternRule {
        id: "access.elem_get.closed",
        kind: IrOpKind::ElemGet,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsElements.cpp:695",
        description: "bl GetByVal* / ArrayGetAtIndex*",
    },
    PatternRule {
        id: "access.elem_get.runtime",
        kind: IrOpKind::ElemGet,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::IndirectRuntimeCall,
        emitter_ref: "AOTStubsElements.cpp:802",
        description: "operationAOTGetByVal* / EnumeratorGetByVal",
    },
    PatternRule {
        id: "access.elem_set.open",
        kind: IrOpKind::ElemSet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineElemWrite,
        emitter_ref: "AOTElementAccessEmitterStores.cpp:366",
        description: "butterfly bounds check + indexed element str",
    },
    PatternRule {
        id: "access.elem_set.closed",
        kind: IrOpKind::ElemSet,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsElements.cpp:1238",
        description: "bl PutByVal* / DefineByValCached / ArrayPutAtIndex*",
    },
    PatternRule {
        id: "access.elem_set.runtime",
        kind: IrOpKind::ElemSet,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::IndirectRuntimeCall,
        emitter_ref: "AOTStubsElements.cpp:1238",
        description: "operationAOTPutByVal* / ArrayPush / AppendElements / AppendIterable",
    },
    PatternRule {
        id: "access.elem_has.closed",
        kind: IrOpKind::ElemHas,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsKeyedAccess.cpp:1847",
        description: "bl InByValCached / operationAOTInByVal*",
    },
    PatternRule {
        id: "access.elem_delete.runtime",
        kind: IrOpKind::ElemDelete,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTElementAccessEmitter.cpp:168",
        description: "operationAOTDeleteByVal*",
    },
    // --- Calls & Construct ---
    PatternRule {
        id: "call.direct.open",
        kind: IrOpKind::Call,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::DirectFunctionCall,
        emitter_ref: "AOTCallEmitterDirect.cpp:165",
        description: "bl <CatalogFunction> / <InnerEntry>",
    },
    PatternRule {
        id: "call.value.closed",
        kind: IrOpKind::Call,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsCalls.cpp:498",
        description: "bl CallValue* / CallMethodAtSite* / ResolveCallValue",
    },
    PatternRule {
        id: "call.runtime",
        kind: IrOpKind::Call,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::IndirectRuntimeCall,
        emitter_ref: "AOTCallEmitter.cpp:162",
        description: "operationAOTCall* / operationAOTApply* / operationAOTRequireModule",
    },
    PatternRule {
        id: "call.builtin.closed",
        kind: IrOpKind::CallBuiltin,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsCallHost.cpp:208",
        description: "bl CallBoxedBuiltin / CallHostFunction* / CallDirectFunction",
    },
    PatternRule {
        id: "call.construct.closed",
        kind: IrOpKind::Construct,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsCalls.cpp:1162",
        description: "bl ConstructValue* / CallInternalFunction.Construct / ConstructFrontEnd",
    },
    PatternRule {
        id: "call.construct.open",
        kind: IrOpKind::Construct,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::DirectFunctionCall,
        emitter_ref: "AOTCallEmitter.cpp:174",
        description: "bl <constructEntrypoint>",
    },
    PatternRule {
        id: "call.tail.closed",
        kind: IrOpKind::TailCall,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::TailBranchCall,
        emitter_ref: "AOTCallEmitter.cpp:162",
        description: "b <external function or call stub>",
    },
    // --- Allocations ---
    PatternRule {
        id: "alloc.object.closed",
        kind: IrOpKind::NewObject,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsAllocation.cpp:262",
        description: "bl AllocateCell* / AllocateInstance / operationAOTAllocateSlow*",
    },
    PatternRule {
        id: "alloc.dictionary.closed",
        kind: IrOpKind::NewDictionary,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTAllocationEmitterObjects.cpp:35",
        description: "bl NewDictionary / operationAOTNewDictionary",
    },
    PatternRule {
        id: "alloc.array.closed",
        kind: IrOpKind::NewArray,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsArrayLiterals.cpp:159",
        description: "bl ArrayLiteral* / NewEmptyArrayAtSite / operationAOTNewArray*",
    },
    PatternRule {
        id: "alloc.closure.closed",
        kind: IrOpKind::NewClosure,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsClosures.cpp:125",
        description: "bl NewClosure / NewSlimClosure* / ClosureOfTable / operationAOTNewClosureSlow",
    },
    PatternRule {
        id: "alloc.class.runtime",
        kind: IrOpKind::NewClass,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTClassEmitter.cpp:30",
        description: "bl operationAOTNewClass",
    },
    // --- Bindings & Captures ---
    PatternRule {
        id: "binding.global_get.open",
        kind: IrOpKind::GlobalGet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineModuleVarGet,
        emitter_ref: "AOTBindingEmitter.cpp:74",
        description: "sub xT, x26, #statics; ldr xD, [xT, #off] (GetModuleVariable)",
    },
    PatternRule {
        id: "binding.global_get.closed",
        kind: IrOpKind::GlobalGet,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsConstants.cpp:642",
        description: "bl GetGlobalBinding / operationAOTGetGlobalBinding*",
    },
    PatternRule {
        id: "binding.global_set.open",
        kind: IrOpKind::GlobalSet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineModuleVarSet,
        emitter_ref: "AOTBindingEmitter.cpp:119",
        description: "sub xT, x26, #statics; str xV, [xT, #off] + card store (PutModuleVariable)",
    },
    PatternRule {
        id: "binding.global_set.closed",
        kind: IrOpKind::GlobalSet,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsConstants.cpp:680",
        description: "bl SetGlobalBinding / operationAOTSetGlobalBinding*",
    },
    PatternRule {
        id: "binding.capture_get.open",
        kind: IrOpKind::CaptureGet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineCaptureRead,
        emitter_ref: "AOTEnvironmentEmitter.cpp:21",
        description: "ldr xD, [xClosure/xEnv, #capture_off]",
    },
    PatternRule {
        id: "binding.capture_set.open",
        kind: IrOpKind::CaptureSet,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineCaptureWrite,
        emitter_ref: "AOTBindingEmitter.cpp:192",
        description: "str xV, [xEnv, #field_off]",
    },
    // --- Operators, TypeTests, Conversions, Concatenation ---
    PatternRule {
        id: "op.arith.open",
        kind: IrOpKind::Arith,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineArithmetic,
        emitter_ref: "AOTOperatorEmitterArithmetic.cpp:117",
        description: "add/sub/mul/sdiv/fadd/fsub/fmul/fdiv/neg/fneg",
    },
    PatternRule {
        id: "op.arith.closed",
        kind: IrOpKind::Arith,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsArithmetic.cpp:708",
        description: "bl BinaryOperation.{Add,Sub,Mul,Div,Mod} / BinaryWithDouble / UnaryOperation",
    },
    PatternRule {
        id: "op.bitwise.open",
        kind: IrOpKind::Bitwise,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineBitwise,
        emitter_ref: "AOTOperatorEmitterBitwise.cpp:44",
        description: "and/orr/eor/lsl/lsr/asr/mvn",
    },
    PatternRule {
        id: "op.bitwise.closed",
        kind: IrOpKind::Bitwise,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsArithmetic.cpp:708",
        description: "bl BinaryOperation.{BitAnd,BitOr,BitXor,LShift,RShift,URShift} / UnaryOperation.BitNot",
    },
    PatternRule {
        id: "op.compare.open",
        kind: IrOpKind::Compare,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineComparison,
        emitter_ref: "AOTOperatorEmitterComparisons.cpp:133",
        description: "cmp/cmn/fcmp (+ cset)",
    },
    PatternRule {
        id: "op.compare.closed",
        kind: IrOpKind::Compare,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsValues.cpp:477",
        description: "bl Equal / BinaryOperation.{Less,LessEq,Greater,GreaterEq} / StringEqualsLiteral",
    },
    PatternRule {
        id: "op.typetest.open",
        kind: IrOpKind::TypeTest,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineTypeGuard,
        emitter_ref: "AOTTypeTestEmitter.cpp:121",
        description: "and xT, xV, #~8; cmp xT, #2 / tst xV, x28 / ldurb [xObj, #5] / ldur wT, [xObj, #0]",
    },
    PatternRule {
        id: "op.typetest.runtime",
        kind: IrOpKind::TypeTest,
        form: SpeculationForm::Runtime,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsValues.cpp:190",
        description: "bl TypeOf / InstanceOf / IsCallableCell / operationAOTTypeOf / operationAOTDefaultHasInstance",
    },
    PatternRule {
        id: "op.convert.open",
        kind: IrOpKind::Convert,
        form: SpeculationForm::Open,
        matcher: PatternMatcherKind::InlineConversion,
        emitter_ref: "AOTConversionEmitter.cpp:173",
        description: "scvtf / fcvtzs / sxtw / uxtw / ubfx / sbfx",
    },
    PatternRule {
        id: "op.convert.closed",
        kind: IrOpKind::Convert,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsValues.cpp:234",
        description: "bl ToBoolean / ValueIsTruthy / BoxNumber / UnaryOperation.ToString / Substring",
    },
    PatternRule {
        id: "op.strcat.closed",
        kind: IrOpKind::Strcat,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTStubsStringConcatenation.cpp:409",
        description: "bl Concatenate / ConvertAndConcatenate / RopeCharacters",
    },
    // --- Coroutines ---
    PatternRule {
        id: "coroutine.await.closed",
        kind: IrOpKind::Await,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTSavedFrameEmitter.cpp:101",
        description: "bl AwaitBySavingFrame / AwaitCallBySavingFrame",
    },
    PatternRule {
        id: "coroutine.yield.closed",
        kind: IrOpKind::Yield,
        form: SpeculationForm::Closed,
        matcher: PatternMatcherKind::SharedStubCall,
        emitter_ref: "AOTSavedFrameEmitter.cpp:101",
        description: "bl SuspendGenerator / StepAsyncGenerator / operationAOTSaveFrameAndYield",
    },
];

/// Returns all pattern rules matching `(kind, form)`.
pub fn rules_for(kind: IrOpKind, form: SpeculationForm) -> Vec<&'static PatternRule> {
    PATTERN_TABLE
        .iter()
        .filter(|r| r.kind == kind && r.form == form)
        .collect()
}

/// Looks up a rule by its stable `id`.
pub fn rule_by_id(id: &str) -> Option<&'static PatternRule> {
    PATTERN_TABLE.iter().find(|r| r.id == id)
}
