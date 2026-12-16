//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def HexagonOptions : OptionsStruct<prefix = "hexagon-">;

// HexagonISelLowering.cpp
defm : BoolField<"hexagon-align-loads", "false",
  "Rewrite unaligned loads as a pair of aligned loads">;
defm : BoolField<"hexagon-args-min-alignment", "true",
  "Enable minimum alignment of 1 for arguments passed by value on stack">;
defm : BoolField<"hexagon-constant-loads-to-imm", "true",
  "Convert constant loads to immediate values">;
defm : BoolField<"hexagon-emit-jump-tables", "true",
  "Control jump table emission on Hexagon target">;
defm : ValueField<"hexagon-minimum-jump-tables", "int", "5",
  "Set minimum jump tables">;
defm : BoolField<"hexagon-sdnode-sched", "false",
  "Enable Hexagon SDNode scheduling">;

// HexagonISelLoweringHVX.cpp
defm : BoolField<"hexagon-fp-fast-convert", "false",
  "Enable FP fast conversion routine">;
defm : OptionalValueField<"hexagon-hvx-widen", "unsigned",
  "Lower threshold (in bytes) for widening to HVX vectors">;
defm : BoolField<"hexagon-qf-fast-convert", "false",
  "Enable XQF fast conversion routine">;

// HexagonFrameLowering.cpp
defm : BoolField<"hexagon-dealloc-ret", "true",
  "Enable Dealloc Return for Hexagon target">;
defm : BoolField<"hexagon-fp-elim", "true",
  "Refrain from using FP whenever possible">;
defm : ValueField<"hexagon-hlx-vector-stack-limit", "unsigned", "~0U",
  "Maximum HLX vector (VTCM) stack frame size in bytes">;
defm : ValueField<"hexagon-number-scavenger-slots", "unsigned", "2",
  "Set the number of scavenger slots">;
defm : BoolField<"hexagon-opt-spill", "true",
  "Optimize spill slots">;
defm : BoolField<"hexagon-save-parent-vsp", "false",
  "Save the caller's VSP on the stack in functions with an HLX vector stack frame, for debuggers">;
defm : BoolField<"hexagon-save-restore-long", "false",
  "Enable long calls for save-restore stubs">;
defm : BoolField<"hexagon-shrink-frame", "true",
  "Enable stack frame shrink wrapping">;
defm : OptionalValueField<"hexagon-shrink-frame-limit", "unsigned",
  "Max count of stack frame shrink-wraps">;
defm : ValueField<"hexagon-spill-func-threshold", "int", "6",
  "Specify O2(not Os) spill func threshold">;
defm spill_func_threshold_os : ValueField<"hexagon-spill-func-threshold-Os", "int",
  "1", "Specify Os spill func threshold">;
let Condition = AssertsOnly in
defm : OptionalValueField<"hexagon-spill-opt-max", "unsigned", "">;
defm : BoolField<"hexagon-stackovf-sanitizer", "false",
  "Enable runtime checks for stack overflow">;

// HexagonSubtarget.cpp
defm : BoolField<"enable-hexagon-scalar-vectorization", "false",
  "Enable vectorization in general purpose registers (scalar SIMD) for Hexagon">;
defm : OptionalBoolField<"hexagon-bsb-sched", "">;
defm : BoolField<"hexagon-check-bank-conflict", "true",
  "Enable checking for cache bank conflicts">;
defm : BoolField<"hexagon-cur-sched", "true",
  "Enable the scheduler to generate .cur">;
defm : OptionalBoolField<"hexagon-long-calls",
  "If present, forces/disables the use of long calls">;
defm : BoolField<"hexagon-misched", "true",
  "Enable Hexagon MI Scheduling">;
defm : BoolField<"hexagon-pred-calls", "false",
  "Consider calls to be predicable">;
defm : BoolField<"hexagon-sched-preds-closer", "true", "">;
defm : BoolField<"hexagon-sched-retval-optimization", "true", "">;

// HexagonHardwareLoops.cpp
// Option to create preheader only for a specific function.
let Condition = AssertsOnly in
defm : ValueField<"hexagon-hwloop-phfn", "StringRef", "\"\"", "">;
// Option to create a preheader if one doesn't exist.
defm : BoolField<"hexagon-hwloop-preheader", "true",
  "Add a preheader to a hardware loop if one doesn't exist">;
// Turn it off by default. If a preheader block is not created here, the
// software pipeliner may be unable to find a block suitable to serve as
// a preheader. In that case SWP will not run.
defm : BoolField<"hexagon-hwloop-spec-preheader", "false",
  "Allow speculation of preheader instructions">;
let Condition = AssertsOnly in
defm : ValueField<"hexagon-max-hwloop", "int", "-1", "">;

// HexagonEarlyIfConv.cpp
defm : BoolField<"hexagon-br-prob", "true",
  "Enable branch probability info">;
defm : ValueField<"hexagon-eif-limit", "unsigned", "6",
  "Size limit in Hexagon early if-conversion">;
defm : BoolField<"hexagon-eif-loop-exit", "true",
  "Convert branches that may exit the loop">;

// HexagonConstExtenders.cpp
defm : OptionalValueField<"hexagon-cext-limit", "unsigned",
  "Maximum number of replacements">;
defm : BoolField<"hexagon-cext-mem-pair", "true",
  "Replace a pair of extended memory operations when other extended instructions compete with them for packet space">;
defm : ValueField<"hexagon-cext-mem-pair-min-other", "unsigned", "2",
  "Minimum number of independent extended instructions in the same region to replace a pair of extended memory operations">;
defm : ValueField<"hexagon-cext-threshold", "unsigned", "3",
  "Minimum number of extenders to trigger replacement">;

// HexagonPeephole.cpp
defm : BoolField<"hexagon-fuse-intrinsic-vminub", "true",
  "Fuse A2_vminub/C2_cmpgtup into A6_vminub_RdP">;
defm : BoolField<"hexagon-opt-ext-to-64", "false",
  "Enable Optimization of extensions to i64">;
defm : BoolField<"hexagon-optszext", "false",
  "Enable Optimization of Sign/Zero Extends">;
defm : BoolField<"hexagon-opt-peephole", "true",
  "Enable Peephole Optimization">;
defm : BoolField<"hexagon-pnotp", "true",
  "Enable Optimization of PNotP">;
defm : BoolField<"hexagon-combines-to-regseq", "true",
  "Replace combines with REG_SEQUENCE">;

// HexagonRegisterInfo.cpp
defm : ValueField<"hexagon-frame-index-reuse-limit", "unsigned", "~0U",
  "Limit on the number of reused registers in frame index elimination">;
defm : ValueField<"hexagon-frame-index-search-range", "unsigned", "32",
  "Limit on instruction search range in frame index elimination">;

// HexagonAccVariableExpansion.cpp
defm : ValueField<"hexagon-acc-var-max-partials", "unsigned", "4",
  "Maximum number of partial accumulators that one accumulator is split into">;

// HexagonTargetMachine.cpp
defm : BoolField<"enable-hexagon-vector-print", "false",
  "Enable Hexagon Vector print instr pass">;
defm : BoolField<"hexagon-amodeopt", "true",
  "Enable Hexagon Addressing Mode Optimization">;
defm : BoolField<"hexagon-bit", "true",
  "Bit simplification">;
defm : BoolField<"hexagon-cext", "true",
  "Enable Hexagon constant-extender optimization">;
defm : BoolField<"hexagon-cfgopt", "true",
  "Enable Hexagon CFG Optimization">;
defm : BoolField<"hexagon-commgep", "true",
  "Enable commoning of GEP instructions">;
defm : BoolField<"hexagon-copy-hoist", "true",
  "Enable Hexagon copy hoisting">;
defm : BoolField<"hexagon-eif", "true",
  "Enable early if-conversion">;
defm : BoolField<"hexagon-expand-acc-vars", "true",
  "Enable Hexagon accumulator variable expansion">;
defm : BoolField<"hexagon-expand-condsets", "true",
  "Early expansion of MUX">;
defm : BoolField<"hexagon-extract", "true",
  "Generate \"extract\" instructions">;
defm : BoolField<"hexagon-gen-mask", "true",
  "Enable Hexagon specific Mask generation pass">;
defm : BoolField<"hexagon-gen-pred", "true",
  "Enable conversion of arithmetic operations to predicate instructions">;
defm : BoolField<"hexagon-handle-qfloat", "true",
  "Fix up QFloat spills and reloads after register allocation">;
defm : BoolField<"hexagon-hcp", "true",
  "Enable Hexagon constant propagation">;
defm : BoolField<"hexagon-hlv", "true",
  "Enable Hexagon specific post-RA live-variable analysis">;
defm : BoolField<"hexagon-hsdr", "true",
  "Enable splitting double registers">;
defm : BoolField<"hexagon-hwloops", "true",
  "Enable Hardware Loops for Hexagon target">;
defm : BoolField<"hexagon-initial-cfg-cleanup", "true",
  "Simplify the CFG after atomic expansion pass">;
defm : BoolField<"hexagon-insert", "true",
  "Generate \"insert\" instructions">;
defm : BoolField<"hexagon-instsimplify", "true",
  "Enable instsimplify">;
defm : BoolField<"hexagon-load-widen", "true",
  "Enable load widening">;
defm : BoolField<"hexagon-loop-prefetch", "false",
  "Enable loop data prefetch on Hexagon">;
defm : BoolField<"hexagon-loop-resched", "true",
  "Loop rescheduling">;
defm : BoolField<"hexagon-mcr", "true",
  "Enable the machine combiner pass">;
defm : BoolField<"hexagon-mem-abs", "true",
  "Generate absolute set instructions">;
defm : BoolField<"hexagon-mux", "true",
  "Enable converting conditional transfers into MUX instructions">;
defm : BoolField<"hexagon-noopt", "false",
  "Disable backend optimizations">;
defm : BoolField<"hexagon-opt-vextract", "true",
  "Enable vextract optimization">;
defm : EnumField<"hexagon-qfloat-mode", "QFloatMode", "QFloatMode::Legacy",
  "strict-ieee,ieee,lossy,legacy", ["QFloatMode::StrictIEEE", "QFloatMode::IEEE", "QFloatMode::Lossy", "QFloatMode::Legacy"],
  "Specify the qfloat mode to operate on">;
defm : BoolField<"hexagon-store-widen", "true",
  "Enable store widening">;
defm : BoolField<"hexagon-tfr-cleanup", "true",
  "Cleanup of TFRs/COPYs">;
defm : BoolField<"hexagon-vector-combine", "true",
  "Enable HVX vector combining">;
defm : BoolField<"rdf-opt", "true",
  "Enable RDF-based optimizations">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"disable-hcp", "hexagon-hcp=false">;
def : AliasOf<"disable-hexagon-amodeopt", "hexagon-amodeopt=false">;
def : AliasOf<"disable-hsdr", "hexagon-hsdr=false">;

// HexagonRDFOpt.cpp
defm : BoolField<"hexagon-aggressive-rdf-copy", "true",
  "Enable aggressive RDF copy propagation with super-register support">;
defm : ValueField<"hexagon-rdf-bb-limit", "unsigned", "1000",
  "Basic block limit for a function for RDF optimizations">;
defm : BoolField<"hexagon-rdf-dump", "false", "">;
defm : OptionalValueField<"hexagon-rdf-limit", "unsigned", "">;
defm : BoolField<"hexagon-rdf-track-reserved", "false", "">;

// HexagonOptAddrMode.cpp
defm : ValueField<"hexagon-amode-growth-limit", "int", "0",
  "Code growth limit for address mode optimization">;

// HexagonPostRAHandleQFP.cpp
defm : BoolField<"hexagon-postra-xqf-check", "false",
  "Enable ABI compliance for xqf operands post regalloc">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"enable-postra-xqf-check", "hexagon-postra-xqf-check">;

// HexagonXQFloatGenerator.cpp
// Diagnostic flags
defm : BoolField<"hexagon-debug-print", "false",
  "Print function mir after transformation">;
// Master flag to remove extraneous qf to sf/hf conversions
defm : BoolField<"hexagon-rem-conv", "false",
  "Enable extraneous conversions removal">;
// Master flag to enable XQF generations
defm : BoolField<"hexagon-xqf-gen", "false",
  "Enable XQFloat generations">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"enable-xqf-gen", "hexagon-xqf-gen">;

// RDFCopy.cpp
let Condition = AssertsOnly in
defm : OptionalValueField<"hexagon-rdf-cp-limit", "unsigned",
  "Limit number of copy propagations in RDF-based copy propagation">;
// HexagonFixupHwLoops.cpp
defm : ValueField<"hexagon-loop-range", "unsigned", "200",
  "Restrict range of loopN instructions (testing only)">;

// HexagonGenMux.cpp
// Initialize this to 0 to always prefer generating mux by default.
defm : ValueField<"hexagon-gen-mux-threshold", "unsigned", "0",
  "Minimum distance between predicate definition and farther of the two predicated uses">;

// HexagonAlignGlobalArrays.cpp
defm : BoolField<"hexagon-enable-global-array-align", "true",
  "Align global integer arrays to an 8-byte boundary">;
defm : BoolField<"hexagon-enable-align-opt-byte-half", "true",
  "Keep byte and half-word arrays at their natural alignment when reducing .rodata size">;

// HexagonCopyHoisting.cpp
defm : ValueField<"hexagon-cphoistfn", "StringRef", "\"\"", "">;

// HexagonTargetTransformInfo.cpp
defm : BoolField<"hexagon-autohvx", "false",
  "Enable loop vectorizer for HVX">;

defm : BoolField<"hexagon-allow-scatter-gather-hvx", "false",
  "Allow auto-generation of HVX scatter-gather">;

defm enable_v68_float_autohvx : BoolField<"hexagon-force-hvx-float", "false",
  "Enable auto-vectorization of floating point types on v68.">;

defm : BoolField<"hexagon-emit-lookup-tables", "true",
  "Control lookup table emission on Hexagon target">;

defm : BoolField<"hexagon-masked-vmem", "true",
  "Enable masked loads/stores for HVX">;

// HexagonTargetObjectFile.cpp
defm : ValueField<"hexagon-small-data-threshold", "unsigned", "8",
  "The maximum size of an object in the sdata section">;

defm sort_small_data : BoolField<"hexagon-sort-sda", "true",
  "Sort small data sections">;

defm : BoolField<"hexagon-statics-in-small-data", "false",
  "Allow static variables in .sdata">;

defm : BoolField<"hexagon-trace-gv-placement", "false",
  "Trace global value placement">;

defm : BoolField<"hexagon-emit-jt-text", "false",
  "Emit hexagon jump tables in function section">;

defm : BoolField<"hexagon-emit-lut-text", "false",
  "Emit hexagon lookup tables in function section">;

// HexagonLoopIdiomRecognition.cpp
defm : BoolField<"hexagon-enable-memcpy-idiom", "true",
  "Generate memcpy in loop idiom recognition">;

defm : BoolField<"hexagon-enable-memmove-idiom", "true",
  "Generate memmove in loop idiom recognition">;

defm : ValueField<"hexagon-runtime-mem-idiom-threshold", "unsigned", "0",
  "Threshold (in bytes) for the runtime check guarding the memmove">;

defm : ValueField<"hexagon-compile-time-mem-idiom-threshold", "unsigned", "64",
  "Threshold (in bytes) to perform the transformation, if the runtime loop count (mem transfer size) is known at compile-time">;

defm : BoolField<"hexagon-only-nonnested-memmove-idiom", "true",
  "Only enable generating memmove in non-nested loops">;

defm : BoolField<"hexagon-enable-volatile-memcpy", "false",
  "Enable Hexagon-specific memcpy for volatile destination">;

defm : ValueField<"hexagon-hlir-simplify-limit", "unsigned", "10000",
  "Maximum number of simplification steps in HLIR">;

// HexagonGlobalScheduler.cpp
defm : OptionalBoolField<"hexagon-enable-pull-up", "Enable Hexagon pull-up pass">;

defm : BoolField<"hexagon-speculative-pull-up", "false",
  "Enable speculation during Hexagon pull-up pass">;

defm : BoolField<"hexagon-local-pull-up", "true",
  "Enable same BB pull during Hexagon pull-up pass">;

defm : BoolField<"hexagon-speculate-loads-on-pull-up", "true",
  "Allow speculative loads during Hexagon pull-up pass">;

defm : BoolField<"hexagon-unlikely-path-pull-up", "true",
  "Allow unlikely path pull up">;

defm : BoolField<"hexagon-dual-jump-in-pull-up", "true",
  "Perform dual jump formation during pull up">;

defm : BoolField<"hexagon-dependent-pull-up", "true",
  "Enable dependent pull-up during Hexagon pull-up pass">;

defm : BoolField<"hexagon-bb-peel-pull-up", "true",
  "Peel a reg copy out of a BBloop">;

defm : OptionalBoolField<"hexagon-prevent-compound-separation",
  "Do not destroy existing compounds during pull up">;

defm : BoolField<"hexagon-prevent-duplex-separation", "true",
  "Do not destroy existing duplexes during pull up">;

defm : ValueField<"hexagon-pull-up-main-queue-size", "unsigned", "8",
  "Size of the main candidate queue during pull up">;

defm : ValueField<"hexagon-pull-up-sec-queue-size", "unsigned", "2",
  "Size of the secondary candidate queue during pull up">;

defm : BoolField<"hexagon-post-pull-up-opt", "true",
  "Enable opt. exposed by pull-up e.g., remove redundant jumps">;

defm : BoolField<"hexagon-speculate-non-pred-insn", "true",
  "Speculate non-predicable instructions in parent BB">;

defm : BoolField<"hexagon-enable-check-bundles", "false",
  "Run Hexagon check bundles pass">;

defm : BoolField<"hexagon-warn-on-bundle-size", "false",
  "Hexagon check bundles and warn on size">;

defm : BoolField<"hexagon-force-noop-hazards", "false",
  "Force noop hazards in scheduler">;

defm : BoolField<"hexagon-def-use-same-packet", "true",
  "Allow moving an instruction out of a packet that redefines one of "
  "its source registers">;

// HexagonVLIWPacketizer.cpp
defm : BoolField<"hexagon-enable-packetizer", "true",
  "Enable Hexagon packetizer pass">;
defm : BoolField<"hexagon-single-float-packet", "false",
  "Allow only one single floating point instruction in a packet">;
defm : BoolField<"hexagon-single-complex-packet", "false",
  "Allow only one complex instruction in a packet">;
defm : BoolField<"hexagon-slot1-store-slot0-load", "true",
  "Allow slot1 store and slot0 load">;
defm : BoolField<"hexagon-packetize-volatiles", "true",
  "Allow non-solo packetization of volatile memory references">;
defm : BoolField<"hexagon-enable-gen-insn", "false",
  "Generate all instruction with TC">;
defm : BoolField<"hexagon-vecdbl-nv-stores", "true",
  "Enable vector double new-value-stores">;

// HexagonNewValueJump.cpp
defm : ValueField<"hexagon-nvj-count", "int", "-1",
  "Maximum number of predicated jumps to be converted to New Value Jump">;
defm : BoolField<"hexagon-nvjump", "true",
  "Enable New Value Jumps">;

// HexagonInstrInfo.cpp
defm : BoolField<"hexagon-sched-inline-asm", "false",
  "Do not consider inline-asm a scheduling/packetization boundary.">;
defm : BoolField<"hexagon-branch-prediction", "true",
  "Enable branch prediction">;
defm : BoolField<"hexagon-nv-schedule", "true",
  "Enable schedule adjustment for new value stores">;
defm : BoolField<"hexagon-alu-forwarding", "true",
  "Enable vec alu forwarding">;
defm : BoolField<"hexagon-acc-forwarding", "true",
  "Enable vec acc forwarding">;
defm : BoolField<"hexagon-branch-relax-asm-large", "true",
  "branch relax asm">;
defm : BoolField<"hexagon-dfa-hazard-rec", "true",
  "Use the DFA based hazard recognizer.">;
defm : BoolField<"hexagon-timing-class-latency", "false",
  "Enable timing class latency">;

// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"constant-loads-to-imm", "hexagon-constant-loads-to-imm">;
def : AliasOf<"disable-hexagon-dealloc-ret", "hexagon-dealloc-ret=false">;
def : AliasOf<"disable-hexagon-misched", "hexagon-misched=false">;
def : AliasOf<"disable-hexagon-opt-ext-to-64", "hexagon-opt-ext-to-64=false">;
def : AliasOf<"disable-hexagon-optszext", "hexagon-optszext=false">;
def : AliasOf<"disable-hexagon-peephole", "hexagon-opt-peephole=false">;
def : AliasOf<"disable-hexagon-pnotp", "hexagon-pnotp=false">;
def : AliasOf<"disable-memcpy-idiom", "hexagon-enable-memcpy-idiom=false">;
def : AliasOf<"disable-nvjump", "hexagon-nvjump=false">;
def : AliasOf<"disable-packetizer", "hexagon-enable-packetizer=false">;
def : AliasOf<"disable-pull-up", "hexagon-enable-pull-up=false">;
def : AliasOf<"eif-limit", "hexagon-eif-limit">;
def : AliasOf<"eif-no-loop-exit", "hexagon-eif-loop-exit=false">;
def : AliasOf<"enable-bsb-sched", "hexagon-bsb-sched">;
def : AliasOf<"enable-cur-sched", "hexagon-cur-sched">;
def : AliasOf<"enable-hexagon-br-prob", "hexagon-br-prob">;
def : AliasOf<"enable-hexagon-sdnode-sched", "hexagon-sdnode-sched">;
def : AliasOf<"enable-save-restore-long", "hexagon-save-restore-long">;
def : AliasOf<"enable-stackovf-sanitizer", "hexagon-stackovf-sanitizer">;
def : AliasOf<"force-hvx-float", "hexagon-force-hvx-float=true">;
def : AliasOf<"hexagon-disable-align-opt-byte-half", "hexagon-enable-align-opt-byte-half=false">;
def : AliasOf<"hexagon-disable-args-min-alignment", "hexagon-args-min-alignment=false">;
def : AliasOf<"hexagon-disable-global-array-align", "hexagon-enable-global-array-align=false">;
def : AliasOf<"hlx-vector-stack-limit", "hexagon-hlx-vector-stack-limit">;
def : AliasOf<"hwloop-spec-preheader", "hexagon-hwloop-spec-preheader">;
def : AliasOf<"minimum-jump-tables", "hexagon-minimum-jump-tables">;
def : AliasOf<"number-scavenger-slots", "hexagon-number-scavenger-slots">;
def : AliasOf<"sched-preds-closer", "hexagon-sched-preds-closer">;
def : AliasOf<"sched-retval-optimization", "hexagon-sched-retval-optimization">;
def : AliasOf<"shrink-frame-limit", "hexagon-shrink-frame-limit">;
def : AliasOf<"single-complex-packet", "hexagon-single-complex-packet">;
def : AliasOf<"single-float-packet", "hexagon-single-float-packet">;
def : AliasOf<"spill-func-threshold", "hexagon-spill-func-threshold">;
def : AliasOf<"spill-func-threshold-Os", "hexagon-spill-func-threshold-Os">;
