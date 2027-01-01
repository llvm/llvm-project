//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def LoongArchOptions : OptionsStruct<prefix = "loongarch-">;

// LoongArchAsmPrinter.cpp
defm : BoolField<"loongarch-annotate-tablejump", "false",
  "Annotate table jump instruction to correlate it with the jump table">;

// LoongArchAvoidStoreForwardingBlocks.cpp
defm : BoolField<"loongarch-avoid-sfb", "true",
  "Enable the store forwarding blocks fixup">;
defm : ValueField<"loongarch-sfb-inspection-limit", "unsigned", "20",
  "Number of instructions backward to inspect for store forwarding blocks">;

// LoongArchISelLowering.cpp
defm : BoolField<"loongarch-check-zero-division", "false",
  "Trap on integer division by zero">;
// 0 uses the constant pool. 6 behaves the same as 5 on loongarch64.
defm : EnumField<"loongarch-materialize-float-imm", "MaterializeFPImm", "MaterializeFPImm::Ins3",
  "0,2,3,4,5,6", ["MaterializeFPImm::None", "MaterializeFPImm::Ins2", "MaterializeFPImm::Ins3", "MaterializeFPImm::Ins4", "MaterializeFPImm::Ins5", "MaterializeFPImm::Ins6"],
  "Maximum number of instructions used (including code sequence to generate the value and moving the value to FPR) when materializing floating-point immediates">;

// LoongArchInstrInfo.cpp
defm : BoolField<"loongarch-reloc-sched", "true",
  "Enable scheduling of instructions with target flags">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"loongarch-disable-reloc-sched", "loongarch-reloc-sched=false">;

// LoongArchMemoryBarrierOpt.cpp
defm : BoolField<"loongarch-merge-amo-with-dbar", "true",
  "Merge AMOs with DBARs into AMO_DB during optimization">;
defm : BoolField<"loongarch-replace-eliminated-dbar-to-nop", "false",
  "Replace eliminated DBARs with NOPs to preserve code layout">;
defm : BoolField<"loongarch-require-no-path-bypass", "true",
  "Optimize only when no paths bypass either memory barrier">;

// LoongArchOptWInstrs.cpp
defm : BoolField<"loongarch-cvt-to-d-suffix", "true",
  "Enable convert to D suffix">;
defm : BoolField<"loongarch-sextw-hoisting", "true",
  "Enable hoisting of sign-extend insn into outer PHI operands">;
defm : BoolField<"loongarch-sextw-removal", "true",
  "Enable removal of sign-extend insn">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"loongarch-disable-cvt-to-d-suffix", "loongarch-cvt-to-d-suffix=false">;
def : AliasOf<"loongarch-disable-sextw-removal", "loongarch-sextw-removal=false">;

// LoongArchSubtarget.cpp
defm : BoolField<"loongarch-use-aa", "true",
  "Enable the use of AA during codegen">;

// LoongArchTargetMachine.cpp
defm : BoolField<"loongarch-dead-defs", "true",
  "Enable the pass that removes dead definitions and replaces stores to them with stores to r0">;
defm : BoolField<"loongarch-loop-data-prefetch", "true",
  "Enable the loop data prefetch pass">;
defm : BoolField<"loongarch-machine-combiner", "true",
  "Enable the machine combiner pass">;
defm : BoolField<"loongarch-merge-offset", "true",
  "Enable the merge base offset pass">;
defm : BoolField<"loongarch-select-opt", "true",
  "Enable select to branch optimizations">;
defm : BoolField<"loongarch-sink-fold", "true",
  "Enable sinking and folding of instruction copies">;
defm : BoolField<"loongarch-enable-copy-propagation", "true",
  "Enable the copy propagation with LoongArch copy instr">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"loongarch-enable-machine-combiner", "loongarch-machine-combiner">;
def : AliasOf<"loongarch-enable-merge-offset", "loongarch-merge-offset">;

// LoongArchTargetTransformInfo.cpp
defm : BoolField<"loongarch-or-like-select", "true", "">;
