//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def BPFOptions : OptionsStruct<prefix = "bpf-">;

// BPFAdjustOpt.cpp
defm : BoolField<"bpf-avoid-speculation", "true",
  "BPF: Enable Avoiding Speculative Code Motion">;
defm : BoolField<"bpf-serialize-icmp", "true",
  "BPF: Enable Serializing ICMP insns">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"bpf-disable-avoid-speculation", "bpf-avoid-speculation=false">;
def : AliasOf<"bpf-disable-serialize-icmp", "bpf-serialize-icmp=false">;

// BPFMIForwardReloads.cpp
defm : BoolField<"bpf-forward-reloads", "true",
  "Forward spilled values from registers to reloads">;

// BPFISelLowering.cpp
defm : BoolField<"bpf-allows-libcalls", "false",
  "Allow libcalls instead of rejecting unsupported built-in functions">;
defm : BoolField<"bpf-expand-memcpy-in-order", "false",
  "Expand memcpy into load/store pairs in order">;
defm : ValueField<"bpf-min-jump-table-entries", "unsigned", "13",
  "Set minimum number of entries to use a jump table on BPF">;

// BPFMIPeephole.cpp
defm : ValueField<"bpf-gotol-abs-low-bound", "int", "16383",
  "Specify gotol lower bound">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"gotol-abs-low-bound", "bpf-gotol-abs-low-bound">;

// BPFMISimplifyPatchable.cpp
defm : BoolField<"bpf-core-optimization", "true",
  "Enable CORE relocation optimization">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"disable-bpf-core-optimization", "bpf-core-optimization=false">;

// BPFRegisterInfo.cpp
defm : ValueField<"bpf-stack-size", "int", "2048",
  "Specify the BPF stack size limit">;

// BPFSelectionDAGInfo.cpp
defm : ValueField<"bpf-max-stores-per-memfunc", "unsigned", "256",
  "Set the maximum number of stores for inlined BPF memory intrinsics">;

// BPFSubtarget.cpp
defm : BoolField<"bpf-bswap", "true",
  "Enable bswap insns">;
defm : BoolField<"bpf-gotol", "true",
  "Enable gotol insn">;
defm : BoolField<"bpf-gotox", "true",
  "Enable gotox insn">;
defm : BoolField<"bpf-hmul", "true",
  "Enable high-half multiply (UHMUL/SHMUL) insns">;
defm : BoolField<"bpf-ldsx", "true",
  "Enable ldsx insns">;
defm : BoolField<"bpf-load-acq-store-rel", "true",
  "Enable load-acquire and store-release insns">;
defm : BoolField<"bpf-movsx", "true",
  "Enable movsx insns">;
defm : BoolField<"bpf-sdiv-smod", "true",
  "Enable sdiv/smod insns">;
defm : BoolField<"bpf-storeimm", "true",
  "Enable BPF_ST (immediate store) insn">;

// BPFTargetMachine.cpp
defm : BoolField<"bpf-peephole", "true",
  "Enable machine peepholes for BPF">;
defm : BoolField<"bpf-trap-unreachable", "true",
  "Enable Trap Unreachable for BPF">;
// TODO: Remove the old spellings after 2027-06.
def : AliasOf<"bpf-disable-trap-unreachable", "bpf-trap-unreachable=false">;
