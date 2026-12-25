//===-- Mips.td - Describe the Mips Target Machine ---------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// This is the top level entry point for the Mips target.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Target-independent interfaces
//===----------------------------------------------------------------------===//

include "llvm/Target/Target.td"

// The overall idea of the PredicateControl class is to chop the Predicates list
// into subsets that are usually overridden independently. This allows
// subclasses to partially override the predicates of their superclasses without
// having to re-add all the existing predicates.
class PredicateControl {
  // Predicates for the encoding scheme in use such as HasStdEnc
  list<Predicate> EncodingPredicates = [];
  // Predicates for the GPR size such as IsGP64bit
  list<Predicate> GPRPredicates = [];
  // Predicates for the PTR size such as IsPTR64bit
  list<Predicate> PTRPredicates = [];
  // Predicates for a symbol's size such as hasSym32.
  list<Predicate> SYMPredicates = [];
  // Predicates for the FGR size and layout such as IsFP64bit
  list<Predicate> FGRPredicates = [];
  // Predicates for the instruction group membership such as ISA's.
  list<Predicate> InsnPredicates = [];
  // Predicate for the ASE that an instruction belongs to.
  list<Predicate> ASEPredicate = [];
  // Predicate for marking the instruction as usable in hard-float mode only.
  list<Predicate> HardFloatPredicate = [];
  // Predicates for anything else
  list<Predicate> AdditionalPredicates = [];
  list<Predicate> Predicates = !listconcat(EncodingPredicates,
                                           GPRPredicates,
                                           PTRPredicates,
                                           SYMPredicates,
                                           FGRPredicates,
                                           InsnPredicates,
                                           HardFloatPredicate,
                                           ASEPredicate,
                                           AdditionalPredicates);
}

// Like Requires<> but for the AdditionalPredicates list
class AdditionalRequires<list<Predicate> preds> {
  list<Predicate> AdditionalPredicates = preds;
}

//===----------------------------------------------------------------------===//
// Mips Subtarget features                                                    //
//===----------------------------------------------------------------------===//

def FeatureNoABICalls  : SubtargetFeature<"noabicalls", "NoABICalls", "true",
                                "Disable SVR4-style position-independent code">;
def FeaturePTR64Bit    : SubtargetFeature<"ptr64", "IsPTR64bit", "true",
                                "Pointers are 64-bit wide">;
// MIPS III and later default to 64-bit GPRs. They do not imply this feature,
// since -gp64 would then turn them off as well. See
// MIPS_MC::setDefaultRegisterSizes().
def FeatureGP64Bit     : SubtargetFeature<"gp64", "IsGP64bit", "true",
                                "General Purpose Registers are 64-bit wide">;
// MIPS III and later, and MIPS32r6, default to 64-bit FP registers. They do
// not imply this feature, since -fp64 would then turn them off as well. See
// MIPS_MC::setDefaultRegisterSizes().
def FeatureFP64Bit     : SubtargetFeature<"fp64", "IsFP64bit", "true",
                                "Support 64-bit FP registers">;
def FeatureFPXX        : SubtargetFeature<"fpxx", "IsFPXX", "true",
                                "Support for FPXX">;
def FeatureNaN2008     : SubtargetFeature<"nan2008", "IsNaN2008bit", "true",
                                "IEEE 754-2008 NaN encoding">;
def FeatureAbs2008     : SubtargetFeature<"abs2008", "Abs2008", "true",
                                          "Disable IEEE 754-2008 abs.fmt mode">;
def FeatureSingleFloat : SubtargetFeature<"single-float", "IsSingleFloat",
                                "true", "Only supports single precision float">;
def FeatureSoftFloat   : SubtargetFeature<"soft-float", "IsSoftFloat", "true",
                                "Does not support floating point instructions">;
def FeatureNoOddSPReg  : SubtargetFeature<"nooddspreg", "UseOddSPReg", "false",
                              "Disable odd numbered single-precision "
                              "registers, except in loads, stores and "
                              "GPR moves with 32-bit FPRs">;
def FeatureVFPU        : SubtargetFeature<"vfpu", "HasVFPU",
                                "true", "Enable vector FPU instructions">;
def FeatureMips1       : SubtargetFeature<"mips1", "MipsArchVersion", "Mips1",
                                "Mips I ISA Support">;
def FeatureMips2       : SubtargetFeature<"mips2", "MipsArchVersion", "Mips2",
                                "Mips II ISA Support",
                                [FeatureMips1]>;
def FeatureMips3_32    : SubtargetFeature<"mips3_32", "HasMips3_32", "true",
                                "Subset of MIPS-III that is also in MIPS32 "
                                "[highly experimental]">;
def FeatureMips3_32r2  : SubtargetFeature<"mips3_32r2", "HasMips3_32r2", "true",
                                "Subset of MIPS-III that is also in MIPS32r2 "
                                "[highly experimental]">;
def FeatureMips3       : SubtargetFeature<"mips3", "MipsArchVersion", "Mips3",
                                "MIPS III ISA Support",
                                [FeatureMips2, FeatureMips3_32,
                                 FeatureMips3_32r2]>;
def FeatureMips4_32    : SubtargetFeature<"mips4_32", "HasMips4_32", "true",
                                "Subset of MIPS-IV that is also in MIPS32 "
                                "[highly experimental]">;
def FeatureMips4_32r2  : SubtargetFeature<"mips4_32r2", "HasMips4_32r2", "true",
                                "Subset of MIPS-IV that is also in MIPS32r2 "
                                "[highly experimental]">;
def FeatureMips4       : SubtargetFeature<"mips4", "MipsArchVersion",
                                "Mips4", "MIPS IV ISA Support",
                                [FeatureMips3, FeatureMips4_32,
                                 FeatureMips4_32r2]>;
def FeatureMips5_32r2  : SubtargetFeature<"mips5_32r2", "HasMips5_32r2", "true",
                                "Subset of MIPS-V that is also in MIPS32r2 "
                                "[highly experimental]">;
def FeatureMips5       : SubtargetFeature<"mips5", "MipsArchVersion", "Mips5",
                                "MIPS V ISA Support [highly experimental]",
                                [FeatureMips4, FeatureMips5_32r2]>;
def FeatureMips32      : SubtargetFeature<"mips32", "MipsArchVersion", "Mips32",
                                "Mips32 ISA Support",
                                [FeatureMips2, FeatureMips3_32,
                                 FeatureMips4_32]>;
def FeatureMips32r2    : SubtargetFeature<"mips32r2", "MipsArchVersion",
                                "Mips32r2", "Mips32r2 ISA Support",
                                [FeatureMips3_32r2, FeatureMips4_32r2,
                                 FeatureMips5_32r2, FeatureMips32]>;
def FeatureMips32r3    : SubtargetFeature<"mips32r3", "MipsArchVersion",
                                "Mips32r3", "Mips32r3 ISA Support",
                                [FeatureMips32r2]>;
def FeatureMips32r5    : SubtargetFeature<"mips32r5", "MipsArchVersion",
                                "Mips32r5", "Mips32r5 ISA Support",
                                [FeatureMips32r3]>;
def FeatureMips32r6    : SubtargetFeature<"mips32r6", "MipsArchVersion",
                                "Mips32r6",
                                "Mips32r6 ISA Support [experimental]",
                                [FeatureMips32r5, FeatureNaN2008,
                                 FeatureAbs2008]>;
def FeatureMips64      : SubtargetFeature<"mips64", "MipsArchVersion",
                                "Mips64", "Mips64 ISA Support",
                                [FeatureMips5, FeatureMips32]>;
def FeatureMips64r2    : SubtargetFeature<"mips64r2", "MipsArchVersion",
                                "Mips64r2", "Mips64r2 ISA Support",
                                [FeatureMips64, FeatureMips32r2]>;
def FeatureMips64r3    : SubtargetFeature<"mips64r3", "MipsArchVersion",
                                "Mips64r3", "Mips64r3 ISA Support",
                                [FeatureMips64r2, FeatureMips32r3]>;
def FeatureMips64r5    : SubtargetFeature<"mips64r5", "MipsArchVersion",
                                "Mips64r5", "Mips64r5 ISA Support",
                                [FeatureMips64r3, FeatureMips32r5]>;
def FeatureMips64r6    : SubtargetFeature<"mips64r6", "MipsArchVersion",
                                "Mips64r6",
                                "Mips64r6 ISA Support [experimental]",
                                [FeatureMips32r6, FeatureMips64r5,
                                 FeatureNaN2008, FeatureAbs2008]>;
def FeatureNanoMips    : SubtargetFeature<"nanomips", "MipsArchVersion",
                                "NanoMips",
                                "NanoMips ISA Support [experimental]",
                                [FeatureNoABICalls]>;
def FeatureSym32       : SubtargetFeature<"sym32", "HasSym32", "true",
                                          "Symbols are 32 bit on Mips64">;

def FeatureMips16  : SubtargetFeature<"mips16", "InMips16Mode", "true",
                                      "Mips16 mode">;

def FeatureDSP : SubtargetFeature<"dsp", "HasDSP", "true", "Mips DSP ASE">;
def FeatureDSPR2 : SubtargetFeature<"dspr2", "HasDSPR2", "true",
                                    "Mips DSP-R2 ASE", [FeatureDSP]>;
def FeatureDSPR3
    : SubtargetFeature<"dspr3", "HasDSPR3", "true", "Mips DSP-R3 ASE",
                       [ FeatureDSP, FeatureDSPR2 ]>;

def FeatureMips3D : SubtargetFeature<"mips3d", "Has3D", "true", "Mips 3D ASE">;

def FeatureMSA : SubtargetFeature<"msa", "HasMSA", "true", "Mips MSA ASE">;

def FeatureEVA : SubtargetFeature<"eva", "HasEVA", "true", "Mips EVA ASE">;

def FeatureCRC : SubtargetFeature<"crc", "HasCRC", "true", "Mips R6 CRC ASE">;

def FeatureVirt : SubtargetFeature<"virt", "HasVirt", "true",
                                   "Mips Virtualization ASE">;

def FeatureGINV : SubtargetFeature<"ginv", "HasGINV", "true",
                                   "Mips Global Invalidate ASE">;

def FeatureMicroMips  : SubtargetFeature<"micromips", "InMicroMipsMode", "true",
                                         "microMips mode">;

def FeatureCnMips : SubtargetFeature<"cnmips", "HasCnMips",
                                     "true", "Octeon cnMIPS Support",
                                     [FeatureMips64r2]>;

def FeatureCnMipsP : SubtargetFeature<"cnmipsp", "HasCnMipsP",
                                      "true", "Octeon+ cnMIPS Support",
                                      [FeatureCnMips]>;

def FeatureFixR5900 : SubtargetFeature<"fix-r5900", "FixR5900", "true",
                                       "Enable R5900 short loop erratum fix">;

def FeatureR5900 : SubtargetFeature<"r5900", "IsR5900", "true",
                                    "R5900 (PS2 Emotion Engine) Support",
                                    [FeatureMips3, FeatureSingleFloat,
                                     FeatureFixR5900]>;

def FeatureLoongson2E : SubtargetFeature<"loongson2e", "IsLoongson2E", "true",
                                         "Loongson 2E Support",
                                         [FeatureMips3]>;

def FeatureLoongson2F : SubtargetFeature<"loongson2f", "IsLoongson2F", "true",
                                         "Loongson 2F Support",
                                         [FeatureMips3]>;

// The processors with sync have this, and llsc implies it. Without it, fences
// are only compiler barriers.
def FeatureSync : SubtargetFeature<"sync", "UseSync", "true",
                                   "Use sync for fences">;

// The processors with ll, sc and sync have this. It can be given for MIPS I
// and the R5900 when the kernel emulates them, or removed so they are not used.
def FeatureLLSC : SubtargetFeature<"llsc", "UseLLSC", "true",
                                   "Use ll and sc for atomic operations and "
                                   "sync for fences", [FeatureSync]>;

def FeatureUseTCCInDIV : SubtargetFeature<
                               "use-tcc-in-div",
                               "UseTCCInDIV", "false",
                               "Force the assembler to use trapping">;

def FeatureNoMadd4
    : SubtargetFeature<"nomadd4", "DisableMadd4", "true",
                       "Disable 4-operand madd.fmt and related instructions">;

def FeatureMT : SubtargetFeature<"mt", "HasMT", "true", "Mips MT ASE">;

def FeatureLongCalls : SubtargetFeature<"long-calls", "UseLongCalls", "true",
                                        "Disable use of the jal instruction">;

def FeatureXGOT
    : SubtargetFeature<"xgot", "UseXGOT", "true", "Assume 32-bit GOT">;

def FeatureUseIndirectJumpsHazard : SubtargetFeature<"use-indirect-jump-hazard",
                                                    "UseIndirectJumpsHazard",
                                                    "true", "Use indirect jump"
                        " guards to prevent certain speculation based attacks">;

def FeatureStrictAlign
    : SubtargetFeature<"strict-align", "StrictAlign", "true",
                       "Disable unaligned load store for r6">;

def FeatureUseCompactBranches
    : SubtargetFeature<"use-compact-branches", "UseCompactBranches", "true",
                       "Use compact branch instructions for MIPS32R6/MIPS64R6">;

// Assume that lock-free native-width atomics are available on a target without
// ll and sc. Atomic loads and stores are done inline, and the other atomic
// operations become __sync libcalls, which the user has to provide. Code built
// with this feature is not ABI-compatible with code built without it if atomic
// variables cross the ABI boundary.
def FeatureForcedAtomics
    : SubtargetFeature<"forced-atomics", "HasForcedAtomics", "true",
                       "Assume that lock-free native-width atomics are "
                       "available">;

//===----------------------------------------------------------------------===//
// Mips Instruction Predicate Definitions.
//===----------------------------------------------------------------------===//

def IsPTR64bit    :   Predicate<"Subtarget->isABI_N64()">,
                      AssemblerPredicate<(all_of FeaturePTR64Bit)>;
def IsPTR32bit    :   Predicate<"!Subtarget->isABI_N64()">,
                      AssemblerPredicate<(none_of FeaturePTR64Bit)>;
def UseCompactBranches : Predicate<"Subtarget->useCompactBranches()">,
                         AssemblerPredicate<(all_of FeatureUseCompactBranches)>;
def NotUseCompactBranches : Predicate<"!Subtarget->useCompactBranches()">;

//===----------------------------------------------------------------------===//
// HwModes
//===----------------------------------------------------------------------===//

defvar MIPS32 = DefaultMode;
def MIPS64 : HwMode<[IsPTR64bit]>;

//===----------------------------------------------------------------------===//
// Register File, Calling Conv, Instruction Descriptions
//===----------------------------------------------------------------------===//

// Keep in sync with MipsAsmVariants in MipsBaseInfo.h.
def MipsAsmVariants {
  string Mips = "mips";
  int Mips_ID = 0;
  string NanoMips = "nanomips";
  int NanoMips_ID = 1;
}

include "MipsRegisterInfo.td"
include "MipsInstrInfo.td"
include "MipsCallingConv.td"
include "MipsRegisterBanks.td"
include "MipsCombine.td"

foreach i = {1-31} in
  def FeatureReserveGPR#i :
      SubtargetFeature<"reserve-gpr"#i, "UserReservedGPR["#i#"]", "true",
                       "Reserve MIPS GPR "#i>;

// Avoid forward declaration issues.
include "MipsScheduleI6400.td"
include "MipsScheduleP5600.td"
include "MipsScheduleGeneric.td"

defm : RemapAllTargetPseudoPointerOperands<mips_ptr_rc>;

def MipsInstrInfo : InstrInfo {
}

//===----------------------------------------------------------------------===//
// Mips processors supported.
//===----------------------------------------------------------------------===//

def ImplP5600 : SubtargetFeature<"p5600", "ProcImpl",
                                 "MipsSubtarget::CPU::P5600",
                                 "The P5600 Processor", [FeatureMips32r5]>;

// The I6500 is the multi-cluster version of the I6400. Both are based on the
// same CPU architecture.
def ImplI6400
    : SubtargetFeature<"i6400", "ProcImpl", "MipsSubtarget::CPU::I6400",
                       "MIPS I6400 Processor", [FeatureMips64r6, FeatureMSA]>;

def ImplI6500
    : SubtargetFeature<"i6500", "ProcImpl", "MipsSubtarget::CPU::I6500",
                       "MIPS I6500 Processor", [FeatureMips64r6, FeatureMSA]>;

class Proc<string Name, list<SubtargetFeature> Features>
 : ProcessorModel<Name, MipsGenericModel, Features>;

def : Proc<"generic", [FeatureMips32, FeatureLLSC]>;
def : Proc<"mips1", [FeatureMips1]>;
def : Proc<"r2000", [FeatureMips1]>;
def : Proc<"r3000", [FeatureMips1]>;
def : Proc<"mips2", [FeatureMips2, FeatureLLSC]>;
def : Proc<"r6000", [FeatureMips2, FeatureLLSC]>;
def : Proc<"mips32", [FeatureMips32, FeatureLLSC]>;
def : Proc<"4kc", [FeatureMips32, FeatureLLSC]>;
def : Proc<"4km", [FeatureMips32, FeatureLLSC]>;
def : Proc<"4kp", [FeatureMips32, FeatureLLSC]>;
def : Proc<"4ksc", [FeatureMips32, FeatureLLSC]>;
def : Proc<"mips32r2", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kf2_1", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kf", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kf1_1", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kfx", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kx", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kef2_1", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"24kef", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"24kef1_1", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"24kefx", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"24kex", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"34kf2_1", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"34kf", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"34kf1_1", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"34kfx", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"34kx", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"1004kf2_1", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"1004kf", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"1004kf1_1", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"interaptiv", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"74kf2_1", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"74kf", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"74kf1_1", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"74kfx", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"74kx", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"74kf3_2", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"4kec", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"4kem", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"4kep", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"4ksd", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"m4k", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kc", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"34kn", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"m14k", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"m14kc", [FeatureMips32r2, FeatureLLSC]>;
def : Proc<"24kec", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"34kc", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"1004kc", [FeatureMips32r2, FeatureDSP, FeatureLLSC]>;
def : Proc<"74kc", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"m14ke", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"m14kec", [FeatureMips32r2, FeatureDSPR2, FeatureLLSC]>;
def : Proc<"mips32r3", [FeatureMips32r3, FeatureLLSC]>;
def : Proc<"mips32r5", [FeatureMips32r5, FeatureLLSC]>;
def : Proc<"m5100", [FeatureMips32r5, FeatureLLSC]>;
def : Proc<"m5101", [FeatureMips32r5, FeatureLLSC]>;
def : Proc<"mips32r6", [FeatureMips32r6, FeatureLLSC]>;

def : Proc<"mips3", [FeatureMips3, FeatureLLSC]>;
def : Proc<"r4000", [FeatureMips3, FeatureLLSC]>;
def : Proc<"r4400", [FeatureMips3, FeatureLLSC]>;
def : Proc<"r4600", [FeatureMips3, FeatureLLSC]>;
def : Proc<"orion", [FeatureMips3, FeatureLLSC]>;
def : Proc<"r4700", [FeatureMips3, FeatureLLSC]>;
def : Proc<"vr4300", [FeatureMips3, FeatureLLSC]>;
def : Proc<"loongson2e", [FeatureLoongson2E, FeatureLLSC]>;
def : Proc<"loongson2f", [FeatureLoongson2F, FeatureLLSC]>;
def : Proc<"mips4", [FeatureMips4, FeatureLLSC]>;
def : Proc<"r8000", [FeatureMips4, FeatureLLSC, FeatureNoMadd4]>;
def : Proc<"r10000", [FeatureMips4, FeatureLLSC]>;
def : Proc<"r12000", [FeatureMips4, FeatureLLSC]>;
def : Proc<"r14000", [FeatureMips4, FeatureLLSC]>;
def : Proc<"r16000", [FeatureMips4, FeatureLLSC]>;
def : Proc<"vr5000", [FeatureMips4, FeatureLLSC]>;
def : Proc<"rm7000", [FeatureMips4, FeatureLLSC]>;
def : Proc<"mips5", [FeatureMips5, FeatureLLSC]>;
def : Proc<"mips64", [FeatureMips64, FeatureLLSC]>;
def : Proc<"5kf", [FeatureMips64, FeatureLLSC]>;
def : Proc<"20kc", [FeatureMips64, FeatureLLSC]>;
def : Proc<"sr71000", [FeatureMips64, FeatureLLSC]>;
def : Proc<"5kc", [FeatureMips64, FeatureLLSC]>;
def : Proc<"mips64r2", [FeatureMips64r2, FeatureLLSC]>;
def : Proc<"xlp", [FeatureMips64r2, FeatureLLSC]>;
def : Proc<"mips64r3", [FeatureMips64r3, FeatureLLSC]>;
def : Proc<"mips64r5", [FeatureMips64r5, FeatureLLSC]>;
def : Proc<"mips64r6", [FeatureMips64r6, FeatureLLSC]>;
def : Proc<"p6600", [FeatureMips64r6, FeatureLLSC]>;
def : Proc<"octeon", [FeatureMips64r2, FeatureCnMips, FeatureLLSC]>;
def : Proc<"octeon+",
           [FeatureMips64r2, FeatureCnMips, FeatureCnMipsP, FeatureLLSC]>;
def : ProcessorModel<"p5600", MipsP5600Model, [ImplP5600, FeatureLLSC]>;
def : Proc<"r5900", [FeatureR5900, FeatureSync]>;
def : ProcessorModel<"i6400", MipsI6400Model, [ImplI6400, FeatureLLSC]>;
def : ProcessorModel<"i6500", MipsI6400Model, [ImplI6500, FeatureLLSC]>;
def : Proc<"nanomips", [FeatureNanoMips, FeatureLLSC]>;

def MipsAsmParser : AsmParser {
  let ShouldEmitMatchRegisterAltNameWithIndex = 1;
  let AllowDuplicateRegisterNames = 1;
}

def MipsAsmParserVariant : AsmParserVariant {
  let Variant = MipsAsmVariants.Mips_ID;
  let Name = MipsAsmVariants.Mips;

  // Recognize hard coded registers.
  string RegisterPrefix = "$";
}

def MipsAsmWriter : AsmWriter {
  int PassSubtarget = 1;
}

def NanoMipsAsmParserVariant : AsmParserVariant {
  let Variant = MipsAsmVariants.NanoMips_ID;
  let Name = MipsAsmVariants.NanoMips;
  // nanoMIPS uses square brackets to refer to a specific encoding of an
  // instruction (e.g. addu[16])
  string TokenizingCharacters = "*!";
  string RegisterPrefix = "$";
}

def Mips : Target {
  let InstructionSet = MipsInstrInfo;
  let AssemblyWriters = [MipsAsmWriter];
  let AssemblyParsers = [MipsAsmParser];
  let AssemblyParserVariants = [MipsAsmParserVariant, NanoMipsAsmParserVariant];
  let AllowRegisterRenaming = 1;
}

//===----------------------------------------------------------------------===//
// Pfm Counters
//===----------------------------------------------------------------------===//

include "MipsPfmCounters.td"
