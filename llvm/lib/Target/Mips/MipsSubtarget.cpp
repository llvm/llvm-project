//===-- MipsSubtarget.cpp - Mips Subtarget Information --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the Mips specific subclass of TargetSubtargetInfo.
//
//===----------------------------------------------------------------------===//

#include "MipsSubtarget.h"
#include "Mips.h"
#include "MipsCallLowering.h"
#include "MipsLegalizerInfo.h"
#include "MipsRegisterBankInfo.h"
#include "MipsRegisterInfo.h"
#include "MipsSelectionDAGInfo.h"
#include "MipsTargetMachine.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Option/LibraryOptions.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "mips-subtarget"

#define GET_SUBTARGETINFO_TARGET_DESC
#define GET_SUBTARGETINFO_CTOR
#include "MipsGenSubtargetInfo.inc"

#define OPTIONS_STRUCT_DEFS
#include "MipsOptions.inc"

bool MipsSubtarget::DspWarningPrinted = false;
bool MipsSubtarget::MSAWarningPrinted = false;
bool MipsSubtarget::VirtWarningPrinted = false;
bool MipsSubtarget::CRCWarningPrinted = false;
bool MipsSubtarget::GINVWarningPrinted = false;

void MipsSubtarget::anchor() {}

MipsSubtarget::MipsSubtarget(const Triple &TT, StringRef CPU, StringRef FS,
                             StringRef ABIName, bool little,
                             const MipsTargetMachine &TM,
                             MaybeAlign StackAlignOverride)
    : MipsGenSubtargetInfo(TT, CPU, /*TuneCPU*/ CPU, FS),
      CLOpts(TM.getCLOpts()), MCCLOpts(TM.getMCCLOpts()),
      MipsArchVersion(MipsDefault), IsLittle(little), IsSoftFloat(false),
      IsSingleFloat(false), IsFPXX(false), NoABICalls(false), Abs2008(false),
      IsFP64bit(false), UseOddSPReg(true), IsNaN2008bit(false),
      IsGP64bit(false), HasVFPU(false), HasCnMips(false), HasCnMipsP(false),
      IsR5900(false), FixR5900(false), HasMips3_32(false), HasMips3_32r2(false),
      HasMips4_32(false), HasMips4_32r2(false), HasMips5_32r2(false),
      InMips16Mode(false), InMips16HardFloat(CLOpts.mips16_hard_float),
      InMicroMipsMode(false), HasDSP(false), HasDSPR2(false), HasDSPR3(false),
      HasMSA(false), UseTCCInDIV(false), HasSym32(false), HasEVA(false),
      DisableMadd4(false), HasMT(false), HasCRC(false), HasVirt(false),
      HasGINV(false), UseIndirectJumpsHazard(false), StrictAlign(false),
      UseCompactBranches(CLOpts.compact_branches != CompactBranchPolicy::Never),
      StackAlignOverride(StackAlignOverride), TM(TM),
      ABI(MipsABIInfo::computeTargetABI(TT, ABIName)),
      InstrInfo(
          MipsInstrInfo::create(initializeSubtargetDependencies(CPU, FS, TM))),
      FrameLowering(MipsFrameLowering::create(*this)),
      TLInfo(MipsTargetLowering::create(TM, *this)) {

  if (MipsArchVersion == MipsDefault)
    MipsArchVersion = Mips32;

  // Don't even attempt to generate code for MIPS-V. It has not
  // been tested and currently exists for the integrated assembler only.
  if (MipsArchVersion == Mips5)
    report_fatal_error("Code generation for MIPS-V is not implemented", false);

  // nanoMIPS is 32-bit architecture and always uses the P32 ABI.
  // Other MIPS 32-bit architectures supports only O32 ABI.
  // 64-bit MIPS architectures supports all ABIs except P32.
  const bool IsValidArchABI =
      (hasNanoMips() && isABI_P32()) ||
      (!hasNanoMips() && ((!isGP64bit() && isABI_O32()) || isGP64bit()));

  if (!IsValidArchABI)
    report_fatal_error("Invalid Arch & ABI pair.", false);

  if (hasMSA() && !isFP64bit())
    report_fatal_error("MSA requires a 64-bit FPU register file (FR=1 mode). "
                       "See -mattr=+fp64.",
                       false);

  if (isFP64bit() && !hasMips64() && hasMips32() && !hasMips32r2())
    report_fatal_error(
        "FPU with 64-bit registers is not available on MIPS32 pre revision 2. "
        "Use -mcpu=mips32r2 or greater.", false);

  // MIPS I and MIPS II have no Status.FR bit, so only 32-bit FPRs, and FPXX
  // code needs ldc1 and sdc1, which MIPS I lacks.
  if (isFP64bit() && !hasMips3() && !hasMips32())
    report_fatal_error("FPU with 64-bit registers is not available on MIPS I "
                       "or MIPS II. Use -mcpu=mips3 or greater.",
                       false);

  if (IsFPXX && !hasMips2())
    report_fatal_error(
        "FPXX is not available on MIPS I. Use -mcpu=mips2 or greater.", false);

  if (IsFPXX && (isABI_N32() || isABI_N64()))
    report_fatal_error("FPXX is not permitted for the N32/N64 ABI's.", false);

  if (hasMips64r6() && InMicroMipsMode)
    report_fatal_error("microMIPS64R6 is not supported", false);

  if (!hasNanoMips()) {
    if (!isABI_O32() && !useOddSPReg())
      report_fatal_error("-mattr=+nooddspreg requires the O32 ABI.", false);

    if (!isABI_O32() && InMicroMipsMode)
      report_fatal_error("microMIPS64 is not supported.", false);
  }

  if (UseIndirectJumpsHazard) {
    if (InMicroMipsMode)
      report_fatal_error(
          "cannot combine indirect jumps with hazard barriers and microMIPS");
    if (!hasMips32r2())
      report_fatal_error(
          "indirect jumps with hazard barriers requires MIPS32R2 or later");
  }
  if (inAbs2008Mode() && hasMips32() && !hasMips32r2()) {
    report_fatal_error("IEEE 754-2008 abs.fmt is not supported for the given "
                       "architecture.",
                       false);
  }

  if (hasMips32r6()) {
    StringRef ISA = hasMips64r6() ? "MIPS64r6" : "MIPS32r6";

    assert(isFP64bit());
    assert(isNaN2008());
    assert(inAbs2008Mode());
    if (hasDSP())
      report_fatal_error(ISA + " is not compatible with the DSP ASE", false);
  }

  if (!NoABICalls && hasNanoMips())
    report_fatal_error("nanoMIPS requires '-mno-abicalls'");

  if (NoABICalls && TM.isPositionIndependent())
    report_fatal_error("position-independent code requires '-mabicalls'");

  if (isABI_N64() && !TM.isPositionIndependent() && !hasSym32())
    NoABICalls = true;

  // Set UseSmallSection.
  UseSmallSection = CLOpts.mgpopt;
  if (!NoABICalls && CLOpts.mgpopt) {
    errs() << "warning: cannot use small-data accesses for '-mabicalls'"
           << "\n";
    UseSmallSection = false;
  }

  if (hasDSPR2() && !DspWarningPrinted) {
    if (hasMips64() && !hasMips64r2()) {
      errs() << "warning: the 'dspr2' ASE requires MIPS64 revision 2 or "
             << "greater\n";
      DspWarningPrinted = true;
    } else if (hasMips32() && !hasMips32r2()) {
      errs() << "warning: the 'dspr2' ASE requires MIPS32 revision 2 or "
             << "greater\n";
      DspWarningPrinted = true;
    }
  } else if (hasDSP() && !DspWarningPrinted) {
    if (hasMips64() && !hasMips64r2()) {
      errs() << "warning: the 'dsp' ASE requires MIPS64 revision 2 or "
             << "greater\n";
      DspWarningPrinted = true;
    } else if (hasMips32() && !hasMips32r2()) {
      errs() << "warning: the 'dsp' ASE requires MIPS32 revision 2 or "
             << "greater\n";
      DspWarningPrinted = true;
    }
  }

  StringRef ArchName = hasMips64() ? "MIPS64" : "MIPS32";

  if (!hasNanoMips()) {
    if (!hasMips32r5() && hasMSA() && !MSAWarningPrinted) {
      errs() << "warning: the 'msa' ASE requires " << ArchName
             << " revision 5 or greater\n";
      MSAWarningPrinted = true;
    }
    if (!hasMips32r5() && hasVirt() && !VirtWarningPrinted) {
      errs() << "warning: the 'virt' ASE requires " << ArchName
             << " revision 5 or greater\n";
      VirtWarningPrinted = true;
    }
    if (!hasMips32r6() && hasCRC() && !CRCWarningPrinted) {
      errs() << "warning: the 'crc' ASE requires " << ArchName
             << " revision 6 or greater\n";
      CRCWarningPrinted = true;
    }
    if (!hasMips32r6() && hasGINV() && !GINVWarningPrinted) {
      errs() << "warning: the 'ginv' ASE requires " << ArchName
             << " revision 6 or greater\n";
      GINVWarningPrinted = true;
    }
  }

  TSInfo = std::make_unique<MipsSelectionDAGInfo>();

  CallLoweringInfo.reset(new MipsCallLowering(*getTargetLowering()));
  Legalizer.reset(new MipsLegalizerInfo(*this));

  auto *RBI = new MipsRegisterBankInfo(*getRegisterInfo());
  RegBankInfo.reset(RBI);
  InstSelector.reset(createMipsInstructionSelector(TM, *this, *RBI));
}

MipsSubtarget::~MipsSubtarget() = default;

bool MipsSubtarget::isPositionIndependent() const {
  return TM.isPositionIndependent();
}

/// This overrides the PostRAScheduler bit in the SchedModel for any CPU.
bool MipsSubtarget::enablePostRAScheduler() const { return true; }

void MipsSubtarget::getCriticalPathRCs(RegClassVector &CriticalPathRCs) const {
  CriticalPathRCs.clear();
  CriticalPathRCs.push_back(isGP64bit() ? &Mips::GPR64RegClass
                                        : &Mips::GPR32RegClass);
}

void MipsSubtarget::mirFileLoaded(MachineFunction &MF) const {
  // We usually compute max call frame size after ISel. Do the computation now
  // if the .mir file didn't specify it. Note that this will probably give you
  // bogus values after PEI has eliminated the callframe setup/destroy pseudo
  // instructions, specify explicitly if you need it to be correct.
  MachineFrameInfo &MFI = MF.getFrameInfo();
  if (!MFI.isMaxCallFrameSizeComputed())
    MFI.computeMaxCallFrameSize(MF);
}

CodeGenOptLevel MipsSubtarget::getOptLevelToEnablePostRAScheduler() const {
  return CodeGenOptLevel::Aggressive;
}

MipsSubtarget &
MipsSubtarget::initializeSubtargetDependencies(StringRef CPU, StringRef FS,
                                               const TargetMachine &TM) {
  StringRef CPUName = MIPS_MC::selectMipsCPU(TM.getTargetTriple(), CPU);

  // Parse features string.
  ParseSubtargetFeatures(CPUName, /*TuneCPU*/ CPUName, FS);
  MIPS_MC::setDefaultRegisterSizes(*this, FS);
  IsGP64bit = hasFeature(Mips::FeatureGP64Bit);
  IsFP64bit = hasFeature(Mips::FeatureFP64Bit);
  if (hasMips32r6() && !IsFP64bit)
    report_fatal_error(StringRef(hasMips64r6() ? "MIPS64r6" : "MIPS32r6") +
                           " requires 64-bit FP registers",
                       false);

  // O32 uses 32-bit GPRs even when the selected CPU supports a 64-bit ISA.
  if (isABI_O32())
    IsGP64bit = false;

  // MIPS III and later imply 64-bit FPRs, which N32 and N64 require. Before
  // MIPS32r2, O32 has no mthc1/mfhc1 to reach the upper half of a 64-bit FPR,
  // so default to 32-bit FPRs there as GCC does, unless 64-bit FPRs were
  // requested explicitly.
  if (isABI_O32() && IsFP64bit && !hasMips32r2()) {
    SubtargetFeatures Features(FS);
    bool ExplicitFP64 = false;
    for (const std::string &Feature : Features.getFeatures()) {
      if (Feature == "+fp64")
        ExplicitFP64 = true;
      else if (Feature == "-fp64")
        ExplicitFP64 = false;
    }
    if (!ExplicitFP64)
      IsFP64bit = false;
  }

  // Before MIPS32, single-precision arithmetic can only use the even FPRs
  // when the FPRs are 32 bits wide. The odd FPRs only hold the upper half of
  // a double. The R5900 and the Allegrex have 32 single-precision FPRs. Like
  // GCC, an explicit -nooddspreg (-modd-spreg in Clang) still allows them.
  bool OddSPRegGiven = false;
  for (StringRef Feature : llvm::split(FS, ','))
    if (Feature == "-nooddspreg")
      OddSPRegGiven = true;
    else if (Feature == "+nooddspreg")
      OddSPRegGiven = false;
  if (isABI_O32() && !IsR5900 && !IsAllegrex && hasMips1() && !hasMips32() &&
      !isFP64bit() && !OddSPRegGiven)
    UseOddSPReg = false;

  if (InMips16Mode && !IsSoftFloat)
    InMips16HardFloat = true;

  if (StackAlignOverride)
    stackAlignment = *StackAlignOverride;
  else if (isABI_N32() || isABI_N64() || isABI_P32())
    stackAlignment = Align(16);
  else {
    assert(isABI_O32() && "Unknown ABI for stack alignment!");
    stackAlignment = Align(8);
  }

  if ((isABI_N32() || isABI_N64()) && !isGP64bit())
    reportFatalUsageError("64-bit code requested on a subtarget that doesn't "
                          "support it!");

  return *this;
}

bool MipsSubtarget::useConstantIslands() const {
  LLVM_DEBUG(dbgs() << "use constant islands " << CLOpts.mips16_constant_islands
                    << "\n");
  return CLOpts.mips16_constant_islands;
}

Reloc::Model MipsSubtarget::getRelocationModel() const {
  return TM.getRelocationModel();
}

bool MipsSubtarget::isABI_N64() const { return getABI().IsN64(); }
bool MipsSubtarget::isABI_N32() const { return getABI().IsN32(); }
bool MipsSubtarget::isABI_O32() const { return getABI().IsO32(); }
bool MipsSubtarget::isABI_P32() const { return getABI().IsP32(); }

const SelectionDAGTargetInfo *MipsSubtarget::getSelectionDAGInfo() const {
  return TSInfo.get();
}

const CallLowering *MipsSubtarget::getCallLowering() const {
  return CallLoweringInfo.get();
}

const LegalizerInfo *MipsSubtarget::getLegalizerInfo() const {
  return Legalizer.get();
}

const RegisterBankInfo *MipsSubtarget::getRegBankInfo() const {
  return RegBankInfo.get();
}

InstructionSelector *MipsSubtarget::getInstructionSelector() const {
  return InstSelector.get();
}

// Libcalls for which no helper is generated. Sorted by name for binary search.
const RTLIB::LibcallImpl MipsSubtarget::HardFloatLibCalls[34] = {
    RTLIB::impl___mips16_adddf3,        RTLIB::impl___mips16_addsf3,
    RTLIB::impl___mips16_divdf3,        RTLIB::impl___mips16_divsf3,
    RTLIB::impl___mips16_eqdf2,         RTLIB::impl___mips16_eqsf2,
    RTLIB::impl___mips16_extendsfdf2,   RTLIB::impl___mips16_fix_truncdfsi,
    RTLIB::impl___mips16_fix_truncsfsi, RTLIB::impl___mips16_floatsidf,
    RTLIB::impl___mips16_floatsisf,     RTLIB::impl___mips16_floatunsidf,
    RTLIB::impl___mips16_floatunsisf,   RTLIB::impl___mips16_gedf2,
    RTLIB::impl___mips16_gesf2,         RTLIB::impl___mips16_gtdf2,
    RTLIB::impl___mips16_gtsf2,         RTLIB::impl___mips16_ledf2,
    RTLIB::impl___mips16_lesf2,         RTLIB::impl___mips16_ltdf2,
    RTLIB::impl___mips16_ltsf2,         RTLIB::impl___mips16_muldf3,
    RTLIB::impl___mips16_mulsf3,        RTLIB::impl___mips16_nedf2,
    RTLIB::impl___mips16_nesf2,         RTLIB::impl___mips16_ret_dc,
    RTLIB::impl___mips16_ret_df,        RTLIB::impl___mips16_ret_sc,
    RTLIB::impl___mips16_ret_sf,        RTLIB::impl___mips16_subdf3,
    RTLIB::impl___mips16_subsf3,        RTLIB::impl___mips16_truncdfsf2,
    RTLIB::impl___mips16_unorddf2,      RTLIB::impl___mips16_unordsf2};

void MipsSubtarget::initLibcallLoweringInfo(LibcallLoweringInfo &Info) const {
  assert(is_sorted(HardFloatLibCalls) && "Array not sorted!");

  static const struct {
    RTLIB::Libcall LC;
    RTLIB::LibcallImpl Mips16Impl;
    RTLIB::LibcallImpl GenericImpl;
  } HardFloatCalls[] = {
      {RTLIB::ADD_F64, RTLIB::impl___mips16_adddf3, RTLIB::impl___adddf3},
      {RTLIB::ADD_F32, RTLIB::impl___mips16_addsf3, RTLIB::impl___addsf3},
      {RTLIB::DIV_F64, RTLIB::impl___mips16_divdf3, RTLIB::impl___divdf3},
      {RTLIB::DIV_F32, RTLIB::impl___mips16_divsf3, RTLIB::impl___divsf3},
      {RTLIB::FCMP3_PRED_OEQ_F64, RTLIB::impl___mips16_eqdf2,
       RTLIB::impl___eqdf2},
      {RTLIB::FCMP3_PRED_OEQ_F32, RTLIB::impl___mips16_eqsf2,
       RTLIB::impl___eqsf2},
      {RTLIB::FPEXT_F32_F64, RTLIB::impl___mips16_extendsfdf2,
       RTLIB::impl___extendsfdf2},
      {RTLIB::FPTOSINT_F64_I32, RTLIB::impl___mips16_fix_truncdfsi,
       RTLIB::impl___fixdfsi},
      {RTLIB::FPTOSINT_F32_I32, RTLIB::impl___mips16_fix_truncsfsi,
       RTLIB::impl___fixsfsi},
      {RTLIB::SINTTOFP_I32_F64, RTLIB::impl___mips16_floatsidf,
       RTLIB::impl___floatsidf},
      {RTLIB::SINTTOFP_I32_F32, RTLIB::impl___mips16_floatsisf,
       RTLIB::impl___floatsisf},
      {RTLIB::UINTTOFP_I32_F64, RTLIB::impl___mips16_floatunsidf,
       RTLIB::impl___floatunsidf},
      {RTLIB::UINTTOFP_I32_F32, RTLIB::impl___mips16_floatunsisf,
       RTLIB::impl___floatunsisf},
      {RTLIB::FCMP3_PRED_OGE_F64, RTLIB::impl___mips16_gedf2,
       RTLIB::impl___gedf2},
      {RTLIB::FCMP3_PRED_OGE_F32, RTLIB::impl___mips16_gesf2,
       RTLIB::impl___gesf2},
      {RTLIB::FCMP3_PRED_OGT_F64, RTLIB::impl___mips16_gtdf2,
       RTLIB::impl___gtdf2},
      {RTLIB::FCMP3_PRED_OGT_F32, RTLIB::impl___mips16_gtsf2,
       RTLIB::impl___gtsf2},
      {RTLIB::FCMP3_PRED_OLE_F64, RTLIB::impl___mips16_ledf2,
       RTLIB::impl___ledf2},
      {RTLIB::FCMP3_PRED_OLE_F32, RTLIB::impl___mips16_lesf2,
       RTLIB::impl___lesf2},
      {RTLIB::FCMP3_PRED_OLT_F64, RTLIB::impl___mips16_ltdf2,
       RTLIB::impl___ltdf2},
      {RTLIB::FCMP3_PRED_OLT_F32, RTLIB::impl___mips16_ltsf2,
       RTLIB::impl___ltsf2},
      {RTLIB::MUL_F64, RTLIB::impl___mips16_muldf3, RTLIB::impl___muldf3},
      {RTLIB::MUL_F32, RTLIB::impl___mips16_mulsf3, RTLIB::impl___mulsf3},
      {RTLIB::FCMP3_PRED_UNE_F64, RTLIB::impl___mips16_nedf2,
       RTLIB::impl___nedf2},
      {RTLIB::FCMP3_PRED_UNE_F32, RTLIB::impl___mips16_nesf2,
       RTLIB::impl___nesf2},
      {RTLIB::MIPS16_RET_DC, RTLIB::impl___mips16_ret_dc, RTLIB::Unsupported},
      {RTLIB::MIPS16_RET_DF, RTLIB::impl___mips16_ret_df, RTLIB::Unsupported},
      {RTLIB::MIPS16_RET_SC, RTLIB::impl___mips16_ret_sc, RTLIB::Unsupported},
      {RTLIB::MIPS16_RET_SF, RTLIB::impl___mips16_ret_sf, RTLIB::Unsupported},
      {RTLIB::SUB_F64, RTLIB::impl___mips16_subdf3, RTLIB::impl___subdf3},
      {RTLIB::SUB_F32, RTLIB::impl___mips16_subsf3, RTLIB::impl___subsf3},
      {RTLIB::FPROUND_F64_F32, RTLIB::impl___mips16_truncdfsf2,
       RTLIB::impl___truncdfsf2},
      {RTLIB::UO_F64, RTLIB::impl___mips16_unorddf2, RTLIB::impl___unorddf2},
      {RTLIB::UO_F32, RTLIB::impl___mips16_unordsf2, RTLIB::impl___unordsf2},
  };

  bool UseMips16HardFloat = inMips16Mode() && !useSoftFloat();
  for (const auto &E : HardFloatCalls) {
    Info.setLibcallImpl(E.LC,
                        UseMips16HardFloat ? E.Mips16Impl : E.GenericImpl);
  }
}
