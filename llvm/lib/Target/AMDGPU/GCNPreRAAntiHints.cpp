//===-- GCNPreRAAntiHints.cpp - MFMA register anti-hints ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Insert register allocation anti-hints.
///
//===----------------------------------------------------------------------===//

#include "GCNPreRAAntiHints.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "SIRegisterInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/TargetSchedule.h"

using namespace llvm;
using namespace llvm::AMDGPU;

#define DEBUG_TYPE "amdgpu-anti-hints"

namespace HC = llvm::AMDGPU::HazardClass;

namespace {

// Classify the MI into a HazardClassMask.
HazardClassMask getInstHazardClass(const MachineInstr &MI,
                                   const HazardContext &Ctx) {
  const SIInstrInfo &TII = *Ctx.TII;
  HazardClassMask Mask = HC::None;

  if (TII.isLDSDMA(MI))
    Mask = HC::VALU | HC::VMEM | HC::DS | HC::LDSDMA;
  else if (TII.isWMMA(MI) || SIInstrInfo::isSWMMAC(MI))
    Mask = HC::WMMA;
  else if (TII.isMFMA(MI))
    Mask = HC::MFMA;
  else if (SIInstrInfo::isTRANS(MI))
    Mask = HC::TRANS;
  else if (SIInstrInfo::isVALU(MI, /*AllowLDSDMA=*/false))
    Mask = HC::VALU;
  else if (TII.isDS(MI))
    Mask = HC::DS;
  else if (TII.isVMEM(MI))
    Mask = HC::VMEM;
  else if (TII.isSMRD(MI))
    Mask = HC::SMEM;
  else if (TII.isEXP(MI))
    Mask = HC::EXP;
  else if (SIInstrInfo::isSALU(MI))
    Mask = HC::SALU;
  else if (MI.isCopy() && MI.getOperand(0).getReg().isVirtual() &&
           Ctx.TRI->hasVGPRs(Ctx.MRI->getRegClass(MI.getOperand(0).getReg())))
    Mask = HC::VALU;
  if (SIInstrInfo::isVALU(MI, /*AllowLDSDMA=*/true))
    Mask |= HC::RawVALU;
  if (MI.mayLoad())
    Mask |= HC::Load;
  for (const MachineOperand &MO : MI.defs()) {
    if (!MO.isReg() || !MO.getReg().isVirtual())
      continue;
    const TargetRegisterClass *RC = Ctx.MRI->getRegClass(MO.getReg());
    if (Ctx.TRI->hasVGPRs(RC))
      Mask |= HC::WritesVGPR;
    else if (SIRegisterInfo::isSGPRClass(RC))
      Mask |= HC::WritesSGPR;
  }

  return Mask;
}

void collectOperandRegs(const MachineInstr &MI, HazardOperand Op,
                        HazardRegFile RegFile, const HazardContext &Ctx,
                        SmallVectorImpl<Register> &Out) {
  auto IsInRegFile = [&](const MachineOperand &MO) {
    if (!MO.isReg() || !MO.getReg().isVirtual())
      return false;
    const TargetRegisterClass *RC = Ctx.MRI->getRegClass(MO.getReg());
    return RegFile == HazardRegFile::VGPR ? Ctx.TRI->hasVGPRs(RC)
                                          : SIRegisterInfo::isSGPRClass(RC);
  };
  const SIInstrInfo &TII = *Ctx.TII;
  switch (Op) {
  case HazardOperand::None:
    break;
  case HazardOperand::Def:
    for (const MachineOperand &MO : MI.all_defs()) {
      if (IsInRegFile(MO))
        Out.push_back(MO.getReg());
    }
    break;
  case HazardOperand::Src0:
    if (const MachineOperand *MO =
            TII.getNamedOperand(MI, AMDGPU::OpName::src0)) {
      if (IsInRegFile(*MO))
        Out.push_back(MO->getReg());
    }
    break;
  case HazardOperand::Src1:
    if (const MachineOperand *MO =
            TII.getNamedOperand(MI, AMDGPU::OpName::src1)) {
      if (IsInRegFile(*MO))
        Out.push_back(MO->getReg());
    }
    break;
  case HazardOperand::Src2:
    if (const MachineOperand *MO =
            TII.getNamedOperand(MI, AMDGPU::OpName::src2)) {
      if (IsInRegFile(*MO))
        Out.push_back(MO->getReg());
    }
    break;
  case HazardOperand::Src0Src1:
    for (AMDGPU::OpName Name : {AMDGPU::OpName::src0, AMDGPU::OpName::src1}) {
      if (const MachineOperand *MO = TII.getNamedOperand(MI, Name)) {
        if (IsInRegFile(*MO))
          Out.push_back(MO->getReg());
      }
    }
    break;
  case HazardOperand::Idx:
    if (const MachineOperand *MO =
            TII.getNamedOperand(MI, AMDGPU::OpName::idx)) {
      if (IsInRegFile(*MO))
        Out.push_back(MO->getReg());
    }
    break;
  case HazardOperand::Vaddr:
    if (const MachineOperand *MO =
            TII.getNamedOperand(MI, AMDGPU::OpName::vaddr)) {
      if (IsInRegFile(*MO))
        Out.push_back(MO->getReg());
    }
    break;
  case HazardOperand::AnySrc:
    for (AMDGPU::OpName Name :
         {AMDGPU::OpName::src0, AMDGPU::OpName::src1, AMDGPU::OpName::src2}) {
      if (const MachineOperand *MO = TII.getNamedOperand(MI, Name)) {
        if (IsInRegFile(*MO))
          Out.push_back(MO->getReg());
      }
    }
    break;
  case HazardOperand::AnyUse:
    for (const MachineOperand &MO : MI.all_uses()) {
      if (IsInRegFile(MO))
        Out.push_back(MO.getReg());
    }
    break;
  }
}

enum class MFMAHazardKind { RAW, WAW, WAR };

// MFMA anti-hint wait-state window, mirroring GCNHazardRecognizer.cpp wait
// states.
unsigned mfmaWaitStates(const MachineInstr &MFMA, MFMAHazardKind Kind,
                        HazardClassMask ReaderClass, const HazardContext &Ctx) {
  const SIInstrInfo &TII = *Ctx.TII;
  const GCNSubtarget &ST = *Ctx.ST;
  const int NumPasses = Ctx.SchedModel->computeInstrLatency(&MFMA);
  const bool IsDGEMM = SIInstrInfo::isDGEMM(MFMA.getOpcode());
  const bool Mem = ReaderClass & (HC::VMEM | HC::DS | HC::EXP);

  auto GFX940NPass = [&]() -> unsigned {
    return TII.isXDL(MFMA)
               ? NumPasses + 3 + (NumPasses != 2 && ST.hasGFX950Insts())
               : NumPasses + 2;
  };
  auto SMFMANPass = [&]() -> unsigned {
    switch (NumPasses) {
    case 2:
      return 5;
    case 8:
      return 11;
    case 16:
      return 19;
    default:
      return 0;
    }
  };

  switch (Kind) {
  case MFMAHazardKind::RAW:
    if (IsDGEMM) {
      switch (NumPasses) {
      case 4:
        return Mem ? 9 : 6;
      case 8:
      case 16:
        return Mem ? 18 : (ST.hasGFX950Insts() ? 19 : 11);
      default:
        return 0;
      }
    }
    return ST.hasGFX940Insts() ? GFX940NPass() : SMFMANPass();

  case MFMAHazardKind::WAW:
    if (IsDGEMM) {
      switch (NumPasses) {
      case 4:
        return 6;
      case 8:
      case 16:
        return 11;
      default:
        return 0;
      }
    }
    return ST.hasGFX940Insts() ? GFX940NPass() : SMFMANPass();

  case MFMAHazardKind::WAR:
    switch (NumPasses) {
    case 2:
      return 1;
    case 4:
      return 3;
    case 8:
      return 7;
    case 16:
      return 15;
    default:
      return 15;
    }
  }
  return 0;
}

unsigned mfmaWawWindow(const MachineInstr &P, HazardClassMask,
                       const HazardContext &Ctx) {
  return mfmaWaitStates(P, MFMAHazardKind::WAW, HC::None, Ctx);
}
unsigned mfmaWarWindow(const MachineInstr &P, HazardClassMask,
                       const HazardContext &Ctx) {
  return mfmaWaitStates(P, MFMAHazardKind::WAR, HC::None, Ctx);
}
unsigned addrAntiHintWindow(const MachineInstr &, HazardClassMask,
                            const HazardContext &Ctx) {
  return Ctx.ST->getCLOpts().addr_anti_hint_window;
}
unsigned vaVdstLookbackWindow(const MachineInstr &, HazardClassMask,
                              const HazardContext &Ctx) {
  return Ctx.ST->getCLOpts().va_vdst_lookback_window;
}

constexpr unsigned NumWMMAHazardCategories = 7;
unsigned wmmaHazardCategory(const MachineInstr &Producer,
                            const HazardContext &Ctx) {
  const bool IsSWMMAC = SIInstrInfo::isSWMMAC(Producer);
  const bool LowestRate = Ctx.ST->hasGFX125xLowestRateWMMA();
  switch (Ctx.SchedModel->computeInstrLatency(&Producer)) {
  case 4:
    return 6;
  case 8:
    return IsSWMMAC ? 2 : 0;
  case 16:
    return LowestRate ? 4 : (IsSWMMAC ? 3 : 1);
  case 32:
    return 5;
  default:
    return NumWMMAHazardCategories;
  }
}

// WMMA/SWMMAC co-exec window.
unsigned wmmaCoexecWindow(const MachineInstr &Producer,
                          HazardClassMask ConsumerClass,
                          const HazardContext &Ctx) {
  const unsigned Category = wmmaHazardCategory(Producer, Ctx);
  if (Category >= NumWMMAHazardCategories)
    return 0;

  static constexpr unsigned WMMAWaitStates[] = {5, 9, 3, 5, 9, 17, 2};
  static constexpr unsigned VALUWaitStates[] = {4, 8, 2, 4, 8, 16, 1};
  return (ConsumerClass & HC::WMMA) ? WMMAWaitStates[Category]
                                    : VALUWaitStates[Category];
}

unsigned mfmaReaderRawWindow(const MachineInstr &Producer,
                             HazardClassMask ReaderClass,
                             const HazardContext &Ctx) {
  return mfmaWaitStates(Producer, MFMAHazardKind::RAW, ReaderClass, Ctx);
}

bool hasMFMAHazard(const HazardContext &Ctx) {
  return Ctx.ST->hasGFX90AInsts();
}

bool hasWMMACoexecHazard(const HazardContext &Ctx) {
  return Ctx.ST->hasWMMACoexecutionHazards();
}

bool hasTransCoexecHazard(const HazardContext &Ctx) {
  return Ctx.ST->hasTransCoexecutionHazard();
}

bool hasGFX1250Insts(const HazardContext &Ctx) {
  return Ctx.ST->hasGFX1250Insts();
}

bool ruleSelected(const HazardContext &Ctx, AntiHintRule Rule) {
  ArrayRef<AntiHintRule> Selection = Ctx.ST->getCLOpts().anti_hints_rules;
  // No -amdgpu-anti-hints-rules on the command line selects every rule.
  if (Selection.empty() || is_contained(Selection, AntiHintRule::All))
    return true;
  return is_contained(Selection, Rule);
}

bool isMFMAWAWRuleEnabled(const HazardContext &Ctx) {
  return hasMFMAHazard(Ctx) && ruleSelected(Ctx, AntiHintRule::MFMAWAW);
}

bool isMFMAWARRuleEnabled(const HazardContext &Ctx) {
  return hasMFMAHazard(Ctx) && ruleSelected(Ctx, AntiHintRule::MFMAWAR);
}

bool isWMMAWARABRuleEnabled(const HazardContext &Ctx) {
  return hasWMMACoexecHazard(Ctx) && ruleSelected(Ctx, AntiHintRule::WMMAWARAB);
}

bool isSWMMACWARIndexRuleEnabled(const HazardContext &Ctx) {
  return hasWMMACoexecHazard(Ctx) &&
         ruleSelected(Ctx, AntiHintRule::SWMMACWARIndex);
}

bool isWMMAWAWRuleEnabled(const HazardContext &Ctx) {
  return hasWMMACoexecHazard(Ctx) && ruleSelected(Ctx, AntiHintRule::WMMAWAW);
}

bool isTransWARRuleEnabled(const HazardContext &Ctx) {
  return hasTransCoexecHazard(Ctx) && ruleSelected(Ctx, AntiHintRule::TransWAR);
}

bool isAddrWARRuleEnabled(const HazardContext &Ctx) {
  return Ctx.ST->getCLOpts().anti_hints_for_addr && hasGFX1250Insts(Ctx) &&
         ruleSelected(Ctx, AntiHintRule::MemAddrWAR);
}

bool isScalarAddrWARRuleEnabled(const HazardContext &Ctx) {
  return Ctx.ST->getCLOpts().anti_hints_for_addr && hasGFX1250Insts(Ctx) &&
         ruleSelected(Ctx, AntiHintRule::ScalarAddrWAR);
}

bool isVAVdstWARRuleEnabled(const HazardContext &Ctx) {
  return Ctx.ST->getCLOpts().anti_hints_for_va_vdst && hasGFX1250Insts(Ctx) &&
         ruleSelected(Ctx, AntiHintRule::VAVdstWAR);
}

bool isXDLMFMA(const MachineInstr &MI, const HazardContext &Ctx) {
  return Ctx.TII->isXDL(MI);
}

bool isXDLWMMA(const MachineInstr &MI, const HazardContext &Ctx) {
  return Ctx.TII->isXDLWMMA(MI);
}

bool isXDLSWMMAC(const MachineInstr &MI, const HazardContext &Ctx) {
  return Ctx.TII->isXDLWMMA(MI) && SIInstrInfo::isSWMMAC(MI);
}

bool isDSorVMEMLoad(const MachineInstr &MI, const HazardContext &Ctx) {
  return MI.mayLoad() && (Ctx.TII->isDS(MI) || Ctx.TII->isVMEM(MI));
}

unsigned resolveWindow(const ConsumerTarget &CT, const MachineInstr &MI,
                       const HazardContext &Ctx) {
  if (CT.Window.Fn)
    return CT.Window.Fn(MI, CT.Side.Match.AnyOf, Ctx);
  return CT.Window.WindowLength;
}

// Builds one anti-hints rule in a constant expression.
class RuleBuilder {
  HazardAntiHintRule Rule;

public:
  constexpr RuleBuilder &producer(ClassMatch M, HazardOperand Op,
                                  InstPredicate Predicate = nullptr) {
    Rule.Producer = {M, Op, Predicate};
    return *this;
  }

  constexpr RuleBuilder &rawCredit(AdvanceForRawWindowFn AdvanceForRawWindow) {
    Rule.AdvanceForRawWindow = AdvanceForRawWindow;
    return *this;
  }

  constexpr RuleBuilder &
  consumer(ClassMatch M, HazardOperand Op, WindowSpec Window,
           HazardClassMask CountMask = 0,
           AntiHintDirection Direction = AntiHintDirection::OneDirectional,
           InstPredicate Predicate = nullptr) {
    Rule.addConsumer({{M, Op, Predicate}, Window, CountMask, Direction});
    return *this;
  }

  constexpr RuleBuilder &enabledIf(RulePredicate Predicate) {
    Rule.Predicate = Predicate;
    return *this;
  }

  constexpr RuleBuilder &regFile(HazardRegFile RegFile) {
    Rule.RegFile = RegFile;
    return *this;
  }

  constexpr RuleBuilder &lifetime(Lifetime Life) {
    Rule.Life = Life;
    return *this;
  }

  constexpr operator HazardAntiHintRule() const { return Rule; }
};

using HO = HazardOperand;

// MFMA relevent windows and consumers
constexpr WindowSpec MfmaWawWindow{0, mfmaWawWindow};
constexpr WindowSpec MfmaWarWindow{0, mfmaWarWindow};
constexpr ClassMatch MfmaConsumers = {HC::DS | HC::VALU | HC::VMEM | HC::TRANS |
                                      HC::EXP};

// WMMA relevent windows and consumers
constexpr WindowSpec WmmaCoexecWindow{0, wmmaCoexecWindow};
constexpr ClassMatch WmmaCoexecConsumers = {/*AnyOf=*/HC::VALU | HC::TRANS,
                                            /*AllOf=*/HC::None,
                                            /*NoneOf=*/HC::LDSDMA};
constexpr HazardClassMask CoexecCounters = HC::VALU | HC::TRANS | HC::WMMA;

// Here the anti-hints rules are inserted.
constexpr HazardAntiHintRule AntiHintsRules[] = {
    // MFMA WAW rules
    RuleBuilder()
        .enabledIf(isMFMAWAWRuleEnabled)
        .producer({HC::MFMA}, HO::Def)
        .rawCredit(mfmaReaderRawWindow)
        .consumer(MfmaConsumers, HO::Def, MfmaWawWindow, HC::None,
                  AntiHintDirection::OneDirectional),

    // MFMA WAR rules
    RuleBuilder()
        .enabledIf(isMFMAWARRuleEnabled)
        .producer({HC::MFMA}, HO::Src2, isXDLMFMA)
        .rawCredit(mfmaReaderRawWindow)
        .consumer(MfmaConsumers, HO::Def, MfmaWarWindow, HC::None,
                  AntiHintDirection::OneDirectional),

    // WMMA WAR.
    RuleBuilder()
        .enabledIf(isWMMAWARABRuleEnabled)
        .producer({HC::WMMA}, HO::Src0Src1, isXDLWMMA)
        .consumer(WmmaCoexecConsumers, HO::Def, WmmaCoexecWindow,
                  CoexecCounters, AntiHintDirection::OneDirectional)
        .consumer({HC::VMEM | HC::DS}, HO::Def, WmmaCoexecWindow,
                  CoexecCounters, AntiHintDirection::OneDirectional),

    // SWMMAC WAR.
    RuleBuilder()
        .enabledIf(isSWMMACWARIndexRuleEnabled)
        .producer({HC::WMMA}, HO::Src2, isXDLSWMMAC)
        .consumer(WmmaCoexecConsumers, HO::Def, WmmaCoexecWindow,
                  CoexecCounters, AntiHintDirection::OneDirectional),

    // WMMA WAW.
    RuleBuilder()
        .enabledIf(isWMMAWAWRuleEnabled)
        .producer({HC::WMMA}, HO::Def, isXDLWMMA)
        .consumer(WmmaCoexecConsumers, HO::Def, WmmaCoexecWindow,
                  CoexecCounters, AntiHintDirection::OneDirectional),

    // TRANS WAR.
    RuleBuilder()
        .enabledIf(isTransWARRuleEnabled)
        .producer({HC::TRANS}, HO::AnyUse)
        .consumer({HC::VALU | HC::WMMA}, HO::Def, {/*WindowLength=*/1},
                  CoexecCounters, AntiHintDirection::OneDirectional),

    // Address WAR.
    RuleBuilder()
        .enabledIf(isAddrWARRuleEnabled)
        .producer({HC::VMEM}, HO::AnyUse)
        .consumer({HC::WritesVGPR}, HO::Def, {0, addrAntiHintWindow}, HC::VMEM,
                  AntiHintDirection::Symmetric),

    // Scalar address WAR: the same hazard for the SGPR operands (descriptor,
    // base address, soffset) of SMEM and VMEM instructions.
    RuleBuilder()
        .enabledIf(isScalarAddrWARRuleEnabled)
        .regFile(HazardRegFile::SGPR)
        .producer({HC::VMEM | HC::SMEM}, HO::AnyUse)
        .consumer({HC::WritesSGPR}, HO::Def, {0, addrAntiHintWindow},
                  HC::VMEM | HC::SMEM, AntiHintDirection::Symmetric),

    // VA_VDST WAR.
    RuleBuilder()
        .enabledIf(isVAVdstWARRuleEnabled)
        .lifetime(Lifetime::RegisterCount)
        .producer({HC::RawVALU}, HO::AnyUse)
        .consumer({HC::Load}, HO::Def, {0, vaVdstLookbackWindow}, HC::None,
                  AntiHintDirection::Symmetric, isDSorVMEMLoad),
};

struct AntiHintWindow {
  SmallVector<Register, 4> Regs;
  const MachineInstr *Producer = nullptr;
  unsigned Len = 0;
  unsigned Elapsed = 0;
};

using ConsumerTracking = SmallVector<AntiHintWindow, 3>;
// One per consumer target of a rule.
using RuleTracking = SmallVector<ConsumerTracking, 3>;

class AntiHintEngine {
  const HazardContext &Ctx;
  ArrayRef<HazardAntiHintRule> Rules;

  SmallVector<bool, 8> RuleApplies;
  bool AnyEnabled = false;

public:
  AntiHintEngine(const HazardContext &Ctx)
      : Ctx(Ctx), Rules(AntiHintsRules), RuleApplies(Rules.size()) {
    for (unsigned R = 0; R < Rules.size(); ++R) {
      const HazardAntiHintRule &Rule = Rules[R];
      RuleApplies[R] = !Rule.Predicate || Rule.Predicate(Ctx);
      AnyEnabled |= RuleApplies[R];
    }
  }

  void run(MachineFunction &MF) {
    if (!AnyEnabled)
      return;

    SmallVector<RuleTracking, 8> Tracking(Rules.size());
    for (unsigned R = 0; R < Rules.size(); ++R)
      Tracking[R].resize(Rules[R].consumers().size());

    for (const MachineBasicBlock &MBB : MF) {
      for (RuleTracking &RT : Tracking) {
        for (ConsumerTracking &Track : RT)
          Track.clear();
      }
      for (const MachineInstr &MI : MBB) {
        if (MI.isMetaInstruction())
          continue;
        const HazardClassMask C = getInstHazardClass(MI, Ctx);
        // Wait states this instruction contributes to an open window.
        unsigned WaitStates = SIInstrInfo::getNumWaitStates(MI);
        addAntiHintsAndExpire(MI, C, WaitStates, Tracking);
        addWindows(MI, C, Tracking);
      }
    }
  }

private:
  // Check if the right class and predicate matches.
  bool sideMatches(const HazardSide &Side, const MachineInstr &MI,
                   HazardClassMask C) {
    return Side.Match.matches(C) &&
           (!Side.Predicate || Side.Predicate(MI, Ctx));
  }

  // Producer phase: open a window for each consumer target.
  void addWindows(const MachineInstr &MI, HazardClassMask C,
                  MutableArrayRef<RuleTracking> Tracking) {
    for (unsigned R = 0; R < Rules.size(); ++R) {
      const HazardAntiHintRule &Rule = Rules[R];
      if (!RuleApplies[R] || !sideMatches(Rule.Producer, MI, C))
        continue;

      SmallVector<Register, 4> Regs;
      // Collect the producer regs.
      collectOperandRegs(MI, Rule.Producer.Op, Rule.RegFile, Ctx, Regs);
      if (Regs.empty())
        continue;
      for (unsigned ConsumerIdx = 0, E = Rule.consumers().size();
           ConsumerIdx != E; ++ConsumerIdx)
        seedWindow(Rule, Rule.consumers()[ConsumerIdx], MI, Regs,
                   Tracking[R][ConsumerIdx]);
    }
  }

  void seedWindow(const HazardAntiHintRule &Rule, const ConsumerTarget &CT,
                  const MachineInstr &MI, ArrayRef<Register> Regs,
                  ConsumerTracking &Track) {
    unsigned Window = resolveWindow(CT, MI, Ctx);
    if (!Window)
      return;

    if (Rule.Life == Lifetime::RegisterCount) {
      // Window length caps the register count.
      if (Track.empty())
        Track.push_back({{}, &MI, Window, 0});
      SmallVectorImpl<Register> &Recent = Track.front().Regs;
      for (Register Reg : Regs) {
        if (llvm::is_contained(Recent, Reg))
          continue;
        Recent.push_back(Reg);
        if (Recent.size() > Window)
          Recent.erase(Recent.begin());
      }
      return;
    }

    Track.push_back({SmallVector<Register, 4>(Regs), &MI, Window, 0});
  }

  void advanceByRawWindow(const MachineInstr &MI, HazardClassMask C,
                          const HazardAntiHintRule &Rule,
                          const ConsumerTarget &CT, ConsumerTracking &Track) {

    if (!Rule.AdvanceForRawWindow || !CT.Side.Match.matches(C))
      return;
    for (AntiHintWindow &Window : Track) {
      // Determine if def generated by producer is read by the MI consumer.
      bool ReadsProducerDef = llvm::any_of(
          Window.Producer->all_defs(), [&](const MachineOperand &MO) {
            return MO.getReg().isVirtual() &&
                   MI.readsVirtualRegister(MO.getReg());
          });
      // Advance by RAW window from the producer if that is larger than current
      // Window.Elapsed.
      if (ReadsProducerDef) {
        Window.Elapsed = std::max(
            Window.Elapsed, Rule.AdvanceForRawWindow(*Window.Producer, C, Ctx));
      }
    }
  }

  // Consumer phase: add anti-hints, then charge and expire open windows.
  void addAntiHintsAndExpire(const MachineInstr &MI, HazardClassMask C,
                             unsigned WaitStates,
                             MutableArrayRef<RuleTracking> Tracking) {
    for (unsigned R = 0; R < Rules.size(); ++R) {
      const HazardAntiHintRule &Rule = Rules[R];
      if (!RuleApplies[R])
        continue;
      for (unsigned ConsumerIdx = 0, E = Rule.consumers().size();
           ConsumerIdx != E; ++ConsumerIdx) {
        const ConsumerTarget &CT = Rule.consumers()[ConsumerIdx];
        ConsumerTracking &Track = Tracking[R][ConsumerIdx];
        if (Track.empty())
          continue;

        // Before adding the anti-hints, see if advancing by RAW window will
        // help remove the window.
        const bool Counts = Rule.Life == Lifetime::WindowBudget;
        if (Counts) {
          advanceByRawWindow(MI, C, Rule, CT, Track);
          llvm::erase_if(Track, [](const AntiHintWindow &Window) {
            return Window.Elapsed >= Window.Len;
          });
        }

        // Add anti-hints if the consumer matches the instruction.
        if (sideMatches(CT.Side, MI, C))
          addAntiHints(Rule, CT, MI, Track);

        // This instruction's own wait states count toward the next one.
        if (Counts && (!CT.CounterMask || (C & CT.CounterMask))) {
          for (AntiHintWindow &Window : Track)
            Window.Elapsed += WaitStates;
        }
      }
    }
  }

  bool isCopyOf(Register Cand, Register HazardReg) const {
    const MachineInstr *Def = Ctx.MRI->getUniqueVRegDef(Cand);
    return Def && Def->isCopy() && Def->getOperand(1).getReg() == HazardReg;
  }

  void addAntiHints(const HazardAntiHintRule &Rule, const ConsumerTarget &CT,
                    const MachineInstr &MI, const ConsumerTracking &Track) {
    if (Track.empty())
      return;
    SmallVector<Register, 4> ConsumerRegs;
    // Collect the consumer regs.
    collectOperandRegs(MI, CT.Side.Op, Rule.RegFile, Ctx, ConsumerRegs);
    if (ConsumerRegs.empty())
      return;
    SlotIndex Slot = Ctx.LIS->getInstructionIndex(MI).getRegSlot();
    auto AntiHint = [&](Register ProducerReg) {
      if (!Ctx.LIS->hasInterval(ProducerReg))
        return;
      const LiveInterval &ProducerLI = Ctx.LIS->getInterval(ProducerReg);
      // Skip a live producer reg.
      if (ProducerLI.liveAt(Slot))
        return;
      for (Register ConsumerReg : ConsumerRegs) {
        if (ConsumerReg == ProducerReg || isCopyOf(ConsumerReg, ProducerReg))
          continue;

        Ctx.MRI->addRegAllocationAntiHints(ConsumerReg, ProducerReg);
        if (CT.Direction == AntiHintDirection::Symmetric)
          Ctx.MRI->addRegAllocationAntiHints(ProducerReg, ConsumerReg);
        LLVM_DEBUG(
            dbgs() << "anti-hint: keep " << printReg(ProducerReg, Ctx.TRI)
                   << (CT.Direction == AntiHintDirection::Symmetric ? " <-> "
                                                                    : " <- ")
                   << printReg(ConsumerReg, Ctx.TRI) << " (consumer "
                   << Ctx.TII->getName(MI.getOpcode()) << ")\n");
      }
    };
    for (const AntiHintWindow &Window : Track) {
      for (Register ProducerReg : Window.Regs)
        AntiHint(ProducerReg);
    }
  }
};

} // namespace

void AMDGPU::applyAntiHintRules(MachineFunction &MF, const HazardContext &Ctx) {
  AntiHintEngine(Ctx).run(MF);
}
