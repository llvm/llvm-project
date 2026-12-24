//===- RemoveRedundantDebugValues.cpp - Remove Redundant Debug Value MIs --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/RemoveRedundantDebugValues.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Function.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include <optional>

/// \file RemoveRedundantDebugValues.cpp
///
/// The RemoveRedundantDebugValues pass removes redundant DBG_VALUEs that
/// appear in MIR after the register allocator.

#define DEBUG_TYPE "removeredundantdebugvalues"

using namespace llvm;

STATISTIC(NumRemovedBackward, "Number of DBG_VALUEs removed (backward scan)");
STATISTIC(NumRemovedForward, "Number of DBG_VALUEs removed (forward scan)");

namespace {

/// Tracks active variable register locations during the forward scan of a
/// MachineBasicBlock using an MCRegUnit inverted index, so instruction clobber
/// checks scale with the number of modified operands rather than the number of
/// currently tracked debug variables.
class ForwardScanTracker {
  struct VarLocation {
    Register Reg;
    unsigned IndexInList;
    const DIExpression *Expr;

    VarLocation(Register Reg, const DIExpression *Expr, unsigned IndexInList)
        : Reg(Reg), IndexInList(IndexInList), Expr(Expr) {}
  };

  using VariableMapType = DenseMap<DebugVariable, VarLocation>;

  const TargetRegisterInfo *TRI = nullptr;
  VariableMapType VariableMap;
  // Physical register -> debug variables currently located in that register.
  SmallDenseMap<MCRegister, SmallVector<DebugVariable, 2>, 16> PhysRegToVars;
  // Active MCRegUnit -> tracked physical registers covering that unit.
  SmallDenseMap<MCRegUnit, SmallVector<MCRegister, 2>, 16> UnitToPhysRegs;
  // Non-physical valid Registers (e.g., virtual registers in pre-RA MIR).
  DenseMap<Register, SmallVector<DebugVariable, 2>> NonPhysRegToVars;
  // Tracked DBG_VALUE $noreg entries (never clobbered by physregs/RegMasks).
  SmallVector<DebugVariable, 4> UndefVars;
  // Fast bitset membership test guarding UnitToPhysRegs lookups.
  BitVector ActiveUnits;
  // Most recent RegMask verified to clobber no key currently in PhysRegToVars.
  const uint32_t *CleanRegMask = nullptr;

  unsigned addToLocationIndex(const DebugVariable &Var, Register Reg) {
    if (!Reg.isValid()) {
      UndefVars.push_back(Var);
      return UndefVars.size() - 1;
    }
    if (!Reg.isPhysical()) {
      auto &Vars = NonPhysRegToVars[Reg];
      Vars.push_back(Var);
      return Vars.size() - 1;
    }

    MCRegister MCReg = Reg.asMCReg();
    auto [PIt, Inserted] = PhysRegToVars.try_emplace(MCReg);
    if (Inserted) {
      CleanRegMask = nullptr;
      if (TRI) {
        for (MCRegUnit Unit : TRI->regunits(MCReg)) {
          UnitToPhysRegs[Unit].push_back(MCReg);
          ActiveUnits.set(static_cast<unsigned>(Unit));
        }
      }
    }
    PIt->second.push_back(Var);
    return PIt->second.size() - 1;
  }

  void removePhysRegFromUnits(MCRegister MCReg) {
    if (!TRI)
      return;
    for (MCRegUnit Unit : TRI->regunits(MCReg)) {
      auto UIt = UnitToPhysRegs.find(Unit);
      assert(UIt != UnitToPhysRegs.end() && "Tracked physreg missing unit");
      auto &RegList = UIt->second;
      auto *RIt = llvm::find(RegList, MCReg);
      assert(RIt != RegList.end() && "Physreg missing from UnitToPhysRegs");
      *RIt = RegList.back();
      RegList.pop_back();
      if (RegList.empty()) {
        UnitToPhysRegs.erase(UIt);
        ActiveUnits.reset(static_cast<unsigned>(Unit));
      }
    }
  }

  void swapAndPopFromList(SmallVectorImpl<DebugVariable> &Vars, unsigned Idx) {
    assert(Idx < Vars.size());
    if (Idx + 1 < Vars.size()) {
      DebugVariable MovedVar = Vars.back();
      Vars[Idx] = MovedVar;
      auto MovedIt = VariableMap.find(MovedVar);
      assert(MovedIt != VariableMap.end());
      MovedIt->second.IndexInList = Idx;
    }
    Vars.pop_back();
  }

  void removeFromLocationIndex(Register Reg, unsigned Idx) {
    if (!Reg.isValid()) {
      swapAndPopFromList(UndefVars, Idx);
      return;
    }
    if (!Reg.isPhysical()) {
      auto NIt = NonPhysRegToVars.find(Reg);
      assert(NIt != NonPhysRegToVars.end());
      swapAndPopFromList(NIt->second, Idx);
      if (NIt->second.empty())
        NonPhysRegToVars.erase(NIt);
      return;
    }
    MCRegister MCReg = Reg.asMCReg();
    auto PIt = PhysRegToVars.find(MCReg);
    assert(PIt != PhysRegToVars.end());
    swapAndPopFromList(PIt->second, Idx);
    if (PIt->second.empty()) {
      PhysRegToVars.erase(PIt);
      removePhysRegFromUnits(MCReg);
    }
  }

  void clearPhysReg(MCRegister MCReg) {
    auto PIt = PhysRegToVars.find(MCReg);
    if (PIt == PhysRegToVars.end())
      return;
    for (const DebugVariable &Var : PIt->second)
      VariableMap.erase(Var);
    PhysRegToVars.erase(PIt);
    removePhysRegFromUnits(MCReg);
  }

  void clearUndefVars() {
    for (const DebugVariable &Var : UndefVars)
      VariableMap.erase(Var);
    UndefVars.clear();
  }

  void clearNonPhysReg(Register Reg) {
    auto NIt = NonPhysRegToVars.find(Reg);
    if (NIt == NonPhysRegToVars.end())
      return;
    for (const DebugVariable &Var : NIt->second)
      VariableMap.erase(Var);
    NonPhysRegToVars.erase(NIt);
  }

public:
  explicit ForwardScanTracker(const TargetRegisterInfo *TRI) : TRI(TRI) {
    if (TRI)
      ActiveUnits.resize(TRI->getNumRegUnits());
  }

  VariableMapType::iterator find(const DebugVariable &Var) {
    return VariableMap.find(Var);
  }

  VariableMapType::iterator end() { return VariableMap.end(); }

  void erase(VariableMapType::iterator VMI) {
    Register OldReg = VMI->second.Reg;
    unsigned OldIdx = VMI->second.IndexInList;
    VariableMap.erase(VMI);
    removeFromLocationIndex(OldReg, OldIdx);
  }

  void track(const DebugVariable &Var, VariableMapType::iterator VMI,
             Register NewReg, const DIExpression *NewExpr) {
    if (VMI == VariableMap.end()) {
      auto [It, Inserted] = VariableMap.try_emplace(Var, NewReg, NewExpr, 0u);
      assert(Inserted);
      (void)Inserted;
      It->second.IndexInList = addToLocationIndex(Var, NewReg);
      return;
    }
    if (VMI->second.Reg != NewReg) {
      Register OldReg = VMI->second.Reg;
      unsigned OldIdx = VMI->second.IndexInList;
      VMI->second.Reg = NewReg;
      // removeFromLocationIndex only looks up MovedVar in VariableMap (never
      // inserts/erases/rehashes), so VMI remains valid across this update.
      removeFromLocationIndex(OldReg, OldIdx);
      VMI->second.IndexInList = addToLocationIndex(Var, NewReg);
    }
    VMI->second.Expr = NewExpr;
  }

  void clobberByInstruction(const MachineInstr &MI) {
    if (VariableMap.empty())
      return;

    SmallVector<MCRegister, 4> ClobberedPhysRegs;
    for (const MachineOperand &MO : MI.operands()) {
      if (MO.isRegMask()) {
        if (PhysRegToVars.empty())
          continue;
        const uint32_t *Mask = MO.getRegMask();
        if (Mask == CleanRegMask)
          continue;
        // Check active MCRegisters directly rather than clobbered MCRegUnits:
        // a RegMask may preserve a subregister (e.g. $xmm6) while clobbering
        // a superregister ($ymm6) that shares the same MCRegUnit.
        ClobberedPhysRegs.clear();
        for (const auto &Entry : PhysRegToVars) {
          if (MO.clobbersPhysReg(Entry.first))
            ClobberedPhysRegs.push_back(Entry.first);
        }
        for (MCRegister Reg : ClobberedPhysRegs)
          clearPhysReg(Reg);
        if (!PhysRegToVars.empty())
          CleanRegMask = Mask;
        if (VariableMap.empty())
          return;
        continue;
      }

      if (!MO.isReg() || !MO.isDef())
        continue;

      Register MOReg = MO.getReg();
      if (!MOReg.isValid()) {
        if (!UndefVars.empty()) {
          clearUndefVars();
          if (VariableMap.empty())
            return;
        }
        continue;
      }

      if (!MOReg.isPhysical()) {
        if (!NonPhysRegToVars.empty()) {
          clearNonPhysReg(MOReg);
          if (VariableMap.empty())
            return;
        }
        continue;
      }

      if (PhysRegToVars.empty())
        continue;

      MCRegister DefMCReg = MOReg.asMCReg();
      if (!TRI) {
        clearPhysReg(DefMCReg);
        if (VariableMap.empty())
          return;
        continue;
      }

      ClobberedPhysRegs.clear();
      for (MCRegUnit Unit : TRI->regunits(DefMCReg)) {
        if (!ActiveUnits.test(static_cast<unsigned>(Unit)))
          continue;
        auto UIt = UnitToPhysRegs.find(Unit);
        assert(UIt != UnitToPhysRegs.end());
        for (MCRegister Candidate : UIt->second) {
          if (!llvm::is_contained(ClobberedPhysRegs, Candidate))
            ClobberedPhysRegs.push_back(Candidate);
        }
      }
      for (MCRegister Reg : ClobberedPhysRegs)
        clearPhysReg(Reg);
      if (VariableMap.empty())
        return;
    }
  }

  void clear() {
    if (!UnitToPhysRegs.empty()) {
      if (UnitToPhysRegs.size() * 8 < ActiveUnits.size()) {
        for (const auto &Entry : UnitToPhysRegs)
          ActiveUnits.reset(static_cast<unsigned>(Entry.first));
      } else {
        ActiveUnits.reset();
      }
      UnitToPhysRegs.clear();
    }
    assert(ActiveUnits.none());
    PhysRegToVars.clear();
    NonPhysRegToVars.clear();
    UndefVars.clear();
    VariableMap.clear();
    CleanRegMask = nullptr;
  }
};

struct RemoveRedundantDebugValuesImpl {
  bool reduceDbgValues(MachineFunction &MF);
};

class RemoveRedundantDebugValuesLegacy : public MachineFunctionPass {
public:
  static char ID;

  RemoveRedundantDebugValuesLegacy();
  /// Remove redundant debug value MIs for the given machine function.
  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // namespace

//===----------------------------------------------------------------------===//
//            Implementation
//===----------------------------------------------------------------------===//

char RemoveRedundantDebugValuesLegacy::ID = 0;

char &llvm::RemoveRedundantDebugValuesID = RemoveRedundantDebugValuesLegacy::ID;

INITIALIZE_PASS(RemoveRedundantDebugValuesLegacy, DEBUG_TYPE,
                "Remove Redundant DEBUG_VALUE analysis", false, false)

/// Default construct and initialize the pass.
RemoveRedundantDebugValuesLegacy::RemoveRedundantDebugValuesLegacy()
    : MachineFunctionPass(ID) {}

// This analysis aims to remove redundant DBG_VALUEs by going forward
// in the basic block by considering the first DBG_VALUE as a valid
// until its first (location) operand is not clobbered/modified.
// For example:
//   (1) DBG_VALUE $edi, !"var1", ...
//   (2) <block of code that does affect $edi>
//   (3) DBG_VALUE $edi, !"var1", ...
//   ...
// in this case, we can remove (3).
// TODO: Support DBG_VALUE_LIST and other debug instructions.
static bool reduceDbgValsForwardScan(MachineBasicBlock &MBB,
                                     ForwardScanTracker &Tracker,
                                     unsigned NumRemainingDbgVals) {
  LLVM_DEBUG(dbgs() << "\n == Forward Scan == \n");

  SmallVector<MachineInstr *, 8> DbgValsToBeRemoved;

  for (auto &MI : MBB) {
    if (MI.isDebugValue()) {
      DebugVariable Var(MI.getDebugVariable(), std::nullopt,
                        MI.getDebugLoc()->getInlinedAt());
      auto VMI = Tracker.find(Var);
      // Just stop tracking this variable, until we cover DBG_VALUE_LIST.
      // 1  DBG_VALUE $rax, "x", DIExpression()
      // ...
      // 2  DBG_VALUE_LIST "x", DIExpression(...), $rax, $rbx
      // ...
      // 3  DBG_VALUE $rax, "x", DIExpression()
      if (MI.isDebugValueList() && VMI != Tracker.end()) {
        Tracker.erase(VMI);
        if (--NumRemainingDbgVals == 0)
          break;
        continue;
      }

      MachineOperand &Loc = MI.getDebugOperand(0);
      if (!Loc.isReg()) {
        // If it's not a register, just stop tracking such variable.
        if (VMI != Tracker.end())
          Tracker.erase(VMI);
        if (--NumRemainingDbgVals == 0)
          break;
        continue;
      }

      // We have found a new value for a variable.
      if (VMI == Tracker.end() || VMI->second.Reg != Loc.getReg() ||
          VMI->second.Expr != MI.getDebugExpression()) {
        Tracker.track(Var, VMI, Loc.getReg(), MI.getDebugExpression());
        if (--NumRemainingDbgVals == 0)
          break;
        continue;
      }

      // Found an identical DBG_VALUE, so it can be considered
      // for later removal.
      DbgValsToBeRemoved.push_back(&MI);
      if (--NumRemainingDbgVals == 0)
        break;
      continue;
    }

    if (MI.isMetaInstruction())
      continue;

    // Stop tracking any location that is clobbered by this instruction.
    Tracker.clobberByInstruction(MI);
  }

  Tracker.clear();

  for (auto &Instr : DbgValsToBeRemoved) {
    LLVM_DEBUG(dbgs() << "removing "; Instr->dump());
    Instr->eraseFromParent();
    ++NumRemovedForward;
  }

  return !DbgValsToBeRemoved.empty();
}

// This analysis aims to remove redundant DBG_VALUEs by going backward
// in the basic block and removing all but the last DBG_VALUE for any
// given variable in a set of consecutive DBG_VALUE instructions.
// For example:
//   (1) DBG_VALUE $edi, !"var1", ...
//   (2) DBG_VALUE $esi, !"var2", ...
//   (3) DBG_VALUE $edi, !"var1", ...
//   ...
// in this case, we can remove (1).
static bool reduceDbgValsBackwardScan(MachineBasicBlock &MBB,
                                      unsigned &NumRemainingDbgVals) {
  LLVM_DEBUG(dbgs() << "\n == Backward Scan == \n");
  SmallVector<MachineInstr *, 8> DbgValsToBeRemoved;
  SmallDenseSet<DebugVariable> VariableSet;
  unsigned NumSeenDbgVals = 0;

  for (MachineInstr &MI : llvm::reverse(MBB)) {
    if (MI.isDebugValue()) {
      ++NumSeenDbgVals;
      DebugVariable Var(MI.getDebugVariable(), MI.getDebugExpression(),
                        MI.getDebugLoc()->getInlinedAt());
      auto R = VariableSet.insert(Var);
      // If it is a DBG_VALUE describing a constant as:
      //   DBG_VALUE 0, ...
      // we just don't consider such instructions as candidates
      // for redundant removal.
      if (MI.isNonListDebugValue()) {
        MachineOperand &Loc = MI.getDebugOperand(0);
        if (!Loc.isReg()) {
          // If we have already encountered this variable, just stop
          // tracking it.
          if (!R.second)
            VariableSet.erase(Var);
          continue;
        }
      }

      // We have already encountered the value for this variable,
      // so this one can be deleted.
      if (!R.second)
        DbgValsToBeRemoved.push_back(&MI);
      continue;
    }

    // If we encountered a non-DBG_VALUE, try to find the next
    // sequence with consecutive DBG_VALUE instructions.
    if (!VariableSet.empty())
      VariableSet.clear();
  }

  for (auto &Instr : DbgValsToBeRemoved) {
    LLVM_DEBUG(dbgs() << "removing "; Instr->dump());
    Instr->eraseFromParent();
    ++NumRemovedBackward;
  }

  NumRemainingDbgVals = NumSeenDbgVals - DbgValsToBeRemoved.size();
  return !DbgValsToBeRemoved.empty();
}

bool RemoveRedundantDebugValuesImpl::reduceDbgValues(MachineFunction &MF) {
  LLVM_DEBUG(dbgs() << "\nDebug Value Reduction\n");

  bool Changed = false;
  std::optional<ForwardScanTracker> Tracker;

  for (auto &MBB : MF) {
    unsigned NumRemainingDbgVals = 0;
    Changed |= reduceDbgValsBackwardScan(MBB, NumRemainingDbgVals);
    if (NumRemainingDbgVals < 2)
      continue;
    if (!Tracker)
      Tracker.emplace(MF.getSubtarget().getRegisterInfo());
    Changed |= reduceDbgValsForwardScan(MBB, *Tracker, NumRemainingDbgVals);
  }

  return Changed;
}

bool RemoveRedundantDebugValuesLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  // Skip functions without debugging information or functions from NoDebug
  // compilation units.
  if (!MF.getFunction().getSubprogram() ||
      (MF.getFunction().getSubprogram()->getUnit()->getEmissionKind() ==
       DICompileUnit::NoDebug))
    return false;

  return RemoveRedundantDebugValuesImpl().reduceDbgValues(MF);
}

PreservedAnalyses
RemoveRedundantDebugValuesPass::run(MachineFunction &MF,
                                    MachineFunctionAnalysisManager &MFAM) {
  // Skip functions without debugging information or functions from NoDebug
  // compilation units.
  if (!MF.getFunction().getSubprogram() ||
      (MF.getFunction().getSubprogram()->getUnit()->getEmissionKind() ==
       DICompileUnit::NoDebug))
    return PreservedAnalyses::all();

  if (!RemoveRedundantDebugValuesImpl().reduceDbgValues(MF))
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
