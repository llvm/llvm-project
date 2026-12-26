//===- MachineCSE.cpp - Machine Common Subexpression Elimination Pass -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass performs global common subexpression elimination on machine
// instructions using a scoped hash table based value numbering scheme. It
// must be run while the machine function is still in SSA form.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/MachineCSE.h"
#include "CodeGenOptions.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/MC/MCRegister.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/Pass.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/RecyclingAllocator.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <iterator>
#include <utility>

using namespace llvm;

#define DEBUG_TYPE "machine-cse"

STATISTIC(NumCoalesces, "Number of copies coalesced");
STATISTIC(NumCSEs,      "Number of common subexpression eliminated");
STATISTIC(NumPREs,      "Number of partial redundant expression"
                        " transformed to fully redundant");
STATISTIC(NumPhysCSEs,
          "Number of physreg referencing common subexpr eliminated");
STATISTIC(NumCrossBBCSEs,
          "Number of cross-MBB physreg referencing CS eliminated");
STATISTIC(NumCommutes,  "Number of copies coalesced after commuting");

namespace {

class MachineCSEImpl {
  const CodeGenOptions &Opts;
  const TargetInstrInfo *TII = nullptr;
  const TargetRegisterInfo *TRI = nullptr;
  MachineDominatorTree *DT = nullptr;
  MachineRegisterInfo *MRI = nullptr;
  MachineBlockFrequencyInfo *MBFI = nullptr;

public:
  MachineCSEImpl(const CodeGenOptions &Opts, MachineDominatorTree *DT,
                 MachineBlockFrequencyInfo *MBFI)
      : Opts(Opts), DT(DT), MBFI(MBFI) {}
  bool run(MachineFunction &MF);

private:
  using AllocatorTy =
      RecyclingAllocator<BumpPtrAllocator,
                         ScopedHashTableVal<MachineInstr *, unsigned>>;
  using ScopedHTType =
      ScopedHashTable<MachineInstr *, unsigned, MachineInstrExpressionTrait,
                      AllocatorTy>;
  using ScopeType = ScopedHTType::ScopeTy;
  using PhysDefVector = SmallVector<std::pair<unsigned, Register>, 2>;

  unsigned LookAheadLimit = 0;
  DenseMap<MachineBasicBlock *, ScopeType *> ScopeMap;
  DenseMap<MachineInstr *, MachineBasicBlock *, MachineInstrExpressionTrait>
      PREMap;
  ScopedHTType VNT;
  SmallVector<MachineInstr *, 64> Exps;
  unsigned CurrVN = 0;

  bool PerformTrivialCopyPropagation(MachineInstr *MI, MachineBasicBlock *MBB);
  bool isPhysDefTriviallyDead(MCRegister Reg,
                              MachineBasicBlock::const_iterator I,
                              MachineBasicBlock::const_iterator E) const;
  bool hasLivePhysRegDefUses(const MachineInstr *MI,
                             const MachineBasicBlock *MBB,
                             SmallSet<MCRegister, 8> &PhysRefs,
                             PhysDefVector &PhysDefs, bool &PhysUseDef) const;
  bool PhysRegDefsReach(MachineInstr *CSMI, MachineInstr *MI,
                        const SmallSet<MCRegister, 8> &PhysRefs,
                        const PhysDefVector &PhysDefs, bool &NonLocal) const;
  bool isCSECandidate(MachineInstr *MI);
  bool isProfitableToCSE(Register CSReg, Register Reg, MachineBasicBlock *CSBB,
                         MachineInstr *MI);
  void EnterScope(MachineBasicBlock *MBB);
  void ExitScope(MachineBasicBlock *MBB);
  bool ProcessBlockCSE(MachineBasicBlock *MBB);
  void ExitScopeIfDone(MachineDomTreeNode *Node,
                       DenseMap<MachineDomTreeNode *, unsigned> &OpenChildren);
  bool PerformCSE(MachineDomTreeNode *Node);

  bool isPRECandidate(MachineInstr *MI, SmallSet<MCRegister, 8> &PhysRefs);
  bool ProcessBlockPRE(MachineDominatorTree *MDT, MachineBasicBlock *MBB);
  bool PerformSimplePRE(MachineDominatorTree *DT);
  bool PerformTreePRE(MachineDominatorTree *DT);
  /// Heuristics to see if it's profitable to move common computations of MBB
  /// and MBB1 to CandidateBB.
  bool isProfitableToHoistInto(MachineBasicBlock *CandidateBB,
                               MachineBasicBlock *MBB, MachineBasicBlock *MBB1);
  void releaseMemory();
};

class MachineCSELegacy : public MachineFunctionPass {
public:
  static char ID; // Pass identification

  MachineCSELegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
    AU.addRequired<MachineDominatorTreeWrapperPass>();
    AU.addRequired<MachineBlockFrequencyInfoWrapperPass>();
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setIsSSA();
  }
};
} // end anonymous namespace

char MachineCSELegacy::ID = 0;

char &llvm::MachineCSELegacyID = MachineCSELegacy::ID;

INITIALIZE_PASS_BEGIN(MachineCSELegacy, DEBUG_TYPE,
                      "Machine Common Subexpression Elimination", false, false)
INITIALIZE_PASS_DEPENDENCY(MachineDominatorTreeWrapperPass)
INITIALIZE_PASS_END(MachineCSELegacy, DEBUG_TYPE,
                    "Machine Common Subexpression Elimination", false, false)

/// The source register of a COPY machine instruction can be propagated to all
/// its users, and this propagation could increase the probability of finding
/// common subexpressions. If the COPY has only one user, the COPY itself can
/// be removed.
bool MachineCSEImpl::PerformTrivialCopyPropagation(MachineInstr *MI,
                                                   MachineBasicBlock *MBB) {
  bool Changed = false;
  for (MachineOperand &MO : MI->all_uses()) {
    Register Reg = MO.getReg();
    if (!Reg.isVirtual())
      continue;
    bool OnlyOneUse = MRI->hasOneNonDBGUse(Reg);
    MachineInstr *DefMI = MRI->getVRegDef(Reg);
    if (!DefMI || !DefMI->isCopy())
      continue;
    Register SrcReg = DefMI->getOperand(1).getReg();
    if (!SrcReg.isVirtual())
      continue;
    // FIXME: We should trivially coalesce subregister copies to expose CSE
    // opportunities on instructions with truncated operands (see
    // cse-add-with-overflow.ll). This can be done here as follows:
    // if (SrcSubReg)
    //  RC = TRI->getMatchingSuperRegClass(MRI->getRegClass(SrcReg), RC,
    //                                     SrcSubReg);
    // MO.substVirtReg(SrcReg, SrcSubReg, *TRI);
    //
    // The 2-addr pass has been updated to handle coalesced subregs. However,
    // some machine-specific code still can't handle it.
    // To handle it properly we also need a way find a constrained subregister
    // class given a super-reg class and subreg index.
    if (DefMI->getOperand(1).getSubReg())
      continue;
    if (!MRI->constrainRegAttrs(SrcReg, Reg))
      continue;
    LLVM_DEBUG(dbgs() << "Coalescing: " << *DefMI);
    LLVM_DEBUG(dbgs() << "***     to: " << *MI);

    // Propagate SrcReg of copies to MI.
    MO.setReg(SrcReg);
    // Coalesce single use copies.
    if (OnlyOneUse) {
      // If (and only if) we've eliminated all uses of the copy, also
      // copy-propagate to any debug-users of MI, or they'll be left using
      // an undefined value.
      DefMI->changeDebugValuesDefReg(SrcReg);

      DefMI->eraseFromParent();
      ++NumCoalesces;
    }
    Changed = true;
  }

  return Changed;
}

bool MachineCSEImpl::isPhysDefTriviallyDead(
    MCRegister Reg, MachineBasicBlock::const_iterator I,
    MachineBasicBlock::const_iterator E) const {
  unsigned LookAheadLeft = LookAheadLimit;
  while (LookAheadLeft) {
    // Skip over dbg_value's.
    I = skipDebugInstructionsForward(I, E);

    if (I == E)
      // Reached end of block, we don't know if register is dead or not.
      return false;

    bool SeenDef = false;
    for (const MachineOperand &MO : I->operands()) {
      if (MO.isRegMask() && MO.clobbersPhysReg(Reg))
        SeenDef = true;
      if (!MO.isReg() || !MO.getReg())
        continue;
      if (!TRI->regsOverlap(MO.getReg(), Reg))
        continue;
      if (MO.isUse())
        // Found a use!
        return false;
      SeenDef = true;
    }
    if (SeenDef)
      // See a def of Reg (or an alias) before encountering any use, it's
      // trivially dead.
      return true;

    --LookAheadLeft;
    ++I;
  }
  return false;
}

static bool isCallerPreservedOrConstPhysReg(MCRegister Reg,
                                            const MachineInstr &MI,
                                            unsigned OpIdx,
                                            const MachineFunction &MF,
                                            const TargetRegisterInfo &TRI,
                                            const TargetInstrInfo &TII) {
  // MachineRegisterInfo::isConstantPhysReg directly called by
  // MachineRegisterInfo::isCallerPreservedOrConstPhysReg expects the
  // reserved registers to be frozen. That doesn't cause a problem  post-ISel as
  // most (if not all) targets freeze reserved registers right after ISel.
  //
  // It does cause issues mid-GlobalISel, however, hence the additional
  // reservedRegsFrozen check.
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  return TRI.isCallerPreservedPhysReg(Reg, MF) ||
         TII.isIgnorableUse(MI, OpIdx) ||
         (MRI.reservedRegsFrozen() && MRI.isConstantPhysReg(Reg));
}

// Unlike CSE, PRE hoists across multiple paths without full physreg liveness
// tracking, so only truly constant physical registers are safe to ignore.
static bool isConstPhysRegUse(MCRegister Reg, const MachineRegisterInfo &MRI) {
  return MRI.reservedRegsFrozen() && MRI.isConstantPhysReg(Reg);
}

/// hasLivePhysRegDefUses - Return true if the specified instruction read/write
/// physical registers (except for dead defs of physical registers). It also
/// returns the physical register def by reference if it's the only one and the
/// instruction does not uses a physical register.
bool MachineCSEImpl::hasLivePhysRegDefUses(const MachineInstr *MI,
                                           const MachineBasicBlock *MBB,
                                           SmallSet<MCRegister, 8> &PhysRefs,
                                           PhysDefVector &PhysDefs,
                                           bool &PhysUseDef) const {
  // First, add all uses to PhysRefs.
  for (const MachineOperand &MO : MI->all_uses()) {
    Register Reg = MO.getReg();
    if (!Reg)
      continue;
    if (Reg.isVirtual())
      continue;
    // Reading either caller preserved or constant physregs is ok.
    if (!isCallerPreservedOrConstPhysReg(Reg.asMCReg(), *MI,
                                         MI->getOperandNo(&MO), *MI->getMF(),
                                         *TRI, *TII))
      for (MCRegAliasIterator AI(Reg, TRI, true); AI.isValid(); ++AI)
        PhysRefs.insert(*AI);
  }

  // Next, collect all defs into PhysDefs.  If any is already in PhysRefs
  // (which currently contains only uses), set the PhysUseDef flag.
  PhysUseDef = false;
  MachineBasicBlock::const_iterator I = MI; I = std::next(I);
  for (const auto &MOP : llvm::enumerate(MI->operands())) {
    const MachineOperand &MO = MOP.value();
    if (!MO.isReg() || !MO.isDef())
      continue;
    Register Reg = MO.getReg();
    if (!Reg)
      continue;
    if (Reg.isVirtual())
      continue;
    // Check against PhysRefs even if the def is "dead".
    if (PhysRefs.count(Reg.asMCReg()))
      PhysUseDef = true;
    // If the def is dead, it's ok. But the def may not marked "dead". That's
    // common since this pass is run before livevariables. We can scan
    // forward a few instructions and check if it is obviously dead.
    if (!MO.isDead() && !isPhysDefTriviallyDead(Reg.asMCReg(), I, MBB->end()))
      PhysDefs.emplace_back(MOP.index(), Reg);
  }

  // Finally, add all defs to PhysRefs as well.
  for (const auto &Def : PhysDefs)
    for (MCRegAliasIterator AI(Def.second, TRI, true); AI.isValid(); ++AI)
      PhysRefs.insert(*AI);

  return !PhysRefs.empty();
}

bool MachineCSEImpl::PhysRegDefsReach(MachineInstr *CSMI, MachineInstr *MI,
                                      const SmallSet<MCRegister, 8> &PhysRefs,
                                      const PhysDefVector &PhysDefs,
                                      bool &NonLocal) const {
  // For now conservatively returns false if the common subexpression is
  // not in the same basic block as the given instruction. The only exception
  // is if the common subexpression is in the sole predecessor block.
  const MachineBasicBlock *MBB = MI->getParent();
  const MachineBasicBlock *CSMBB = CSMI->getParent();

  bool CrossMBB = false;
  if (CSMBB != MBB) {
    if (MBB->pred_size() != 1 || *MBB->pred_begin() != CSMBB)
      return false;

    for (const auto &PhysDef : PhysDefs) {
      if (MRI->isAllocatable(PhysDef.second) || MRI->isReserved(PhysDef.second))
        // Avoid extending live range of physical registers if they are
        //allocatable or reserved.
        return false;
    }
    CrossMBB = true;
  }
  MachineBasicBlock::const_iterator I = CSMI; I = std::next(I);
  MachineBasicBlock::const_iterator E = MI;
  MachineBasicBlock::const_iterator EE = CSMBB->end();
  unsigned LookAheadLeft = LookAheadLimit;
  while (LookAheadLeft) {
    // Skip over dbg_value's.
    while (I != E && I != EE && I->isDebugInstr())
      ++I;

    if (I == EE) {
      assert(CrossMBB && "Reaching end-of-MBB without finding MI?");
      (void)CrossMBB;
      CrossMBB = false;
      NonLocal = true;
      I = MBB->begin();
      EE = MBB->end();
      continue;
    }

    if (I == E)
      return true;

    for (const MachineOperand &MO : I->operands()) {
      // RegMasks go on instructions like calls that clobber lots of physregs.
      // Don't attempt to CSE across such an instruction.
      if (MO.isRegMask())
        return false;
      if (!MO.isReg() || !MO.isDef())
        continue;
      Register MOReg = MO.getReg();
      if (MOReg.isVirtual())
        continue;
      if (PhysRefs.count(MOReg.asMCReg()))
        return false;
    }

    --LookAheadLeft;
    ++I;
  }

  return false;
}

bool MachineCSEImpl::isCSECandidate(MachineInstr *MI) {
  if (MI->isPosition() || MI->isPHI() || MI->isImplicitDef() || MI->isKill() ||
      MI->isInlineAsm() || MI->isDebugInstr() || MI->isJumpTableDebugInfo() ||
      MI->isFakeUse())
    return false;

  // Ignore copies.
  if (MI->isCopyLike())
    return false;

  // Ignore stuff that we obviously can't move.
  if (MI->mayStore() || MI->isCall() || MI->isTerminator() ||
      MI->mayRaiseFPException() || MI->hasUnmodeledSideEffects())
    return false;

  if (MI->mayLoad()) {
    // Okay, this instruction does a load. As a refinement, we allow the target
    // to decide whether the loaded value is actually a constant. If so, we can
    // actually use it as a load.
    if (!MI->isDereferenceableInvariantLoad())
      // FIXME: we should be able to hoist loads with no other side effects if
      // there are no other instructions which can change memory in this loop.
      // This is a trivial form of alias analysis.
      return false;
  }

  // Ignore stack guard loads, otherwise the register that holds CSEed value may
  // be spilled and get loaded back with corrupted data.
  if (MI->getOpcode() == TargetOpcode::LOAD_STACK_GUARD)
    return false;

  return true;
}

/// isProfitableToCSE - Return true if it's profitable to eliminate MI with a
/// common expression that defines Reg. CSBB is basic block where CSReg is
/// defined.
bool MachineCSEImpl::isProfitableToCSE(Register CSReg, Register Reg,
                                       MachineBasicBlock *CSBB,
                                       MachineInstr *MI) {
  if (Opts.machine_cse_aggressive)
    return true;

  // FIXME: Heuristics that works around the lack the live range splitting.

  // If CSReg is used at all uses of Reg, CSE should not increase register
  // pressure of CSReg.
  bool MayIncreasePressure = true;
  if (CSReg.isVirtual() && Reg.isVirtual()) {
    MayIncreasePressure = false;
    SmallPtrSet<MachineInstr*, 8> CSUses;
    int NumOfUses = 0;
    for (MachineInstr &MI : MRI->use_nodbg_instructions(CSReg)) {
      CSUses.insert(&MI);
      // Too costly to compute if NumOfUses is very large. Conservatively assume
      // MayIncreasePressure to avoid spending too much time here.
      if (++NumOfUses > Opts.machine_cse_csuses_threshold) {
        MayIncreasePressure = true;
        break;
      }
    }
    if (!MayIncreasePressure)
      for (MachineInstr &MI : MRI->use_nodbg_instructions(Reg)) {
        if (!CSUses.count(&MI)) {
          MayIncreasePressure = true;
          break;
        }
      }
  }
  if (!MayIncreasePressure) return true;

  // Heuristics #1: Don't CSE "cheap" computation if the def is not local or in
  // an immediate predecessor. We don't want to increase register pressure and
  // end up causing other computation to be spilled.
  if (TII->isAsCheapAsAMove(*MI)) {
    MachineBasicBlock *BB = MI->getParent();
    if (CSBB != BB && !CSBB->isSuccessor(BB))
      return false;
  }

  // Heuristics #2: If the expression doesn't not use a vr and the only use
  // of the redundant computation are copies, do not cse.
  bool HasVRegUse = false;
  for (const MachineOperand &MO : MI->all_uses()) {
    if (MO.getReg().isVirtual()) {
      HasVRegUse = true;
      break;
    }
  }
  if (!HasVRegUse) {
    bool HasNonCopyUse = false;
    for (MachineInstr &MI : MRI->use_nodbg_instructions(Reg)) {
      // Ignore copies.
      if (!MI.isCopyLike()) {
        HasNonCopyUse = true;
        break;
      }
    }
    if (!HasNonCopyUse)
      return false;
  }

  // Heuristics #3: If the common subexpression is used by PHIs, do not reuse
  // it unless the defined value is already used in the BB of the new use.
  bool HasPHI = false;
  for (MachineInstr &UseMI : MRI->use_nodbg_instructions(CSReg)) {
    HasPHI |= UseMI.isPHI();
    if (UseMI.getParent() == MI->getParent())
      return true;
  }

  return !HasPHI;
}

void MachineCSEImpl::EnterScope(MachineBasicBlock *MBB) {
  LLVM_DEBUG(dbgs() << "Entering: " << MBB->getName() << '\n');
  ScopeType *Scope = new ScopeType(VNT);
  ScopeMap[MBB] = Scope;
}

void MachineCSEImpl::ExitScope(MachineBasicBlock *MBB) {
  LLVM_DEBUG(dbgs() << "Exiting: " << MBB->getName() << '\n');
  auto SI = ScopeMap.find(MBB);
  assert(SI != ScopeMap.end());
  delete SI->second;
  ScopeMap.erase(SI);
}

bool MachineCSEImpl::ProcessBlockCSE(MachineBasicBlock *MBB) {
  bool Changed = false;

  SmallVector<std::pair<Register, Register>, 8> CSEPairs;
  SmallVector<unsigned, 2> ImplicitDefsToUpdate;
  SmallVector<Register, 2> ImplicitDefs;
  std::unique_ptr<ScopeType> AfterInlineAsmBrScope;
  for (MachineInstr &MI : llvm::make_early_inc_range(*MBB)) {
    // An INLINEASM_BR can branch to its indirect targets before the
    // instructions after it run, so only the rest of MBB can reuse them. Put
    // them in a scope that ends with MBB, before the blocks it dominates are
    // visited.
    if (MI.getOpcode() == TargetOpcode::INLINEASM_BR) {
      if (!AfterInlineAsmBrScope)
        AfterInlineAsmBrScope = std::make_unique<ScopeType>(VNT);
      continue;
    }

    if (!isCSECandidate(&MI))
      continue;

    bool FoundCSE = VNT.count(&MI);
    if (!FoundCSE) {
      // Using trivial copy propagation to find more CSE opportunities.
      if (PerformTrivialCopyPropagation(&MI, MBB)) {
        Changed = true;

        // After coalescing MI itself may become a copy.
        if (MI.isCopyLike())
          continue;

        // Try again to see if CSE is possible.
        FoundCSE = VNT.count(&MI);
      }
    }

    // Commute commutable instructions.
    bool Commuted = false;
    if (!FoundCSE && MI.isCommutable()) {
      if (MachineInstr *NewMI = TII->commuteInstruction(MI)) {
        Commuted = true;
        FoundCSE = VNT.count(NewMI);
        if (NewMI != &MI) {
          // New instruction. It doesn't need to be kept.
          NewMI->eraseFromParent();
          Changed = true;
        } else if (!FoundCSE)
          // MI was changed but it didn't help, commute it back!
          (void)TII->commuteInstruction(MI);
      }
    }

    // If the instruction defines physical registers and the values *may* be
    // used, then it's not safe to replace it with a common subexpression.
    // It's also not safe if the instruction uses physical registers.
    bool CrossMBBPhysDef = false;
    SmallSet<MCRegister, 8> PhysRefs;
    PhysDefVector PhysDefs;
    bool PhysUseDef = false;
    if (FoundCSE &&
        hasLivePhysRegDefUses(&MI, MBB, PhysRefs, PhysDefs, PhysUseDef)) {
      FoundCSE = false;

      // ... Unless the CS is local or is in the sole predecessor block
      // and it also defines the physical register which is not clobbered
      // in between and the physical register uses were not clobbered.
      // This can never be the case if the instruction both uses and
      // defines the same physical register, which was detected above.
      if (!PhysUseDef) {
        unsigned CSVN = VNT.lookup(&MI);
        MachineInstr *CSMI = Exps[CSVN];
        if (PhysRegDefsReach(CSMI, &MI, PhysRefs, PhysDefs, CrossMBBPhysDef))
          FoundCSE = true;
      }
    }

    if (!FoundCSE) {
      VNT.insert(&MI, CurrVN++);
      Exps.push_back(&MI);
      continue;
    }

    // Found a common subexpression, eliminate it.
    unsigned CSVN = VNT.lookup(&MI);
    MachineInstr *CSMI = Exps[CSVN];
    LLVM_DEBUG(dbgs() << "Examining: " << MI);
    LLVM_DEBUG(dbgs() << "*** Found a common subexpression: " << *CSMI);

    // Prevent CSE-ing non-local convergent instructions.
    // LLVM's current definition of `isConvergent` does not necessarily prove
    // that non-local CSE is illegal. The following check extends the definition
    // of `isConvergent` to assume a convergent instruction is dependent not
    // only on additional conditions, but also on fewer conditions. LLVM does
    // not have a MachineInstr attribute which expresses this extended
    // definition, so it's necessary to use `isConvergent` to prevent illegally
    // CSE-ing the subset of `isConvergent` instructions which do fall into this
    // extended definition.
    if (MI.isConvergent() && MI.getParent() != CSMI->getParent()) {
      LLVM_DEBUG(dbgs() << "*** Convergent MI and subexpression exist in "
                           "different BBs, avoid CSE!\n");
      VNT.insert(&MI, CurrVN++);
      Exps.push_back(&MI);
      continue;
    }

    // Check if it's profitable to perform this CSE.
    bool DoCSE = true;
    unsigned NumDefs = MI.getNumDefs();

    for (unsigned i = 0, e = MI.getNumOperands(); NumDefs && i != e; ++i) {
      MachineOperand &MO = MI.getOperand(i);
      if (!MO.isReg() || !MO.isDef())
        continue;
      Register OldReg = MO.getReg();
      Register NewReg = CSMI->getOperand(i).getReg();

      // Go through implicit defs of CSMI and MI, if a def is not dead at MI,
      // we should make sure it is not dead at CSMI.
      if (MO.isImplicit() && !MO.isDead() && CSMI->getOperand(i).isDead())
        ImplicitDefsToUpdate.push_back(i);

      // Keep track of implicit defs of CSMI and MI, to clear possibly
      // made-redundant kill flags.
      if (MO.isImplicit() && !MO.isDead() && OldReg == NewReg)
        ImplicitDefs.push_back(OldReg);

      if (OldReg == NewReg) {
        --NumDefs;
        continue;
      }

      assert(OldReg.isVirtual() && NewReg.isVirtual() &&
             "Do not CSE physical register defs!");

      if (!isProfitableToCSE(NewReg, OldReg, CSMI->getParent(), &MI)) {
        LLVM_DEBUG(dbgs() << "*** Not profitable, avoid CSE!\n");
        DoCSE = false;
        break;
      }

      // Don't perform CSE if the result of the new instruction cannot exist
      // within the constraints (register class, bank, or low-level type) of
      // the old instruction.
      if (!MRI->constrainRegAttrs(NewReg, OldReg)) {
        LLVM_DEBUG(
            dbgs() << "*** Not the same register constraints, avoid CSE!\n");
        DoCSE = false;
        break;
      }

      CSEPairs.emplace_back(OldReg, NewReg);
      --NumDefs;
    }

    // Actually perform the elimination.
    if (DoCSE) {
      for (const std::pair<Register, Register> &CSEPair : CSEPairs) {
        Register OldReg = CSEPair.first;
        Register NewReg = CSEPair.second;
        // OldReg may have been unused but is used now, clear the Dead flag
        MachineInstr *Def = MRI->getUniqueVRegDef(NewReg);
        assert(Def != nullptr && "CSEd register has no unique definition?");
        Def->clearRegisterDeads(NewReg);
        MRI->replaceRegWith(OldReg, NewReg);
      }

      // Go through implicit defs of CSMI and MI, if a def is not dead at MI,
      // we should make sure it is not dead at CSMI.
      for (unsigned ImplicitDefToUpdate : ImplicitDefsToUpdate)
        CSMI->getOperand(ImplicitDefToUpdate).setIsDead(false);
      for (const auto &PhysDef : PhysDefs)
        if (!MI.getOperand(PhysDef.first).isDead())
          CSMI->getOperand(PhysDef.first).setIsDead(false);

      // Go through implicit defs of CSMI and MI, and clear the kill flags on
      // their uses in all the instructions between CSMI and MI.
      // We might have made some of the kill flags redundant, consider:
      //   subs  ... implicit-def %nzcv    <- CSMI
      //   csinc ... implicit killed %nzcv <- this kill flag isn't valid anymore
      //   subs  ... implicit-def %nzcv    <- MI, to be eliminated
      //   csinc ... implicit killed %nzcv
      // Since we eliminated MI, and reused a register imp-def'd by CSMI
      // (here %nzcv), that register, if it was killed before MI, should have
      // that kill flag removed, because it's lifetime was extended.
      auto ClearKills = [&](MachineBasicBlock::iterator II,
                            MachineBasicBlock::iterator IE) {
        for (; II != IE; ++II)
          for (auto ImplicitDef : ImplicitDefs)
            if (MachineOperand *MO = II->findRegisterUseOperand(
                    ImplicitDef, TRI, /*isKill=*/true))
              MO->setIsKill(false);
      };
      if (CSMI->getParent() == MBB) {
        ClearKills(CSMI, MI);
      } else {
        ClearKills(CSMI, CSMI->getParent()->end());
        ClearKills(MBB->begin(), MI);
      }

      if (CrossMBBPhysDef) {
        // Add physical register defs now coming in from a predecessor to MBB
        // livein list.
        while (!PhysDefs.empty()) {
          auto LiveIn = PhysDefs.pop_back_val();
          if (!MBB->isLiveIn(LiveIn.second))
            MBB->addLiveIn(LiveIn.second);
        }
        ++NumCrossBBCSEs;
      }

      CSMI->setFlags(CSMI->intersectFlagsWith(MI));

      MI.eraseFromParent();
      ++NumCSEs;
      if (!PhysRefs.empty())
        ++NumPhysCSEs;
      if (Commuted)
        ++NumCommutes;
      Changed = true;
    } else {
      VNT.insert(&MI, CurrVN++);
      Exps.push_back(&MI);
    }
    CSEPairs.clear();
    ImplicitDefsToUpdate.clear();
    ImplicitDefs.clear();
  }

  return Changed;
}

/// ExitScopeIfDone - Destroy scope for the MBB that corresponds to the given
/// dominator tree node if its a leaf or all of its children are done. Walk
/// up the dominator tree to destroy ancestors which are now done.
void MachineCSEImpl::ExitScopeIfDone(
    MachineDomTreeNode *Node,
    DenseMap<MachineDomTreeNode *, unsigned> &OpenChildren) {
  if (OpenChildren[Node])
    return;

  // Pop scope.
  ExitScope(Node->getBlock());

  // Now traverse upwards to pop ancestors whose offsprings are all done.
  while (MachineDomTreeNode *Parent = Node->getIDom()) {
    unsigned Left = --OpenChildren[Parent];
    if (Left != 0)
      break;
    ExitScope(Parent->getBlock());
    Node = Parent;
  }
}

bool MachineCSEImpl::PerformCSE(MachineDomTreeNode *Node) {
  SmallVector<MachineDomTreeNode*, 32> Scopes;
  SmallVector<MachineDomTreeNode*, 8> WorkList;
  DenseMap<MachineDomTreeNode*, unsigned> OpenChildren;

  CurrVN = 0;

  // Perform a DFS walk to determine the order of visit.
  WorkList.push_back(Node);
  do {
    Node = WorkList.pop_back_val();
    Scopes.push_back(Node);
    size_t WorkListSize = WorkList.size();
    append_range(WorkList, Node->children());
    OpenChildren[Node] = WorkList.size() - WorkListSize; // Number of children.
  } while (!WorkList.empty());

  // Now perform CSE.
  bool Changed = false;
  for (MachineDomTreeNode *Node : Scopes) {
    MachineBasicBlock *MBB = Node->getBlock();
    EnterScope(MBB);
    Changed |= ProcessBlockCSE(MBB);
    // If it's a leaf node, it's done. Traverse upwards to pop ancestors.
    ExitScopeIfDone(Node, OpenChildren);
  }

  return Changed;
}

// We use stronger checks for PRE candidate rather than for CSE ones to embrace
// checks inside ProcessBlockCSE(), not only inside isCSECandidate(). This helps
// to exclude instrs created by PRE that won't be CSEed later.
bool MachineCSEImpl::isPRECandidate(MachineInstr *MI,
                                    SmallSet<MCRegister, 8> &PhysRefs) {
  if (!isCSECandidate(MI) ||
      MI->isNotDuplicable() ||
      MI->mayLoad() ||
      TII->isAsCheapAsAMove(*MI) ||
      MI->getNumDefs() != 1 ||
      MI->getNumExplicitDefs() != 1)
    return false;

  for (const MachineOperand &MO : MI->operands()) {
    if (!MO.isReg() || !MO.getReg() || MO.getReg().isVirtual())
      continue;
    if (MO.isDef())
      return false;
    if (!isConstPhysRegUse(MO.getReg().asMCReg(), *MRI))
      PhysRefs.insert(MO.getReg().asMCReg());
  }

  return true;
}

bool MachineCSEImpl::ProcessBlockPRE(MachineDominatorTree *DT,
                                     MachineBasicBlock *MBB) {
  bool Changed = false;
  for (MachineInstr &MI : llvm::make_early_inc_range(*MBB)) {
    SmallSet<MCRegister, 8> PhysRefs;
    if (!isPRECandidate(&MI, PhysRefs))
      continue;

    auto [It, Inserted] = PREMap.try_emplace(&MI, MBB);
    if (Inserted)
      continue;

    auto *MBB1 = It->second;
    assert(
        !DT->properlyDominates(MBB, MBB1) &&
        "MBB cannot properly dominate MBB1 while DFS through dominators tree!");
    auto CMBB = DT->findNearestCommonDominator(MBB, MBB1);
    if (!CMBB->isLegalToHoistInto())
      continue;

    if (!isProfitableToHoistInto(CMBB, MBB, MBB1))
      continue;

    // Two instrs are partial redundant if their basic blocks are reachable
    // from one to another but one doesn't dominate another.
    if (CMBB != MBB1) {
      auto BB = MBB->getBasicBlock(), BB1 = MBB1->getBasicBlock();
      if (BB != nullptr && BB1 != nullptr &&
          (isPotentiallyReachable(BB1, BB) ||
           isPotentiallyReachable(BB, BB1))) {
        // The following check extends the definition of `isConvergent` to
        // assume a convergent instruction is dependent not only on additional
        // conditions, but also on fewer conditions. LLVM does not have a
        // MachineInstr attribute which expresses this extended definition, so
        // it's necessary to use `isConvergent` to prevent illegally PRE-ing the
        // subset of `isConvergent` instructions which do fall into this
        // extended definition.
        if (MI.isConvergent() && CMBB != MBB)
          continue;

        // If this instruction uses physical registers then we can only do PRE
        // if it's using the value that is live at the place we're hoisting to.
        bool NonLocal;
        PhysDefVector PhysDefs;
        if (!PhysRefs.empty() &&
            !PhysRegDefsReach(&*(CMBB->getFirstTerminator()), &MI, PhysRefs,
                              PhysDefs, NonLocal))
          continue;

        assert(MI.getOperand(0).isDef() &&
               "First operand of instr with one explicit def must be this def");
        Register VReg = MI.getOperand(0).getReg();
        Register NewReg = MRI->cloneVirtualRegister(VReg);
        if (!isProfitableToCSE(NewReg, VReg, CMBB, &MI))
          continue;
        MachineInstr &NewMI =
            TII->duplicate(*CMBB, CMBB->getFirstTerminator(), MI);

        // When hoisting, make sure we don't carry the debug location of
        // the original instruction, as that's not correct and can cause
        // unexpected jumps when debugging optimized code.
        auto EmptyDL = DebugLoc();
        NewMI.setDebugLoc(EmptyDL);

        NewMI.getOperand(0).setReg(NewReg);

        PREMap[&MI] = CMBB;
        ++NumPREs;
        Changed = true;
      }
    }
  }
  return Changed;
}

// Perform bounded tree-level PRE (partial redundancy elimination) for
// multi-instruction expression trees that cannot be hoisted one instruction at
// a time by PerformSimplePRE (e.g., chains containing subregister COPYs or
// invariant constant-pool loads as interior nodes).
//
// Each basic block is hashed bottom-up in O(1) per instruction so candidate
// roots can be matched via hash-bucket lookup. When two matching trees are
// found in mutually non-dominating blocks where one can reach the other, the
// tree is cloned into their nearest common dominator, both roots are replaced
// and erased immediately to preserve SSA, and any dead interior nodes are
// cleaned up in reverse topological order.
bool MachineCSEImpl::PerformTreePRE(MachineDominatorTree *DT) {
  constexpr unsigned MaxTreeDepth = 6;
  constexpr unsigned MaxTreeNodes = 12;
  constexpr unsigned MaxBucketSize = 8;

  auto isValidTreeNode = [&](MachineInstr *MI, bool IsRoot) -> bool {
    if (MI->isConvergent() || MI->isBundled() || MI->getNumDefs() != 1 ||
        MI->getNumExplicitDefs() != 1 || !MI->getOperand(0).isReg() ||
        !MI->getOperand(0).getReg().isVirtual())
      return false;

    // Allow full/subregister virtual-register COPYs and dereferenceable
    // invariant loads (e.g. constant-pool loads) only as interior nodes so we
    // never hoist standalone copies or loads.
    if (!IsRoot) {
      if (MI->isCopy()) {
        const MachineOperand &Src = MI->getOperand(1);
        return Src.isReg() && Src.getReg().isVirtual() &&
               !MI->isNotDuplicable();
      }
      if (MI->mayLoad()) {
        if (!isCSECandidate(MI) || MI->isNotDuplicable() ||
            !MI->isDereferenceableInvariantLoad())
          return false;
        for (const MachineOperand &MO : MI->operands()) {
          if (!MO.isReg() || !MO.getReg() || MO.getReg().isVirtual())
            continue;
          if (MO.isDef() || !isConstPhysRegUse(MO.getReg().asMCReg(), *MRI))
            return false;
        }
        return true;
      }
    }

    SmallSet<MCRegister, 8> PhysRefs;
    if (!isPRECandidate(MI, PhysRefs))
      return false;

    // Require no non-constant physreg uses so hoisting across multiple
    // predecessors is always safe without tracking physreg liveness.
    return PhysRefs.empty();
  };

  auto operandsCompatible = [](const MachineOperand &A,
                               const MachineOperand &B) -> bool {
    if (A.getType() != B.getType())
      return false;
    if (A.isReg())
      return A.isDef() == B.isDef() && A.isImplicit() == B.isImplicit() &&
             A.getSubReg() == B.getSubReg() &&
             A.isEarlyClobber() == B.isEarlyClobber() &&
             A.isTied() == B.isTied() && A.isUndef() == B.isUndef();
    return A.isIdenticalTo(B);
  };

  auto memOperandsCompatible = [](const MachineInstr *A,
                                  const MachineInstr *B) -> bool {
    if (!A->mayLoad() && !B->mayLoad())
      return true;
    if (A->getNumMemOperands() != B->getNumMemOperands())
      return false;
    for (auto [MMOA, MMOB] : llvm::zip(A->memoperands(), B->memoperands())) {
      if (!(*MMOA == *MMOB))
        return false;
    }
    return true;
  };

  SmallDenseMap<std::pair<MachineInstr *, MachineInstr *>, bool, 16> Visited;

  // Structurally match two expression trees rooted at RootA (in MBB) and
  // RootB (in PrevMBB). Populates TopoPairs in post-order (leaves first, root
  // last) so cloning into CMBB preserves def-before-use order.
  auto matchTrees =
      [&](MachineInstr *RootA, MachineInstr *RootB, MachineBasicBlock *CMBB,
          SmallVectorImpl<std::pair<MachineInstr *, MachineInstr *>> &TopoPairs)
      -> bool {
    Visited.clear();

    auto Match = [&](auto &&Self, MachineInstr *A, MachineInstr *B,
                     unsigned Depth) -> bool {
      if (Depth > MaxTreeDepth || TopoPairs.size() >= MaxTreeNodes)
        return false;
      if (auto It = Visited.find({A, B}); It != Visited.end())
        return It->second;

      if (A == B || A->getOpcode() != B->getOpcode() ||
          A->getNumOperands() != B->getNumOperands())
        return false;
      if (!isValidTreeNode(A, Depth == 0) || !isValidTreeNode(B, Depth == 0))
        return false;
      if (!memOperandsCompatible(A, B))
        return false;
      if (!operandsCompatible(A->getOperand(0), B->getOperand(0)))
        return false;

      Register DefA = A->getOperand(0).getReg();
      Register DefB = B->getOperand(0).getReg();
      const TargetRegisterClass *RCA = MRI->getRegClassOrNull(DefA);
      const TargetRegisterClass *RCB = MRI->getRegClassOrNull(DefB);
      if (!RCA || RCA != RCB)
        return false;

      for (unsigned i = 1, e = A->getNumOperands(); i != e; ++i) {
        const MachineOperand &MOA = A->getOperand(i);
        const MachineOperand &MOB = B->getOperand(i);
        if (!operandsCompatible(MOA, MOB))
          return false;
        if (!MOA.isReg())
          continue;

        Register RegA = MOA.getReg();
        Register RegB = MOB.getReg();
        if (RegA.isVirtual() != RegB.isVirtual())
          return false;
        if (!RegA.isVirtual()) {
          if (RegA != RegB)
            return false;
          continue;
        }

        // Leaf virtual register: must dominate the insertion point in CMBB
        // (and not be defined by a terminator in CMBB itself).
        if (RegA == RegB) {
          MachineInstr *DefMI = MRI->getVRegDef(RegA);
          if (!DefMI || !DT->dominates(DefMI->getParent(), CMBB) ||
              (DefMI->getParent() == CMBB && DefMI->isTerminator()))
            return false;
          continue;
        }

        MachineInstr *SubA = MRI->getVRegDef(RegA);
        MachineInstr *SubB = MRI->getVRegDef(RegB);
        if (!SubA || !SubB || SubA->getParent() != A->getParent() ||
            SubB->getParent() != B->getParent())
          return false;

        if (!Self(Self, SubA, SubB, Depth + 1))
          return false;
      }

      Visited[{A, B}] = true;
      TopoPairs.emplace_back(A, B);
      return true;
    };

    return Match(Match, RootA, RootB, 0);
  };

  // Lookup table keyed by structural tree hash, storing candidate root vregs
  // (vreg numbers are never recycled, unlike MachineInstr pointers).
  DenseMap<size_t, SmallVector<Register, 2>> TreePREMap;
  DenseMap<const MachineInstr *, std::pair<size_t, unsigned>> LocalHashes;
  SmallVector<MachineDomTreeNode *, 32> BBs;
  BBs.push_back(DT->getRootNode());

  bool Changed = false;
  while (!BBs.empty()) {
    auto *Node = BBs.pop_back_val();
    append_range(BBs, Node->children());
    MachineBasicBlock *MBB = Node->getBlock();

    // Compute bottom-up structural hashes for MBB in a single forward pass and
    // collect candidate (RootReg, TreeHash) pairs so erasing interior nodes
    // never invalidates list iterators.
    LocalHashes.clear();
    SmallVector<std::pair<Register, size_t>, 32> Roots;
    for (MachineInstr &MI : *MBB) {
      if (!isValidTreeNode(&MI, /*IsRoot=*/false))
        continue;

      hash_code H = hash_combine(MI.getOpcode(), MI.getNumOperands());
      unsigned Depth = 0;
      bool Hashable = true;

      for (unsigned i = 1, e = MI.getNumOperands(); i != e; ++i) {
        const MachineOperand &MO = MI.getOperand(i);
        if (MO.isReg()) {
          Register Reg = MO.getReg();
          if (Reg.isVirtual()) {
            MachineInstr *DefMI = MRI->getVRegDef(Reg);
            if (DefMI && DefMI->getParent() == MBB) {
              auto It = LocalHashes.find(DefMI);
              if (It == LocalHashes.end() ||
                  It->second.second >= MaxTreeDepth) {
                Hashable = false;
                break;
              }
              H = hash_combine(H, MO.getSubReg(), It->second.first);
              Depth = std::max(Depth, It->second.second + 1);
            } else {
              H = hash_combine(H, MO.getSubReg(), Reg.id());
            }
          } else {
            H = hash_combine(H, Reg.id(), MO.getSubReg());
          }
        } else if (MO.isImm()) {
          H = hash_combine(H, MO.getType(), MO.getImm());
        } else if (MO.isCPI() || MO.isFI() || MO.isJTI()) {
          H = hash_combine(H, MO.getType(), MO.getIndex());
        } else {
          H = hash_combine(H, MO.getType());
        }
      }

      if (Hashable) {
        size_t HashVal = static_cast<size_t>(H);
        LocalHashes[&MI] = {HashVal, Depth};
        // Depth == 0 has no local virtual operands and is left to
        // PerformSimplePRE.
        if (Depth > 0 && isValidTreeNode(&MI, /*IsRoot=*/true))
          Roots.emplace_back(MI.getOperand(0).getReg(), HashVal);
      }
    }

    // Visit collected roots in reverse so we match the outermost root before
    // any of its interior operands.
    for (auto [RootReg, TreeHash] : llvm::reverse(Roots)) {
      MachineInstr *MI = MRI->getVRegDef(RootReg);
      if (!MI)
        continue;

      auto &Bucket = TreePREMap[TreeHash];
      // Prune erased candidates from the bucket.
      llvm::erase_if(Bucket,
                     [&](Register R) { return MRI->getVRegDef(R) == nullptr; });

      bool Matched = false;
      for (Register &PrevRootReg : Bucket) {
        MachineInstr *PrevMI = MRI->getVRegDef(PrevRootReg);
        if (!PrevMI)
          continue;

        MachineBasicBlock *PrevMBB = PrevMI->getParent();
        if (PrevMBB == MBB || DT->dominates(PrevMBB, MBB) ||
            DT->dominates(MBB, PrevMBB))
          continue;

        MachineBasicBlock *CMBB = DT->findNearestCommonDominator(MBB, PrevMBB);
        if (!CMBB || !CMBB->isLegalToHoistInto() ||
            !isProfitableToHoistInto(CMBB, MBB, PrevMBB))
          continue;

        SmallVector<std::pair<MachineInstr *, MachineInstr *>, 12> TopoPairs;
        if (!matchTrees(MI, PrevMI, CMBB, TopoPairs) || TopoPairs.size() < 2)
          continue;

        // Require at least two non-COPY instructions so we don't hoist a single
        // cheap instruction wrapped in a subregister COPY and increase register
        // pressure.
        unsigned NonCopyCount = 0;
        for (auto [NodeA, NodeB] : TopoPairs)
          if (!NodeA->isCopy())
            ++NonCopyCount;
        if (NonCopyCount < 2)
          continue;

        // Mirror PerformSimplePRE's profitability check on the root.
        if (!isProfitableToCSE(PrevRootReg, RootReg, CMBB, MI))
          continue;

        // Defer the CFG reachability walk until after the trees match.
        const BasicBlock *BB = MBB->getBasicBlock();
        const BasicBlock *PrevBB = PrevMBB->getBasicBlock();
        if (!BB || !PrevBB ||
            (!isPotentiallyReachable(PrevBB, BB) &&
             !isPotentiallyReachable(BB, PrevBB)))
          continue;

        // Collect interior def registers before mutating/erasing instructions.
        SmallVector<Register, 24> InteriorDefs;
        for (size_t idx = TopoPairs.size() - 1; idx-- > 0;) {
          auto [NodeA, NodeB] = TopoPairs[idx];
          InteriorDefs.push_back(NodeA->getOperand(0).getReg());
          InteriorDefs.push_back(NodeB->getOperand(0).getReg());
        }

        // Clone the matched tree into CMBB in topological order.
        DenseMap<Register, Register> RegMap;
        MachineInstr *HoistedRoot = nullptr;
        for (auto [NodeA, NodeB] : TopoPairs) {
          Register OldRegA = NodeA->getOperand(0).getReg();
          Register NewReg = MRI->cloneVirtualRegister(OldRegA);
          MachineInstr &NewMI =
              TII->duplicate(*CMBB, CMBB->getFirstTerminator(), *NodeA);
          // Drop debug locations when hoisting to avoid misleading line info.
          NewMI.setDebugLoc(DebugLoc());
          NewMI.setFlags(NewMI.intersectFlagsWith(*NodeB));
          NewMI.getOperand(0).setReg(NewReg);

          for (MachineOperand &MO : NewMI.all_uses()) {
            if (!MO.getReg().isVirtual())
              continue;
            if (auto RegIt = RegMap.find(MO.getReg()); RegIt != RegMap.end())
              MO.setReg(RegIt->second);
            else
              MRI->clearKillFlags(MO.getReg());
            MO.setIsKill(false);
          }

          RegMap[OldRegA] = NewReg;
          HoistedRoot = &NewMI;
        }

        // Replace both roots with the hoisted root and erase them immediately
        // so HoistedReg keeps a single SSA definition. Clear kill flags since
        // one block can reach the other.
        Register HoistedReg = HoistedRoot->getOperand(0).getReg();
        MRI->replaceRegWith(RootReg, HoistedReg);
        MRI->replaceRegWith(PrevRootReg, HoistedReg);
        MRI->clearKillFlags(HoistedReg);
        MI->eraseFromParent();
        PrevMI->eraseFromParent();

        // Erase now-dead interior nodes in reverse topological order.
        for (Register R : InteriorDefs) {
          MachineInstr *N = MRI->getVRegDef(R);
          if (!N || !MRI->use_nodbg_empty(R))
            continue;
          MRI->markUsesInDebugValueAsUndef(R);
          N->eraseFromParent();
        }

        PrevRootReg = HoistedReg;
        ++NumPREs;
        Changed = true;
        Matched = true;
        break;
      }

      if (!Matched && Bucket.size() < MaxBucketSize)
        Bucket.push_back(RootReg);
    }
  }

  return Changed;
}

// This simple PRE (partial redundancy elimination) pass doesn't actually
// eliminate partial redundancy but transforms it to full redundancy,
// anticipating that the next CSE step will eliminate this created redundancy.
// If CSE doesn't eliminate this, than created instruction will remain dead
// and eliminated later by Remove Dead Machine Instructions pass.
bool MachineCSEImpl::PerformSimplePRE(MachineDominatorTree *DT) {
  SmallVector<MachineDomTreeNode *, 32> BBs;

  PREMap.clear();
  bool Changed = false;
  BBs.push_back(DT->getRootNode());
  do {
    auto Node = BBs.pop_back_val();
    append_range(BBs, Node->children());

    MachineBasicBlock *MBB = Node->getBlock();
    Changed |= ProcessBlockPRE(DT, MBB);

  } while (!BBs.empty());

  return Changed;
}

bool MachineCSEImpl::isProfitableToHoistInto(MachineBasicBlock *CandidateBB,
                                             MachineBasicBlock *MBB,
                                             MachineBasicBlock *MBB1) {
  if (CandidateBB->getParent()->getFunction().hasMinSize())
    return true;
  assert(DT->dominates(CandidateBB, MBB) && "CandidateBB should dominate MBB");
  assert(DT->dominates(CandidateBB, MBB1) &&
         "CandidateBB should dominate MBB1");
  return MBFI->getBlockFreq(CandidateBB) <=
         MBFI->getBlockFreq(MBB) + MBFI->getBlockFreq(MBB1);
}

void MachineCSEImpl::releaseMemory() {
  ScopeMap.clear();
  PREMap.clear();
  Exps.clear();
}

bool MachineCSEImpl::run(MachineFunction &MF) {
  TII = MF.getSubtarget().getInstrInfo();
  TRI = MF.getSubtarget().getRegisterInfo();
  MRI = &MF.getRegInfo();
  LookAheadLimit = TII->getMachineCSELookAheadLimit();
  bool ChangedTreePRE = PerformTreePRE(DT);
  bool ChangedPRE = PerformSimplePRE(DT);
  bool ChangedCSE = PerformCSE(DT->getRootNode());
  releaseMemory();
  return ChangedTreePRE || ChangedPRE || ChangedCSE;
}

PreservedAnalyses MachineCSEPass::run(MachineFunction &MF,
                                      MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);

  MachineDominatorTree &MDT = MFAM.getResult<MachineDominatorTreeAnalysis>(MF);
  MachineBlockFrequencyInfo &MBFI =
      MFAM.getResult<MachineBlockFrequencyAnalysis>(MF);
  MachineCSEImpl Impl(getCodeGenOptions(MF), &MDT, &MBFI);
  bool Changed = Impl.run(MF);
  if (!Changed)
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

bool MachineCSELegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;

  MachineDominatorTree &MDT =
      getAnalysis<MachineDominatorTreeWrapperPass>().getDomTree();
  MachineBlockFrequencyInfo &MBFI =
      getAnalysis<MachineBlockFrequencyInfoWrapperPass>().getMBFI();
  MachineCSEImpl Impl(getCodeGenOptions(MF), &MDT, &MBFI);
  return Impl.run(MF);
}
