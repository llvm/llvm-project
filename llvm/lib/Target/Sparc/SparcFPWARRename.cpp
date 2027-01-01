//===-- SparcFPWARRename.cpp - Avoid LEON FP write-after-read stalls ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The LEON FP controller holds an FP load that writes a register while a
// queued FP operation still has to read it, which stalls the integer pipeline.
// Register allocation introduces such write-after-read dependencies by reusing
// a register soon after its last read.
//
// This pass runs after register allocation, before post-RA scheduling. For an
// FP load that closely follows a queued FP read of the register it loads, it
// renames the loaded value to an FP register that is free over the value's
// live range and was not read recently. Only loads are renamed, since an FP
// operation that writes such a register is queued and does not hold the
// integer pipeline.
//
// Reads are tracked within a basic block, starting with the reads at the end
// of its predecessors. Since a successor such as a loop header may already
// have been processed, a renamed value that is read near the end of its block
// preferably gets a register that the loads at the top of the successors do
// not write. A value is only renamed if it is not live out of the block and is
// only referenced through the exact register, in explicit, untied operands.
// Quad precision registers are not handled, since no LEON implements them in
// hardware.
//
// Any allocatable FP register may be used, since SPARC has no callee-saved FP
// registers.
//
//===----------------------------------------------------------------------===//

#include "Sparc.h"
#include "SparcSubtarget.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/Support/Debug.h"
#include <limits>

using namespace llvm;

#define DEBUG_TYPE "sparc-fp-war-rename"

STATISTIC(NumRenamed, "Number of FP loads renamed");

// Number of instructions after a queued FP read in which a load to the same
// register is renamed.
static constexpr int FPWARWindow = 16;

// Longest range, in instructions, that is scanned for one rename.
static constexpr int MaxScanLength = 256;

// Position of the last queued FP read of a register that has none.
static constexpr int NoRead = std::numeric_limits<int>::min();

namespace {

/// The references to a renamed value and the end of the range over which the
/// new register must be free.
struct RenameRange {
  SmallVector<MachineOperand *, 8> Uses;
  SmallVector<MachineInstr *, 4> DebugUsers;
  /// The instruction that redefines the old register, or else the last use,
  /// or Def itself when there is neither.
  MachineInstr *End = nullptr;
  /// Number of instructions from Def to the last queued FP operation that
  /// reads the value, or 0 if there is none.
  int LastReadDist = 0;
};

/// Renames the results of FP loads that follow a queued FP read of the same
/// register.
class FPWARRenamer {
public:
  /// Rename in every block of MF. Return true if MF was changed.
  bool run(MachineFunction &MF);

private:
  const TargetRegisterInfo *TRI = nullptr;
  const TargetInstrInfo *TII = nullptr;
  const MachineRegisterInfo *MRI = nullptr;

  bool processBlock(MachineBasicBlock &MBB);
  bool tryRename(MachineInstr &Def, const LiveRegUnits &LiveOuts,
                 ArrayRef<int> LastRead, int Pos, int BlockLength);
  bool collectRenameRange(MachineInstr &Def, MCRegister Reg,
                          const LiveRegUnits &LiveOuts,
                          RenameRange &Range) const;
  bool isAvailableForRange(MachineInstr &Def, MachineInstr *RangeEnd,
                           MCRegister Reg, const LiveRegUnits &LiveOuts) const;
};

class SparcFPWARRenameLegacy : public MachineFunctionPass {
public:
  static char ID;
  SparcFPWARRenameLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (skipFunction(MF.getFunction()))
      return false;
    return FPWARRenamer().run(MF);
  }

  StringRef getPassName() const override {
    return "Sparc FP write-after-read renaming";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs().setTracksLiveness();
  }
};

} // end anonymous namespace

char SparcFPWARRenameLegacy::ID = 0;

INITIALIZE_PASS(SparcFPWARRenameLegacy, DEBUG_TYPE,
                "Sparc FP write-after-read renaming", false, false)

FunctionPass *llvm::createSparcFPWARRenameLegacyPass() {
  return new SparcFPWARRenameLegacy();
}

PreservedAnalyses
SparcFPWARRenamePass::run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  return FPWARRenamer().run(MF) ? getMachineFunctionPassPreservedAnalyses()
                                      .preserveSet<CFGAnalyses>()
                                : PreservedAnalyses::all();
}

/// Return true if MI is emitted and so counts in the distances.
static bool takesPosition(const MachineInstr &MI) {
  return !MI.isDebugInstr() && !MI.isMetaInstruction();
}

/// Return true for the single and double precision FP registers.
static bool isFPReg(MCRegister Reg) {
  return SP::FPRegsRegClass.contains(Reg) || SP::DFPRegsRegClass.contains(Reg);
}

/// Return true if the FP controller queues MI, which then reads its FP
/// operands when it starts.
static bool isQueuedFPOp(const MachineInstr &MI) {
  if (MI.isMetaInstruction() || MI.mayLoadOrStore() || MI.isBranch() ||
      MI.isCall() || MI.isInlineAsm())
    return false;
  // An implicit use, for example of a return value register, is not a read.
  return any_of(MI.explicit_uses(), [](const MachineOperand &MO) {
    return MO.isReg() && MO.getReg() && isFPReg(MO.getReg());
  });
}

/// Return true for a load whose only result is an FP register.
static bool isFPLoad(const MachineInstr &MI) {
  return MI.mayLoad() && !MI.isCall() && !MI.isInlineAsm() &&
         MI.getNumExplicitDefs() == 1 && MI.getOperand(0).isReg() &&
         isFPReg(MI.getOperand(0).getReg());
}

/// The position of the last queued FP read of Reg or a register overlapping
/// it, or NoRead if there is none.
static int lastRead(const TargetRegisterInfo &TRI, ArrayRef<int> LastRead,
                    MCRegister Reg) {
  int Read = NoRead;
  for (MCRegUnit U : TRI.regunits(Reg))
    Read = std::max(Read, LastRead[static_cast<unsigned>(U)]);
  return Read;
}

/// Return true if a queued FP operation read Reg, or a register overlapping it,
/// within the window before position Pos.
static bool readRecently(const TargetRegisterInfo &TRI, ArrayRef<int> LastRead,
                         MCRegister Reg, int Pos) {
  int Read = lastRead(TRI, LastRead, Reg);
  return Read != NoRead && Pos - Read <= FPWARWindow;
}

/// Return true if Reg is not referenced from Def to RangeEnd and its old value
/// is not needed after that.
bool FPWARRenamer::isAvailableForRange(MachineInstr &Def,
                                       MachineInstr *RangeEnd, MCRegister Reg,
                                       const LiveRegUnits &LiveOuts) const {
  bool PastRange = RangeEnd == &Def;
  int Scanned = 0;
  for (MachineBasicBlock::iterator I = std::next(Def.getIterator()),
                                   E = Def.getParent()->end();
       I != E; ++I) {
    MachineInstr &MI = *I;
    if (MI.isDebugInstr())
      continue;
    if (++Scanned > MaxScanLength)
      return false;
    bool Reads = false, Writes = false;
    for (const MachineOperand &MO : MI.operands()) {
      if (MO.isRegMask()) {
        Writes |= MO.clobbersPhysReg(Reg);
        continue;
      }
      if (!MO.isReg() || !MO.getReg() || !TRI->regsOverlap(MO.getReg(), Reg))
        continue;
      // A definition of only part of Reg leaves the rest as it was, so treat
      // it as a read.
      if (MO.readsReg() || !TRI->isSuperRegisterEq(Reg, MO.getReg()))
        Reads = true;
      else
        Writes = true;
    }
    if (Reads || (Writes && !PastRange))
      return false;
    if (Writes)
      return true;
    if (&MI == RangeEnd)
      PastRange = true;
  }
  return LiveOuts.available(Reg);
}

/// Collect the references to the value that Def defines in Reg, up to the
/// instruction that redefines Reg or the end of the block. Return false if the
/// value cannot be renamed.
bool FPWARRenamer::collectRenameRange(MachineInstr &Def, MCRegister Reg,
                                      const LiveRegUnits &LiveOuts,
                                      RenameRange &Range) const {
  bool FoundRedef = false;
  int Scanned = 0;
  int Dist = 0;
  for (MachineBasicBlock::iterator I = std::next(Def.getIterator()),
                                   E = Def.getParent()->end();
       I != E && !FoundRedef; ++I) {
    MachineInstr &MI = *I;
    if (takesPosition(MI))
      ++Dist;
    if (MI.isDebugInstr()) {
      if ((MI.isDebugValue() || MI.isDebugPHI()) &&
          any_of(MI.operands(), [&](const MachineOperand &MO) {
            return MO.isReg() && MO.getReg() &&
                   TRI->regsOverlap(MO.getReg(), Reg);
          }))
        Range.DebugUsers.push_back(&MI);
      continue;
    }
    if (++Scanned > MaxScanLength)
      return false;
    bool Redefined = false;
    for (MachineOperand &MO : MI.operands()) {
      if (MO.isRegMask()) {
        if (MO.clobbersPhysReg(Reg))
          Redefined = true;
        continue;
      }
      if (!MO.isReg() || !MO.getReg() || !TRI->regsOverlap(MO.getReg(), Reg))
        continue;
      if (MO.getReg() != Reg || MO.isImplicit() || MO.isTied() || MI.isCall() ||
          MI.isInlineAsm())
        return false;
      // Uses in the instruction that redefines Reg read the renamed value.
      if (MO.isDef()) {
        Redefined = true;
        continue;
      }
      if (!MO.isRenamable())
        return false;
      Range.Uses.push_back(&MO);
      if (isQueuedFPOp(MI))
        Range.LastReadDist = Dist;
    }
    FoundRedef = Redefined;
    if (FoundRedef)
      Range.End = &MI;
  }
  // A value that reaches the end of the block must not be live out.
  if (!FoundRedef) {
    if (!LiveOuts.available(Reg))
      return false;
    Range.End = Range.Uses.empty() ? &Def : Range.Uses.back()->getParent();
  }
  return true;
}

/// Drop the debug locations after Def that refer to the previous value of
/// NewReg, up to where it is redefined.
static void dropStaleDebugValues(MachineInstr &Def, MCRegister NewReg,
                                 const TargetRegisterInfo &TRI) {
  LiveRegUnits Stale(TRI);
  Stale.addReg(NewReg);
  for (MachineBasicBlock::iterator I = std::next(Def.getIterator()),
                                   E = Def.getParent()->end();
       I != E && !Stale.empty(); ++I) {
    MachineInstr &MI = *I;
    if (MI.isDebugValue()) {
      if (any_of(MI.debug_operands(), [&](const MachineOperand &MO) {
            return MO.isReg() && MO.getReg() && !Stale.available(MO.getReg());
          }))
        MI.setDebugValueUndef();
      continue;
    }
    for (const MachineOperand &MO : MI.operands()) {
      if (MO.isRegMask())
        Stale.removeRegsNotPreserved(MO.getRegMask());
      else if (MO.isReg() && MO.getReg() && MO.isDef())
        Stale.removeReg(MO.getReg());
    }
  }
}

/// Rename the value that the FP load Def defines to the first register of the
/// same class that is free over its range and was not read recently. Pos is
/// the position of Def, and BlockLength the number of instructions in its
/// block. Return true if the value was renamed.
bool FPWARRenamer::tryRename(MachineInstr &Def, const LiveRegUnits &LiveOuts,
                             ArrayRef<int> LastRead, int Pos, int BlockLength) {
  MachineOperand &DefMO = Def.getOperand(0);
  MCRegister Reg = DefMO.getReg().asMCReg();
  const TargetRegisterClass *RC = TII->getRegClass(Def.getDesc(), 0);
  if (!RC || !DefMO.isRenamable())
    return false;

  // The load must not define a wider register that contains Reg as well.
  if (any_of(Def.implicit_operands(), [&](const MachineOperand &MO) {
        return MO.isReg() && MO.getReg() && TRI->regsOverlap(MO.getReg(), Reg);
      }))
    return false;

  RenameRange Range;
  if (!collectRenameRange(Def, Reg, LiveOuts, Range))
    return false;

  // The last queued FP read of the value moves to the new register and is
  // followed by the loads at the top of the successors. In a single-block
  // loop, these are the loads of the next iteration.
  LiveRegUnits LoadedNext(*TRI);
  if (Range.LastReadDist) {
    MachineBasicBlock &MBB = *Def.getParent();
    // Distance from the read to the start of a successor.
    int SuccDist = BlockLength - (Pos + Range.LastReadDist);
    // If that read is the one that Def follows, Def follows it in the new
    // register as well.
    if (MBB.isSuccessor(&MBB) && lastRead(*TRI, LastRead, Reg) == -SuccDist)
      return false;
    // Prefer a register that no load writes within the window after the read.
    // In a single-block loop, stop at Def, since the loads after it see the
    // read when they are reached.
    for (const MachineBasicBlock *Succ : MBB.successors()) {
      int Dist = SuccDist;
      for (const MachineInstr &MI : *Succ) {
        if (Dist > FPWARWindow || &MI == &Def)
          break;
        if (!takesPosition(MI))
          continue;
        if (isFPLoad(MI))
          LoadedNext.addReg(MI.getOperand(0).getReg().asMCReg());
        ++Dist;
      }
    }
  }

  // Try the registers that the register allocator uses least first.
  MCRegister NewReg;
  for (MCPhysReg Cand : reverse(RC->getRegisters())) {
    if (readRecently(*TRI, LastRead, Cand, Pos) ||
        TRI->regsOverlap(Cand, Reg) || !MRI->isAllocatable(Cand) ||
        !isAvailableForRange(Def, Range.End, Cand, LiveOuts))
      continue;
    bool Fits = all_of(Range.Uses, [&](MachineOperand *MO) {
      const MachineInstr &MI = *MO->getParent();
      const TargetRegisterClass *UseRC =
          TII->getRegClass(MI.getDesc(), MO->getOperandNo());
      return UseRC && UseRC->contains(Cand);
    });
    if (!Fits)
      continue;
    // Otherwise take the first register that fits.
    if (!NewReg)
      NewReg = Cand;
    if (LoadedNext.available(Cand)) {
      NewReg = Cand;
      break;
    }
  }
  if (!NewReg)
    return false;

  LLVM_DEBUG(dbgs() << "Renaming " << printReg(Reg, TRI) << " to "
                    << printReg(NewReg, TRI) << " in " << Def);
  if (Def.getMF()->getFunction().getSubprogram())
    dropStaleDebugValues(Def, NewReg, *TRI);
  // setReg clears the renamable flag.
  DefMO.setReg(NewReg);
  DefMO.setIsRenamable();
  for (MachineOperand *MO : Range.Uses) {
    MO->setReg(NewReg);
    MO->setIsRenamable();
  }
  // Debug locations follow the value.
  MRI->updateDbgUsersToReg(Reg, NewReg, Range.DebugUsers);
  ++NumRenamed;
  return true;
}

/// Rename the FP loads in MBB that follow a queued FP read of the register
/// they write, in MBB or at the end of a predecessor. Return true if MBB was
/// changed.
bool FPWARRenamer::processBlock(MachineBasicBlock &MBB) {
  if (none_of(MBB, isFPLoad))
    return false;

  LiveRegUnits LiveOuts(*TRI);
  LiveOuts.addLiveOuts(MBB);

  // Position of the most recent queued FP read of each register unit. Start
  // with the reads at the end of the predecessors, at their negative distance
  // from the start of the block.
  SmallVector<int, 0> LastRead(TRI->getNumRegUnits(), NoRead);
  for (const MachineBasicBlock *Pred : MBB.predecessors()) {
    int ReadPos = 0;
    for (const MachineInstr &MI : reverse(*Pred)) {
      if (!takesPosition(MI))
        continue;
      if (--ReadPos < -FPWARWindow)
        break;
      if (isQueuedFPOp(MI))
        for (const MachineOperand &MO : MI.explicit_uses())
          if (MO.isReg() && MO.getReg() && isFPReg(MO.getReg()))
            for (MCRegUnit U : TRI->regunits(MO.getReg())) {
              int &Read = LastRead[static_cast<unsigned>(U)];
              Read = std::max(Read, ReadPos);
            }
    }
  }
  int BlockLength = count_if(MBB, takesPosition);
  bool Changed = false;
  int Pos = 0;
  for (MachineInstr &MI : MBB) {
    if (MI.isDebugInstr())
      continue;
    if (isFPLoad(MI) &&
        readRecently(*TRI, LastRead, MI.getOperand(0).getReg().asMCReg(), Pos))
      Changed |= tryRename(MI, LiveOuts, LastRead, Pos, BlockLength);
    // Record the reads last, since an instruction does not stall on its own.
    if (isQueuedFPOp(MI))
      for (const MachineOperand &MO : MI.explicit_uses())
        if (MO.isReg() && MO.getReg() && isFPReg(MO.getReg()))
          for (MCRegUnit U : TRI->regunits(MO.getReg()))
            LastRead[static_cast<unsigned>(U)] = Pos;
    if (takesPosition(MI))
      ++Pos;
  }
  return Changed;
}

bool FPWARRenamer::run(MachineFunction &MF) {
  const SparcSubtarget &ST = MF.getSubtarget<SparcSubtarget>();
  // The renaming costs nothing on a LEON FPU that does not have the stall.
  if (!ST.isLeon())
    return false;
  TRI = ST.getRegisterInfo();
  TII = ST.getInstrInfo();
  MRI = &MF.getRegInfo();

#ifndef NDEBUG
  // A callee-saved register that the function does not save must not be used.
  for (const MCPhysReg *CSR = MRI->getCalleeSavedRegs(); *CSR; ++CSR)
    assert(!isFPReg(*CSR) && "unexpected callee-saved FP register");
#endif

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF)
    Changed |= processBlock(MBB);
  return Changed;
}
