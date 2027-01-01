//===-- BPFMIForwardReloads.cpp - Forward spilled values to reloads -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Replace a reload from a spill slot with a copy from a register that still
// holds the slot's value, set by an earlier reload or by the spill itself.
//
// The verifier narrows the range of a register on a conditional jump, but
// older verifiers do not narrow the stack slot the register was loaded from.
// A value that is reloaded, bounds-checked and reloaded again for its use
// reaches the use without the range the check proved:
//
//   w1 = *(u32 *)(r10 - 8)
//   if w1 > 254 goto LBB0_2
//   w4 = *(u32 *)(r10 - 8)
//
// Copying w1 into w4 instead keeps the range, and replaces a load with a move.
//
// Values are followed through extended basic blocks: a block with a single
// predecessor starts with what is known at the end of that predecessor. Spill
// stores are never removed, as they can carry a narrower range into the slot.
//
//===----------------------------------------------------------------------===//

#include "BPF.h"
#include "BPFInstrInfo.h"
#include "BPFSubtarget.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachinePassManager.h"

using namespace llvm;

#define DEBUG_TYPE "bpf-mi-forward-reloads"

STATISTIC(NumForwarded, "Number of reloads replaced with a copy");
STATISTIC(NumRemoved, "Number of reloads removed");

namespace {

// Reg holds the value of spill slot FI since Def, a reload or a spill.
struct SlotValue {
  int FI;
  MCRegister Reg;
  MachineInstr *Def;
};

class BPFMIForwardReloadsImpl {
  MachineFunction *MF = nullptr;
  const BPFInstrInfo *TII = nullptr;
  const TargetRegisterInfo *TRI = nullptr;
  const MachineFrameInfo *MFI = nullptr;
  const uint32_t *CallPreserved = nullptr;
  SmallPtrSet<MachineBasicBlock *, 8> NewLiveIns;

  void clobber(SmallVectorImpl<SlotValue> &Avail, MCRegister Reg) const;
  void extendLiveRange(const SlotValue &V, MachineInstr &Use);
  bool forwardInBlock(MachineBasicBlock &MBB,
                      SmallVectorImpl<SlotValue> &Avail);

public:
  bool run(MachineFunction &Fn);
};

void BPFMIForwardReloadsImpl::clobber(SmallVectorImpl<SlotValue> &Avail,
                                      MCRegister Reg) const {
  erase_if(Avail,
           [&](const SlotValue &V) { return TRI->regsOverlap(V.Reg, Reg); });
}

// Make V.Reg live from V.Def to Use. Values only flow into blocks with a single
// predecessor, so the blocks in between form a chain.
void BPFMIForwardReloadsImpl::extendLiveRange(const SlotValue &V,
                                              MachineInstr &Use) {
  MachineBasicBlock *DefMBB = V.Def->getParent();
  MachineBasicBlock *MBB = Use.getParent();
  MachineBasicBlock::iterator End = Use.getIterator();
  while (true) {
    MachineBasicBlock::iterator Begin =
        MBB == DefMBB ? V.Def->getIterator() : MBB->begin();
    for (MachineInstr &MI : make_range(Begin, End))
      MI.clearRegisterKills(V.Reg, TRI);
    if (MBB == DefMBB)
      break;
    if (none_of(MBB->liveins(), [&](const auto &LI) {
          return TRI->isSubRegisterEq(LI.PhysReg, V.Reg);
        })) {
      MBB->addLiveIn(V.Reg);
      NewLiveIns.insert(MBB);
    }
    MBB = *MBB->pred_begin();
    End = MBB->end();
  }
  if (MachineOperand *MO = V.Def->findRegisterDefOperand(V.Reg, TRI))
    MO->setIsDead(false);
}

bool BPFMIForwardReloadsImpl::forwardInBlock(
    MachineBasicBlock &MBB, SmallVectorImpl<SlotValue> &Avail) {
  bool Changed = false;
  for (MachineInstr &MI : make_early_inc_range(MBB)) {
    if (MI.isDebugInstr())
      continue;
    if (MI.isBundled()) {
      Avail.clear();
      continue;
    }

    int FI;
    Register Dst = TII->isLoadFromStackSlot(MI, FI);
    if (Dst && MFI->isSpillSlotObjectIndex(FI)) {
      const TargetRegisterClass *RC = TRI->getMinimalPhysRegClass(Dst);
      auto *It = find_if(Avail, [&](const SlotValue &V) {
        return V.FI == FI && TRI->getMinimalPhysRegClass(V.Reg) == RC;
      });
      if (It == Avail.end()) {
        clobber(Avail, Dst);
        Avail.push_back({FI, Dst, &MI});
        continue;
      }

      SlotValue V = *It;
      LLVM_DEBUG(dbgs() << "Forwarding " << printReg(V.Reg, TRI) << " from "
                        << *V.Def << "  to " << MI);
      extendLiveRange(V, MI);
      Changed = true;
      if (V.Reg == Dst.asMCReg() && !MI.peekDebugInstrNum()) {
        MI.eraseFromParent();
        ++NumRemoved;
        continue;
      }
      MachineInstr *Copy =
          BuildMI(MBB, MI, MI.getDebugLoc(), TII->get(TargetOpcode::COPY), Dst)
              .addReg(V.Reg)
              .getInstr();
      MF->substituteDebugValuesForInst(MI, *Copy, /*MaxOperand=*/1);
      MI.eraseFromParent();
      ++NumForwarded;
      clobber(Avail, Dst);
      Avail.push_back({FI, Dst, Copy});
      continue;
    }

    Register Src = TII->isStoreToStackSlot(MI, FI);
    if (Src && MFI->isSpillSlotObjectIndex(FI)) {
      erase_if(Avail, [&](const SlotValue &V) { return V.FI == FI; });
      Avail.push_back({FI, Src, &MI});
      continue;
    }

    // A bpf_fastcall call preserves caller-saved registers in its regmask only
    // because a spill and a fill are added around it before emission, which
    // costs more than the reload this would save.
    if (MI.isCall())
      erase_if(Avail, [&](const SlotValue &V) {
        return MachineOperand::clobbersPhysReg(CallPreserved, V.Reg);
      });

    for (const MachineOperand &MO : MI.operands()) {
      if (MO.isRegMask())
        erase_if(Avail,
                 [&](const SlotValue &V) { return MO.clobbersPhysReg(V.Reg); });
      else if (MO.isReg() && MO.isDef() && MO.getReg())
        clobber(Avail, MO.getReg().asMCReg());
      else if (MO.isFI() && MI.mayStore())
        erase_if(Avail,
                 [&](const SlotValue &V) { return V.FI == MO.getIndex(); });
    }
  }
  return Changed;
}

bool BPFMIForwardReloadsImpl::run(MachineFunction &Fn) {
  MF = &Fn;
  TII = MF->getSubtarget<BPFSubtarget>().getInstrInfo();
  TRI = MF->getSubtarget<BPFSubtarget>().getRegisterInfo();
  MFI = &MF->getFrameInfo();
  if (!MFI->hasStackObjects())
    return false;
  CallPreserved = TRI->getCallPreservedMask(*MF, CallingConv::C);

  DenseMap<const MachineBasicBlock *, SmallVector<SlotValue, 8>> AtEnd;
  bool Changed = false;
  for (MachineBasicBlock *MBB :
       ReversePostOrderTraversal<MachineFunction *>(MF)) {
    SmallVector<SlotValue, 8> Avail;
    // EH pads and asm goto targets are not entered from the predecessor's end.
    if (MBB->pred_size() == 1 && !MBB->isEHPad() &&
        !MBB->isInlineAsmBrIndirectTarget()) {
      auto It = AtEnd.find(*MBB->pred_begin());
      if (It != AtEnd.end())
        Avail = It->second;
    }
    Changed |= forwardInBlock(*MBB, Avail);
    AtEnd[MBB] = std::move(Avail);
  }
  for (MachineBasicBlock *MBB : NewLiveIns)
    MBB->sortUniqueLiveIns();
  NewLiveIns.clear();
  return Changed;
}

class BPFMIForwardReloadsLegacy : public MachineFunctionPass {
public:
  static char ID;
  BPFMIForwardReloadsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (skipFunction(MF.getFunction()))
      return false;
    return BPFMIForwardReloadsImpl().run(MF);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }
};

} // namespace

char BPFMIForwardReloadsLegacy::ID = 0;
INITIALIZE_PASS(BPFMIForwardReloadsLegacy, DEBUG_TYPE,
                "BPF Forward Spilled Values to Reloads", false, false)

FunctionPass *llvm::createBPFMIForwardReloadsLegacyPass() {
  return new BPFMIForwardReloadsLegacy();
}

PreservedAnalyses
BPFMIForwardReloadsPass::run(MachineFunction &MF,
                             MachineFunctionAnalysisManager &MFAM) {
  if (!BPFMIForwardReloadsImpl().run(MF))
    return PreservedAnalyses::all();
  return getMachineFunctionPassPreservedAnalyses().preserveSet<CFGAnalyses>();
}
