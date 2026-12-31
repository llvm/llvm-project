//===-- RISCVLateBranchOpt.cpp - Late Stage Branch Optimization -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This pass folds conditional branches with known outcomes into unconditional
/// branches or fallthroughs. When optimizing for size, it can also replace a
/// small constant load before BEQ or BNE with an ADDI that subtracts the
/// constant in place, allowing the branch to use C.BEQZ or C.BNEZ.
///
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"
#include "llvm/Support/MathExtras.h"

using namespace llvm;

#define RISCV_LATE_BRANCH_OPT_NAME "RISC-V Late Branch Optimisation Pass"

namespace {

struct RISCVLateBranchOptLegacy : public MachineFunctionPass {
  static char ID;

  RISCVLateBranchOptLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return RISCV_LATE_BRANCH_OPT_NAME; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }

  bool runOnMachineFunction(MachineFunction &Fn) override;
};
} // namespace

char RISCVLateBranchOptLegacy::ID = 0;
INITIALIZE_PASS(RISCVLateBranchOptLegacy, "riscv-late-branch-opt",
                RISCV_LATE_BRANCH_OPT_NAME, false, false)

// Find the LI (ADDI from x0) that provides the value of Reg at Br, skipping
// over instructions that neither read nor write Reg.
static MachineInstr *findSmallImmLoad(MachineBasicBlock::iterator Br,
                                      Register Reg,
                                      const TargetRegisterInfo &TRI) {
  MachineBasicBlock &MBB = *Br->getParent();
  for (MachineInstr &MI : make_range(std::next(Br.getReverse()), MBB.rend())) {
    if (MI.isDebugOrPseudoInstr() ||
        (!MI.readsRegister(Reg, &TRI) && !MI.modifiesRegister(Reg, &TRI)))
      continue;

    if (!RISCVInstrInfo::isNonZeroLoadImmediate(MI) ||
        MI.getNumImplicitOperands() != 0 || MI.getOperand(0).getReg() != Reg)
      return nullptr;

    // Imm must fit C.LI and -Imm must fit C.ADDI. This keeps the sequence
    // size-neutral when the branch target is out of compressed range.
    int64_t Imm = MI.getOperand(2).getImm();
    return isInt<6>(Imm) && isInt<6>(-Imm) ? &MI : nullptr;
  }
  return nullptr;
}

static bool foldSmallImmBranch(MachineBasicBlock &MBB,
                               const RISCVInstrInfo &TII) {
  auto Br = MBB.getFirstTerminator();
  if (Br == MBB.begin() || Br == MBB.end() || Br->getNumImplicitOperands() != 0)
    return false;

  const MachineRegisterInfo &MRI = MBB.getParent()->getRegInfo();
  const TargetRegisterInfo &TRI = *MRI.getTargetRegisterInfo();

  // Either branch operand can hold the immediate.
  unsigned ImmIdx = 0;
  MachineInstr *LI = findSmallImmLoad(Br, Br->getOperand(0).getReg(), TRI);
  if (!LI) {
    ImmIdx = 1;
    LI = findSmallImmLoad(Br, Br->getOperand(1).getReg(), TRI);
  }
  if (!LI)
    return false;
  int64_t Imm = LI->getOperand(2).getImm();

  // The other operand must be in x8-x15 for C.BEQZ or C.BNEZ.
  Register ImmReg = LI->getOperand(0).getReg();
  const MachineOperand &SrcOp = Br->getOperand(1 - ImmIdx);
  Register Src = SrcOp.getReg();
  if (Src == ImmReg || !RISCV::GPRCRegClass.contains(Src) ||
      !ImmReg.isPhysical())
    return false;

  // Both registers must be available after the comparison. Account for
  // successor live-ins and uses by any following terminator.
  LivePhysRegs Live(TRI);
  Live.addLiveOuts(MBB);
  for (const MachineInstr &MI : make_range(MBB.rbegin(), Br.getReverse()))
    Live.stepBackward(MI);
  if (!Live.available(MRI, Src) || !Live.available(MRI, ImmReg))
    return false;

  // Salvage debug uses of ImmReg between its definition and the branch.
  for (MachineInstr &MI :
       make_range(std::next(MachineBasicBlock::iterator(LI)), Br)) {
    if (!MI.isDebugInstr() || MI.isDebugEntryValue())
      continue;
    for (MachineOperand &MO : MI.operands()) {
      if (!MO.isReg() || !TRI.regsOverlap(MO.getReg(), ImmReg))
        continue;
      // Only a direct use of the whole register denotes Imm itself.
      if (MO.getReg() == ImmReg && MI.isDebugValue() &&
          !MI.isIndirectDebugValue())
        MO.ChangeToImmediate(Imm);
      else
        MO.setReg(0);
    }
  }

  // Subtract Imm in place at the branch so earlier debug uses still see Src.
  BuildMI(MBB, Br, Br->getDebugLoc(), TII.get(RISCV::ADDI), Src)
      .add(SrcOp)
      .addImm(-Imm);

  // Compare the difference with zero and drop the original LI.
  Br->getOperand(0).ChangeToRegister(Src, /*isDef=*/false, /*isImp=*/false,
                                     /*isKill=*/true);
  Br->getOperand(1).ChangeToRegister(RISCV::X0, /*isDef=*/false);
  LI->eraseFromParent();
  return true;
}

static bool runLateBranchOptOnMBB(MachineBasicBlock &MBB,
                                  const RISCVInstrInfo *RII,
                                  bool CompressBranches) {
  MachineBasicBlock *TBB, *FBB;
  SmallVector<MachineOperand, 4> Cond;
  if (RII->analyzeBranch(MBB, TBB, FBB, Cond, /*AllowModify=*/false))
    return false;

  if (!TBB || Cond.size() != 3)
    return false;

  unsigned Opc = Cond[0].getImm();
  RISCVCC::CondCode CC = RISCVInstrInfo::getCondFromBranchOpc(Opc);
  assert(CC != RISCVCC::COND_INVALID);

  MachineRegisterInfo &MRI = MBB.getParent()->getRegInfo();

  // Try and convert a conditional branch that can be evaluated statically
  // into an unconditional branch.
  int64_t C0, C1;
  if (!RISCVInstrInfo::isFromLoadImm(MRI, Cond[1], C0) ||
      !RISCVInstrInfo::isFromLoadImm(MRI, Cond[2], C1))
    return CompressBranches && (Opc == RISCV::BEQ || Opc == RISCV::BNE) &&
           foldSmallImmBranch(MBB, *RII);

  MachineBasicBlock *Folded =
      RISCVInstrInfo::evaluateCondBranch(CC, C0, C1) ? TBB : FBB;

  // At this point, its legal to optimize.
  RII->removeBranch(MBB);

  // Only need to insert a branch if we're not falling through.
  if (Folded) {
    DebugLoc DL = MBB.findBranchDebugLoc();
    RII->insertBranch(MBB, Folded, nullptr, {}, DL);
  }

  // Update the successors. Remove them all and add back the correct one.
  while (!MBB.succ_empty())
    MBB.removeSuccessor(MBB.succ_end() - 1);

  // If it's a fallthrough, we need to figure out where MBB is going.
  if (!Folded) {
    MachineFunction::iterator Fallthrough = ++MBB.getIterator();
    if (Fallthrough != MBB.getParent()->end())
      MBB.addSuccessor(&*Fallthrough);
  } else
    MBB.addSuccessor(Folded);

  return true;
}

static bool runLateBranchOptOnMF(MachineFunction &Fn) {
  auto &ST = Fn.getSubtarget<RISCVSubtarget>();
  const RISCVInstrInfo *RII = ST.getInstrInfo();

  bool CompressBranches = Fn.getFunction().hasOptSize() && ST.hasStdExtZca() &&
                          Fn.getRegInfo().tracksLiveness();
  bool Changed = false;
  for (MachineBasicBlock &MBB : Fn)
    Changed |= runLateBranchOptOnMBB(MBB, RII, CompressBranches);
  return Changed;
}

FunctionPass *llvm::createRISCVLateBranchOptLegacyPass() {
  return new RISCVLateBranchOptLegacy();
}

bool RISCVLateBranchOptLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return runLateBranchOptOnMF(MF);
}

PreservedAnalyses
RISCVLateBranchOptPass::run(MachineFunction &MF,
                            MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);

  return runLateBranchOptOnMF(MF) ? getMachineFunctionPassPreservedAnalyses()
                                  : PreservedAnalyses::all();
}
