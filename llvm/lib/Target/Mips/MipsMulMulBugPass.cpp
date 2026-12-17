//===- MipsMulMulBugPass.cpp - Mips VR4300 mulmul bugfix pass -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Early revisions of the VR4300 have a hardware bug where two consecutive
// multiplications can produce an incorrect result in the second multiply.
//
// This pass scans for mul instructions in each basic block and inserts
// a nop whenever the following conditions are met:
//
// - The current instruction is a single or double-precision floating-point
//   mul instruction.
// - The next instruction is a mul instruction (any kind).
//
// An instruction of any kind between the two multiplications, including a
// branch, avoids the bug.
//
// If the mul is the last instruction of a block that falls through, the next
// instruction is the first one of the following block.
//
// The pass runs after the delay slot filler, so that it sees the final order
// of instructions. The filler does not put FP multiplications into delay slots
// when this workaround is enabled, so execution never goes from a mul straight
// to a branch target.
//===----------------------------------------------------------------------===//

#include "Mips.h"
#include "MipsInstrInfo.h"
#include "MipsSubtarget.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/Analysis.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"
#include "llvm/Target/TargetMachine.h"

#define DEBUG_TYPE "mips-mulmul-bug-fix"

using namespace llvm;

namespace {

class MipsMulMulBugFixLegacy : public MachineFunctionPass {
public:
  MipsMulMulBugFixLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "Mips VR4300 mulmul bugfix"; }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  static char ID;
};

} // namespace

INITIALIZE_PASS(MipsMulMulBugFixLegacy, "mips-mulmul-bug-fix",
                "Mips VR4300 mulmul bugfix", false, false)

char MipsMulMulBugFixLegacy::ID = 0;

static bool isFirstMul(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case Mips::FMUL_S:
  case Mips::FMUL_D:
  case Mips::FMUL_D32:
  case Mips::FMUL_D64:
    return true;
  default:
    return false;
  }
}

static bool isSecondMul(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case Mips::MUL:
  case Mips::FMUL_S:
  case Mips::FMUL_D:
  case Mips::FMUL_D32:
  case Mips::FMUL_D64:
  case Mips::MULT:
  case Mips::MULTu:
  case Mips::DMULT:
  case Mips::DMULTu:
  // Integer multiplies stay pseudos until they are emitted.
  case Mips::PseudoMULT:
  case Mips::PseudoMULTu:
  case Mips::PseudoDMULT:
  case Mips::PseudoDMULTu:
    return true;
  default:
    return false;
  }
}

static bool fixMulMulBB(MachineBasicBlock &MBB, const MipsInstrInfo &MipsII) {
  bool Modified = false;

  MachineBasicBlock::instr_iterator NextMII;

  // Iterate through the instructions in the basic block
  for (MachineBasicBlock::instr_iterator MII = MBB.instr_begin(),
                                         E = MBB.instr_end();
       MII != E; MII = NextMII) {

    NextMII = next_nodbg(MII, E);

    // Trigger when the current instruction is a mul and the next instruction
    // is a mul too.
    if (NextMII != E && isFirstMul(*MII) && isSecondMul(*NextMII)) {
      LLVM_DEBUG(dbgs() << "Found mulmul!\n");

      const MCInstrDesc &NewMCID = MipsII.get(Mips::NOP);
      BuildMI(MBB, NextMII, DebugLoc(), NewMCID);
      Modified = true;
    }
  }

  // A block that ends with a mul has no terminator, so it falls through to
  // the next block in the layout. Check that block's first instruction too.
  const MachineInstr *Last = nullptr;
  for (const MachineInstr &MI : llvm::reverse(MBB.instrs()))
    if (!MI.isMetaInstruction()) {
      Last = &MI;
      break;
    }
  if (!Last || !isFirstMul(*Last))
    return Modified;

  const MachineInstr *NextBlockFirst = nullptr;
  MachineFunction &MF = *MBB.getParent();
  for (auto Next = std::next(MBB.getIterator()); Next != MF.end(); ++Next) {
    auto I = llvm::find_if(Next->instrs(), [](MachineInstr &MI) {
      return !MI.isMetaInstruction();
    });
    if (I == Next->instr_end())
      continue; // Empty block: look at the one after it.
    NextBlockFirst = &*I;
    break;
  }
  if (NextBlockFirst && isSecondMul(*NextBlockFirst)) {
    LLVM_DEBUG(dbgs() << "Found mulmul across a fall-through!\n");
    BuildMI(MBB, MBB.end(), DebugLoc(), MipsII.get(Mips::NOP));
    Modified = true;
  }

  return Modified;
}

static bool fixMulMulBugInMF(MachineFunction &MF) {
  const MipsInstrInfo &MipsII =
      *static_cast<const MipsInstrInfo *>(MF.getSubtarget().getInstrInfo());

  bool Modified = false;

  for (auto &MBB : MF)
    Modified |= fixMulMulBB(MBB, MipsII);

  return Modified;
}

FunctionPass *llvm::createMipsMulMulBugFixLegacyPass() {
  return new MipsMulMulBugFixLegacy();
}

bool MipsMulMulBugFixLegacy::runOnMachineFunction(MachineFunction &MF) {
  return fixMulMulBugInMF(MF);
}

PreservedAnalyses
MipsMulMulBugFixPass::run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM) {
  return fixMulMulBugInMF(MF) ? getMachineFunctionPassPreservedAnalyses()
                                    .preserveSet<CFGAnalyses>()
                              : PreservedAnalyses::all();
}
