//===- AMDGPUAlignWideVALURuns.cpp - Align runs of 8-byte VALU ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// GFX9 fetches instructions in aligned 32-byte windows. In a run of 8-byte
/// instructions that starts at an address of 4 mod 8, every fourth instruction
/// crosses a window boundary, and each window holds only three whole
/// instructions. When these instructions issue at full rate, the wave waits
/// for the next window before every crossing.
///
/// This pass finds long runs of full-rate 8-byte VALU instructions in loops
/// and aligns the start of each run to 8 bytes. The alignment is resolved on
/// the final layout, so it costs at most one s_nop and nothing when the run is
/// already aligned. It runs after all passes that insert instructions inside
/// such runs (waitcnt insertion, hazard recognition).
///
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/TargetSchedule.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-align-wide-valu-runs"

STATISTIC(NumRunsAligned, "Number of VALU runs aligned to 8 bytes");

static cl::opt<unsigned> MinRunLength(
    "amdgpu-align-wide-valu-runs-min",
    cl::desc("Minimum number of consecutive full-rate 8-byte VALU "
             "instructions in a loop to align to 8 bytes (0 disables)"),
    cl::init(16), cl::Hidden);

namespace {

class AMDGPUAlignWideVALURuns {
  const SIInstrInfo *TII = nullptr;
  const MachineLoopInfo *MLI = nullptr;
  TargetSchedModel SchedModel;

  // The GFX9 scheduling model encodes the issue rate of a VALU as its latency,
  // so a latency of 1 means full rate.
  bool isFullRateWideVALU(const MachineInstr &MI) const {
    return SIInstrInfo::isVALU(MI, /*AllowLDSDMA=*/false) &&
           TII->getInstSizeInBytes(MI) == 8 &&
           SchedModel.computeInstrLatency(&MI) <= 1;
  }

  bool alignRun(MachineBasicBlock &MBB, MachineInstr &First) const;

public:
  static bool shouldRun(const MachineFunction &MF);
  bool run(MachineFunction &MF, const MachineLoopInfo &LI);
};

} // end anonymous namespace

bool AMDGPUAlignWideVALURuns::alignRun(MachineBasicBlock &MBB,
                                       MachineInstr &First) const {
  // Meta instructions before the run move with it, so that debug info does
  // not change where the block is split.
  MachineBasicBlock::iterator Start = First.getIterator();
  while (Start != MBB.begin() && std::prev(Start)->isMetaInstruction())
    --Start;

  MachineFunction &MF = *MBB.getParent();
  bool TracksLiveness = MF.getProperties().hasTracksLiveness();
  MachineBasicBlock *RunMBB = &MBB;
  if (Start != MBB.begin()) {
    RunMBB = MBB.splitAt(*std::prev(Start), TracksLiveness);
  } else if (MBB.getAlignment() >= Align(8)) {
    // The padding before the run is at most Align - 4 bytes. If the cap of the
    // existing alignment can skip it, move that alignment to an empty block
    // before MBB and align MBB itself. Both paddings then precede the label
    // that branches to MBB target, and run only on fallthrough entry.
    Align A = MBB.getAlignment();
    unsigned MaxBytes = MBB.getMaxBytesForAlignment();
    if (!MaxBytes || MaxBytes >= A.value() - 4)
      return false;
    if (&MBB == &MF.front())
      return false;
    MachineBasicBlock *Prev = MBB.getPrevNode();
    bool FallsThrough = Prev->getFallThrough() == &MBB;
    // Padding on a fallthrough edge inside the loop would run every iteration.
    // A branch from Prev to MBB, including asm goto, would bypass the new
    // block.
    if (FallsThrough &&
        (MLI->getLoopFor(&MBB)->contains(Prev) ||
         any_of(Prev->instrs(), [&](const MachineInstr &MI) {
           return any_of(MI.operands(), [&](const MachineOperand &MO) {
             return MO.isMBB() && MO.getMBB() == &MBB;
           });
         })))
      return false;
    MachineBasicBlock *PadMBB = MF.CreateMachineBasicBlock(MBB.getBasicBlock());
    MF.insert(MBB.getIterator(), PadMBB);
    PadMBB->setAlignment(A, MaxBytes);
    if (FallsThrough) {
      Prev->replaceSuccessor(&MBB, PadMBB);
      PadMBB->addSuccessor(&MBB);
      if (TracksLiveness)
        for (const MachineBasicBlock::RegisterMaskPair &LI : MBB.liveins())
          PadMBB->addLiveIn(LI);
    }
  }

  RunMBB->setAlignment(Align(8), /*MaxBytes=*/0);
  ++NumRunsAligned;
  LLVM_DEBUG(dbgs() << "Align run at " << First);
  return true;
}

bool AMDGPUAlignWideVALURuns::shouldRun(const MachineFunction &MF) {
  return MinRunLength &&
         MF.getSubtarget<GCNSubtarget>().hasFetchWindowSplitPenalty() &&
         !MF.getFunction().hasOptSize();
}

bool AMDGPUAlignWideVALURuns::run(MachineFunction &MF,
                                  const MachineLoopInfo &LI) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  TII = ST.getInstrInfo();
  MLI = &LI;
  SchedModel.init(&ST);

  SmallVector<std::pair<MachineBasicBlock *, MachineInstr *>, 8> Runs;
  for (MachineBasicBlock &MBB : MF) {
    if (!MLI->getLoopFor(&MBB) ||
        any_of(MBB.instrs(),
               [](const MachineInstr &MI) { return MI.isInlineAsm(); }))
      continue;
    MachineInstr *First = nullptr;
    unsigned Len = 0;
    for (MachineInstr &MI : MBB) {
      if (MI.isMetaInstruction())
        continue;
      if (isFullRateWideVALU(MI)) {
        if (!Len++)
          First = &MI;
        continue;
      }
      if (Len >= MinRunLength)
        Runs.push_back({&MBB, First});
      Len = 0;
    }
    if (Len >= MinRunLength)
      Runs.push_back({&MBB, First});
  }

  // Split from the last run to the first, so that a split never moves a run
  // that is still to be processed out of its recorded block.
  bool Changed = false;
  for (auto [MBB, First] : reverse(Runs))
    Changed |= alignRun(*MBB, *First);
  return Changed;
}

namespace {

class AMDGPUAlignWideVALURunsLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUAlignWideVALURunsLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "AMDGPU Align Wide VALU Runs";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<MachineLoopInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (skipFunction(MF.getFunction()) ||
        !AMDGPUAlignWideVALURuns::shouldRun(MF))
      return false;
    return AMDGPUAlignWideVALURuns().run(
        MF, getAnalysis<MachineLoopInfoWrapperPass>().getLI());
  }
};

} // end anonymous namespace

char AMDGPUAlignWideVALURunsLegacy::ID = 0;

char &llvm::AMDGPUAlignWideVALURunsID = AMDGPUAlignWideVALURunsLegacy::ID;

INITIALIZE_PASS_BEGIN(AMDGPUAlignWideVALURunsLegacy, DEBUG_TYPE,
                      "AMDGPU Align Wide VALU Runs", false, false)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_END(AMDGPUAlignWideVALURunsLegacy, DEBUG_TYPE,
                    "AMDGPU Align Wide VALU Runs", false, false)

PreservedAnalyses
AMDGPUAlignWideVALURunsPass::run(MachineFunction &MF,
                                 MachineFunctionAnalysisManager &MFAM) {
  if (!AMDGPUAlignWideVALURuns::shouldRun(MF) ||
      !AMDGPUAlignWideVALURuns().run(MF,
                                     MFAM.getResult<MachineLoopAnalysis>(MF)))
    return PreservedAnalyses::all();
  return getMachineFunctionPassPreservedAnalyses();
}
