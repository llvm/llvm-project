//===- AArch64WinCFI.cpp - Windows ARM64 unwind range insertion -----------===//
//
// This pass runs after machine block layout and branch relaxation to describe
// shrink-wrapped, handler-free functions as contiguous Windows unwind ranges.
// It tracks where the real prologue's effects remain in force, then inserts
// explicit range-boundary pseudos. Ranges entered with those effects already
// in force receive a copy of its unwind recipe and an end_c marker, describing
// a phantom prologue without emitting additional frame instructions.
//
//===----------------------------------------------------------------------===//

#include "AArch64.h"
#include "AArch64InstrInfo.h"
#include "AArch64MachineFunctionInfo.h"
#include "AArch64Subtarget.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/Support/ErrorHandling.h"
#include <cassert>

using namespace llvm;

#define DEBUG_TYPE "aarch64-win-cfi"

namespace {
class AArch64WinCFILegacy : public MachineFunctionPass {
public:
  static char ID;
  AArch64WinCFILegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }

  StringRef getPassName() const override {
    return "AArch64 Windows unwind range insertion";
  }
};
} // namespace

char AArch64WinCFILegacy::ID = 0;

INITIALIZE_PASS(AArch64WinCFILegacy, DEBUG_TYPE,
                "AArch64 Windows unwind range insertion", false, false)

static SmallPtrSet<const MachineBasicBlock *, 16>
getFramedBlocks(const MachineBasicBlock &Prologue,
                const SmallPtrSetImpl<const MachineBasicBlock *> &Epilogues) {
  SmallPtrSet<const MachineBasicBlock *, 16> FramedBlocks;
  SmallVector<const MachineBasicBlock *, 16> PendingBlocks{&Prologue};
  while (!PendingBlocks.empty()) {
    const MachineBasicBlock *Block = PendingBlocks.pop_back_val();
    if (!FramedBlocks.insert(Block).second || Epilogues.contains(Block))
      continue;
    append_range(PendingBlocks, Block->successors());
  }
  return FramedBlocks;
}

void AArch64InstrInfo::getTailMergeBlockGroups(
    const MachineFunction &MF,
    DenseMap<const MachineBasicBlock *, unsigned> &Groups) const {
  if (!Subtarget.isTargetWindows() || !MF.hasWinCFI() || MF.empty() ||
      MF.getFunction().hasPersonalityFn() || MF.hasEHFunclets())
    return;

  const MachineBasicBlock *Prologue = nullptr;
  SmallPtrSet<const MachineBasicBlock *, 4> Epilogues;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB.instrs()) {
      if (MI.getOpcode() == AArch64::SEH_PrologEnd) {
        // Leave functions with an ordinary entry prologue alone.
        if (&MBB == &MF.front())
          return;
        Prologue = &MBB;
      } else if (MI.getOpcode() == AArch64::SEH_EpilogEnd) {
        Epilogues.insert(&MBB);
      }
    }
  }
  if (!Prologue)
    return;

  // A PC can have only one unwind recipe. Share tails within the framed or
  // frameless region, but keep each epilogue with its implicit terminator.
  for (const MachineBasicBlock *MBB : getFramedBlocks(*Prologue, Epilogues))
    Groups[MBB] = 1;
  unsigned Group = 2;
  for (const MachineBasicBlock *MBB : Epilogues)
    Groups[MBB] = Group++;
}

static void endWinCFIRange(MachineBasicBlock &MBB, const AArch64InstrInfo &TII,
                           MachineBasicBlock::iterator InsertPt) {
  MachineInstr *End =
      BuildMI(MBB, InsertPt, DebugLoc(), TII.get(AArch64::SEH_EndProc));
  // Cover the final terminator too. Bundling the zero-size end marker with
  // it preserves the terminator's CFG properties and keeps the MIR valid.
  if (End->getPrevNode() && End->getPrevNode()->isTerminator())
    End->bundleWithPred();
}

static bool insertWinCFIRanges(MachineFunction &MF) {
  const auto &ST = MF.getSubtarget<AArch64Subtarget>();

  assert(ST.isTargetWindows() &&
         "Windows CFI range insertion requires a Windows target");

  // Without Windows CFI, there is no SEH frame recipe to split into ranges.
  if (!MF.hasWinCFI())
    return false;

  // Leave handler-bearing functions on WinException's existing path until
  // range splitting preserves their language-specific handler data.
  if (MF.getFunction().hasPersonalityFn())
    return false;

  // Funclets have independent frames; this pass describes a single frame.
  if (MF.hasEHFunclets())
    return false;

  // Propagating the prologue's effects through the CFG needs an entry block.
  if (MF.empty())
    return false;

  // Find the physical prologue's SEH marker.
  MachineBasicBlock *PrologueBlock = nullptr;
  SmallPtrSet<const MachineBasicBlock *, 4> EpilogueBlocks;
  for (MachineBasicBlock &MBB : MF) {
    bool HasSEHPrologueInstruction = false;
    for (const MachineInstr &MI : MBB) {
      if (MI.getOpcode() == AArch64::SEH_StartProc)
        reportFatalInternalError(
            "AArch64 Windows unwind range insertion cannot be run twice");
      if (MI.getOpcode() == AArch64::SEH_PrologEnd) {
        if (PrologueBlock)
          reportFatalInternalError(
              "AArch64 Windows unwind range insertion does "
              "not support multiple prologues");
        PrologueBlock = &MBB;
      }
      if (MI.getOpcode() == AArch64::SEH_EpilogEnd)
        EpilogueBlocks.insert(&MBB);
      if (MI.getFlag(MachineInstr::FrameSetup) &&
          AArch64InstrInfo::isSEHInstruction(MI))
        HasSEHPrologueInstruction = true;
    }
    if (HasSEHPrologueInstruction && PrologueBlock != &MBB)
      reportFatalInternalError(
          "AArch64 Windows unwind range insertion found an SEH prologue "
          "instruction outside the physical prologue block");
  }
  if (!PrologueBlock)
    return false;

  auto IsRealInstruction = [](const MachineInstr &MI) {
    return !MI.isMetaInstruction() && !AArch64InstrInfo::isSEHInstruction(MI);
  };

  // Branch folding can merge a shrink-wrapped prologue into the entry block
  // after ordinary instructions creating a prefix that must not be included in
  // the frame. If that happens, then we will need to create an explicit range
  // to include those instructions instead of relying on an implicit range.
  bool NeedsExplicitRange = PrologueBlock != &MF.front();

  // Collect the real prologue's SEH unwind pseudos to copy into phantom
  // prologues later; do not collect the instructions that establish the frame.
  // The first frame-setup instruction also locates the real range's start,
  // excluding any frameless prefix within this block.
  SmallVector<const MachineInstr *, 8> PrologueSEHInstructions;
  auto PrologueStart = PrologueBlock->end();
  for (MachineInstr &MI : *PrologueBlock) {
    if (MI.getOpcode() == AArch64::SEH_PrologEnd)
      break;
    if (!MI.getFlag(MachineInstr::FrameSetup)) {
      if (!NeedsExplicitRange && IsRealInstruction(MI))
        NeedsExplicitRange = true;
      continue;
    }
    if (PrologueStart == PrologueBlock->end()) {
      if (!NeedsExplicitRange)
        return false;
      PrologueStart = MI.getIterator();
    }
    if (AArch64InstrInfo::isSEHInstruction(MI))
      PrologueSEHInstructions.push_back(&MI);
  }
  // No prologue instructions, so nothing to do.
  if (PrologueStart == PrologueBlock->end())
    return false;

  // The framed region starts at the prologue and includes epilogue blocks,
  // but not their successors.
  auto FramedBlocks = getFramedBlocks(*PrologueBlock, EpilogueBlocks);

  // Region membership must agree with the frame state on every reachable edge,
  // including joins with frameless paths and loop backedges.
  SmallPtrSet<const MachineBasicBlock *, 16> ReachableBlocks;
  for (const MachineBasicBlock &Block : MF) {
    bool FrameOnExit =
        FramedBlocks.contains(&Block) && !EpilogueBlocks.contains(&Block);
    for (const MachineBasicBlock *Successor : Block.successors()) {
      bool FrameOnEntry =
          Successor != PrologueBlock && FramedBlocks.contains(Successor);
      if (FrameOnExit == FrameOnEntry)
        continue;
      // Only compute reachability on a mismatch. Dead predecessors do not
      // constrain the frame state of their live successors.
      if (ReachableBlocks.empty())
        ReachableBlocks.insert_range(depth_first(&MF.front()));
      if (ReachableBlocks.contains(&Block))
        reportFatalInternalError(
            "inconsistent Windows ARM64 frame state at CFG join");
    }
  }

  // Group framed blocks into contiguous records in final layout. Other gaps
  // retain leaf-style unwinding.
  const AArch64InstrInfo &TII = *ST.getInstrInfo();
  MachineBasicBlock *PreviousLayoutBlock = nullptr;
  bool RangeStarted = false;
  for (MachineBasicBlock &MBB : MF) {
    bool IsFramed = FramedBlocks.contains(&MBB);
    bool IsPhysicalPrologue = &MBB == PrologueBlock;
    // The physical prologue starts a new record. Otherwise only section
    // boundaries and frameless gaps separate adjacent framed blocks.
    if (RangeStarted &&
        (MBB.isBeginSection() || !IsFramed || IsPhysicalPrologue)) {
      endWinCFIRange(*PreviousLayoutBlock, TII, PreviousLayoutBlock->end());
      RangeStarted = false;
    }

    if (IsFramed && !RangeStarted) {
      if (IsPhysicalPrologue) {
        BuildMI(MBB, PrologueStart, DebugLoc(),
                TII.get(AArch64::SEH_StartProc));
      } else {
        // This range does not execute the prologue. Copy its recipe and use
        // end_c to prevent partial-prologue unwinding near the range start.
        auto InsertPt = MBB.begin();
        BuildMI(MBB, InsertPt, DebugLoc(), TII.get(AArch64::SEH_StartProc));
        for (const MachineInstr *MI : PrologueSEHInstructions)
          MBB.insert(InsertPt, MF.CloneMachineInstr(MI));
        BuildMI(MBB, InsertPt, DebugLoc(), TII.get(AArch64::SEH_EndC));
        BuildMI(MBB, InsertPt, DebugLoc(), TII.get(AArch64::SEH_PrologEnd));
      }
      RangeStarted = true;
    }

    // Late transformations can append frameless code after an epilogue in the
    // same block. End the record before such a suffix; otherwise PCs beyond the
    // encoded epilogue would be treated as function body, causing the unwinder
    // to apply the prologue recipe to an already-restored frame.
    if (RangeStarted && EpilogueBlocks.contains(&MBB)) {
      auto EpilogueEnd = llvm::find_if(MBB, [](const MachineInstr &MI) {
        return MI.getOpcode() == AArch64::SEH_EpilogEnd;
      });
      auto Suffix = make_range(std::next(EpilogueEnd), MBB.end());
      auto FirstInstrAfterEpilog = llvm::find_if(Suffix, IsRealInstruction);
      // Only a lone four-byte terminator fits the epilogue's implicit final
      // instruction. Terminator pseudos may expand to multiple instructions.
      if (FirstInstrAfterEpilog != MBB.end() &&
          (!FirstInstrAfterEpilog->isTerminator() ||
           TII.getInstSizeInBytes(*FirstInstrAfterEpilog) != 4 ||
           llvm::any_of(make_range(std::next(FirstInstrAfterEpilog), MBB.end()),
                        IsRealInstruction))) {
        endWinCFIRange(MBB, TII, Suffix.begin());
        RangeStarted = false;
      }
    }

    // Close the record while emission is still in its text section, before a
    // section switch or the end-of-function machinery runs.
    if (RangeStarted && (MBB.isEndSection() || &MBB == &MF.back())) {
      endWinCFIRange(MBB, TII, MBB.end());
      RangeStarted = false;
    }
    PreviousLayoutBlock = &MBB;
  }
  MF.getInfo<AArch64FunctionInfo>()->setHasExplicitWinCFIRanges(true);
  return true;
}

bool AArch64WinCFILegacy::runOnMachineFunction(MachineFunction &MF) {
  return insertWinCFIRanges(MF);
}

PreservedAnalyses AArch64WinCFIPass::run(MachineFunction &MF,
                                         MachineFunctionAnalysisManager &MFAM) {
  if (!insertWinCFIRanges(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

FunctionPass *llvm::createAArch64WinCFIPass() {
  return new AArch64WinCFILegacy();
}
