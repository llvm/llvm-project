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
#include "llvm/CodeGen/MFPropsModifier.h"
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

static bool isRealInstruction(const MachineInstr &MI) {
  return !MI.isMetaInstruction() && !MI.isBundle() &&
         !AArch64InstrInfo::isSEHInstruction(MI);
}

static bool hasFramelessEpilogueSuffix(const MachineInstr &EpilogueEnd,
                                       const AArch64InstrInfo &TII) {
  auto End = EpilogueEnd.getParent()->instr_end();
  auto First = llvm::find_if(
      make_range(std::next(EpilogueEnd.getIterator()), End), isRealInstruction);
  // Only a lone four-byte terminator fits the epilogue's implicit final
  // instruction. Terminator pseudos may expand to multiple instructions.
  return First != End &&
         (!First->isTerminator() || TII.getInstSizeInBytes(*First) != 4 ||
          llvm::any_of(make_range(std::next(First), End), isRealInstruction));
}

static bool hasFramelessEpilogueContinuation(const MachineInstr &EpilogueEnd,
                                             const AArch64InstrInfo &TII) {
  const MachineBasicBlock &MBB = *EpilogueEnd.getParent();
  // A catchret can resume a framed parent scope, not a frameless continuation.
  return (!MBB.succ_empty() && !MBB.isEHScopeReturnBlock()) ||
         hasFramelessEpilogueSuffix(EpilogueEnd, TII);
}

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
  if (!Subtarget.isTargetWindows() || !MF.hasWinCFI())
    return;

  SmallVector<const MachineBasicBlock *, 4> Prologues;
  SmallPtrSet<const MachineBasicBlock *, 4> Epilogues;
  bool HasFramelessCode = false;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB.instrs()) {
      if (MI.getOpcode() == AArch64::SEH_PrologEnd) {
        Prologues.push_back(&MBB);
        HasFramelessCode |= &MBB != &MF.front() && !MBB.isEHFuncletEntry();
      } else if (MI.getOpcode() == AArch64::SEH_EpilogEnd) {
        Epilogues.insert(&MBB);
        HasFramelessCode =
            HasFramelessCode || hasFramelessEpilogueContinuation(MI, *this);
      }
    }
  }
  // Preserve ordinary tail merging unless a prologue is delayed to another
  // block or code continues past an epilogue.
  if (Prologues.empty() || !HasFramelessCode)
    return;

  // A PC can have only one unwind recipe. Keep frames from different
  // prologues separate, even if their instructions happen to match.
  const unsigned Mixed = Prologues.size() + 1;
  unsigned Group = 1;
  for (const MachineBasicBlock *Prologue : Prologues) {
    for (const MachineBasicBlock *MBB : getFramedBlocks(*Prologue, Epilogues)) {
      auto [It, Inserted] = Groups.try_emplace(MBB, Group);
      if (!Inserted)
        It->second = Mixed;
    }
    ++Group;
  }

  // Don't share ambiguous tails or separate an epilogue from its implicit
  // terminator.
  unsigned UniqueGroup = Mixed + 1;
  for (const MachineBasicBlock &MBB : MF)
    if (Epilogues.contains(&MBB) || Groups.lookup(&MBB) == Mixed)
      Groups[&MBB] = UniqueGroup++;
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

  const AArch64InstrInfo &TII = *ST.getInstrInfo();
  // Find the physical prologue's SEH marker.
  MachineBasicBlock *PrologueBlock = nullptr;
  SmallPtrSet<const MachineBasicBlock *, 4> EpilogueBlocks;
  bool HasEpilogueContinuation = false;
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
      if (MI.getOpcode() == AArch64::SEH_EpilogEnd) {
        EpilogueBlocks.insert(&MBB);
        HasEpilogueContinuation = HasEpilogueContinuation ||
                                  hasFramelessEpilogueContinuation(MI, TII);
      }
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

  // Branch folding can merge a shrink-wrapped prologue into the entry block
  // after ordinary instructions creating a prefix that must not be included in
  // the frame. A continuation after an epilogue can also require explicit
  // ranges, even when the prologue starts at function entry.
  bool NeedsExplicitRange =
      PrologueBlock != &MF.front() || HasEpilogueContinuation;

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
      if (!NeedsExplicitRange && isRealInstruction(MI))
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
      if (hasFramelessEpilogueSuffix(*EpilogueEnd, TII)) {
        endWinCFIRange(MBB, TII, std::next(EpilogueEnd));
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
  MFPropsModifier _(*this, MF);
  if (!insertWinCFIRanges(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

FunctionPass *llvm::createAArch64WinCFIPass() {
  return new AArch64WinCFILegacy();
}
