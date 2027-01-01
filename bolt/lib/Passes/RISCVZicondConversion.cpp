//===- RISCVZicondConversion.cpp - RISC-V Zicond conversion ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bolt/Passes/RISCVZicondConversion.h"
#include "bolt/Core/BinaryBasicBlock.h"
#include "bolt/Core/BinaryContext.h"
#include "bolt/Utils/CommandLineOpts.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

namespace opts {
extern cl::OptionCategory BoltOptCategory;

static cl::opt<unsigned> RISCVZicondMispredictionThreshold(
    "riscv-zicond-conversion-misprediction-threshold",
    cl::desc("minimum misprediction rate (pct) for Zicond conversion, "
             "0 to ignore mispredictions"),
    cl::ReallyHidden, cl::init(5), cl::cat(BoltOptCategory));
} // namespace opts

namespace llvm {
namespace bolt {
namespace {

bool hasLRSC(const BinaryFunction &Function) {
  const MCPlusBuilder &MIB = *Function.getBinaryContext().MIB;
  for (const BinaryBasicBlock &BB : Function)
    for (const MCInst &Inst : BB)
      if (MIB.isExclusiveLoad(Inst) || MIB.isExclusiveStore(Inst))
        return true;
  return false;
}

bool shouldConvert(const BinaryBasicBlock &BB) {
  if (!BB.getKnownExecutionCount())
    return false;

  // Inferred fall-throughs contribute to the execution count only.
  double Count = 0;
  double Mispredictions = 0;
  for (const auto &BI : BB.branch_info()) {
    if (BI.Count == BinaryBasicBlock::COUNT_NO_PROFILE)
      return false;
    Count += BI.Count;
    if (BI.MispredictedCount != BinaryBasicBlock::COUNT_INFERRED)
      Mispredictions += BI.MispredictedCount;
  }
  return Count && 100 * Mispredictions >=
                      opts::RISCVZicondMispredictionThreshold * Count;
}

// An arm may contain one assignment followed by an unconditional jump.
const MCInst *getAssignment(const BinaryBasicBlock &Arm,
                            const MCPlusBuilder &MIB) {
  const MCInst *Assignment = nullptr;
  for (const MCInst &Inst : Arm) {
    if (MIB.isPseudo(Inst) || MIB.getInstLabel(Inst))
      return nullptr;
    if (&Inst == Arm.getLastNonPseudoInstr() && MIB.isUnconditionalBranch(Inst))
      continue;
    if (Assignment)
      return nullptr;
    Assignment = &Inst;
  }
  return Assignment;
}

bool isPrivateArm(const BinaryBasicBlock &Arm, const BinaryBasicBlock &Head) {
  return Arm.isValid() && &Arm != &Head && !Arm.isEntryPoint() &&
         !Arm.isLandingPad() && Arm.pred_size() == 1 &&
         *Arm.pred_begin() == &Head && Arm.succ_size() == 1 &&
         Arm.getFragmentNum() == Head.getFragmentNum();
}

struct ConditionalZero {
  BinaryBasicBlock *ZeroArm;
  BinaryBasicBlock *MoveArm;
  BinaryBasicBlock *Join;
  MCInst Replacement;
};

// Match a conditional clear (triangle) or a register-or-zero select (diamond).
// TODO: Extend this single-czero transform to general register comparisons
// and selects between two registers.
std::optional<ConditionalZero> matchCFGSubgraph(BinaryBasicBlock &Head,
                                                const MCInst &Branch,
                                                const MCPlusBuilder &MIB) {
  for (bool ZeroOnTaken : {true, false}) {
    BinaryBasicBlock *ZeroArm = Head.getConditionalSuccessor(ZeroOnTaken);
    BinaryBasicBlock *Other = Head.getConditionalSuccessor(!ZeroOnTaken);
    if (ZeroArm == Other || !isPrivateArm(*ZeroArm, Head))
      continue;

    BinaryBasicBlock *Join = ZeroArm->getSuccessor();
    if (Join == &Head || Join == ZeroArm || !Join->isValid() ||
        Join->getFragmentNum() != Head.getFragmentNum())
      continue;

    BinaryBasicBlock *MoveArm = Other == Join ? nullptr : Other;
    if (MoveArm &&
        (!isPrivateArm(*MoveArm, Head) || MoveArm->getSuccessor() != Join))
      continue;

    const MCInst *Zero = getAssignment(*ZeroArm, MIB);
    const MCInst *Move = MoveArm ? getAssignment(*MoveArm, MIB) : nullptr;
    if (!Zero || (MoveArm && !Move))
      continue;

    if (Head.getFunction()->hasCFI()) {
      const int32_t State = Head.getCFIStateAtExit();
      if (ZeroArm->getCFIState() != State || Join->getCFIState() != State ||
          (MoveArm && MoveArm->getCFIState() != State))
        continue;
    }

    if (auto Inst = MIB.createConditionalZero(Branch, *Zero, Move, ZeroOnTaken))
      return ConditionalZero{ZeroArm, MoveArm, Join, std::move(*Inst)};
  }
  return std::nullopt;
}

} // namespace

void RISCVZicondConversion::runOnFunction(BinaryFunction &Function) {
  const MCPlusBuilder &MIB = *Function.getBinaryContext().MIB;
  bool Modified = false;
  for (BinaryBasicBlock *BB : post_order(&Function)) {
    if (BB->succ_size() != 2 || BB->hasJumpTable() || !shouldConvert(*BB))
      continue;

    const MCSymbol *TBB = nullptr, *FBB = nullptr;
    MCInst *Branch = nullptr, *Jump = nullptr;
    if (!BB->analyzeBranch(TBB, FBB, Branch, Jump) || !Branch ||
        MIB.getInstLabel(*Branch) || (Jump && MIB.getInstLabel(*Jump)))
      continue;

    auto Match = matchCFGSubgraph(*BB, *Branch, MIB);
    if (!Match)
      continue;

    // Constrained LR/SC loops exclude Zicond even on the retry path.
    // Scan the function once, before the first conversion.
    if (!Modified && hasLRSC(Function))
      return;

    if (auto Offset = MIB.getOffset(*Branch))
      MIB.setOffset(Match->Replacement, *Offset);
    *Branch = std::move(Match->Replacement);
    if (Jump)
      BB->eraseInstruction(BB->findInstruction(Jump));

    // The join may have other predecessors. Keep it and its profile intact.
    BB->removeAllSuccessors();
    Match->ZeroArm->markValid(false);
    if (Match->MoveArm)
      Match->MoveArm->markValid(false);
    BB->addSuccessor(Match->Join, BB->getExecutionCount(), 0);

    ++NumConverted;
    DynamicCount += BB->getKnownExecutionCount();
    Modified = true;
  }
  if (Modified)
    Function.eraseInvalidBBs();
}

Error RISCVZicondConversion::runOnFunctions(BinaryContext &BC) {
  if (!BC.TheTriple->isRISCV64() || !BC.STI->checkFeatures("+zicond")) {
    BC.outs() << "BOLT-INFO: skipping RISC-V Zicond conversion: "
                 "requires RV64 with Zicond\n";
    return Error::success();
  }

  for (auto &It : BC.getBinaryFunctions()) {
    BinaryFunction &Function = It.second;
    if (!shouldOptimize(Function) || !Function.hasValidProfile() ||
        Function.isMultiEntry() || Function.hasEHRanges())
      continue;
    runOnFunction(Function);
  }

  BC.outs() << "BOLT-INFO: RISC-V Zicond conversion: converted " << NumConverted
            << " regions with dynamic execution count " << DynamicCount << '\n';
  return Error::success();
}

} // namespace bolt
} // namespace llvm
