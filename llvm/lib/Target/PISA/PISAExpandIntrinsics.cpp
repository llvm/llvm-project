//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements expansion of memory intrinsics for the PISA target.
///
//===----------------------------------------------------------------------===//

#include "PISA.h"
#include "PISASubtarget.h"
#include "PISATargetMachine.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/InitializePasses.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/LowerMemIntrinsics.h"

#define DEBUG_TYPE "pisa-expand-intrinsics"
#define DEBUG_NAME "PISA expand intrinsics"

using namespace llvm;

namespace {

class PISAExpandIntrinsicsLegacy : public FunctionPass {
public:
  static char ID;

  PISAExpandIntrinsicsLegacy() : FunctionPass(ID) {}
  StringRef getPassName() const override { return DEBUG_NAME; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetPassConfig>();
    AU.addRequired<TargetTransformInfoWrapperPass>();
  }
  bool runOnFunction(Function &F) override;
};

} // namespace

char PISAExpandIntrinsicsLegacy::ID = 0;

INITIALIZE_PASS_BEGIN(PISAExpandIntrinsicsLegacy, DEBUG_TYPE, DEBUG_NAME, false,
                      false)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_DEPENDENCY(TargetTransformInfoWrapperPass)
INITIALIZE_PASS_END(PISAExpandIntrinsicsLegacy, DEBUG_TYPE, DEBUG_NAME, false,
                    false)

static bool expandIntrinsics(Function &F, const PISATargetMachine &TM,
                             const TargetTransformInfo &TTI) {
  const PISASubtarget *ST = TM.getSubtargetImpl(F);
  const PISATargetLowering *TLI = ST->getTargetLowering();

  SmallVector<MemIntrinsic *> MemIntrs;
  for (Instruction &I : instructions(F)) {
    IntrinsicInst *II = dyn_cast<IntrinsicInst>(&I);
    if (!II)
      continue;
    if (II->getIntrinsicID() == Intrinsic::memset ||
        II->getIntrinsicID() == Intrinsic::memcpy ||
        II->getIntrinsicID() == Intrinsic::memmove) {
      MemIntrinsic *MI = cast<MemIntrinsic>(II);
      uint64_t Len = ~0, Limit = 0;
      if (ConstantInt *LenCI = dyn_cast<ConstantInt>(MI->getLength()))
        Len = LenCI->getZExtValue();
      switch (II->getIntrinsicID()) {
      case Intrinsic::memset:
        Limit = TLI->getMaxStoresPerMemset(F.hasOptSize());
        break;
      case Intrinsic::memcpy:
        Limit = TLI->getMaxStoresPerMemcpy(F.hasOptSize());
        break;
      case Intrinsic::memmove:
        Limit = TLI->getMaxStoresPerMemmove(F.hasOptSize());
        break;
      }
      if (Len > Limit)
        MemIntrs.push_back(MI);
    }
  }

  bool Changed = false;

  // Expand llvm.mem* intrinsics to a loop
  for (MemIntrinsic *MemCall : MemIntrs) {
    if (MemCpyInst *Memcpy = dyn_cast<MemCpyInst>(MemCall))
      expandMemCpyAsLoop(Memcpy, TTI);
    else if (MemMoveInst *Memmove = dyn_cast<MemMoveInst>(MemCall))
      expandMemMoveAsLoop(Memmove, TTI);
    else if (MemSetInst *Memset = dyn_cast<MemSetInst>(MemCall))
      expandMemSetAsLoop(Memset, TTI);
    Changed = true;
    MemCall->eraseFromParent();
  }

  return Changed;
}

bool PISAExpandIntrinsicsLegacy::runOnFunction(Function &F) {
  TargetPassConfig &TPC = getAnalysis<TargetPassConfig>();
  const PISATargetMachine &TM = TPC.getTM<PISATargetMachine>();
  const TargetTransformInfo &TTI =
      getAnalysis<TargetTransformInfoWrapperPass>().getTTI(F);
  return expandIntrinsics(F, TM, TTI);
}

FunctionPass *llvm::createPISAExpandIntrinsicsLegacyPass() {
  return new PISAExpandIntrinsicsLegacy();
}

PreservedAnalyses PISAExpandIntrinsicsPass::run(Function &F,
                                                FunctionAnalysisManager &FAM) {
  const TargetTransformInfo &TTI = FAM.getResult<TargetIRAnalysis>(F);
  return expandIntrinsics(F, TM, TTI) ? PreservedAnalyses::none()
                                      : PreservedAnalyses::all();
}
