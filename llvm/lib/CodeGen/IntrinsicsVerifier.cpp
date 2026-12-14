//===- IntrinsicsVerifier.cpp - Target intrinsic feature checks -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/Twine.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/GuardedIntrinsicInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Target/TargetMachine.h"
#include <cassert>

using namespace llvm;

#define DEBUG_TYPE "intrinsics-verifier"

namespace {
class IntrinsicsVerifier : public FunctionPass {
  const TargetMachine *TM = nullptr;

public:
  static char ID;
  IntrinsicsVerifier() : FunctionPass(ID) {}
  explicit IntrinsicsVerifier(const TargetMachine &TM)
      : FunctionPass(ID), TM(&TM) {}

  StringRef getPassName() const override { return "Intrinsics Verifier"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetTransformInfoWrapperPass>();
    AU.setPreservesAll();
  }

  bool runOnFunction(Function &F) override {
    assert(TM && "target machine is required");
    const GuardedIntrinsicInfo *Info =
        getAnalysis<TargetTransformInfoWrapperPass>()
            .getTTI(F)
            .getIntrinsicInfo();
    if (!Info)
      return false;
    const TargetSubtargetInfo &STI = *TM->getSubtargetImpl(F);

    for (Instruction &I : instructions(F)) {
      auto *II = dyn_cast<IntrinsicInst>(&I);
      if (!II)
        continue;
      GuardedIntrinsicInfo::CheckResult Result =
          Info->verifyIntrinsicInst(*II, STI);
      if (!Result.HasGuards || Result.Valid)
        continue;

      auto Report = [&](const Twine &DiagMsg, StringRef GuardName = {}) {
        StringRef Name = II->getCalledFunction()->getName();
        reportFatalUsageError(Twine("intrinsic '") + Name + "' in function '" +
                              F.getName() + "' " + DiagMsg +
                              (GuardName.empty()
                                   ? Twine()
                                   : Twine(" in ") + GuardName + " mode"));
      };
      if (!Result.FoundSignature)
        Report("has an unsupported type signature");
      else if (!Result.Failed)
        Report("is unavailable");
      else if (!Result.Failed->NumClauses)
        Report("is unavailable", Info->getGuardName(*Result.Failed));
      else
        Report(Twine("requires ") + Info->getGuardExpression(*Result.Failed),
               Info->getGuardName(*Result.Failed));
    }
    return false;
  }
};
} // namespace

char IntrinsicsVerifier::ID = 0;

INITIALIZE_PASS_BEGIN(IntrinsicsVerifier, DEBUG_TYPE, "Intrinsics Verifier",
                      false, true)
INITIALIZE_PASS_DEPENDENCY(TargetTransformInfoWrapperPass)
INITIALIZE_PASS_END(IntrinsicsVerifier, DEBUG_TYPE, "Intrinsics Verifier",
                    false, true)

FunctionPass *llvm::createIntrinsicsVerifierPass(const TargetMachine &TM) {
  return new IntrinsicsVerifier(TM);
}
