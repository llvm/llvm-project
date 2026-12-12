//===- IntrinsicsVerifier.cpp - Target intrinsic feature checks -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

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
      GuardedIntrinsicInfo::CheckResult Result = Info->checkIntrinsic(*II, STI);
      if (!Result.HasGuards || Result.Valid)
        continue;

      StringRef Name = II->getCalledFunction()->getName();
      std::string Message = "intrinsic '" + Name.str() + "' in function '" +
                            F.getName().str() + "' ";
      if (!Result.FoundSignature)
        Message += "has an unsupported type signature";
      else if (!Result.Failed || !Result.Failed->NumClauses)
        Message += "is unavailable";
      else
        Message += "requires " + Info->getGuardExpression(*Result.Failed).str();
      if (Result.Failed) {
        StringRef GuardName = Info->getGuardName(*Result.Failed);
        if (!GuardName.empty())
          Message += " in " + GuardName.str() + " mode";
      }
      reportFatalUsageError(StringRef(Message));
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
