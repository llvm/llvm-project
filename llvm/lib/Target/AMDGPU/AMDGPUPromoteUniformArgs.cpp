//===-- AMDGPUPromoteUniformArgs.cpp --------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Promote arguments of internal callees to \c inreg when every visible
// call-site operand is trivially uniform: a constant, an argument passed in an
// SGPR, or an always-uniform intrinsic in the same block as the call.
//
// The module is visited until no argument changes, so promotion along a call
// chain does not depend on the order functions appear in the module.
//
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
using namespace llvm;

#define DEBUG_TYPE "amdgpu-promote-uniform-args"

STATISTIC(NumPromotedInRegArgs,
          "Number of uniform arguments promoted to inreg");
STATISTIC(NumPromotedInRegFuncs,
          "Number of functions with a promoted uniform argument");

// The verifier rejects inreg together with byval, inalloca, preallocated,
// byref and nest. sret may be combined with inreg.
static bool canPromoteArgToInReg(const Argument &A) {
  return !A.hasInRegAttr() && !A.hasPassPointeeByValueCopyAttr() &&
         !A.hasByRefAttr() && !A.hasNestAttr();
}

// A call site's attributes need not agree with the callee's.
static bool hasIncompatibleParamAttr(const CallBase &CB, unsigned ArgNo) {
  return CB.isPassPointeeByValueArgument(ArgNo) ||
         CB.paramHasAttr(ArgNo, Attribute::ByRef) ||
         CB.paramHasAttr(ArgNo, Attribute::Nest);
}

static bool collectDirectCallSites(Function &F,
                                   SmallVectorImpl<CallBase *> &Calls) {
  if (!F.canChangeSignature() || !F.hasLocalLinkage())
    return false;

  // A use is a call site only when it is the callee of a direct call with this
  // function type; any other use may reach F through a call that is not
  // visible here.
  for (Use &U : F.uses()) {
    CallBase *CB = dyn_cast<CallBase>(U.getUser());
    if (!CB || !CB->isCallee(&U) ||
        CB->getFunctionType() != F.getFunctionType())
      return false;
    if (CB->isMustTailCall())
      return false;
    Calls.push_back(CB);
  }
  if (Calls.empty())
    return false;

  // Checked last: the only gate here that walks F's body. A musttail call
  // requires F's ABI-impacting parameter attributes to agree positionally with
  // its callee's, so F cannot be promoted on its own. Promoting both in
  // lockstep is left for later.
  return none_of(
      F, [](const BasicBlock &BB) { return BB.getTerminatingMustTailCall(); });
}

static bool promoteImpl(Module &M) {
  bool Changed = false;
  SmallPtrSet<Function *, 8> PromotedFuncs;

  // Marking an argument inreg can make a call-site operand that forwards it
  // trivially uniform, so a function visited earlier may qualify on a later
  // pass. Each pass only adds inreg, so the loop terminates.
  bool PassChanged;
  do {
    PassChanged = false;
    for (Function &F : M) {
      SmallVector<CallBase *, 8> Calls;
      if (!collectDirectCallSites(F, Calls))
        continue;

      for (Argument &A : F.args()) {
        if (!canPromoteArgToInReg(A))
          continue;

        unsigned ArgNo = A.getArgNo();
        bool AllUniform = true;
        for (CallBase *CB : Calls) {
          if (hasIncompatibleParamAttr(*CB, ArgNo) ||
              !AMDGPU::isTriviallyUniform(CB->getArgOperandUse(ArgNo))) {
            AllUniform = false;
            break;
          }
        }
        if (!AllUniform)
          continue;

        A.addAttr(Attribute::InReg);
        for (CallBase *CB : Calls)
          CB->addParamAttr(ArgNo, Attribute::InReg);
        ++NumPromotedInRegArgs;
        PromotedFuncs.insert(&F);
        PassChanged = true;
      }
    }
    Changed |= PassChanged;
  } while (PassChanged);

  // Count each function once, even if it was promoted on several passes.
  NumPromotedInRegFuncs += PromotedFuncs.size();
  return Changed;
}

PreservedAnalyses AMDGPUPromoteUniformArgsPass::run(Module &M,
                                                    ModuleAnalysisManager &) {
  if (!promoteImpl(M))
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
