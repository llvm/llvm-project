//===- BasicTargetTransformInfo.cpp - Basic target-independent TTI impl ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// This file provides the implementation of a basic TargetTransformInfo pass
/// predicated on the target abstractions present in the target independent
/// code generator. It uses these (primarily TargetLowering) to model as much
/// of the TTI query interface as possible. It is included by most targets so
/// that they can specialize only a small subset of the query space.
///
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/BasicTTIImpl.h"
#include "llvm/CodeGen/TargetLowering.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Target/TargetMachine.h"
#include <algorithm>
#include <vector>

using namespace llvm;

static cl::opt<unsigned>
    PartialUnrollingThreshold("partial-unrolling-threshold", cl::init(0),
                              cl::desc("Threshold for partial unrolling"),
                              cl::Hidden);

std::optional<unsigned> llvm::getPartialUnrollingThreshold() {
  if (PartialUnrollingThreshold.getNumOccurrences())
    return PartialUnrollingThreshold;
  return std::nullopt;
}

bool llvm::isProfitableToExpandMemset(const MemSetInst &MS, bool OptForSize,
                                      const TargetLowering *TLI) {
  auto *Len = dyn_cast<ConstantInt>(MS.getLength());
  if (!Len || !Len->getValue().isIntN(64))
    return false;
  if (Len->isZero())
    return true;

  // Targets without SelectionDAG register classes have no store model here.
  if (!TLI || llvm::none_of(MVT::integer_valuetypes(), [&](MVT VT) {
        return VT != MVT::i1 && TLI->isTypeLegal(VT);
      }))
    return false;

  const Function &F = *MS.getFunction();
  // Keep the Darwin size policy in sync with shouldLowerMemFuncForSize() in
  // SelectionDAG.cpp.
  if (TLI->getTargetMachine().getTargetTriple().isOSDarwin())
    OptForSize = F.hasMinSize();
  // Bound the cost of this query on targets with an unlimited store budget.
  constexpr unsigned MaxStoresToModel = 128;
  unsigned Limit =
      std::min(TLI->getMaxStoresPerMemset(OptForSize), MaxStoresToModel);
  auto *AI = dyn_cast<AllocaInst>(MS.getRawDest());
  auto *Value = dyn_cast<ConstantInt>(MS.getValue());
  MemOp Op = MemOp::Set(Len->getZExtValue(), AI && AI->isStaticAlloca(),
                        MS.getDestAlign().valueOrOne(),
                        Value && Value->isZero(), MS.isVolatile());
  std::vector<EVT> MemOps;
  return TLI->findOptimalMemOpLowering(MS.getContext(), MemOps, Limit, Op,
                                       MS.getDestAddressSpace(), ~0u,
                                       F.getAttributes(), nullptr);
}

BasicTTIImpl::BasicTTIImpl(const TargetMachine *TM, const Function &F)
    : BaseT(TM, F.getDataLayout()), ST(TM->getSubtargetImpl(F)),
      TLI(ST->getTargetLowering()) {}
