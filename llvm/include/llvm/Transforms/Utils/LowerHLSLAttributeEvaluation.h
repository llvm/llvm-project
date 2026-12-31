//===- LowerHLSLAttributeEvaluation.h ----------------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_UTILS_LOWERHLSLATTRIBUTEEVALUATION_H
#define LLVM_TRANSFORMS_UTILS_LOWERHLSLATTRIBUTEEVALUATION_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class LowerHLSLAttributeEvaluationPass
    : public RequiredPassInfoMixin<LowerHLSLAttributeEvaluationPass> {
public:
  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

} // namespace llvm

#endif
