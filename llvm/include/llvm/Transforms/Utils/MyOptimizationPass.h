//===-- MuOptimizationPass.h -------------------*- C++ -*-===//
//
// A simple optimization pass that transforms multiplication by a power of 2
// into a shift operation
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_UTILS_MYOPTIMIZATIONPASS_H
#define LLVM_TRANSFORMS_UTILS_MYOPTIMIZATIONPASS_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class MyOptimizationPass : public OptionalPassInfoMixin<MyOptimizationPass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_UTILS_MYOPTIMIZATIONPASS_H
