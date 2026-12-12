//===- LLVMWrapper.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Sandbox-IR wrapper functions for LLVM IR functions.
//

#ifndef LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_LLVMWRAPPER_H
#define LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_LLVMWRAPPER_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/SandboxIR/Instruction.h"
#include "llvm/Transforms/Utils/MetadataUtils.h"

namespace llvm {

namespace sandboxir {

class LLVMWrapper {
public:
  /// Propagates metadata from the values in \p VL to the vector instruction
  /// \p I, as done by the vectorizers.
  template <typename ValueRangeT>
  static void propagateMetadataForVectorization(Instruction *I,
                                                const ValueRangeT &VL) {
    auto *LLVM_I = cast<llvm::Instruction>(I->Val);
    SmallVector<llvm::Value *> LLVM_VL;
    LLVM_VL.reserve(VL.size());
    for (Value *V : VL)
      LLVM_VL.push_back(V->Val);
    llvm::propagateMetadataForVectorization(LLVM_I, LLVM_VL);
  }
};

} // namespace sandboxir

} // namespace llvm

#endif // LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_LLVMWRAPPER_H
