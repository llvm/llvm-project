//===- VectorizeUtils.h - Vectorizer utilities ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TRANSFORMS_VECTORIZE_VECTORIZEUTILS_H
#define LLVM_LIB_TRANSFORMS_VECTORIZE_VECTORIZEUTILS_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Instruction.h"

namespace llvm {

/// Returns true if \p I has a vector result or any vector operand.
inline bool operatesOnVectors(const Instruction &I) {
  return I.getType()->isVectorTy() ||
         any_of(I.operand_values(),
                [](const Value *Op) { return Op->getType()->isVectorTy(); });
}

} // namespace llvm

#endif // LLVM_LIB_TRANSFORMS_VECTORIZE_VECTORIZEUTILS_H
