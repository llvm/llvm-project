//===- Transforms.h - EmitC transformations as patterns --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_EMITC_TRANSFORMS_TRANSFORMS_H
#define MLIR_DIALECT_EMITC_TRANSFORMS_TRANSFORMS_H

#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace emitc {
/// Append missing standard headers to the module preamble. Reuse matching
/// includes marked `emitc.generated` and preserve user-authored includes.
void addStandardIncludes(ModuleOp module, ArrayRef<StringRef> headers);
/// Request a header for a generated operation in a module-scoped rewrite.
/// Insert into the preamble of the nearest module or emitc.file.
void addStandardInclude(OpBuilder &builder, Operation *user, StringRef header);

//===----------------------------------------------------------------------===//
// Expression transforms
//===----------------------------------------------------------------------===//

ExpressionOp createExpression(Operation *op, OpBuilder &builder);

//===----------------------------------------------------------------------===//
// Populate functions
//===----------------------------------------------------------------------===//

/// Populates `patterns` with expression-related patterns.
void populateExpressionPatterns(RewritePatternSet &patterns);

//===----------------------------------------------------------------------===//
// The WrapFuncInClass pass.
//===----------------------------------------------------------------------===//

void populateWrapFuncInClass(
    RewritePatternSet &patterns, StringRef funcName, StringRef classNameFormat,
    DenseMap<FuncOp, llvm::SetVector<GlobalOp>> &globalsToMove);

//===----------------------------------------------------------------------===//
// The AddReflectionMap pass.
//===----------------------------------------------------------------------===//

void populateMLGOAddReflectionMapPatterns(
    RewritePatternSet &patterns, ArrayRef<std::string> includedFieldAttrs);

} // namespace emitc
} // namespace mlir

#endif // MLIR_DIALECT_EMITC_TRANSFORMS_TRANSFORMS_H
