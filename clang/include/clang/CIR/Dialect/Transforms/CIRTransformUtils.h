//===- CIRTransformUtils.h - Shared helpers for CIR transforms -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_CIR_DIALECT_TRANSFORMS_CIRTRANSFORMUTILS_H
#define LLVM_CLANG_CIR_DIALECT_TRANSFORMS_CIRTRANSFORMUTILS_H

#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/SmallVector.h"

namespace cir {
/// Helper type for lowering global ctor/dtors, that contain all the values
/// needed for transforming the values between IRs.
struct GlobalCtorDtorEntry {
  GlobalCtorDtorEntry(llvm::StringRef name, uint32_t priority,
                      llvm::StringRef associated = "")
      : name(name), priority(priority), associated(associated) {}
  std::string name;
  uint32_t priority;
  std::string associated;
};

/// Replace a `cir::CallOp` with a `cir::TryCallOp` whose unwind destination
/// is \p unwindDest. The call's parent block is split immediately after the
/// call; the resulting suffix block becomes the try_call's normal
/// destination and is returned to the caller.
///
/// All attributes of the original call other than the callee and operand
/// segment sizes (which `TryCallOp::create` sets itself) are copied onto
/// the new try_call. Uses of the original call's result, if any, are
/// redirected to the try_call's result, and the original call is erased.
/// The try_call has the location of the call, or \p loc if the call has an
/// unknown location.
///
/// The call must not already be marked nothrow.
mlir::Block *replaceCallWithTryCall(cir::CallOp callOp, mlir::Block *unwindDest,
                                    mlir::Location loc,
                                    mlir::RewriterBase &rewriter);

/// Replace a `cir::ThrowOp` with a `cir::TryThrowOp` whose unwind
/// destination is \p unwindDest. The try_throw's normal destination is a new
/// block, inserted right after the throw's block, that holds only a
/// `cir.unreachable`; it is returned to the caller. The ops that followed the
/// throw in its block (typically a `cir.unreachable`) are erased.
///
/// All attributes of the original throw other than the operand segment
/// sizes (which `TryThrowOp::create` sets itself) are copied onto the new
/// try_throw, and the original throw is erased. The new ops have the location
/// of the throw, or \p loc if the throw has an unknown location.
mlir::Block *replaceThrowWithTryThrow(cir::ThrowOp throwOp,
                                      mlir::Block *unwindDest,
                                      mlir::Location loc,
                                      mlir::RewriterBase &rewriter);

/// Move the static alloca \p alloca into \p destBlock, after the allocas
/// already at the start of that block, and clear its `const` attribute.
/// \p insertPoint holds the first non-alloca op of \p destBlock. If it is
/// null, it is computed and stored so that later calls for the same block
/// place their allocas after this one, preserving their relative order.
void hoistAlloca(cir::AllocaOp alloca, mlir::Block &destBlock,
                 mlir::Operation *&insertPoint);

/// Collect ops in blocks that are unreachable from their region's entry,
/// appending them to \p ops. Used by CIR passes that drive
/// `applyPartialConversion` and need to feed it operations the conversion
/// driver's dominance-order traversal would otherwise skip.
void collectUnreachable(mlir::Operation *parent,
                        llvm::SmallVectorImpl<mlir::Operation *> &ops);

/// Returns true if \p region holds only cir.lifetime.end operations and its
/// terminator. Such a cleanup participates in existing EH paths but does not
/// require an unwind edge of its own.
bool isLifetimeMarkerOnly(mlir::Region &region);

/// Returns the innermost operation that an exception escaping \p op reaches
/// within its function, or null if there is none. The result is one of:
///   - a cir.try whose try region contains \p op and that has a handler other
///     than `unwind`,
///   - a cir.cleanup.scope whose body region contains \p op and whose cleanup
///     runs on the EH path and does more than end lifetimes, or
///   - a loop whose cleanup has not yet been rewritten to a cir.cleanup.scope,
///     where \p op is outside that cleanup and the cleanup meets the same
///     condition.
/// A cir.try does not catch exceptions from its own handlers, and a cleanup
/// does not protect itself, so the search follows regions rather than parent
/// operations.
mlir::Operation *getEnclosingEHScope(mlir::Operation *op);

/// Returns true if \p tryOp is a terminate scope, which has a single catch-all
/// handler whose region begins with cir.eh.terminate.
bool isTerminateScope(cir::TryOp tryOp);

} // namespace cir

#endif // LLVM_CLANG_CIR_DIALECT_TRANSFORMS_CIRTRANSFORMUTILS_H
