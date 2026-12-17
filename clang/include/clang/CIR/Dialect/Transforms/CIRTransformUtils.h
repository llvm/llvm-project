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

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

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
/// try_throw, and the original throw is erased.
mlir::Block *replaceThrowWithTryThrow(cir::ThrowOp throwOp,
                                      mlir::Block *unwindDest,
                                      mlir::Location loc,
                                      mlir::RewriterBase &rewriter);

/// Collect ops in blocks that are unreachable from their region's entry,
/// appending them to \p ops. Used by CIR passes that drive
/// `applyPartialConversion` and need to feed it operations the conversion
/// driver's dominance-order traversal would otherwise skip.
void collectUnreachable(mlir::Operation *parent,
                        llvm::SmallVectorImpl<mlir::Operation *> &ops);

/// Returns the block that holds the allocas of code at \p op: the entry block
/// of the closest enclosing region whose op is isolated from above, an
/// outlineable OpenMP op, such as omp.parallel, or an OpenACC compute op, such
/// as acc.parallel. Normally that is the entry block of the function.
mlir::Block *getAllocaScopeBlock(mlir::Operation *op);

/// The labels that block address attributes name, keyed by function name.
/// Each set is in walk order and names a label once.
using AttrBlockAddressLabels =
    llvm::StringMap<llvm::SmallSetVector<mlir::StringAttr, 4>>;

/// Collects the labels that block address attributes of `cir.global` and
/// `cir.const` ops in \p module name. Such a label's address is taken although
/// no op in its function may refer to it; a `cir.block_address` op names its
/// label within the function itself.
AttrBlockAddressLabels collectAttrBlockAddressLabels(mlir::ModuleOp module);

/// Creates an alloca of \p type named `name` at the start of \p entry, aligned
/// as the module's data layout says.
cir::AllocaOp createEntryAlloca(mlir::Block &entry, mlir::Type type,
                                mlir::OpBuilder &builder, mlir::Location loc,
                                llvm::StringRef name);

/// Creates a signed 32-bit alloca named `name` at the start of \p entry, for
/// the destination ids of branches that share a dispatch.
cir::AllocaOp createDestSlot(mlir::Block &entry, mlir::OpBuilder &builder,
                             mlir::Location loc, llvm::StringRef name);

} // namespace cir

#endif // LLVM_CLANG_CIR_DIALECT_TRANSFORMS_CIRTRANSFORMUTILS_H
