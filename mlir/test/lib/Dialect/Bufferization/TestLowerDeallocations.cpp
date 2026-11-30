//===- TestLowerDeallocations.cpp - Test the dealloc lowering's options ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

#include "TestTypesCore.h" // TestMemrefType

using namespace mlir;

/// Returns `buffer` as a builtin memref: a builtin memref as it is, and a test
/// memref cast to the builtin memref of its shape, element type and layout.
/// Returns a null value for a buffer of any other type.
static Value getAsBuiltinMemRef(OpBuilder &builder, Location loc,
                                Value buffer) {
  if (isa<BaseMemRefType>(buffer.getType()))
    return buffer;
  auto type = dyn_cast<test::TestMemrefType>(buffer.getType());
  if (!type)
    return Value();
  auto memrefType =
      MemRefType::get(type.getShape(), type.getElementType(), type.getLayout());
  return UnrealizedConversionCastOp::create(builder, loc, memrefType, buffer)
      .getResult(0);
}

/// Adds the lowering of `bufferization.dealloc` with functions that deallocate
/// and identify a test memref as a builtin memref.
static void buildTestLowerDeallocationsPipeline(OpPassManager &pm) {
  bufferization::LowerDeallocationsOptions options;
  options.deallocationFn = [](OpBuilder &builder, Location loc,
                              Value buffer) -> LogicalResult {
    Value memref = getAsBuiltinMemRef(builder, loc, buffer);
    if (!memref)
      return failure();
    memref::DeallocOp::create(builder, loc, memref);
    return success();
  };
  options.allocationIdFn = [](OpBuilder &builder, Location loc,
                              Value buffer) -> FailureOr<Value> {
    Value memref = getAsBuiltinMemRef(builder, loc, buffer);
    if (!memref)
      return failure();
    return memref::ExtractAlignedPointerAsIndexOp::create(builder, loc, memref)
        .getResult();
  };
  pm.addPass(bufferization::createLowerDeallocationsPass(options));
}

namespace mlir::test {
void registerTestLowerDeallocationsPipeline() {
  PassPipelineRegistration<>(
      "test-lower-deallocations",
      "Lowers `bufferization.dealloc` operations with functions that "
      "deallocate and identify a test memref as a builtin memref.",
      buildTestLowerDeallocationsPipeline);
}
} // namespace mlir::test
