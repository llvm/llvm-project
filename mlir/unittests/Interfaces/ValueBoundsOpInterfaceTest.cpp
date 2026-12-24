//===- ValueBoundsOpInterfaceTest.cpp - ValueBounds unit tests -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Region.h"
#include "mlir/Support/LogicalResult.h"

#include <gtest/gtest.h>

using namespace mlir;

TEST(ValueBoundsOpInterfaceTest, AreEqualIdenticalOpFoldResults) {
  MLIRContext ctx;
  Builder builder(&ctx);
  OpFoldResult value = builder.getIndexAttr(4);

  FailureOr<bool> equal = ValueBoundsConstraintSet::areEqual(value, value);
  ASSERT_TRUE(succeeded(equal));
  EXPECT_TRUE(*equal);
}

TEST(ValueBoundsOpInterfaceTest, AreEqualDistinctConstantOpFoldResults) {
  MLIRContext ctx;
  Builder builder(&ctx);
  OpFoldResult lhs = builder.getIndexAttr(4);
  OpFoldResult rhs = builder.getIndexAttr(5);

  FailureOr<bool> equal = ValueBoundsConstraintSet::areEqual(lhs, rhs);
  ASSERT_TRUE(succeeded(equal));
  EXPECT_FALSE(*equal);
}

TEST(ValueBoundsOpInterfaceTest, AreEqualIdenticalValues) {
  MLIRContext ctx;
  Region region;
  Block *block = new Block();
  region.push_back(block);
  Value value = block->addArgument(IndexType::get(&ctx), UnknownLoc::get(&ctx));

  FailureOr<bool> equal = ValueBoundsConstraintSet::areEqual(value, value);
  ASSERT_TRUE(succeeded(equal));
  EXPECT_TRUE(*equal);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
TEST(ValueBoundsOpInterfaceTest, AreEqualRejectsNonIndexIdenticalValues) {
  EXPECT_DEATH(
      {
        MLIRContext ctx;
        Region region;
        Block *block = new Block();
        region.push_back(block);
        Value value =
            block->addArgument(Float32Type::get(&ctx), UnknownLoc::get(&ctx));
        (void)ValueBoundsConstraintSet::areEqual(value, value);
      },
      "expected index");
}
#endif // !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
