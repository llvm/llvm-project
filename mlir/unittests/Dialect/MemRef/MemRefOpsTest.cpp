//===- MemRefOpsTest.cpp - MemRef ops unit tests --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::memref;

TEST(MemRefOpsTest, CastCompatibleIdentityAndStrided) {
  MLIRContext ctx;
  ctx.loadDialect<MemRefDialect>();
  OpBuilder b(&ctx);
  Type f32 = b.getF32Type();
  int64_t dyn = ShapedType::kDynamic;

  auto idDyn2D = MemRefType::get({dyn, dyn}, f32);
  auto id4xDyn = MemRefType::get({4, dyn}, f32);
  auto id1xDyn = MemRefType::get({1, dyn}, f32);
  auto stridedDyn1 = MemRefType::get({dyn, dyn}, f32,
                                     StridedLayoutAttr::get(&ctx, 0, {dyn, 1}));
  auto strided4x16Contig =
      MemRefType::get({4, 16}, f32, StridedLayoutAttr::get(&ctx, 0, {16, 1}));
  auto strided4x16NonContig =
      MemRefType::get({4, 16}, f32, StridedLayoutAttr::get(&ctx, 0, {32, 1}));
  auto strided1x16NonContig =
      MemRefType::get({1, 16}, f32, StridedLayoutAttr::get(&ctx, 0, {32, 1}));

  // memref<?x?xf32> -> memref<?x?xf32, strided<[?, 1]>>
  EXPECT_TRUE(CastOp::areCastCompatible(idDyn2D, stridedDyn1));
  // memref<?x?xf32, strided<[?, 1]>> -> memref<?x?xf32>
  EXPECT_TRUE(CastOp::areCastCompatible(stridedDyn1, idDyn2D));

  // memref<4x16xf32, strided<[16, 1]>> -> memref<4x?xf32>
  EXPECT_TRUE(CastOp::areCastCompatible(strided4x16Contig, id4xDyn));
  // memref<4x16xf32, strided<[32, 1]>> -> memref<4x?xf32>
  EXPECT_FALSE(CastOp::areCastCompatible(strided4x16NonContig, id4xDyn));
  // memref<4x?xf32> -> memref<4x16xf32, strided<[32, 1]>>
  EXPECT_FALSE(CastOp::areCastCompatible(id4xDyn, strided4x16NonContig));

  // memref<1x16xf32, strided<[32, 1]>> -> memref<1x?xf32>
  EXPECT_TRUE(CastOp::areCastCompatible(strided1x16NonContig, id1xDyn));
}

TEST(MemRefOpsTest, CastCanFoldIntoConsumerOp) {
  MLIRContext ctx;
  ctx.loadDialect<MemRefDialect>();
  OpBuilder b(&ctx);
  Location loc = b.getUnknownLoc();
  Type f32 = b.getF32Type();
  int64_t dyn = ShapedType::kDynamic;

  auto idDyn2D = MemRefType::get({dyn, dyn}, f32);
  auto idDyn4 = MemRefType::get({dyn, 4}, f32);
  auto stridedDyn1 = MemRefType::get({dyn, dyn}, f32,
                                     StridedLayoutAttr::get(&ctx, 0, {dyn, 1}));
  auto stridedDyn16Contig =
      MemRefType::get({dyn, 16}, f32, StridedLayoutAttr::get(&ctx, 0, {16, 1}));
  auto stridedUnitNonContig =
      MemRefType::get({1, 4}, f32, StridedLayoutAttr::get(&ctx, 0, {999, 1}));
  auto id1x4 = MemRefType::get({1, 4}, f32);

  Block block;
  Value argStrided = block.addArgument(stridedDyn1, loc);
  Value argIdentity = block.addArgument(idDyn2D, loc);
  Value argContigStrided = block.addArgument(stridedDyn16Contig, loc);
  Value argUnitStrided = block.addArgument(stridedUnitNonContig, loc);
  b.setInsertionPointToEnd(&block);

  // memref<?x?xf32, strided<[?, 1]>> -> memref<?x?xf32>
  EXPECT_FALSE(CastOp::canFoldIntoConsumerOp(
      CastOp::create(b, loc, idDyn2D, argStrided)));
  // memref<1x4xf32, strided<[999, 1]>> -> memref<?x4xf32>
  EXPECT_FALSE(CastOp::canFoldIntoConsumerOp(
      CastOp::create(b, loc, idDyn4, argUnitStrided)));
  // memref<1x4xf32, strided<[999, 1]>> -> memref<1x4xf32>
  EXPECT_FALSE(CastOp::canFoldIntoConsumerOp(
      CastOp::create(b, loc, id1x4, argUnitStrided)));
  // memref<?x?xf32> -> memref<?x?xf32, strided<[?, 1]>>
  EXPECT_TRUE(CastOp::canFoldIntoConsumerOp(
      CastOp::create(b, loc, stridedDyn1, argIdentity)));
  // memref<?x16xf32, strided<[16, 1]>> -> memref<?x?xf32>
  EXPECT_TRUE(CastOp::canFoldIntoConsumerOp(
      CastOp::create(b, loc, idDyn2D, argContigStrided)));
}
