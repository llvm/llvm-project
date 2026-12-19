//===- LayoutTest.cpp - unit tests related to memref layout ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../../test/lib/Dialect/Test/TestAttributes.h"
#include "../../test/lib/Dialect/Test/TestDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::memref;

//
// Test the correctness of `memref::getNumContiguousTrailingDims`
//
TEST(MemRefLayout, numContigDim) {
  MLIRContext ctx;
  OpBuilder b(&ctx);

  const int64_t _ = ShapedType::kDynamic;
  const FloatType f32 = b.getF32Type();
  auto strided = [&ctx](ArrayRef<int64_t> s) {
    return StridedLayoutAttr::get(&ctx, 0, s);
  };

  // Special case for identity maps and no explicit `strided` attribute - the
  // memref is entirely contiguous even if the strides cannot be determined
  // statically.

  // memref<?x?x?xf32>
  auto m0 = MemRefType::get({_, _, _}, f32);
  EXPECT_EQ(m0.getNumContiguousTrailingDims(), 3);

  // Conservatively assume memref is sparse everywhere if cannot get the
  // strides.

  // memref<2x2x2xf32, (i,j,k)->(i,k,j)>
  auto m1 = MemRefType::get(
      {2, 2, 2}, f32,
      AffineMap::getPermutationMap(ArrayRef<int64_t>{0, 2, 1}, &ctx));
  EXPECT_EQ(m1.getNumContiguousTrailingDims(), 0);

  // A base cases of a fixed memref with the usual strides.

  // memref<2x2x2xf32, strided<[4, 2, 1]>>
  auto m3 = MemRefType::get({2, 2, 2}, f32, strided({4, 2, 1}));
  EXPECT_EQ(m3.getNumContiguousTrailingDims(), 3);

  // A fixed memref with a discontinuity in the rightmost dimension.

  // memref<2x2x2xf32, strided<[8, 4, 2]>>
  auto m4 = MemRefType::get({2, 2, 2}, f32, strided({8, 4, 2}));
  EXPECT_EQ(m4.getNumContiguousTrailingDims(), 0);

  // A fixed memref with a discontinuity in the "middle".

  // memref<2x2x2xf32, strided<[8, 2, 1]>>
  auto m5 = MemRefType::get({2, 2, 2}, f32, strided({8, 2, 1}));
  EXPECT_EQ(m5.getNumContiguousTrailingDims(), 2);

  // A dynamic memref where the dynamic dimension breaks continuity.

  // memref<2x?x2xf32, strided<[4, 2, 1]>>
  auto m6 = MemRefType::get({2, _, 2}, f32, strided({4, 2, 1}));
  EXPECT_EQ(m6.getNumContiguousTrailingDims(), 2);

  // A edge case of a dynamic memref where the dynamic dimension is the first
  // one.

  // memref<?x2x2xf32, strided<[4, 2, 1]>>
  auto m7 = MemRefType::get({2, _, 2}, f32, strided({4, 2, 1}));
  EXPECT_EQ(m7.getNumContiguousTrailingDims(), 2);

  // A memref with a unit dimension. Unit dimensions do not affect continuity,
  // even if the corresponding stride is dynamic.

  // memref<2x1x2xf32, strided<[2,?,1]>>
  auto m8 = MemRefType::get({2, 1, 2}, f32, strided({2, _, 1}));
  EXPECT_EQ(m8.getNumContiguousTrailingDims(), 3);
}

//
// Test the member function `memref::areTrailingDimsContiguous`
//
TEST(MemRefLayout, contigTrailingDim) {
  MLIRContext ctx;
  OpBuilder b(&ctx);

  const int64_t _ = ShapedType::kDynamic;
  const FloatType f32 = b.getF32Type();
  auto strided = [&ctx](ArrayRef<int64_t> s) {
    return StridedLayoutAttr::get(&ctx, 0, s);
  };

  // A not-entirely-continuous, not-entirely-discontinuous memref.
  // ensure `areTrailingDimsContiguous` returns `true` for the value
  // returned by `getNumContiguousTrailingDims` and `false` for the next bigger
  // number.

  // memref<2x?x2xf32, strided<[?,2,1]>>
  auto m = MemRefType::get({2, _, 2}, f32, strided({_, 2, 1}));
  int64_t n = m.getNumContiguousTrailingDims();
  EXPECT_TRUE(m.areTrailingDimsContiguous(n));
  ASSERT_TRUE(n + 1 <= m.getRank());
  EXPECT_FALSE(m.areTrailingDimsContiguous(n + 1));
}

TEST(MemRefLayout, canonicalizeStridedLayout) {
  MLIRContext ctx;
  OpBuilder b(&ctx);

  const int64_t _ = ShapedType::kDynamic;
  const FloatType f32 = b.getF32Type();
  auto strided = [&ctx](ArrayRef<int64_t> strides, int64_t offset = 0) {
    return StridedLayoutAttr::get(&ctx, offset, strides);
  };
  auto mapAttr = [](AffineMap m) { return AffineMapAttr::get(m); };

  AffineExpr d0 = b.getAffineDimExpr(0);
  AffineExpr d1 = b.getAffineDimExpr(1);
  AffineExpr d2 = b.getAffineDimExpr(2);
  AffineExpr s0 = b.getAffineSymbolExpr(0);

  // 1-D strided<[1]> and identity maps with unused symbols normalize to empty
  // identity layout; custom layout attributes stay unchanged.
  EXPECT_EQ(MemRefType::get({_}, f32, strided({1})).canonicalizeStridedLayout(),
            MemRefType::get({_}, f32));
  EXPECT_EQ(MemRefType::get({16}, f32, mapAttr(AffineMap::get(1, 1, d0)))
                .canonicalizeStridedLayout(),
            MemRefType::get({16}, f32));
  ctx.loadDialect<test::TestDialect>();
  auto customMemRef = MemRefType::get(
      {16}, f32,
      test::TestMemRefLayoutAttr::get(&ctx, b.getStringAttr("custom")));
  EXPECT_EQ(customMemRef.canonicalizeStridedLayout(), customMemRef);

  // Static inner dims with matching static strides canonicalize to identity.
  EXPECT_EQ(MemRefType::get({4, 128}, f32, strided({128, 1}))
                .canonicalizeStridedLayout(),
            MemRefType::get({4, 128}, f32));
  EXPECT_EQ(MemRefType::get({_, 128}, f32, strided({128, 1}))
                .canonicalizeStridedLayout(),
            MemRefType::get({_, 128}, f32));
  EXPECT_EQ(
      MemRefType::get({4, 128}, f32,
                      mapAttr(AffineMap::get(2, 1, d0 * 128 + d1 + s0 - s0)))
          .canonicalizeStridedLayout(),
      MemRefType::get({4, 128}, f32));

  // Dynamic strides or non-zero offsets must not collapse to identity.
  EXPECT_EQ(MemRefType::get({_, 128}, f32, strided({_, 1}))
                .canonicalizeStridedLayout(),
            MemRefType::get({_, 128}, f32,
                            mapAttr(AffineMap::get(2, 1, d0 * s0 + d1))));
  EXPECT_FALSE(MemRefType::get({4, 128}, f32, strided({128, 1}, _))
                   .canonicalizeStridedLayout()
                   .getLayout()
                   .isIdentity());

  // Dynamic, zero, or overflowing inner dims emit symbolic canonical strides
  // and must not collapse to identity.
  auto expectedDynInner2D =
      MemRefType::get({_, _}, f32, mapAttr(AffineMap::get(2, 1, d0 * s0 + d1)));
  EXPECT_EQ(
      MemRefType::get({_, _}, f32, strided({_, 1})).canonicalizeStridedLayout(),
      expectedDynInner2D);
  auto dynInner2DReversed =
      MemRefType::get({_, _}, f32, mapAttr(AffineMap::get(2, 1, d1 + d0 * s0)));
  EXPECT_EQ(dynInner2DReversed.canonicalizeStridedLayout(), dynInner2DReversed);
  EXPECT_EQ(
      MemRefType::get({_, _, 128}, f32, strided({_, 128, 1}))
          .canonicalizeStridedLayout(),
      MemRefType::get({_, _, 128}, f32,
                      mapAttr(AffineMap::get(3, 1, d0 * s0 + d1 * 128 + d2))));
  EXPECT_FALSE(MemRefType::get({4, 0}, f32, strided({_, 1}))
                   .canonicalizeStridedLayout()
                   .getLayout()
                   .isIdentity());
  EXPECT_FALSE(
      MemRefType::get({2, int64_t{1} << 62, 4}, f32, strided({_, 4, 1}))
          .canonicalizeStridedLayout()
          .getLayout()
          .isIdentity());
}

TEST(MemRefLayout, canonicalizeStridedLayout0D) {
  MLIRContext ctx;
  ctx.loadDialect<test::TestDialect>();
  OpBuilder b(&ctx);

  const FloatType f32 = b.getF32Type();
  const AffineExpr zero = getAffineConstantExpr(0, &ctx);
  const AffineExpr four = getAffineConstantExpr(4, &ctx);
  const AffineExpr s0 = getAffineSymbolExpr(0, &ctx);

  auto identity0D = MemRefType::get({}, f32);

  // Zero-offset, unused-symbol, and cancelling-symbol 0-D layouts collapse to
  // identity.
  EXPECT_EQ(
      MemRefType::get({}, f32, StridedLayoutAttr::get(&ctx, /*offset=*/0, {}))
          .canonicalizeStridedLayout(),
      identity0D);
  EXPECT_EQ(MemRefType::get({}, f32, AffineMap::get(0, 1, zero))
                .canonicalizeStridedLayout(),
            identity0D);

  AffineExpr unsimplifiedZero = (s0 + 1) * 2 - s0 * 2 - 2;
  ASSERT_NE(unsimplifiedZero, zero);
  EXPECT_EQ(MemRefType::get({}, f32, AffineMap::get(0, 1, unsimplifiedZero))
                .canonicalizeStridedLayout(),
            identity0D);

  // Non-zero static and dynamic 0-D strided layouts normalize to AffineMapAttr.
  // Reducible symbolic offsets simplify.
  auto staticOffsetAffine =
      MemRefType::get({}, f32, AffineMap::get(0, 0, four));
  EXPECT_EQ(
      MemRefType::get({}, f32, StridedLayoutAttr::get(&ctx, /*offset=*/4, {}))
          .canonicalizeStridedLayout(),
      staticOffsetAffine);

  auto dynOffsetAffine = MemRefType::get({}, f32, AffineMap::get(0, 1, s0));
  EXPECT_EQ(MemRefType::get(
                {}, f32, StridedLayoutAttr::get(&ctx, ShapedType::kDynamic, {}))
                .canonicalizeStridedLayout(),
            dynOffsetAffine);

  AffineExpr unsimplifiedS0 = (s0 + 1) * 2 - s0 - 2;
  ASSERT_NE(unsimplifiedS0, s0);
  auto reducibleDynOffset =
      MemRefType::get({}, f32, AffineMap::get(0, 1, unsimplifiedS0));
  EXPECT_NE(reducibleDynOffset, dynOffsetAffine);
  EXPECT_EQ(reducibleDynOffset.canonicalizeStridedLayout(), dynOffsetAffine);

  // Non-single-result maps and custom identity layouts remain unchanged.
  auto multiResult0D =
      MemRefType::get({}, f32, AffineMap::get(0, 0, {zero, zero}, &ctx));
  EXPECT_EQ(multiResult0D.canonicalizeStridedLayout(), multiResult0D);

  auto zeroResult1D = MemRefType::get({4}, f32, AffineMap::get(1, 0, {}, &ctx));
  EXPECT_EQ(zeroResult1D.canonicalizeStridedLayout(), zeroResult1D);

  auto customMemRef = MemRefType::get(
      {4}, f32,
      test::TestMemRefLayoutAttr::get(&ctx, b.getStringAttr("custom")));
  EXPECT_EQ(customMemRef.canonicalizeStridedLayout(), customMemRef);
}
