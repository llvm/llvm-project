//===- ABIRewriteContextTest.cpp - Unit tests for ABIRewriteContext -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/ABI/ABIRewriteContext.h"
#include <gtest/gtest.h>

using namespace mlir;
using namespace mlir::abi;

namespace {

class MockRewriteContext : public ABIRewriteContext {
public:
  LogicalResult rewriteFunctionDefinition(FunctionOpInterface,
                                          const FunctionClassification &,
                                          OpBuilder &) override {
    return success();
  }

  LogicalResult rewriteCallSite(Operation *, const FunctionClassification &,
                                OpBuilder &) override {
    return success();
  }

  StringRef getDialectNamespace() const override { return "mock"; }
};

TEST(ABIRewriteContextTest, MockCanBeConstructedAndDestroyed) {
  MockRewriteContext ctx;
  EXPECT_EQ(ctx.getDialectNamespace(), "mock");
}

TEST(ABIRewriteContextTest, ArgClassificationDirect) {
  auto c = ArgClassification::getDirect();
  EXPECT_EQ(c.getKind(), ArgKind::Direct);
  EXPECT_EQ(c.getCoercedType(), nullptr);
  EXPECT_TRUE(c.getCanFlatten());
  EXPECT_FALSE(c.isInReg());
  EXPECT_TRUE(c.isPassThrough());
}

TEST(ABIRewriteContextTest, ArgClassificationInRegNotPassThroughAndEquality) {
  auto plain = ArgClassification::getDirect();
  auto inReg = ArgClassification::getDirect();
  inReg.setInReg(true);

  EXPECT_TRUE(plain.isPassThrough());
  EXPECT_FALSE(inReg.isPassThrough());
  EXPECT_FALSE(plain == inReg);

  auto inRegCopy = ArgClassification::getDirect();
  inRegCopy.setInReg(true);
  EXPECT_TRUE(inReg == inRegCopy);

  FunctionClassification fc;
  fc.returnInfo = ArgClassification::getDirect();
  fc.argInfos.push_back(inReg);
  EXPECT_TRUE(fc.needsRewrite());

  auto indirectPlain = ArgClassification::getIndirect(llvm::Align(8), false, 0);
  auto indirectInReg = indirectPlain;
  indirectInReg.setInReg(true);
  EXPECT_FALSE(indirectPlain == indirectInReg);
  EXPECT_FALSE(indirectInReg.isPassThrough());
}

TEST(ABIRewriteContextTest,
     ArgClassificationSretAfterThisNotPassThroughAndEquality) {
#ifdef NDEBUG
  auto directSret = ArgClassification::getDirect();
  directSret.setSRetAfterThis(true);
  EXPECT_FALSE(directSret.isPassThrough());
  EXPECT_FALSE(directSret == ArgClassification::getDirect());
#endif

  auto indirectPlain = ArgClassification::getIndirect(llvm::Align(8), false, 0);
  auto indirectSret = indirectPlain;
  indirectSret.setSRetAfterThis(true);
  EXPECT_FALSE(indirectSret.isPassThrough());
  EXPECT_FALSE(indirectPlain == indirectSret);

  auto indirectSretCopy = indirectPlain;
  indirectSretCopy.setSRetAfterThis(true);
  EXPECT_TRUE(indirectSret == indirectSretCopy);

  auto indirectBoth = indirectSret;
  indirectBoth.setInReg(true);
  EXPECT_FALSE(indirectBoth == indirectSret);
}

TEST(ABIRewriteContextTest, ArgClassificationDirectWithType) {
  MLIRContext mlirCtx;
  auto i32 = IntegerType::get(&mlirCtx, 32);
  auto c = ArgClassification::getDirect(i32, /*offset=*/0);
  EXPECT_EQ(c.getKind(), ArgKind::Direct);
  EXPECT_EQ(c.getCoercedType(), i32);
}

TEST(ABIRewriteContextTest, ArgClassificationIgnore) {
  auto c = ArgClassification::getIgnore();
  EXPECT_EQ(c.getKind(), ArgKind::Ignore);
}

TEST(ABIRewriteContextTest, ArgClassificationIndirect) {
  auto c = ArgClassification::getIndirect(llvm::Align(8), true, 0);
  EXPECT_EQ(c.getKind(), ArgKind::Indirect);
  EXPECT_EQ(c.getIndirectAlign(), llvm::Align(8));
  EXPECT_TRUE(c.isByVal());
  EXPECT_EQ(c.getIndirectAddrSpace(), 0u);
}

TEST(ABIRewriteContextTest, ArgClassificationIndirectNoByVal) {
  auto c = ArgClassification::getIndirect(llvm::Align(16), false, 0);
  EXPECT_EQ(c.getKind(), ArgKind::Indirect);
  EXPECT_EQ(c.getIndirectAlign(), llvm::Align(16));
  EXPECT_FALSE(c.isByVal());
}

TEST(ABIRewriteContextTest, ArgClassificationIndirectAddrSpace) {
  auto c = ArgClassification::getIndirect(llvm::Align(8), true, 5);
  EXPECT_EQ(c.getKind(), ArgKind::Indirect);
  EXPECT_EQ(c.getIndirectAddrSpace(), 5u);
  EXPECT_FALSE(c == ArgClassification::getIndirect(llvm::Align(8), true, 0));
}

TEST(ABIRewriteContextTest, ArgClassificationIndirectAliased) {
  auto c = ArgClassification::getIndirectAliased(llvm::Align(8), 4);
  EXPECT_EQ(c.getKind(), ArgKind::IndirectAliased);
  EXPECT_EQ(c.getIndirectAlign(), llvm::Align(8));
  EXPECT_EQ(c.getIndirectAddrSpace(), 4u);
  EXPECT_FALSE(c.isPassThrough());
  EXPECT_FALSE(c == ArgClassification::getIndirect(llvm::Align(8), false, 4));
}

TEST(ABIRewriteContextTest, ArgClassificationExtend) {
  MLIRContext mlirCtx;
  auto i8 = IntegerType::get(&mlirCtx, 8);

  auto signExt = ArgClassification::getExtend(i8, true);
  EXPECT_EQ(signExt.getKind(), ArgKind::Extend);
  EXPECT_TRUE(signExt.isSignExtend());

  auto zeroExt = ArgClassification::getExtend(i8, false);
  EXPECT_EQ(zeroExt.getKind(), ArgKind::Extend);
  EXPECT_FALSE(zeroExt.isSignExtend());
}

TEST(ABIRewriteContextTest, FunctionClassificationHoldsReturnAndArgs) {
  FunctionClassification fc;
  fc.returnInfo = ArgClassification::getDirect();
  fc.argInfos.push_back(ArgClassification::getDirect());
  fc.argInfos.push_back(
      ArgClassification::getIndirect(llvm::Align(8), true, 0));
  fc.argInfos.push_back(ArgClassification::getIgnore());

  EXPECT_EQ(fc.returnInfo.getKind(), ArgKind::Direct);
  EXPECT_EQ(fc.argInfos.size(), 3u);
  EXPECT_EQ(fc.argInfos[0].getKind(), ArgKind::Direct);
  EXPECT_EQ(fc.argInfos[1].getKind(), ArgKind::Indirect);
  EXPECT_EQ(fc.argInfos[2].getKind(), ArgKind::Ignore);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG)
TEST(ABIRewriteContextTest, ArgClassificationKindAssertions) {
  MLIRContext mlirCtx;
  auto i8 = IntegerType::get(&mlirCtx, 8);
  auto direct = ArgClassification::getDirect();
  auto directOffset = ArgClassification::getDirect(i8, /*offset=*/4);
  auto extend = ArgClassification::getExtend(i8, /*signExt=*/true);
  auto indirect = ArgClassification::getIndirect(llvm::Align(8), true, 0);
  auto aliased = ArgClassification::getIndirectAliased(llvm::Align(8), 0);
  auto ignore = ArgClassification::getIgnore();
  auto expand = ArgClassification::getExpand();

  EXPECT_DEATH((void)indirect.getCoercedType(), "coercedType");
  EXPECT_DEATH((void)aliased.getCoercedType(), "coercedType");
  EXPECT_DEATH((void)ignore.getCoercedType(), "coercedType");
  EXPECT_DEATH((void)expand.getCoercedType(), "coercedType");
  EXPECT_DEATH(ignore.setCoercedType(i8), "coercedType");
  EXPECT_DEATH(directOffset.setCoercedType(nullptr), "direct offset");

  EXPECT_DEATH((void)direct.getIndirectAlign(), "indirectAlign");
  EXPECT_DEATH((void)extend.getIndirectAlign(), "indirectAlign");
  EXPECT_DEATH((void)ignore.getIndirectAlign(), "indirectAlign");
  EXPECT_DEATH((void)expand.getIndirectAlign(), "indirectAlign");

  EXPECT_DEATH((void)direct.getIndirectAddrSpace(), "indirectAddrSpace");
  EXPECT_DEATH((void)extend.getIndirectAddrSpace(), "indirectAddrSpace");
  EXPECT_DEATH((void)ignore.getIndirectAddrSpace(), "indirectAddrSpace");
  EXPECT_DEATH((void)expand.getIndirectAddrSpace(), "indirectAddrSpace");

  EXPECT_DEATH((void)direct.isSignExtend(), "signExtend");
  EXPECT_DEATH((void)indirect.isSignExtend(), "signExtend");
  EXPECT_DEATH((void)aliased.isSignExtend(), "signExtend");
  EXPECT_DEATH((void)ignore.isSignExtend(), "signExtend");
  EXPECT_DEATH((void)expand.isSignExtend(), "signExtend");

  EXPECT_DEATH((void)direct.isConservative(), "conservative");
  EXPECT_DEATH((void)indirect.isConservative(), "conservative");
  EXPECT_DEATH((void)aliased.isConservative(), "conservative");
  EXPECT_DEATH((void)ignore.isConservative(), "conservative");
  EXPECT_DEATH((void)expand.isConservative(), "conservative");

  EXPECT_DEATH((void)extend.getCanFlatten(), "canFlatten");
  EXPECT_DEATH((void)indirect.getCanFlatten(), "canFlatten");
  EXPECT_DEATH((void)aliased.getCanFlatten(), "canFlatten");
  EXPECT_DEATH((void)ignore.getCanFlatten(), "canFlatten");
  EXPECT_DEATH((void)expand.getCanFlatten(), "canFlatten");
  EXPECT_DEATH(extend.setCanFlatten(false), "canFlatten");

  EXPECT_DEATH((void)direct.isByVal(), "byVal");
  EXPECT_DEATH((void)extend.isByVal(), "byVal");
  EXPECT_DEATH((void)aliased.isByVal(), "byVal");
  EXPECT_DEATH((void)ignore.isByVal(), "byVal");
  EXPECT_DEATH((void)expand.isByVal(), "byVal");

  EXPECT_DEATH((void)aliased.isInReg(), "inReg");
  EXPECT_DEATH((void)ignore.isInReg(), "inReg");
  EXPECT_DEATH((void)expand.isInReg(), "inReg");
  EXPECT_DEATH(aliased.setInReg(true), "inReg");
  EXPECT_DEATH(ignore.setInReg(true), "inReg");
  EXPECT_DEATH(expand.setInReg(true), "inReg");

  EXPECT_DEATH((void)direct.isSRetAfterThis(), "sretAfterThis");
  EXPECT_DEATH((void)extend.isSRetAfterThis(), "sretAfterThis");
  EXPECT_DEATH((void)aliased.isSRetAfterThis(), "sretAfterThis");
  EXPECT_DEATH((void)ignore.isSRetAfterThis(), "sretAfterThis");
  EXPECT_DEATH((void)expand.isSRetAfterThis(), "sretAfterThis");
  EXPECT_DEATH(direct.setSRetAfterThis(true), "sretAfterThis");
  EXPECT_DEATH(extend.setSRetAfterThis(true), "sretAfterThis");
  EXPECT_DEATH(aliased.setSRetAfterThis(true), "sretAfterThis");
  EXPECT_DEATH(ignore.setSRetAfterThis(true), "sretAfterThis");
  EXPECT_DEATH(expand.setSRetAfterThis(true), "sretAfterThis");

  EXPECT_DEATH((void)indirect.getDirectOffset(), "directOffset");
  EXPECT_DEATH((void)aliased.getDirectOffset(), "directOffset");
  EXPECT_DEATH((void)ignore.getDirectOffset(), "directOffset");
  EXPECT_DEATH((void)expand.getDirectOffset(), "directOffset");

  EXPECT_DEATH((void)indirect.getDirectAlign(), "directAlign");
  EXPECT_DEATH((void)aliased.getDirectAlign(), "directAlign");
  EXPECT_DEATH((void)ignore.getDirectAlign(), "directAlign");
  EXPECT_DEATH((void)expand.getDirectAlign(), "directAlign");
}
#endif
} // namespace
