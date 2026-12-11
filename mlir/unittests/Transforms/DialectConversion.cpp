//===- DialectConversion.cpp - Dialect conversion unit tests --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Config/mlir-config.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OwningOpRef.h"
#include "gtest/gtest.h"
#include <functional>

using namespace mlir;

static Operation *createOp(MLIRContext *context) {
  context->allowUnregisteredDialects();
  return Operation::create(
      UnknownLoc::get(context), OperationName("foo.bar", context), {}, {},
      NamedAttrList(), /*properties=*/PropertyRef(), {}, 0);
}

namespace {
struct DummyOp {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DummyOp)

  static StringRef getOperationName() { return "foo.bar"; }
};

TEST(DialectConversionTest, DynamicallyLegalOpCallbackOrder) {
  MLIRContext context;
  ConversionTarget target(context);

  int index = 0;
  int callbackCalled1 = 0;
  target.addDynamicallyLegalOp<DummyOp>([&](Operation *) {
    callbackCalled1 = ++index;
    return true;
  });

  int callbackCalled2 = 0;
  target.addDynamicallyLegalOp<DummyOp>(
      [&](Operation *) -> std::optional<bool> {
        callbackCalled2 = ++index;
        return std::nullopt;
      });

  auto *op = createOp(&context);
  EXPECT_TRUE(target.isLegal(op));
  EXPECT_EQ(2, callbackCalled1);
  EXPECT_EQ(1, callbackCalled2);
  EXPECT_FALSE(target.isIllegal(op));
  EXPECT_EQ(4, callbackCalled1);
  EXPECT_EQ(3, callbackCalled2);
  op->destroy();
}

TEST(DialectConversionTest, DynamicallyLegalOpCallbackSkip) {
  MLIRContext context;
  ConversionTarget target(context);

  int index = 0;
  int callbackCalled = 0;
  target.addDynamicallyLegalOp<DummyOp>(
      [&](Operation *) -> std::optional<bool> {
        callbackCalled = ++index;
        return std::nullopt;
      });

  auto *op = createOp(&context);
  EXPECT_FALSE(target.isLegal(op));
  EXPECT_EQ(1, callbackCalled);
  EXPECT_FALSE(target.isIllegal(op));
  EXPECT_EQ(2, callbackCalled);
  op->destroy();
}

TEST(DialectConversionTest, DynamicallyLegalUnknownOpCallbackOrder) {
  MLIRContext context;
  ConversionTarget target(context);

  int index = 0;
  int callbackCalled1 = 0;
  target.markUnknownOpDynamicallyLegal([&](Operation *) {
    callbackCalled1 = ++index;
    return true;
  });

  int callbackCalled2 = 0;
  target.markUnknownOpDynamicallyLegal([&](Operation *) -> std::optional<bool> {
    callbackCalled2 = ++index;
    return std::nullopt;
  });

  auto *op = createOp(&context);
  EXPECT_TRUE(target.isLegal(op));
  EXPECT_EQ(2, callbackCalled1);
  EXPECT_EQ(1, callbackCalled2);
  EXPECT_FALSE(target.isIllegal(op));
  EXPECT_EQ(4, callbackCalled1);
  EXPECT_EQ(3, callbackCalled2);
  op->destroy();
}

TEST(DialectConversionTest, DynamicallyLegalReturnNone) {
  MLIRContext context;
  ConversionTarget target(context);

  target.addDynamicallyLegalOp<DummyOp>(
      [&](Operation *) -> std::optional<bool> { return std::nullopt; });

  auto *op = createOp(&context);
  EXPECT_FALSE(target.isLegal(op));
  EXPECT_FALSE(target.isIllegal(op));

  EXPECT_TRUE(succeeded(applyPartialConversion(op, target, {})));
  EXPECT_TRUE(failed(applyFullConversion(op, target, {})));

  op->destroy();
}

TEST(DialectConversionTest, DynamicallyLegalUnknownReturnNone) {
  MLIRContext context;
  ConversionTarget target(context);

  target.markUnknownOpDynamicallyLegal(
      [&](Operation *) -> std::optional<bool> { return std::nullopt; });

  auto *op = createOp(&context);
  EXPECT_FALSE(target.isLegal(op));
  EXPECT_FALSE(target.isIllegal(op));

  EXPECT_TRUE(succeeded(applyPartialConversion(op, target, {})));
  EXPECT_TRUE(failed(applyFullConversion(op, target, {})));

  op->destroy();
}

using RewriteCallback =
    std::function<LogicalResult(Operation *, ConversionPatternRewriter &)>;

struct CallbackConversionPattern : ConversionPattern {
  CallbackConversionPattern(MLIRContext *context, RewriteCallback callback,
                            unsigned benefit)
      : ConversionPattern("foo.bar", benefit, context),
        callback(std::move(callback)) {
    setHasBoundedRewriteRecursion();
  }

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value>,
                  ConversionPatternRewriter &rewriter) const override {
    return callback(op, rewriter);
  }

  RewriteCallback callback;
};

class RewriteCheckTest : public testing::Test {
protected:
  RewriteCheckTest() : target(context), patterns(&context) {
    context.disableMultithreading();
    context.allowUnregisteredDialects();
    OperationState state(UnknownLoc::get(&context), "foo.bar");
    auto *block = new Block;
    block->addArgument(Builder(&context).getI32Type(), state.location);
    state.addRegion()->push_back(block);
    root = Operation::create(state);
    target.markUnknownOpDynamicallyLegal([&](Operation *op) {
      return op != root.get() || op->hasAttr("legal");
    });
  }

  void addPattern(RewriteCallback callback, unsigned benefit = 1) {
    patterns.add<CallbackConversionPattern>(&context, std::move(callback),
                                            benefit);
  }

  LogicalResult convert() {
    ConversionConfig config;
    config.foldingMode = DialectConversionFoldingMode::Never;
    return applyPartialConversion(root.get(), target, std::move(patterns),
                                  config);
  }

  MLIRContext context;
  OwningOpRef<Operation *> root;
  ConversionTarget target;
  RewritePatternSet patterns;
};

TEST_F(RewriteCheckTest, RetryBlockConversionAfterRollback) {
  unsigned attempts = 0;
  auto convertBlock = [&](Operation *op, ConversionPatternRewriter &rewriter) {
    ++attempts;
    TypeConverter::SignatureConversion signature(1);
    signature.addInputs(0, rewriter.getI64Type());
    return rewriter.applySignatureConversion(&op->getRegion(0).front(),
                                             signature);
  };
  addPattern(
      [&](Operation *op, ConversionPatternRewriter &rewriter) {
        convertBlock(op, rewriter);
        return failure();
      },
      /*benefit=*/2);
  addPattern([&](Operation *op, ConversionPatternRewriter &rewriter) {
    convertBlock(op, rewriter);
    rewriter.modifyOpInPlace(
        op, [&] { op->setAttr("legal", rewriter.getUnitAttr()); });
    return success();
  });
  EXPECT_TRUE(succeeded(convert()));
  EXPECT_EQ(attempts, 2u);
  EXPECT_TRUE(
      root->getRegion(0).front().getArgument(0).getType().isInteger(64));
}

TEST_F(RewriteCheckTest, CancelModificationInMiddleOfLog) {
  Operation *child = createOp(&context);
  root->getRegion(0).front().push_back(child);
  addPattern([&](Operation *op, ConversionPatternRewriter &rewriter) {
    rewriter.modifyOpInPlace(
        op, [&] { op->setAttr("kept", rewriter.getUnitAttr()); });
    rewriter.startOpModification(op);
    rewriter.modifyOpInPlace(
        child, [&] { child->setAttr("modified", rewriter.getUnitAttr()); });
    rewriter.cancelOpModification(op);
    rewriter.modifyOpInPlace(
        op, [&] { op->setAttr("legal", rewriter.getUnitAttr()); });
    return success();
  });
  EXPECT_TRUE(succeeded(convert()));
  EXPECT_TRUE(root->hasAttr("kept"));
  EXPECT_TRUE(child->hasAttr("modified"));
}

#if MLIR_ENABLE_EXPENSIVE_PATTERN_API_CHECKS
TEST_F(RewriteCheckTest, BlockSignatureCannotBeConvertedTwice) {
  addPattern([&](Operation *op, ConversionPatternRewriter &rewriter) {
    Block *block = &op->getRegion(0).front();
    TypeConverter::SignatureConversion signature(1);
    signature.addInputs(0, rewriter.getI64Type());
    rewriter.applySignatureConversion(block, signature);
    rewriter.applySignatureConversion(block, signature);
    return failure();
  });
  EXPECT_DEATH_IF_SUPPORTED((void)convert(), "block was already converted");
}

TEST_F(RewriteCheckTest, EarlierModificationDoesNotSatisfyRootCheck) {
  addPattern([&](Operation *op, ConversionPatternRewriter &rewriter) {
    if (!op->hasAttr("modified"))
      rewriter.modifyOpInPlace(
          op, [&] { op->setAttr("modified", rewriter.getUnitAttr()); });
    // The recursive application does not modify its root. The outer pattern's
    // modification must not satisfy its root check.
    return success();
  });
  EXPECT_DEATH_IF_SUPPORTED((void)convert(),
                            "expected pattern to replace the root operation");
}

TEST_F(RewriteCheckTest, CanceledModificationDoesNotSatisfyRootCheck) {
  Operation *child = createOp(&context);
  root->getRegion(0).front().push_back(child);
  addPattern([&](Operation *op, ConversionPatternRewriter &rewriter) {
    rewriter.startOpModification(op);
    rewriter.modifyOpInPlace(
        child, [&] { child->setAttr("modified", rewriter.getUnitAttr()); });
    rewriter.cancelOpModification(op);
    // Only the child's modification remains in the log.
    return success();
  });
  EXPECT_DEATH_IF_SUPPORTED((void)convert(),
                            "expected pattern to replace the root operation");
}

TEST_F(RewriteCheckTest, CanceledLastModificationDoesNotSatisfyRootCheck) {
  addPattern([&](Operation *op, ConversionPatternRewriter &rewriter) {
    rewriter.startOpModification(op);
    rewriter.cancelOpModification(op);
    return success();
  });
  EXPECT_DEATH_IF_SUPPORTED((void)convert(),
                            "expected pattern to replace the root operation");
}
#endif
} // namespace
