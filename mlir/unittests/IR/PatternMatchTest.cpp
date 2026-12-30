//===- PatternMatchTest.cpp - PatternMatch unit tests ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/PatternMatch.h"
#include "gtest/gtest.h"

#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

#include "TestOpsPatterns.h"

using namespace mlir;

namespace {
struct AnOpRewritePattern : OpRewritePattern<test::OpA> {
  AnOpRewritePattern(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/1,
                         /*generatedNames=*/{test::OpB::getOperationName()}) {}

  LogicalResult matchAndRewrite(test::OpA op,
                                PatternRewriter &rewriter) const override {
    return failure();
  }
};
TEST(OpRewritePatternTest, GetGeneratedNames) {
  MLIRContext context;
  AnOpRewritePattern pattern(&context);
  ArrayRef<OperationName> ops = pattern.getGeneratedOps();

  ASSERT_EQ(ops.size(), 1u);
  ASSERT_EQ(ops.front().getStringRef(), test::OpB::getOperationName());
}
} // end anonymous namespace

namespace {
template <int ID>
struct ConstructorArgumentPattern : RewritePattern {
  ConstructorArgumentPattern(MLIRContext *context, std::string argument,
                             std::vector<std::string> *arguments)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, context) {
    arguments->push_back(std::move(argument));
  }

  LogicalResult matchAndRewrite(Operation *, PatternRewriter &) const override {
    return failure();
  }
};

using ConstructorArgumentPattern0 = ConstructorArgumentPattern<0>;
using ConstructorArgumentPattern1 = ConstructorArgumentPattern<1>;

TEST(RewritePatternSetTest, CopyArgumentsWhenAddingMultiplePatterns) {
  MLIRContext context;
  std::vector<std::string> arguments;

  RewritePatternSet addPatterns(&context);
  addPatterns.add<ConstructorArgumentPattern0, ConstructorArgumentPattern1>(
      &context, std::string("add"), &arguments);
  EXPECT_EQ(arguments, (std::vector<std::string>{"add", "add"}));

  arguments.clear();
  RewritePatternSet labeledPatterns(&context);
  labeledPatterns
      .addWithLabel<ConstructorArgumentPattern0, ConstructorArgumentPattern1>(
          {"test"}, &context, std::string("addWithLabel"), &arguments);
  EXPECT_EQ(arguments,
            (std::vector<std::string>{"addWithLabel", "addWithLabel"}));

  arguments.clear();
  RewritePatternSet insertPatterns(&context);
  insertPatterns
      .insert<ConstructorArgumentPattern0, ConstructorArgumentPattern1>(
          &context, std::string("insert"), &arguments);
  EXPECT_EQ(arguments, (std::vector<std::string>{"insert", "insert"}));
}
} // end anonymous namespace

namespace {
LogicalResult anOpRewritePatternFunc(test::OpA op, PatternRewriter &rewriter) {
  return failure();
}
TEST(AnOpRewritePatternTest, PatternFuncAttributes) {
  MLIRContext context;
  RewritePatternSet patterns(&context);

  patterns.add(anOpRewritePatternFunc, /*benefit=*/3,
               /*generatedNames=*/{test::OpB::getOperationName()});
  ASSERT_EQ(patterns.getNativePatterns().size(), 1U);
  auto &pattern = patterns.getNativePatterns().front();
  ASSERT_EQ(pattern->getBenefit(), 3);
  ASSERT_EQ(pattern->getGeneratedOps().size(), 1U);
  ASSERT_EQ(pattern->getGeneratedOps().front().getStringRef(),
            test::OpB::getOperationName());
}
} // end anonymous namespace

#if MLIR_ENABLE_PDL_IN_PATTERNMATCH
namespace {
class TestPDLResultList : public PDLResultList {
public:
  TestPDLResultList() : PDLResultList(/*maxNumResults=*/4) {}
  ArrayRef<PDLValue> getResults() const { return results; }
};

TEST(PDLValueTest, BlockAndRegion) {
  Region region;
  Block &block = region.emplaceBlock();

  PDLValue blockVal(&block);
  EXPECT_TRUE(static_cast<bool>(blockVal));
  EXPECT_EQ(blockVal.getKind(), PDLValue::Kind::Block);
  EXPECT_TRUE(blockVal.isa<Block *>());
  EXPECT_FALSE(blockVal.isa<Region *>());
  EXPECT_EQ(blockVal.cast<Block *>(), &block);
  EXPECT_EQ(blockVal.dyn_cast<Block *>(), &block);
  EXPECT_EQ(blockVal.dyn_cast<Region *>(), nullptr);

  PDLValue regionVal(&region);
  EXPECT_TRUE(static_cast<bool>(regionVal));
  EXPECT_EQ(regionVal.getKind(), PDLValue::Kind::Region);
  EXPECT_TRUE(regionVal.isa<Region *>());
  EXPECT_FALSE(regionVal.isa<Block *>());
  EXPECT_EQ(regionVal.cast<Region *>(), &region);
  EXPECT_EQ(regionVal.dyn_cast<Region *>(), &region);
  EXPECT_EQ(regionVal.dyn_cast<Block *>(), nullptr);

  // Check printing of kinds and values.
  std::string out;
  llvm::raw_string_ostream os(out);
  PDLValue::print(os, PDLValue::Kind::Block);
  EXPECT_EQ(out, "Block");
  out.clear();
  PDLValue::print(os, PDLValue::Kind::Region);
  EXPECT_EQ(out, "Region");
  out.clear();
  blockVal.print(os);
  EXPECT_FALSE(out.empty());
  out.clear();
  regionVal.print(os);
  EXPECT_FALSE(out.empty());

  // Check PDLResultList::push_back.
  TestPDLResultList resultList;
  resultList.push_back(&block);
  resultList.push_back(&region);
  ASSERT_EQ(resultList.getResults().size(), 2u);
  EXPECT_EQ(resultList.getResults()[0].dyn_cast<Block *>(), &block);
  EXPECT_EQ(resultList.getResults()[1].dyn_cast<Region *>(), &region);

  // Check ProcessPDLValue for Block * and Region *.
  using detail::pdl_function_builder::ProcessPDLValue;
  MLIRContext context;
  PatternRewriter rewriter(&context);
  auto errorFn = [](const Twine &) -> LogicalResult { return failure(); };
  EXPECT_TRUE(succeeded(
      ProcessPDLValue<Block *>::verifyAsArg(errorFn, blockVal, /*argIdx=*/0)));
  EXPECT_TRUE(failed(ProcessPDLValue<Block *>::verifyAsArg(errorFn, PDLValue(),
                                                           /*argIdx=*/0)));
  EXPECT_EQ(ProcessPDLValue<Block *>::processAsArg(blockVal), &block);

  EXPECT_TRUE(succeeded(ProcessPDLValue<Region *>::verifyAsArg(
      errorFn, regionVal, /*argIdx=*/0)));
  EXPECT_TRUE(failed(ProcessPDLValue<Region *>::verifyAsArg(errorFn, PDLValue(),
                                                            /*argIdx=*/0)));
  EXPECT_EQ(ProcessPDLValue<Region *>::processAsArg(regionVal), &region);

  TestPDLResultList processedResults;
  ProcessPDLValue<Block *>::processAsResult(rewriter, processedResults, &block);
  ProcessPDLValue<Region *>::processAsResult(rewriter, processedResults,
                                             &region);
  ASSERT_EQ(processedResults.getResults().size(), 2u);
  EXPECT_EQ(processedResults.getResults()[0].dyn_cast<Block *>(), &block);
  EXPECT_EQ(processedResults.getResults()[1].dyn_cast<Region *>(), &region);
}
} // end anonymous namespace
#endif // MLIR_ENABLE_PDL_IN_PATTERNMATCH
