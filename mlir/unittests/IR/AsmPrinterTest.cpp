//===- AsmPrinterTest.cpp - Assembly printer tests
//-------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TestDialect.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace mlir;

namespace {
class StableSSAIDsTest : public testing::Test {
protected:
  StableSSAIDsTest() { context.allowUnregisteredDialects(); }

  OwningOpRef<ModuleOp> parse(StringRef text) {
    return parseSourceString<ModuleOp>(text, &context);
  }

  SmallVector<std::string> names(ModuleOp module, bool stable = true) {
    AsmState state(module, OpPrintingFlags().printStableSSAIDs(stable));
    SmallVector<std::string> result;
    module.walk([&](Operation *op) {
      for (Value value : op->getResults()) {
        std::string name;
        llvm::raw_string_ostream os(name);
        value.printAsOperand(os, state);
        result.push_back(std::move(name));
      }
    });
    return result;
  }

  std::string print(ModuleOp module) {
    std::string text;
    llvm::raw_string_ostream os(text);
    module.print(os, OpPrintingFlags().printStableSSAIDs());
    return text;
  }

  MLIRContext context;
};

TEST_F(StableSSAIDsTest, MovingAndInsertingOperations) {
  auto module = parse(R"mlir(
    %a = "test.a"() : () -> i32
    %b = "test.b"() : () -> i32
    %use = "test.use"(%a, %b) : (i32, i32) -> i32
  )mlir");
  ASSERT_TRUE(module);
  auto before = names(*module);
  auto &ops = module->getBody()->getOperations();
  Operation *a = &ops.front();
  Operation *b = a->getNextNode();
  b->moveBefore(a);
  auto moved = names(*module);
  EXPECT_EQ(before[0], moved[1]);
  EXPECT_EQ(before[1], moved[0]);
  EXPECT_EQ(before[2], moved[2]);

  OperationState state(module->getLoc(), "test.inserted");
  state.addTypes(IntegerType::get(&context, 32));
  Operation *inserted = Operation::create(state);
  ops.insert(Block::iterator(a), inserted);
  auto after = names(*module);
  EXPECT_EQ(before[0], after[2]);
  EXPECT_EQ(before[1], after[0]);
  EXPECT_EQ(before[2], after[3]);
}

TEST_F(StableSSAIDsTest, CollisionCountersAreIndependent) {
  auto module = parse(R"mlir(
    %a0 = "test.a"() : () -> i32
    %a1 = "test.a"() : () -> i32
    %b0 = "test.b"() : () -> i32
    %b1 = "test.b"() : () -> i32
    %a2 = "test.a"() : () -> i32
  )mlir");
  ASSERT_TRUE(module);
  auto before = names(*module);
  EXPECT_EQ(before[0] + "_0", before[1]);
  EXPECT_EQ(before[2] + "_0", before[3]);
  EXPECT_EQ(before[0] + "_1", before[4]);
  auto &ops = module->getBody()->getOperations();
  std::next(ops.begin())->erase();
  auto after = names(*module);
  EXPECT_EQ(before[2], after[1]);
  EXPECT_EQ(before[3], after[2]);
  EXPECT_EQ(before[1], after[3]);
}

TEST_F(StableSSAIDsTest, ContextAndLocationIndependent) {
  StringRef text = R"mlir(
    %a = "test.a"() {value = 42 : i32} : () -> i32
    %b = "test.b"(%a) : (i32) -> i64
  )mlir";
  auto module = parse(text);
  ASSERT_TRUE(module);
  auto before = names(*module);
  module->walk([&](Operation *op) {
    op->setLoc(FileLineColLoc::get(&context, "moved.mlir", 42, 7));
  });
  EXPECT_EQ(before, names(*module));

  MLIRContext otherContext;
  otherContext.allowUnregisteredDialects();
  // Perturb interning order in the second context.
  (void)StringAttr::get(&otherContext, "unrelated");
  auto other = parseSourceString<ModuleOp>(text, &otherContext);
  ASSERT_TRUE(other);
  EXPECT_EQ(before, names(*other));
}

TEST_F(StableSSAIDsTest, SignatureIncludesAttributesPropertiesAndTypes) {
  auto module = parse(R"mlir(
    %a = "test.a"() {value = 1 : i32} : () -> i32
    %b = "test.a"() {value = 2 : i32} : () -> i32
    %c = "test.a"() <{value = 1 : i32}> : () -> i32
    %d = "test.a"() <{value = 2 : i32}> : () -> i32
    %e = "test.a"() {value = 1 : i32} : () -> i64
  )mlir");
  ASSERT_TRUE(module);
  auto result = names(*module);
  EXPECT_NE(result[0], result[1]);
  EXPECT_NE(result[2], result[3]);
  EXPECT_NE(result[0], result[4]);
  EXPECT_EQ(std::string::npos, result[1].find('_'));
  EXPECT_EQ(std::string::npos, result[3].find('_'));
  EXPECT_EQ(std::string::npos, result[4].find('_'));
}

TEST_F(StableSSAIDsTest, OperandsDoNotPropagateRenaming) {
  auto module = parse(R"mlir(
    %a = "test.a"() : () -> i32
    %b = "test.b"() : () -> i32
    %use = "test.use"(%a) : (i32) -> i32
  )mlir");
  ASSERT_TRUE(module);
  auto before = names(*module);
  auto &ops = module->getBody()->getOperations();
  ops.back().setOperand(0, std::next(ops.begin())->getResult(0));
  EXPECT_EQ(before, names(*module));
}

TEST_F(StableSSAIDsTest, RoundTripRegionsArgumentsAndMultipleResults) {
  auto module = parse(R"mlir(
    "test.region"() ({
    ^bb0(%arg: i32):
      %a:2 = "test.a"(%arg) : (i32) -> (i32, i64)
      "test.use"(%a#0, %a#1) : (i32, i64) -> ()
    }, {
    ^bb0(%arg: i32):
      %a:2 = "test.a"(%arg) : (i32) -> (i32, i64)
      "test.use"(%a#0, %a#1) : (i32, i64) -> ()
    }) : () -> ()
  )mlir");
  ASSERT_TRUE(module);
  std::string text = print(*module);
  auto roundTrip = parse(text);
  ASSERT_TRUE(roundTrip);
  EXPECT_EQ(text, print(*roundTrip));
  auto result = names(*module);
  EXPECT_EQ(result[0].substr(0, result[0].find('#')) + "#1", result[1]);
}

TEST_F(StableSSAIDsTest, CustomResultGroupsAndNameLocArePreserved) {
  context.getOrLoadDialect<test::TestDialect>();
  auto module = parse(R"mlir(
    %a, %b:2 = "test.custom_result_name"() <{names = ["first", "rest"]}>
        : () -> (i32, i32, i32)
  )mlir");
  ASSERT_TRUE(module);
  EXPECT_EQ((SmallVector<std::string>{"%first", "%rest#0", "%rest#1"}),
            names(*module));
  auto roundTrip = parse(print(*module));
  ASSERT_TRUE(roundTrip);
  EXPECT_EQ(print(*module), print(*roundTrip));

  auto unnamed = parse(R"mlir(
    %a = "unknown.a"() : () -> i32 loc("chosen")
  )mlir");
  ASSERT_TRUE(unnamed);
  AsmState state(*unnamed,
                 OpPrintingFlags().printStableSSAIDs().printNameLocAsPrefix());
  std::string name;
  llvm::raw_string_ostream os(name);
  unnamed->getBody()->front().getResult(0).printAsOperand(os, state);
  EXPECT_EQ("%chosen", name);
}

TEST_F(StableSSAIDsTest, DefaultNumberingIsUnchanged) {
  auto module = parse(R"mlir(
    %a = "test.a"() : () -> i32
    %b = "test.b"() : () -> i32
  )mlir");
  ASSERT_TRUE(module);
  EXPECT_EQ((SmallVector<std::string>{"%0", "%1"}), names(*module, false));
}
} // namespace
