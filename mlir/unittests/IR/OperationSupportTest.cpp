//===- OperationSupportTest.cpp - Operation support unit tests ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/OperationSupport.h"
#include "TestOpsPatterns.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ExtensibleDialect.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Interfaces/FoldInterfaces.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/Repeated.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::detail;

static Operation *createOp(MLIRContext *context, ArrayRef<Value> operands = {},
                           ArrayRef<Type> resultTypes = {},
                           unsigned int numRegions = 0) {
  context->allowUnregisteredDialects();
  return Operation::create(
      UnknownLoc::get(context), OperationName("foo.bar", context), resultTypes,
      operands, NamedAttrList(), PropertyRef(), {}, numRegions);
}

namespace {
TEST(DynamicOpDefinitionTest, Lookup) {
  MLIRContext context;
  context.getOrLoadDialect<test::TestDialect>();

  EXPECT_NE(DynamicOpDefinition::lookup("test.dynamic_generic", &context),
            nullptr);
  EXPECT_EQ(DynamicOpDefinition::lookup("test.missing", &context), nullptr);
  // An extensible dialect can also contain statically defined operations.
  EXPECT_EQ(DynamicOpDefinition::lookup(test::OpAttrMatch1::getOperationName(),
                                        &context),
            nullptr);
}

TEST(OperandStorageTest, NonResizable) {
  MLIRContext context;
  Builder builder(&context);

  Operation *useOp =
      createOp(&context, /*operands=*/{}, builder.getIntegerType(16));
  Value operand = useOp->getResult(0);

  // Create a non-resizable operation with one operand.
  Operation *user = createOp(&context, operand);

  // The same number of operands is okay.
  user->setOperands(operand);
  EXPECT_EQ(user->getNumOperands(), 1u);

  // Removing is okay.
  user->setOperands({});
  EXPECT_EQ(user->getNumOperands(), 0u);

  // Destroy the operations.
  user->destroy();
  useOp->destroy();
}

TEST(OperandStorageTest, Resizable) {
  MLIRContext context;
  Builder builder(&context);

  Operation *useOp =
      createOp(&context, /*operands=*/{}, builder.getIntegerType(16));
  Value operand = useOp->getResult(0);

  // Create a resizable operation with one operand.
  Operation *user = createOp(&context, operand);

  // The same number of operands is okay.
  user->setOperands(operand);
  EXPECT_EQ(user->getNumOperands(), 1u);

  // Removing is okay.
  user->setOperands({});
  EXPECT_EQ(user->getNumOperands(), 0u);

  // Adding more operands is okay.
  user->setOperands({operand, operand, operand});
  EXPECT_EQ(user->getNumOperands(), 3u);

  // Destroy the operations.
  user->destroy();
  useOp->destroy();
}

TEST(OperandStorageTest, RangeReplace) {
  MLIRContext context;
  Builder builder(&context);

  Operation *useOp =
      createOp(&context, /*operands=*/{}, builder.getIntegerType(16));
  Value operand = useOp->getResult(0);

  // Create a resizable operation with one operand.
  Operation *user = createOp(&context, operand);

  // Check setting with the same number of operands.
  user->setOperands(/*start=*/0, /*length=*/1, operand);
  EXPECT_EQ(user->getNumOperands(), 1u);

  // Check setting with more operands.
  user->setOperands(/*start=*/0, /*length=*/1, {operand, operand, operand});
  EXPECT_EQ(user->getNumOperands(), 3u);

  // Check setting with less operands.
  user->setOperands(/*start=*/1, /*length=*/2, {operand});
  EXPECT_EQ(user->getNumOperands(), 2u);

  // Check inserting without replacing operands.
  user->setOperands(/*start=*/2, /*length=*/0, {operand});
  EXPECT_EQ(user->getNumOperands(), 3u);

  // Check erasing operands.
  user->setOperands(/*start=*/0, /*length=*/3, {});
  EXPECT_EQ(user->getNumOperands(), 0u);

  // Destroy the operations.
  user->destroy();
  useOp->destroy();
}

TEST(OperandStorageTest, MutableRange) {
  MLIRContext context;
  Builder builder(&context);

  Operation *useOp =
      createOp(&context, /*operands=*/{}, builder.getIntegerType(16));
  Value operand = useOp->getResult(0);

  // Create a resizable operation with one operand.
  Operation *user = createOp(&context, operand);

  // Check setting with the same number of operands.
  MutableOperandRange mutableOperands(user);
  mutableOperands.assign(operand);
  EXPECT_EQ(mutableOperands.size(), 1u);
  EXPECT_EQ(user->getNumOperands(), 1u);

  // Check setting with more operands.
  mutableOperands.assign({operand, operand, operand});
  EXPECT_EQ(mutableOperands.size(), 3u);
  EXPECT_EQ(user->getNumOperands(), 3u);

  // Check with inserting a new operand.
  mutableOperands.append({operand, operand});
  EXPECT_EQ(mutableOperands.size(), 5u);
  EXPECT_EQ(user->getNumOperands(), 5u);

  // Check erasing operands.
  mutableOperands.clear();
  EXPECT_EQ(mutableOperands.size(), 0u);
  EXPECT_EQ(user->getNumOperands(), 0u);

  // Destroy the operations.
  user->destroy();
  useOp->destroy();
}

TEST(OperandStorageTest, RangeErase) {
  MLIRContext context;
  Builder builder(&context);

  Type type = builder.getNoneType();
  Operation *useOp = createOp(&context, /*operands=*/{}, {type, type});
  Value operand1 = useOp->getResult(0);
  Value operand2 = useOp->getResult(1);

  // Create an operation with operands to erase.
  Operation *user =
      createOp(&context, {operand2, operand1, operand2, operand1});
  BitVector eraseIndices(user->getNumOperands());

  // Check erasing no operands.
  user->eraseOperands(eraseIndices);
  EXPECT_EQ(user->getNumOperands(), 4u);

  // Check erasing disjoint operands.
  eraseIndices.set(0);
  eraseIndices.set(3);
  user->eraseOperands(eraseIndices);
  EXPECT_EQ(user->getNumOperands(), 2u);
  EXPECT_EQ(user->getOperand(0), operand1);
  EXPECT_EQ(user->getOperand(1), operand2);

  // Destroy the operations.
  user->destroy();
  useOp->destroy();
}

TEST(OperationOrderTest, OrderIsAlwaysValid) {
  MLIRContext context;
  Builder builder(&context);

  Operation *containerOp = createOp(&context, /*operands=*/{},
                                    /*resultTypes=*/{},
                                    /*numRegions=*/1);
  Region &region = containerOp->getRegion(0);
  Block *block = new Block();
  region.push_back(block);

  // Insert two operations, then iteratively add more operations in the middle
  // of them. Eventually we will insert more than kOrderStride operations and
  // the block order will need to be recomputed.
  Operation *frontOp = createOp(&context);
  Operation *backOp = createOp(&context);
  block->push_back(frontOp);
  block->push_back(backOp);

  // Chosen to be larger than Operation::kOrderStride.
  int kNumOpsToInsert = 10;
  for (int i = 0; i < kNumOpsToInsert; ++i) {
    Operation *op = createOp(&context);
    block->getOperations().insert(backOp->getIterator(), op);
    ASSERT_TRUE(op->isBeforeInBlock(backOp));
    // Note verifyOpOrder() returns false if the order is valid.
    ASSERT_FALSE(block->verifyOpOrder());
  }

  containerOp->destroy();
}

TEST(OperationOrderTest, SpliceSingleOperationWithinBlock) {
  for (bool useRange : {false, true}) {
    SCOPED_TRACE(useRange);
    MLIRContext context;
    Block block;
    Operation *a = createOp(&context);
    Operation *b = createOp(&context);
    Operation *c = createOp(&context);
    Operation *d = createOp(&context);
    for (Operation *op : {a, b, c, d})
      block.push_back(op);
    block.recomputeOpOrder();

    auto moveBefore = [&](Operation *op, Block::iterator before) {
      auto &ops = block.getOperations();
      if (useRange)
        ops.splice(before, ops, op->getIterator(),
                   std::next(op->getIterator()));
      else
        ops.splice(before, ops, op->getIterator());
      // Check before querying the order, since a query may recompute it.
      EXPECT_TRUE(block.isOpOrderValid());
      EXPECT_FALSE(block.verifyOpOrder());
    };

    moveBefore(d, b->getIterator());
    EXPECT_TRUE(a->isBeforeInBlock(d));
    EXPECT_TRUE(d->isBeforeInBlock(b));
    EXPECT_TRUE(b->isBeforeInBlock(c));

    moveBefore(a, block.end());
    EXPECT_TRUE(c->isBeforeInBlock(a));
    EXPECT_FALSE(a->isBeforeInBlock(d));

    moveBefore(c, block.begin());
    EXPECT_TRUE(c->isBeforeInBlock(d));
    EXPECT_FALSE(d->isBeforeInBlock(c));
    EXPECT_FALSE(block.verifyOpOrder());
  }
}

TEST(OperationOrderTest, SpliceAcrossBlocks) {
  // Cover a singleton, a range, and the whole-list overload. Adjacent moved
  // operations may require a full recomputation when their order is queried.
  for (unsigned count : {1u, 2u, 3u}) {
    SCOPED_TRACE(count);
    MLIRContext context;
    Block source, destination;
    SmallVector<Operation *> moved;
    for (unsigned i = 0; i < 3; ++i) {
      moved.push_back(createOp(&context));
      source.push_back(moved.back());
    }
    Operation *a = createOp(&context);
    Operation *b = createOp(&context);
    destination.push_back(a);
    destination.push_back(b);
    source.recomputeOpOrder();
    destination.recomputeOpOrder();

    auto &srcOps = source.getOperations();
    auto &dstOps = destination.getOperations();
    if (count == 1)
      dstOps.splice(b->getIterator(), srcOps, source.begin());
    else if (count == 2)
      dstOps.splice(b->getIterator(), srcOps, source.begin(),
                    moved[count]->getIterator());
    else
      dstOps.splice(b->getIterator(), srcOps);

    EXPECT_TRUE(source.isOpOrderValid());
    EXPECT_TRUE(destination.isOpOrderValid());
    EXPECT_FALSE(source.verifyOpOrder());
    EXPECT_FALSE(destination.verifyOpOrder());
    for (unsigned i = 0; i < moved.size(); ++i)
      EXPECT_EQ(moved[i]->getBlock(), i < count ? &destination : &source);

    // An order query on untouched operations can reuse their cached indices.
    EXPECT_TRUE(a->isBeforeInBlock(b));
    Operation *previous = a;
    for (Operation *op : ArrayRef(moved).take_front(count)) {
      EXPECT_TRUE(previous->isBeforeInBlock(op));
      EXPECT_FALSE(op->isBeforeInBlock(previous));
      previous = op;
    }
    EXPECT_TRUE(previous->isBeforeInBlock(b));
    EXPECT_EQ(source.empty(), count == moved.size());
    EXPECT_FALSE(destination.verifyOpOrder());
  }
}

TEST(OperationOrderTest, SpliceRangeWithinBlock) {
  MLIRContext context;
  Block block;
  Operation *a = createOp(&context);
  Operation *b = createOp(&context);
  Operation *c = createOp(&context);
  Operation *d = createOp(&context);
  for (Operation *op : {a, b, c, d})
    block.push_back(op);
  block.recomputeOpOrder();

  auto &ops = block.getOperations();
  ops.splice(block.begin(), ops, c->getIterator(), block.end());
  EXPECT_TRUE(c->isBeforeInBlock(d));
  EXPECT_TRUE(d->isBeforeInBlock(a));
  EXPECT_TRUE(a->isBeforeInBlock(b));
  EXPECT_FALSE(b->isBeforeInBlock(c));
  EXPECT_FALSE(block.verifyOpOrder());
}

TEST(OperationOrderTest, SpliceNoOpPreservesOrderValidity) {
  MLIRContext context;
  Block block, empty;
  Operation *a = createOp(&context);
  Operation *b = createOp(&context);
  block.push_back(a);
  block.push_back(b);
  block.recomputeOpOrder();

  auto &ops = block.getOperations();
  ops.splice(a->getIterator(), ops, a->getIterator());
  EXPECT_TRUE(block.isOpOrderValid());
  ops.splice(b->getIterator(), ops, a->getIterator());
  EXPECT_TRUE(block.isOpOrderValid());
  ops.splice(block.end(), ops, b->getIterator());
  EXPECT_TRUE(block.isOpOrderValid());
  ops.splice(block.end(), ops, block.begin(), block.end());
  EXPECT_TRUE(block.isOpOrderValid());
  ops.splice(block.begin(), ops, block.end(), block.end());
  EXPECT_TRUE(block.isOpOrderValid());
  ops.splice(block.begin(), empty.getOperations());
  EXPECT_TRUE(block.isOpOrderValid());
  EXPECT_TRUE(a->isBeforeInBlock(b));
  EXPECT_FALSE(block.verifyOpOrder());
}

TEST(OperationOrderTest, MoveAdjacentOperationsPreservesOrderValidity) {
  MLIRContext context;
  Block block;
  Operation *a = createOp(&context);
  Operation *b = createOp(&context);
  Operation *c = createOp(&context);
  Operation *d = createOp(&context);
  for (Operation *op : {a, b, c, d})
    block.push_back(op);
  block.recomputeOpOrder();

  a->moveAfter(d);
  b->moveBefore(&block, block.end());
  EXPECT_TRUE(block.isOpOrderValid());
  EXPECT_TRUE(c->isBeforeInBlock(d));
  EXPECT_TRUE(d->isBeforeInBlock(a));
  EXPECT_TRUE(a->isBeforeInBlock(b));
  EXPECT_FALSE(b->isBeforeInBlock(c));
  EXPECT_FALSE(block.verifyOpOrder());
}

TEST(OperationFormatPrintTest, CanUseVariadicFormat) {
  MLIRContext context;
  Builder builder(&context);

  Operation *op = createOp(&context);

  std::string str = formatv("{0}", *op).str();
  ASSERT_STREQ(str.c_str(), "\"foo.bar\"() : () -> ()");

  op->destroy();
}

TEST(OperationFormatPrintTest, CanPrintNameAsPrefix) {
  MLIRContext context;
  Builder builder(&context);

  context.allowUnregisteredDialects();
  Operation *op = Operation::create(
      NameLoc::get(StringAttr::get(&context, "my_named_loc")),
      OperationName("t.op", &context), builder.getIntegerType(16), {},
      NamedAttrList(), PropertyRef(), {}, 0);

  std::string str;
  OpPrintingFlags flags;
  flags.printNameLocAsPrefix(true);
  llvm::raw_string_ostream os(str);
  op->print(os, flags);
  ASSERT_STREQ(str.c_str(), "%my_named_loc = \"t.op\"() : () -> i16\n");

  op->destroy();
}

TEST(NamedAttrListTest, TestAppendAssign) {
  MLIRContext ctx;
  NamedAttrList attrs;
  Builder b(&ctx);

  attrs.append(b.getStringAttr("foo"), b.getStringAttr("bar"));
  attrs.append("baz", b.getStringAttr("boo"));

  {
    auto *it = attrs.begin();
    EXPECT_EQ(it->getName(), b.getStringAttr("foo"));
    EXPECT_EQ(it->getValue(), b.getStringAttr("bar"));
    ++it;
    EXPECT_EQ(it->getName(), b.getStringAttr("baz"));
    EXPECT_EQ(it->getValue(), b.getStringAttr("boo"));
  }

  attrs.append("foo", b.getStringAttr("zoo"));
  {
    auto dup = attrs.findDuplicate();
    ASSERT_TRUE(dup.has_value());
  }

  SmallVector<NamedAttribute> newAttrs = {
      b.getNamedAttr("foo", b.getStringAttr("f")),
      b.getNamedAttr("zoo", b.getStringAttr("z")),
  };
  attrs.assign(newAttrs);

  auto dup = attrs.findDuplicate();
  ASSERT_FALSE(dup.has_value());

  {
    auto *it = attrs.begin();
    EXPECT_EQ(it->getName(), b.getStringAttr("foo"));
    EXPECT_EQ(it->getValue(), b.getStringAttr("f"));
    ++it;
    EXPECT_EQ(it->getName(), b.getStringAttr("zoo"));
    EXPECT_EQ(it->getValue(), b.getStringAttr("z"));
  }

  attrs.assign({});
  ASSERT_TRUE(attrs.empty());
}

TEST(OperandStorageTest, PopulateDefaultAttrs) {
  MLIRContext context;
  context.getOrLoadDialect<test::TestDialect>();
  Builder builder(&context);

  OpBuilder b(&context);
  auto req1 = b.getI32IntegerAttr(10);
  auto req2 = b.getI32IntegerAttr(60);
  // Verify default attributes populated post op creation.
  Operation *op = test::OpAttrMatch1::create(b, b.getUnknownLoc(), req1,
                                             nullptr, nullptr, req2);
  auto opt = op->getInherentAttr("default_valued_attr");
  EXPECT_NE(opt, nullptr) << *op;
  auto typed = op->getInherentAttrOfType<IntegerAttr>("default_valued_attr");
  ASSERT_TRUE(typed) << *op;
  EXPECT_EQ(typed.getInt(), 42);
  EXPECT_FALSE(op->getInherentAttrOfType<StringAttr>("default_valued_attr"));
  EXPECT_FALSE(op->getInherentAttrOfType<IntegerAttr>("unknown_attr"));

  op->destroy();
}

TEST(OperationEquivalenceTest, HashWorksWithFlags) {
  MLIRContext context;
  context.getOrLoadDialect<test::TestDialect>();
  OpBuilder b(&context);

  auto *op1 = createOp(&context);
  // `op1` has an unknown loc.
  auto *op2 = createOp(&context);
  op2->setLoc(NameLoc::get(StringAttr::get(&context, "foo")));
  auto getHash = [](Operation *op, OperationEquivalence::Flags flags) {
    return OperationEquivalence::computeHash(
        op, OperationEquivalence::ignoreHashValue,
        OperationEquivalence::ignoreHashValue, flags);
  };
  // Check ignore location.
  EXPECT_EQ(getHash(op1, OperationEquivalence::IgnoreLocations),
            getHash(op2, OperationEquivalence::IgnoreLocations));
  EXPECT_NE(getHash(op1, OperationEquivalence::None),
            getHash(op2, OperationEquivalence::None));
  op1->setLoc(NameLoc::get(StringAttr::get(&context, "foo")));
  // Check ignore discardable dictionary attributes.
  SmallVector<NamedAttribute> newAttrs = {
      b.getNamedAttr("foo", b.getStringAttr("f"))};
  op1->setDiscardableAttrs(newAttrs);
  EXPECT_EQ(getHash(op1, OperationEquivalence::IgnoreDiscardableAttrs),
            getHash(op2, OperationEquivalence::IgnoreDiscardableAttrs));
  EXPECT_NE(getHash(op1, OperationEquivalence::None),
            getHash(op2, OperationEquivalence::None));
  op1->destroy();
  op2->destroy();

  // Check ignore properties.
  auto req1 = b.getI32IntegerAttr(10);
  Operation *opWithProperty1 = test::OpAttrMatch1::create(
      b, b.getUnknownLoc(), req1, nullptr, nullptr, req1);
  auto req2 = b.getI32IntegerAttr(60);
  Operation *opWithProperty2 = test::OpAttrMatch1::create(
      b, b.getUnknownLoc(), req2, nullptr, nullptr, req2);
  EXPECT_EQ(getHash(opWithProperty1, OperationEquivalence::IgnoreProperties),
            getHash(opWithProperty2, OperationEquivalence::IgnoreProperties));
  EXPECT_NE(getHash(opWithProperty1, OperationEquivalence::None),
            getHash(opWithProperty2, OperationEquivalence::None));
  opWithProperty1->destroy();
  opWithProperty2->destroy();
}

TEST(OperationCloneTest, CloneWithDifferentResults) {
  MLIRContext context;
  Builder builder(&context);

  Operation *useOp = createOp(&context, {}, builder.getI32Type());
  IRMapping map;
  Operation *cloneOp = useOp->clone(
      map, Operation::CloneOptions::all().withResultTypes(
               SmallVector<Type>{builder.getI32Type(), builder.getI16Type()}));

  ASSERT_EQ(cloneOp->getNumResults(), 2u);
  EXPECT_EQ(cloneOp->getResult(0).getType(), builder.getI32Type());
  EXPECT_EQ(cloneOp->getResult(1).getType(), builder.getI16Type());
  EXPECT_FALSE(map.contains(useOp->getResult(0)));

  useOp->destroy();
  cloneOp->destroy();
}

TEST(RepeatedRangeTest, TypeRangeFromRepeatedType) {
  MLIRContext context;
  Builder builder(&context);
  Type i32 = builder.getI32Type();

  llvm::Repeated<Type> rep(3, i32);
  TypeRange range(rep);

  EXPECT_EQ(range.size(), 3u);
  EXPECT_FALSE(range.empty());
  for (Type t : range)
    EXPECT_EQ(t, i32);

  // Indexing and slicing exercise offset_base (which must not advance).
  EXPECT_EQ(range[0], i32);
  EXPECT_EQ(range[2], i32);
  TypeRange sliced = range.drop_front(1);
  EXPECT_EQ(sliced.size(), 2u);
  EXPECT_EQ(sliced[0], i32);

  llvm::Repeated<Type> emptyRep(0, Type{});
  TypeRange emptyTypeRange(emptyRep);

  EXPECT_EQ(emptyTypeRange.size(), 0u);
  EXPECT_TRUE(emptyTypeRange.empty());
}

TEST(RepeatedRangeTest, ValueRangeFromRepeatedValue) {
  Value nullVal;
  llvm::Repeated<Value> rep(4, nullVal);
  ValueRange range(rep);

  EXPECT_EQ(range.size(), 4u);
  EXPECT_FALSE(range.empty());
  for (Value v : range)
    EXPECT_EQ(v, nullVal);

  llvm::Repeated<Value> emptyRep(0, nullVal);
  ValueRange emptyRange(emptyRep);
  EXPECT_EQ(emptyRange.size(), 0u);
  EXPECT_TRUE(emptyRange.empty());
}

TEST(RepeatedRangeTest, TypeRangeFromRepeatedValueViaValueRange) {
  MLIRContext context;
  Builder builder(&context);

  Operation *useOp =
      createOp(&context, /*operands=*/{}, builder.getIntegerType(16));
  Value operand = useOp->getResult(0);

  llvm::Repeated<Value> rep(3, operand);
  ValueRange vr(rep);
  TypeRange tr(vr);

  EXPECT_EQ(tr.size(), 3u);
  for (Type t : tr)
    EXPECT_EQ(t, builder.getIntegerType(16));

  useOp->destroy();
}

TEST(OperationPrintTest, NullOperand) {
  // Regression test for https://github.com/llvm/llvm-project/issues/182747.
  // Verify that printing (including alias collection) does not crash when an
  // operation has a null operand.
  MLIRContext context;
  Builder builder(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&context));
  Operation *defOp = createOp(&context, /*operands=*/{}, builder.getI1Type());
  Operation *op = createOp(&context, defOp->getResult(0));
  module->getBody()->push_back(op);
  defOp->dropAllUses();
  defOp->destroy();

  std::string output;
  llvm::raw_string_ostream os(output);
  module->print(os);
  EXPECT_NE(output.find("\"foo.bar\"(<<NULL VALUE>>)"), std::string::npos);
  EXPECT_NE(output.find("<<NULL TYPE>>"), std::string::npos);
}

struct CountingConstantOp
    : public Op<CountingConstantOp, OpTrait::ZeroOperands, OpTrait::OneResult,
                OpTrait::ConstantLike> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CountingConstantOp)
  static constexpr StringLiteral getOperationName() {
    return StringLiteral("fold_test.const");
  }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
  static int foldCount;

  OpFoldResult fold(ArrayRef<Attribute>) {
    ++foldCount;
    return IntegerAttr::get(getOperation()->getResult(0).getType(), 42);
  }
};
int CountingConstantOp::foldCount = 0;

struct NoFoldOp : public Op<NoFoldOp, OpTrait::OneOperand, OpTrait::OneResult> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NoFoldOp)
  static constexpr StringLiteral getOperationName() {
    return StringLiteral("fold_test.no_fold");
  }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
};

template <typename ConcreteType>
struct CustomFoldTrait
    : public OpTrait::TraitBase<ConcreteType, CustomFoldTrait> {
  static LogicalResult foldTrait(Operation *op, ArrayRef<Attribute> operands,
                                 SmallVectorImpl<OpFoldResult> &results) {
    if (operands.size() == 1 && operands[0]) {
      results.push_back(operands[0]);
      return success();
    }
    return failure();
  }
};

struct TraitFoldOp : public Op<TraitFoldOp, OpTrait::OneOperand,
                               OpTrait::OneResult, CustomFoldTrait> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TraitFoldOp)
  static constexpr StringLiteral getOperationName() {
    return StringLiteral("fold_test.trait_fold");
  }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
};

struct FoldTestDialect : public Dialect {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldTestDialect)
  explicit FoldTestDialect(MLIRContext *ctx)
      : Dialect(getDialectNamespace(), ctx, TypeID::get<FoldTestDialect>()) {
    addOperations<CountingConstantOp, NoFoldOp, TraitFoldOp>();
  }
  static constexpr StringLiteral getDialectNamespace() {
    return StringLiteral("fold_test");
  }
};

struct NoFoldInFoldDialectOp
    : public Op<NoFoldInFoldDialectOp, OpTrait::OneOperand,
                OpTrait::OneResult> {
  using Op::Op;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NoFoldInFoldDialectOp)
  static constexpr StringLiteral getOperationName() {
    return StringLiteral("fold_iface_test.no_fold");
  }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
};

struct TestDialectFoldInterface : public DialectFoldInterface {
  using DialectFoldInterface::DialectFoldInterface;
  LogicalResult fold(Operation *op, ArrayRef<Attribute> operands,
                     SmallVectorImpl<OpFoldResult> &results) const final {
    if (operands.size() == 1 && operands[0]) {
      results.push_back(operands[0]);
      return success();
    }
    return failure();
  }
};

struct FoldIfaceTestDialect : public Dialect {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldIfaceTestDialect)
  explicit FoldIfaceTestDialect(MLIRContext *ctx)
      : Dialect(getDialectNamespace(), ctx,
                TypeID::get<FoldIfaceTestDialect>()) {
    addOperations<NoFoldInFoldDialectOp>();
    addInterfaces<TestDialectFoldInterface>();
  }
  static constexpr StringLiteral getDialectNamespace() {
    return StringLiteral("fold_iface_test");
  }
};

TEST(OperationFoldTest, SkipOperandExtractionWithoutFoldHook) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  context.getOrLoadDialect<FoldTestDialect>();
  context.getOrLoadDialect<FoldIfaceTestDialect>();

  Builder builder(&context);
  Type i32 = builder.getI32Type();
  Location loc = UnknownLoc::get(&context);
  CountingConstantOp::foldCount = 0;

  Operation *constOp = Operation::create(
      loc, OperationName(CountingConstantOp::getOperationName(), &context),
      {i32}, {}, NamedAttrList(), PropertyRef(), {}, 0);
  Value constVal = constOp->getResult(0);

  Operation *unregisteredOp = createOp(&context, {constVal}, {i32});
  Operation *noFoldOp = Operation::create(
      loc, OperationName(NoFoldOp::getOperationName(), &context), {i32},
      {constVal}, NamedAttrList(), PropertyRef(), {}, 0);
  Operation *traitFoldOp = Operation::create(
      loc, OperationName(TraitFoldOp::getOperationName(), &context), {i32},
      {constVal}, NamedAttrList(), PropertyRef(), {}, 0);
  Operation *ifaceFoldOp = Operation::create(
      loc, OperationName(NoFoldInFoldDialectOp::getOperationName(), &context),
      {i32}, {constVal}, NamedAttrList(), PropertyRef(), {}, 0);

  EXPECT_FALSE(unregisteredOp->getName().hasFoldHook());
  EXPECT_TRUE(constOp->getName().hasFoldHook());
  EXPECT_FALSE(noFoldOp->getName().hasFoldHook());
  EXPECT_TRUE(traitFoldOp->getName().hasFoldHook());
  EXPECT_FALSE(ifaceFoldOp->getName().hasFoldHook());

  SmallVector<OpFoldResult> results;
  // Unregistered and non-foldable ops without DialectFoldInterface must bail
  // out before probing constant operands.
  EXPECT_TRUE(failed(unregisteredOp->fold(results)));
  EXPECT_TRUE(failed(noFoldOp->fold(results)));
  EXPECT_EQ(CountingConstantOp::foldCount, 0);

  // Ops with a foldTrait must still extract constant operands and fold.
  results.clear();
  EXPECT_TRUE(succeeded(traitFoldOp->fold(results)));
  EXPECT_EQ(CountingConstantOp::foldCount, 1);
  ASSERT_EQ(results.size(), 1u);

  // Ops without an op-level fold hook whose dialect implements
  // DialectFoldInterface must still extract constant operands and fold.
  results.clear();
  EXPECT_TRUE(succeeded(ifaceFoldOp->fold(results)));
  EXPECT_EQ(CountingConstantOp::foldCount, 2);
  ASSERT_EQ(results.size(), 1u);

  ifaceFoldOp->destroy();
  traitFoldOp->destroy();
  noFoldOp->destroy();
  unregisteredOp->destroy();
  constOp->destroy();
}
} // namespace
