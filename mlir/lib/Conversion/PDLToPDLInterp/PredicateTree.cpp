//===- PredicateTree.cpp - Predicate tree merging -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PredicateTree.h"
#include "RootOrdering.h"

#include "mlir/Dialect/PDL/IR/PDLTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/DebugLog.h"
#include <queue>

#define DEBUG_TYPE "pdl-predicate-tree"

using namespace mlir;
using namespace mlir::pdl_to_pdl_interp;

//===----------------------------------------------------------------------===//
// Predicate List Building
//===----------------------------------------------------------------------===//

static void getTreePredicates(std::vector<PositionalPredicate> &predList,
                              Value val, PredicateBuilder &builder,
                              DenseMap<Value, Position *> &inputs,
                              Position *pos);

/// Compares two positions by operation depth, breaking ties by position kind
/// so deeper-kind positions (such as regions, blocks, and block arguments)
/// sort after operations and operands at the same operation depth.
static bool comparePosDepth(Position *lhs, Position *rhs) {
  return std::pair(lhs->getOperationDepth(), lhs->getKind()) <
         std::pair(rhs->getOperationDepth(), rhs->getKind());
}

/// Returns the number of non-range elements within `values`.
static unsigned getNumNonRangeValues(ValueRange values) {
  return llvm::count_if(values.getTypes(),
                        [](Type type) { return !isa<pdl::RangeType>(type); });
}

static void getTreePredicates(std::vector<PositionalPredicate> &predList,
                              Value val, PredicateBuilder &builder,
                              DenseMap<Value, Position *> &inputs,
                              AttributePosition *pos) {
  assert(isa<pdl::AttributeType>(val.getType()) && "expected attribute type");
  predList.emplace_back(pos, builder.getIsNotNull());

  if (auto attr = val.getDefiningOp<pdl::AttributeOp>()) {
    // If the attribute has a type or value, add a constraint.
    if (Value type = attr.getValueType())
      getTreePredicates(predList, type, builder, inputs, builder.getType(pos));
    else if (Attribute value = attr.getValueAttr())
      predList.emplace_back(pos, builder.getAttributeConstraint(value));
  }
}

/// Collect all of the predicates for the given operand position.
static void getOperandTreePredicates(std::vector<PositionalPredicate> &predList,
                                     Value val, PredicateBuilder &builder,
                                     DenseMap<Value, Position *> &inputs,
                                     Position *pos) {
  Type valueType = val.getType();
  bool isVariadic = isa<pdl::RangeType>(valueType);

  // If this is a typed operand, add a type constraint.
  TypeSwitch<Operation *>(val.getDefiningOp())
      .Case<pdl::OperandOp, pdl::OperandsOp>([&](auto op) {
        // Prevent traversal into a null value if the operand has a proper
        // index.
        if (std::is_same<pdl::OperandOp, decltype(op)>::value ||
            cast<OperandGroupPosition>(pos)->getOperandGroupNumber())
          predList.emplace_back(pos, builder.getIsNotNull());

        if (Value type = op.getValueType())
          getTreePredicates(predList, type, builder, inputs,
                            builder.getType(pos));
      })
      .Case<pdl::ResultOp, pdl::ResultsOp>([&](auto op) {
        std::optional<unsigned> index = op.getIndex();

        // Prevent traversal into a null value if the result has a proper index.
        if (index)
          predList.emplace_back(pos, builder.getIsNotNull());

        // Get the parent operation of this operand.
        OperationPosition *parentPos = builder.getOperandDefiningOp(pos);
        predList.emplace_back(parentPos, builder.getIsNotNull());

        // Ensure that the operands match the corresponding results of the
        // parent operation.
        Position *resultPos = nullptr;
        if (std::is_same<pdl::ResultOp, decltype(op)>::value)
          resultPos = builder.getResult(parentPos, *index);
        else
          resultPos = builder.getResultGroup(parentPos, index, isVariadic);
        predList.emplace_back(resultPos, builder.getEqualTo(pos));

        // Collect the predicates of the parent operation.
        getTreePredicates(predList, op.getParent(), builder, inputs,
                          (Position *)parentPos);
      });
}

static void
getTreePredicates(std::vector<PositionalPredicate> &predList, Value val,
                  PredicateBuilder &builder,
                  DenseMap<Value, Position *> &inputs, OperationPosition *pos,
                  std::optional<unsigned> ignoreOperand = std::nullopt) {
  assert(isa<pdl::OperationType>(val.getType()) && "expected operation");
  pdl::OperationOp op = cast<pdl::OperationOp>(val.getDefiningOp());
  OperationPosition *opPos = cast<OperationPosition>(pos);

  // Ensure getDefiningOp returns a non-null operation.
  if (!opPos->isRoot())
    predList.emplace_back(pos, builder.getIsNotNull());

  // Check that this is the correct root operation.
  if (std::optional<StringRef> opName = op.getOpName())
    predList.emplace_back(pos, builder.getOperationName(*opName));

  // Check that the operation has the proper number of operands. If there are
  // any variable length operands, we check a minimum instead of an exact count.
  OperandRange operands = op.getOperandValues();
  unsigned minOperands = getNumNonRangeValues(operands);
  if (minOperands != operands.size()) {
    if (minOperands)
      predList.emplace_back(pos, builder.getOperandCountAtLeast(minOperands));
  } else {
    predList.emplace_back(pos, builder.getOperandCount(minOperands));
  }

  // Check that the operation has the proper number of results. If there are
  // any variable length results, we check a minimum instead of an exact count.
  OperandRange types = op.getTypeValues();
  unsigned minResults = getNumNonRangeValues(types);
  if (minResults == types.size())
    predList.emplace_back(pos, builder.getResultCount(types.size()));
  else if (minResults)
    predList.emplace_back(pos, builder.getResultCountAtLeast(minResults));

  // Recurse into any attributes, operands, or results.
  for (auto [attrName, attr] :
       llvm::zip(op.getAttributeValueNames(), op.getAttributeValues())) {
    getTreePredicates(
        predList, attr, builder, inputs,
        builder.getAttribute(opPos, cast<StringAttr>(attrName).getValue()));
  }

  // Process the operands and results of the operation. For all values up to
  // the first variable length value, we use the concrete operand/result
  // number. After that, we use the "group" given that we can't know the
  // concrete indices until runtime. If there is only one variadic operand
  // group, we treat it as all of the operands/results of the operation.
  /// Operands.
  if (operands.size() == 1 && isa<pdl::RangeType>(operands[0].getType())) {
    // Ignore the operands if we are performing an upward traversal (in that
    // case, they have already been visited).
    if (!opPos->isOperandUser())
      getTreePredicates(predList, operands.front(), builder, inputs,
                        builder.getAllOperands(opPos));
  } else {
    bool foundVariableLength = false;
    for (const auto &operandIt : llvm::enumerate(operands)) {
      bool isVariadic = isa<pdl::RangeType>(operandIt.value().getType());
      foundVariableLength |= isVariadic;

      // Ignore the specified operand, usually because this position was
      // visited in an upward traversal via an iterative choice.
      if (ignoreOperand == operandIt.index())
        continue;

      Position *pos =
          foundVariableLength
              ? builder.getOperandGroup(opPos, operandIt.index(), isVariadic)
              : builder.getOperand(opPos, operandIt.index());
      getTreePredicates(predList, operandIt.value(), builder, inputs, pos);
    }
  }
  /// Results.
  if (types.size() == 1 && isa<pdl::RangeType>(types[0].getType())) {
    getTreePredicates(predList, types.front(), builder, inputs,
                      builder.getType(builder.getAllResults(opPos)));
    return;
  }

  bool foundVariableLength = false;
  for (auto [idx, typeValue] : llvm::enumerate(types)) {
    bool isVariadic = isa<pdl::RangeType>(typeValue.getType());
    foundVariableLength |= isVariadic;

    auto *resultPos = foundVariableLength
                          ? builder.getResultGroup(pos, idx, isVariadic)
                          : builder.getResult(pos, idx);
    predList.emplace_back(resultPos, builder.getIsNotNull());
    getTreePredicates(predList, typeValue, builder, inputs,
                      builder.getType(resultPos));
  }
}

static void getTreePredicates(std::vector<PositionalPredicate> &predList,
                              Value val, PredicateBuilder &builder,
                              DenseMap<Value, Position *> &inputs,
                              TypePosition *pos) {
  // Check for a constraint on a constant type.
  if (pdl::TypeOp typeOp = val.getDefiningOp<pdl::TypeOp>()) {
    if (Attribute type = typeOp.getConstantTypeAttr())
      predList.emplace_back(pos, builder.getTypeConstraint(type));
  } else if (pdl::TypesOp typeOp = val.getDefiningOp<pdl::TypesOp>()) {
    if (Attribute typeAttr = typeOp.getConstantTypesAttr())
      predList.emplace_back(pos, builder.getTypeConstraint(typeAttr));
  }
}

/// Collect the tree predicates anchored at the given value.
static void getTreePredicates(std::vector<PositionalPredicate> &predList,
                              Value val, PredicateBuilder &builder,
                              DenseMap<Value, Position *> &inputs,
                              Position *pos) {
  // Make sure this input value is accessible to the rewrite.
  auto it = inputs.try_emplace(val, pos);
  if (!it.second) {
    // If this is an input value that has been visited in the tree, add a
    // constraint to ensure that both instances refer to the same value.
    if (isa<pdl::AttributeOp, pdl::OperandOp, pdl::OperandsOp, pdl::OperationOp,
            pdl::ResultOp, pdl::ResultsOp, pdl::TypeOp, pdl::BlockArgOp,
            pdl::BlockArgsOp>(val.getDefiningOp())) {
      auto minMaxPositions =
          std::minmax(pos, it.first->second, comparePosDepth);
      predList.emplace_back(minMaxPositions.second,
                            builder.getEqualTo(minMaxPositions.first));
    }
    return;
  }

  TypeSwitch<Position *>(pos)
      .Case<AttributePosition, OperationPosition, TypePosition>([&](auto *pos) {
        getTreePredicates(predList, val, builder, inputs, pos);
      })
      .Case<OperandPosition, OperandGroupPosition>([&](auto *pos) {
        getOperandTreePredicates(predList, val, builder, inputs, pos);
      })
      .DefaultUnreachable("unexpected position kind");
}

static void getAttributePredicates(pdl::AttributeOp op,
                                   std::vector<PositionalPredicate> &predList,
                                   PredicateBuilder &builder,
                                   DenseMap<Value, Position *> &inputs) {
  Position *&attrPos = inputs[op];
  if (attrPos)
    return;
  Attribute value = op.getValueAttr();
  assert(value && "expected non-tree `pdl.attribute` to contain a value");
  attrPos = builder.getAttributeLiteral(value);
}

namespace {
/// Tracks state shared across on-demand and pass-based non-tree predicate
/// collection so constraints and block arguments are registered at most once.
struct NonTreeState {
  NonTreeState(std::vector<PositionalPredicate> &predList,
               PredicateBuilder &builder, DenseMap<Value, Position *> &inputs)
      : predList(predList), builder(builder), inputs(inputs) {}

  std::vector<PositionalPredicate> &predList;
  PredicateBuilder &builder;
  DenseMap<Value, Position *> &inputs;
  DenseSet<Operation *> processedConstraints;
  DenseSet<Operation *> processedBlockArgs;
};
} // namespace

static Position *ensurePosition(Value val, NonTreeState &state);

/// Returns whether `val` is defined by or nested under an
/// `ApplyNativeConstraintOp`.
static bool isConstraintBacked(Value val) {
  Operation *defOp = val.getDefiningOp();
  if (!defOp)
    return false;
  return TypeSwitch<Operation *, bool>(defOp)
      .Case([](pdl::ApplyNativeConstraintOp) { return true; })
      .Case<pdl::BlockOp, pdl::BlockArgOp, pdl::BlockArgsOp>(
          [](auto op) { return isConstraintBacked(op.getParent()); })
      .Default(false);
}

static void getResultPredicates(pdl::ResultOp op,
                                std::vector<PositionalPredicate> &predList,
                                PredicateBuilder &builder,
                                DenseMap<Value, Position *> &inputs) {
  Position *&resultPos = inputs[op];
  if (resultPos)
    return;

  // Ensure that the result isn't null.
  auto *parentPos = cast<OperationPosition>(inputs.lookup(op.getParent()));
  resultPos = builder.getResult(parentPos, op.getIndex());
  predList.emplace_back(resultPos, builder.getIsNotNull());
}

static void getResultPredicates(pdl::ResultsOp op,
                                std::vector<PositionalPredicate> &predList,
                                PredicateBuilder &builder,
                                DenseMap<Value, Position *> &inputs) {
  Position *&resultPos = inputs[op];
  if (resultPos)
    return;

  // Ensure that the result isn't null if the result has an index.
  auto *parentPos = cast<OperationPosition>(inputs.lookup(op.getParent()));
  bool isVariadic = isa<pdl::RangeType>(op.getType());
  std::optional<unsigned> index = op.getIndex();
  resultPos = builder.getResultGroup(parentPos, index, isVariadic);
  if (index)
    predList.emplace_back(resultPos, builder.getIsNotNull());
}

static void getTypePredicates(Value typeValue,
                              function_ref<Attribute()> typeAttrFn,
                              PredicateBuilder &builder,
                              DenseMap<Value, Position *> &inputs) {
  Position *&typePos = inputs[typeValue];
  if (typePos)
    return;
  Attribute typeAttr = typeAttrFn();
  assert(typeAttr &&
         "expected non-tree `pdl.type`/`pdl.types` to contain a value");
  typePos = builder.getTypeLiteral(typeAttr);
}

/// Adds the predicate `pred` on `pos` unless the pattern already has it, e.g.
/// because two `pdl.region` or `pdl.block` values navigate to the same
/// position.
static void addPredicateOnce(std::vector<PositionalPredicate> &predList,
                             Position *pos,
                             const PredicateBuilder::Predicate &pred) {
  if (llvm::none_of(predList, [&](const PositionalPredicate &p) {
        return p.position == pos && p.question == pred.first &&
               p.answer == pred.second;
      }))
    predList.emplace_back(pos, pred);
}

/// Return the `RegionPosition` for `regionOp`. On first use, register it in
/// `inputs` and require the region to exist (and to have no blocks if it is
/// marked `empty`).
static RegionPosition *getRegionPosition(pdl::RegionOp regionOp,
                                         NonTreeState &state) {
  if (Position *pos = state.inputs.lookup(regionOp))
    return cast<RegionPosition>(pos);
  auto *parentPos =
      cast<OperationPosition>(state.inputs.lookup(regionOp.getParent()));
  RegionPosition *regionPos =
      state.builder.getRegion(parentPos, regionOp.getIndex());
  state.inputs[regionOp] = regionPos;
  addPredicateOnce(state.predList, regionPos, state.builder.getIsNotNull());
  if (regionOp.getEmpty())
    addPredicateOnce(state.predList, regionPos, state.builder.getBlockCount(0));
  return regionPos;
}

/// Return the `BlockPosition` for `blockOp`. On first use, register it (and
/// its parent region) in `inputs` and require the block to exist.
static BlockPosition *getBlockPosition(pdl::BlockOp blockOp,
                                       NonTreeState &state) {
  if (Position *pos = state.inputs.lookup(blockOp))
    return cast<BlockPosition>(pos);
  Position *parentPos = ensurePosition(blockOp.getParent(), state);
  BlockPosition *blockPos =
      state.builder.getBlock(parentPos, blockOp.getIndex());
  state.inputs[blockOp] = blockPos;
  addPredicateOnce(state.predList, blockPos, state.builder.getIsNotNull());
  return blockPos;
}

/// Bind a block argument position (`BlockArgOp` or `BlockArgsOp`) in `inputs`.
/// If the value was already visited (e.g., as an operand of an operation),
/// emit an equality constraint between the two positions and keep the
/// shallower position in `inputs`. Also emit a non-null check if the position
/// may be out of range, and any attached type constraint.
static void bindBlockArgPosition(Value argVal, Position *argPos,
                                 Value valueType, bool mayBeNull,
                                 std::vector<PositionalPredicate> &predList,
                                 PredicateBuilder &builder,
                                 DenseMap<Value, Position *> &inputs) {
  if (mayBeNull)
    addPredicateOnce(predList, argPos, builder.getIsNotNull());
  auto [it, inserted] = inputs.try_emplace(argVal, argPos);
  if (!inserted && it->second != argPos) {
    auto [first, second] = std::minmax(argPos, it->second, comparePosDepth);
    predList.emplace_back(second, builder.getEqualTo(first));
    it->second = first;
  }
  if (valueType)
    getTreePredicates(predList, valueType, builder, inputs,
                      builder.getType(argPos));
}

template <typename ArgOpT>
static Position *getBlockArgPosition(ArgOpT argOp, NonTreeState &state) {
  if (!state.processedBlockArgs.insert(argOp).second)
    return state.inputs.lookup(argOp);
  Position *blockPos = ensurePosition(argOp.getParent(), state);
  Position *argPos;
  bool mayBeNull = true;
  if constexpr (std::is_same_v<ArgOpT, pdl::BlockArgOp>) {
    argPos = state.builder.getBlockArg(blockPos, argOp.getIndex());
  } else {
    bool isVariadic = isa<pdl::RangeType>(argOp.getType());
    argPos =
        state.builder.getBlockArgRange(blockPos, argOp.getIndex(), isVariadic);
    // The range of all arguments always exists.
    mayBeNull = argOp.getIndex() || !isVariadic;
  }
  bindBlockArgPosition(argOp, argPos, argOp.getValueType(), mayBeNull,
                       state.predList, state.builder, state.inputs);
  return state.inputs.lookup(argOp);
}

static void getConstraintPredicates(pdl::ApplyNativeConstraintOp op,
                                    NonTreeState &state) {
  if (!state.processedConstraints.insert(op).second)
    return;
  OperandRange arguments = op.getArgs();

  std::vector<Position *> allPositions;
  allPositions.reserve(arguments.size());
  for (Value arg : arguments)
    allPositions.push_back(ensurePosition(arg, state));

  // Push the constraint to the furthest position.
  Position *pos = *llvm::max_element(allPositions, comparePosDepth);
  ResultRange results = op.getResults();
  PredicateBuilder::Predicate pred = state.builder.getConstraint(
      op.getName(), allPositions, SmallVector<Type>(results.getTypes()),
      op.getIsNegated());

  // For each result register a position so it can be used later.
  for (auto [i, result] : llvm::enumerate(results)) {
    ConstraintQuestion *q = cast<ConstraintQuestion>(pred.first);
    ConstraintPosition *constrPos = state.builder.getConstraintPosition(q, i);
    auto [it, inserted] = state.inputs.try_emplace(result, constrPos);
    // If this value was already visited in the tree, anchor the equality check
    // on the tree position so its own non-null checks run first while
    // `dependsOn` orders it after this constraint.
    if (!inserted)
      state.predList.emplace_back(it->second,
                                  state.builder.getEqualTo(constrPos));
  }
  state.predList.emplace_back(pos, pred);
}

/// Resolve `val` to a `Position *`, registering non-tree operations on demand.
static Position *ensurePosition(Value val, NonTreeState &state) {
  if (Position *pos = state.inputs.lookup(val))
    return pos;

  Operation *defOp = val.getDefiningOp();
  assert(defOp && "expected value defined by an operation");
  return TypeSwitch<Operation *, Position *>(defOp)
      .Case([&](pdl::RegionOp regionOp) {
        return getRegionPosition(regionOp, state);
      })
      .Case([&](pdl::BlockOp blockOp) {
        return getBlockPosition(blockOp, state);
      })
      .Case<pdl::BlockArgOp, pdl::BlockArgsOp>(
          [&](auto argOp) { return getBlockArgPosition(argOp, state); })
      .Case([&](pdl::AttributeOp attrOp) {
        getAttributePredicates(attrOp, state.predList, state.builder,
                               state.inputs);
        return state.inputs.lookup(val);
      })
      .Case<pdl::ResultOp, pdl::ResultsOp>([&](auto resultOp) {
        getResultPredicates(resultOp, state.predList, state.builder,
                            state.inputs);
        return state.inputs.lookup(val);
      })
      .Case([&](pdl::TypeOp typeOp) {
        getTypePredicates(
            typeOp, [&] { return typeOp.getConstantTypeAttr(); }, state.builder,
            state.inputs);
        return state.inputs.lookup(val);
      })
      .Case([&](pdl::TypesOp typesOp) {
        getTypePredicates(
            typesOp, [&] { return typesOp.getConstantTypesAttr(); },
            state.builder, state.inputs);
        return state.inputs.lookup(val);
      })
      .Case([&](pdl::ApplyNativeConstraintOp constraintOp) {
        getConstraintPredicates(constraintOp, state);
        return state.inputs.lookup(val);
      })
      .Default([](Operation *) -> Position * {
        llvm_unreachable("unexpected operation while resolving position");
      });
}

/// Collect all of the predicates that cannot be determined via walking the
/// tree.
static void getNonTreePredicates(pdl::PatternOp pattern, NonTreeState &state) {
  // The block argument count required by the `pdl.block` values of a block.
  // Contradicting exact counts are folded into an unsatisfiable pair of an
  // exact and an at-least check.
  struct BlockArgCount {
    std::optional<unsigned> exact;
    unsigned atLeast = 0;
  };
  llvm::MapVector<BlockPosition *, BlockArgCount> blockArgCounts;
  auto recordBlockArgCount = [&](pdl::BlockOp blockOp,
                                 BlockPosition *blockPos) {
    std::optional<unsigned> argCount = blockOp.getArgCount();
    if (!argCount)
      return;
    BlockArgCount &count = blockArgCounts[blockPos];
    if (blockOp.getArgCountAtLeast()) {
      count.atLeast = std::max(count.atLeast, *argCount);
    } else if (!count.exact) {
      count.exact = argCount;
    } else if (*count.exact != *argCount) {
      count.atLeast = std::max({count.atLeast, *count.exact, *argCount});
      count.exact = std::min(*count.exact, *argCount);
    }
  };

  // First process tree-anchored structural region/block/block-arg ops so that
  // any `pdl.type`/`pdl.types` constraining a block argument is bound before
  // constraint-backed navigation or non-tree literal type handling runs.
  for (bool constraintBacked : {false, true}) {
    for (Operation &op : pattern.getBodyRegion().getOps()) {
      TypeSwitch<Operation *>(&op)
          .Case([&](pdl::RegionOp regionOp) {
            if (!constraintBacked)
              getRegionPosition(regionOp, state);
          })
          .Case([&](pdl::BlockOp blockOp) {
            if (isConstraintBacked(blockOp) != constraintBacked)
              return;
            BlockPosition *blockPos = getBlockPosition(blockOp, state);
            recordBlockArgCount(blockOp, blockPos);
          })
          .Case<pdl::BlockArgOp, pdl::BlockArgsOp>([&](auto argOp) {
            if (isConstraintBacked(argOp) != constraintBacked)
              return;
            getBlockArgPosition(argOp, state);
          });
    }
  }
  for (auto &[blockPos, count] : blockArgCounts) {
    if (count.exact)
      state.predList.emplace_back(blockPos,
                                  state.builder.getBlockArgCount(*count.exact));
    if (count.atLeast > count.exact.value_or(0))
      state.predList.emplace_back(
          blockPos, state.builder.getBlockArgCountAtLeast(count.atLeast));
  }

  for (Operation &op : pattern.getBodyRegion().getOps()) {
    TypeSwitch<Operation *>(&op)
        .Case([&](pdl::AttributeOp attrOp) {
          getAttributePredicates(attrOp, state.predList, state.builder,
                                 state.inputs);
        })
        .Case([&](pdl::ApplyNativeConstraintOp constraintOp) {
          getConstraintPredicates(constraintOp, state);
        })
        .Case<pdl::ResultOp, pdl::ResultsOp>([&](auto resultOp) {
          getResultPredicates(resultOp, state.predList, state.builder,
                              state.inputs);
        })
        .Case([&](pdl::TypeOp typeOp) {
          getTypePredicates(
              typeOp, [&] { return typeOp.getConstantTypeAttr(); },
              state.builder, state.inputs);
        })
        .Case([&](pdl::TypesOp typeOp) {
          getTypePredicates(
              typeOp, [&] { return typeOp.getConstantTypesAttr(); },
              state.builder, state.inputs);
        })
        .Case([&](pdl::OperationOp operationOp) {
          // If this operation has a parentBlock, add a predicate to check
          // that the matched operation is contained within the expected block.
          Value parentBlock = operationOp.getParentBlock();
          if (!parentBlock)
            return;
          Position *opPos = state.inputs.lookup(operationOp);
          Position *blockPos = state.inputs.lookup(parentBlock);
          assert(opPos && blockPos &&
                 "expected operation and parent block positions to be mapped");

          // Skip CheckParentBlock when opPos was directly obtained by
          // iterating over blockPos via GetBlockOps.
          if (auto *foreachPos =
                  dyn_cast_or_null<ForEachPosition>(opPos->getParent())) {
            if (auto *blockOpsPos =
                    dyn_cast_or_null<BlockOpsPosition>(foreachPos->getParent());
                blockOpsPos && blockOpsPos->getParent() == blockPos)
              return;
          }

          // Attach the predicate to whichever position is deeper so both
          // handles are validated non-null before checking containment.
          auto [first, second] = std::minmax(opPos, blockPos, comparePosDepth);
          state.predList.emplace_back(second,
                                      state.builder.getParentBlockIs(first));
        });
  }
}

namespace {

/// An op accepting a value at an optional index.
struct OpIndex {
  Value parent;
  std::optional<unsigned> index;
};

/// The parent and operand index of each operation for each root, stored
/// as a nested map [root][operation].
using ParentMaps = DenseMap<Value, DenseMap<Value, OpIndex>>;

} // namespace

/// Given a pattern, determines the set of roots present in this pattern.
/// These are the operations whose results are not consumed by other operations.
static SmallVector<Value> detectRoots(pdl::PatternOp pattern) {
  // First, collect all the operations that are used as operands
  // to other operations. These are not roots by default.
  DenseSet<Value> used;
  for (auto operationOp : pattern.getBodyRegion().getOps<pdl::OperationOp>()) {
    for (Value operand : operationOp.getOperandValues())
      TypeSwitch<Operation *>(operand.getDefiningOp())
          .Case<pdl::ResultOp, pdl::ResultsOp>(
              [&used](auto resultOp) { used.insert(resultOp.getParent()); });
  }

  // Remove the specified root from the use set, so that we can
  // always select it as a root, even if it is used by other operations.
  if (Value root = pattern.getRewriter().getRoot())
    used.erase(root);

  // Finally, collect all the unused operations.
  SmallVector<Value> roots;
  for (Value operationOp : pattern.getBodyRegion().getOps<pdl::OperationOp>())
    if (!used.contains(operationOp))
      roots.push_back(operationOp);

  return roots;
}

/// Returns whether `val` can be evaluated once the operations in `parentMap`
/// have been matched.
static bool canEvaluateFrom(Value val,
                            const DenseMap<Value, OpIndex> &parentMap) {
  Operation *defOp = val.getDefiningOp();
  if (!defOp)
    return false;
  return TypeSwitch<Operation *, bool>(defOp)
      .Case([&](pdl::AttributeOp attrOp) {
        if (attrOp.getValueAttr())
          return true;
        return llvm::any_of(attrOp->getUsers(), [&](Operation *user) {
          auto op = dyn_cast<pdl::OperationOp>(user);
          return op && parentMap.contains(op);
        });
      })
      .Case<pdl::TypeOp, pdl::TypesOp>([&](auto typeOp) {
        if constexpr (std::is_same_v<decltype(typeOp), pdl::TypeOp>) {
          if (typeOp.getConstantTypeAttr())
            return true;
        } else {
          if (typeOp.getConstantTypesAttr())
            return true;
        }
        return llvm::any_of(typeOp->getUsers(), [&](Operation *user) {
          return isa<pdl::OperationOp, pdl::OperandOp, pdl::OperandsOp,
                     pdl::AttributeOp, pdl::BlockArgOp, pdl::BlockArgsOp>(
                     user) &&
                 canEvaluateFrom(user->getResult(0), parentMap);
        });
      })
      .Case([&](pdl::ApplyNativeConstraintOp constraintOp) {
        return llvm::all_of(constraintOp.getArgs(), [&](Value arg) {
          return canEvaluateFrom(arg, parentMap);
        });
      })
      .Case([&](pdl::RegionOp regionOp) {
        return parentMap.contains(regionOp.getParent());
      })
      .Case([&](pdl::BlockOp blockOp) {
        return canEvaluateFrom(blockOp.getParent(), parentMap);
      })
      .Case<pdl::BlockArgOp, pdl::BlockArgsOp>([&](auto argOp) {
        return canEvaluateFrom(argOp.getParent(), parentMap);
      })
      .Case<pdl::ResultOp, pdl::ResultsOp>(
          [&](auto resOp) { return parentMap.contains(resOp.getParent()); })
      .Default([&](Operation *) { return parentMap.contains(val); });
}

/// Returns whether `startRoot` can reach every root in `roots` via directed
/// edges in `graph`.
static bool canReachAllRoots(const RootOrderingGraph &graph,
                             ArrayRef<Value> roots, Value startRoot) {
  if (roots.size() <= 1)
    return true;
  DenseSet<Value> visited;
  SmallVector<Value> worklist;
  visited.insert(startRoot);
  worklist.push_back(startRoot);
  while (!worklist.empty()) {
    Value curr = worklist.pop_back_val();
    for (const auto &[target, sources] : graph) {
      if (!visited.contains(target) && sources.contains(curr)) {
        visited.insert(target);
        worklist.push_back(target);
      }
    }
  }
  return visited.size() == roots.size();
}

/// Given a list of candidate roots, builds the cost graph for connecting them.
/// The graph is formed by traversing the DAG of operations starting from each
/// root and marking the depth of each connector value (operand). Then we join
/// the candidate roots based on the common connector values, taking the one
/// with the minimum depth. Along the way, we compute, for each candidate root,
/// a mapping from each operation (in the DAG underneath this root) to its
/// parent operation and the corresponding operand index.
static void buildCostGraph(ArrayRef<Value> roots, RootOrderingGraph &graph,
                           ParentMaps &parentMaps) {

  // The entry of a queue. The entry consists of the following items:
  // * the value in the DAG underneath the root;
  // * the parent of the value;
  // * the operand index of the value in its parent;
  // * the depth of the visited value.
  struct Entry {
    Entry(Value value, Value parent, std::optional<unsigned> index,
          unsigned depth, unsigned order, bool canBeTarget)
        : value(value), parent(parent), index(index), depth(depth),
          order(order), canBeTarget(canBeTarget) {}

    Value value;
    Value parent;
    std::optional<unsigned> index;
    unsigned depth;
    unsigned order;
    bool canBeTarget;

    bool operator>(const Entry &rhs) const {
      return std::pair(depth, order) > std::pair(rhs.depth, rhs.order);
    }
  };

  // A root of a value and its depth (distance from root to the value).
  struct RootDepth {
    Value root;
    unsigned depth = 0;
    bool canBeTarget = true;
  };

  // Map from candidate connector values to their roots and depths. Using a
  // small vector with 1 entry because most values belong to a single root.
  llvm::MapVector<Value, SmallVector<RootDepth, 1>> connectorsRootsDepths;

  // Perform a shortest-path traversal of the op DAG rooted at each root.
  for (Value root : roots) {
    // The queue of visited values. A value may be present multiple times in
    // the queue, for multiple parents. We only accept the first occurrence,
    // which is guaranteed to have the lowest depth.
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> toVisit;
    unsigned nextOrder = 0;
    toVisit.emplace(root, Value(), 0, 0, nextOrder++, /*canBeTarget=*/true);

    // The map from value to its parent for the current root.
    DenseMap<Value, OpIndex> &parentMap = parentMaps[root];

    while (!toVisit.empty()) {
      Entry entry = toVisit.top();
      toVisit.pop();
      // Skip if already visited.
      if (!parentMap.insert({entry.value, {entry.parent, entry.index}}).second)
        continue;

      // Mark the root and depth of the value.
      connectorsRootsDepths[entry.value].push_back(
          {root, entry.depth, entry.canBeTarget});

      // Traverse the operands of an operation and result ops.
      // We intentionally do not traverse attributes and types, because those
      // are expensive to join on.
      TypeSwitch<Operation *>(entry.value.getDefiningOp())
          .Case([&](pdl::OperationOp operationOp) {
            OperandRange operands = operationOp.getOperandValues();
            // Special case when we pass all the operands in one range.
            // For those, the index is empty.
            if (operands.size() == 1 &&
                isa<pdl::RangeType>(operands[0].getType())) {
              toVisit.emplace(operands[0], entry.value, std::nullopt,
                              entry.depth + 1, nextOrder++, entry.canBeTarget);
            } else {
              // Default case: visit all the operands.
              for (const auto &p :
                   llvm::enumerate(operationOp.getOperandValues()))
                toVisit.emplace(p.value(), entry.value, p.index(),
                                entry.depth + 1, nextOrder++,
                                entry.canBeTarget);
            }

            // Follow structural edges: traverse into the regions of this
            // operation navigated in the matcher. Reaching the enclosing
            // operation upward via `get_parent_op` is O(1), so these hops add
            // zero loop cost.
            for (Operation *user : operationOp->getUsers()) {
              auto regionOp = dyn_cast<pdl::RegionOp>(user);
              if (regionOp && isa<pdl::PatternOp>(regionOp->getParentOp()))
                toVisit.emplace(regionOp.getResult(), entry.value,
                                regionOp.getIndex(), entry.depth, nextOrder++,
                                entry.canBeTarget);
            }

            // Follow parentBlock edge upward: if this operation has a
            // parentBlock, the block value is a connector to the outer
            // root. Iterating over all ops in a block via `get_block_ops` +
            // `foreach` is more expensive than O(1) `get_parent_op` or
            // iterating users of a single SSA value.
            if (Value parentBlock = operationOp.getParentBlock()) {
              toVisit.emplace(parentBlock, entry.value, std::nullopt,
                              entry.depth + 2, nextOrder++, entry.canBeTarget);
            }
          })
          .Case<pdl::ResultOp, pdl::ResultsOp>([&](auto resultOp) {
            toVisit.emplace(resultOp.getParent(), entry.value,
                            resultOp.getIndex(), entry.depth, nextOrder++,
                            entry.canBeTarget);
          })
          .Case([&](pdl::RegionOp regionOp) {
            // Traverse from a region into its blocks. A block is not traversed
            // into its inner operations (which reach it via `parentBlock`),
            // only into its block arguments below.
            for (Operation *user : regionOp->getUsers()) {
              if (auto blockOp = dyn_cast<pdl::BlockOp>(user))
                toVisit.emplace(blockOp.getResult(), entry.value,
                                blockOp.getIndex(), entry.depth, nextOrder++,
                                entry.canBeTarget);
            }
          })
          .Case([&](pdl::BlockOp blockOp) {
            // Traverse from a block into its block arguments only when the
            // block's owner is already reachable from this root (so inner ops
            // do not skip visiting their enclosing operation). Navigating
            // backwards from a block argument to its owning block is not
            // supported, so these edges cannot be targeted.
            if (!isa_and_nonnull<pdl::OperationOp>(
                    entry.parent ? entry.parent.getDefiningOp() : nullptr) ||
                (isConstraintBacked(blockOp) &&
                 canEvaluateFrom(blockOp, parentMap))) {
              for (Operation *user : blockOp->getUsers()) {
                if (isa<pdl::BlockArgOp, pdl::BlockArgsOp>(user))
                  toVisit.emplace(user->getResult(0), entry.value, std::nullopt,
                                  entry.depth, nextOrder++,
                                  /*canBeTarget=*/false);
              }
            }
          })
          .Case([&](pdl::ApplyNativeConstraintOp constraintOp) {
            if (isa<pdl::RegionType>(entry.value.getType())) {
              for (Operation *user : entry.value.getUsers()) {
                if (auto blockOp = dyn_cast<pdl::BlockOp>(user))
                  toVisit.emplace(blockOp.getResult(), entry.value,
                                  blockOp.getIndex(), entry.depth, nextOrder++,
                                  /*canBeTarget=*/false);
              }
            } else if (isa<pdl::BlockType>(entry.value.getType())) {
              if (!isa_and_nonnull<pdl::OperationOp>(
                      entry.parent ? entry.parent.getDefiningOp() : nullptr) ||
                  canEvaluateFrom(entry.value, parentMap)) {
                for (Operation *user : entry.value.getUsers()) {
                  if (isa<pdl::BlockArgOp, pdl::BlockArgsOp>(user))
                    toVisit.emplace(user->getResult(0), entry.value,
                                    std::nullopt, entry.depth, nextOrder++,
                                    /*canBeTarget=*/false);
                }
              }
            }
          });

      // Follow native constraints returning `!pdl.region` or `!pdl.block`.
      // Native constraints cannot be inverted, so their results cannot be
      // targeted.
      for (Operation *user : entry.value.getUsers()) {
        auto cst = dyn_cast<pdl::ApplyNativeConstraintOp>(user);
        if (!cst)
          continue;
        for (Value res : cst.getResults()) {
          if (isa<pdl::RegionType, pdl::BlockType>(res.getType()))
            toVisit.emplace(res, entry.value, std::nullopt, entry.depth,
                            nextOrder++, /*canBeTarget=*/false);
        }
      }
    }
  }

  // Now build the cost graph.
  // This is simply a minimum over all depths for the target root.
  unsigned nextID = 0;
  for (const auto &connectorRootsDepths : connectorsRootsDepths) {
    Value value = connectorRootsDepths.first;
    ArrayRef<RootDepth> rootsDepths = connectorRootsDepths.second;
    // If there is only one root for this value, this will not trigger
    // any edges in the cost graph (a perf optimization).
    if (rootsDepths.size() == 1)
      continue;

    for (const RootDepth &p : rootsDepths) {
      // When `value` is backed by a native constraint, `p` can only serve as
      // a source if it can evaluate the constraint (or already obtained `value`
      // as an operand).
      if (isConstraintBacked(value) &&
          !(isa<pdl::BlockArgOp, pdl::BlockArgsOp>(value.getDefiningOp()) &&
            p.canBeTarget) &&
          !canEvaluateFrom(value, parentMaps[p.root]))
        continue;

      for (const RootDepth &q : rootsDepths) {
        if (&p == &q || !q.canBeTarget)
          continue;
        // Insert or retrieve the property of edge from p to q.
        RootOrderingEntry &entry = graph[q.root][p.root];
        if (!entry.connector /* new edge */ || entry.cost.first > q.depth) {
          if (!entry.connector)
            entry.cost.second = nextID++;
          entry.cost.first = q.depth;
          entry.connector = value;
        }
      }
    }
  }
}

/// Returns true if the operand at the given index needs to be queried using an
/// operand group, i.e., if it is variadic itself or follows a variadic operand.
static bool useOperandGroup(pdl::OperationOp op, unsigned index) {
  OperandRange operands = op.getOperandValues();
  assert(index < operands.size() && "operand index out of range");
  for (unsigned i = 0; i <= index; ++i)
    if (isa<pdl::RangeType>(operands[i].getType()))
      return true;
  return false;
}

/// Visit a node during upward traversal.
static void visitUpward(std::vector<PositionalPredicate> &predList,
                        OpIndex opIndex, PredicateBuilder &builder,
                        DenseMap<Value, Position *> &valueToPosition,
                        Position *&pos, unsigned rootID) {
  Value value = opIndex.parent;
  TypeSwitch<Operation *>(value.getDefiningOp())
      .Case([&](pdl::OperationOp operationOp) {
        LDBG() << "  * Value: " << value;

        // Get users and iterate over them.
        Position *usersPos = builder.getUsers(pos, /*useRepresentative=*/true);
        Position *foreachPos = builder.getForEach(usersPos, rootID);
        OperationPosition *opPos = builder.getPassthroughOp(foreachPos);

        // Compare the operand(s) of the user against the input value(s).
        Position *operandPos;
        if (!opIndex.index) {
          // We are querying all the operands of the operation.
          operandPos = builder.getAllOperands(opPos);
        } else if (useOperandGroup(operationOp, *opIndex.index)) {
          // We are querying an operand group.
          Type type = operationOp.getOperandValues()[*opIndex.index].getType();
          bool variadic = isa<pdl::RangeType>(type);
          operandPos = builder.getOperandGroup(opPos, opIndex.index, variadic);
        } else {
          // We are querying an individual operand.
          operandPos = builder.getOperand(opPos, *opIndex.index);
        }
        predList.emplace_back(operandPos, builder.getEqualTo(pos));

        // Guard against duplicate upward visits. These are not possible,
        // because if this value was already visited, it would have been
        // cheaper to start the traversal at this value rather than at the
        // `connector`, violating the optimality of our spanning tree.
        bool inserted = valueToPosition.try_emplace(value, opPos).second;
        (void)inserted;
        assert(inserted && "duplicate upward visit");

        // Obtain the tree predicates at the current value.
        getTreePredicates(predList, value, builder, valueToPosition, opPos,
                          opIndex.index);

        // Update the position
        pos = opPos;
      })
      .Case([&](pdl::ResultOp resultOp) {
        // Traverse up an individual result.
        auto *opPos = dyn_cast<OperationPosition>(pos);
        assert(opPos && "operations and results must be interleaved");
        pos = builder.getResult(opPos, *opIndex.index);

        // Insert the result position in case we have not visited it yet.
        valueToPosition.try_emplace(value, pos);
      })
      .Case([&](pdl::ResultsOp resultOp) {
        // Traverse up a group of results.
        auto *opPos = dyn_cast<OperationPosition>(pos);
        assert(opPos && "operations and results must be interleaved");
        bool isVariadic = isa<pdl::RangeType>(value.getType());
        if (opIndex.index)
          pos = builder.getResultGroup(opPos, opIndex.index, isVariadic);
        else
          pos = builder.getAllResults(opPos);

        // Insert the result position in case we have not visited it yet.
        valueToPosition.try_emplace(value, pos);
      });
}

/// Visit an operation inside a block during downward structural traversal.
/// This is the analog of visitUpward for structural edges: instead of iterating
/// over the users of a value, we iterate over the operations of the block (via
/// get_block_ops + foreach) to find the operation.
static OperationPosition *
visitDownward(std::vector<PositionalPredicate> &predList, Value innerOp,
              PredicateBuilder &builder,
              DenseMap<Value, Position *> &valueToPosition, Position *blockPos,
              unsigned rootID) {
  assert(isa<pdl::OperationOp>(innerOp.getDefiningOp()) &&
         "expected the inner hop to be an operation");
  LDBG() << "  * Downward into block: " << innerOp;
  Position *blockOpsPos = builder.getBlockOps(blockPos);
  Position *foreachPos = builder.getForEach(blockOpsPos, rootID);
  OperationPosition *opPos = builder.getPassthroughOp(foreachPos);

  // Register the inner op's position and collect its tree predicates (which
  // includes the non-null check for non-root OperationPositions).
  valueToPosition[innerOp] = opPos;
  getTreePredicates(predList, innerOp, builder, valueToPosition, opPos);
  return opPos;
}

/// Traverse a structural edge between two roots connected by the block of
/// `blockOp`. Each root reaches the block either from the enclosing operation
/// via `pdl.region` (outer side) or from an operation inside it via its
/// `parentBlock` (inner side). Returns the value and position from which the
/// traversal continues upward along operand-result edges towards the target.
static std::pair<Value, Position *> visitStructuralEdge(
    std::vector<PositionalPredicate> &predList, pdl::BlockOp blockOp,
    const DenseMap<Value, OpIndex> &sourceParentMap,
    const DenseMap<Value, OpIndex> &targetParentMap, PredicateBuilder &builder,
    DenseMap<Value, Position *> &valueToPosition, NonTreeState &nonTreeState,
    unsigned rootID) {
  Value block = blockOp.getResult();
  auto regionOp = blockOp.getParent().getDefiningOp<pdl::RegionOp>();
  if (regionOp) {
    Value outerOp = regionOp.getParent();

    // Make sure that the enclosing operation is visited. If it is not, the
    // source reaches the block from the inside, so navigate upward from there.
    if (!valueToPosition.contains(outerOp)) {
      Value innerOp = sourceParentMap.lookup(block).parent;
      assert(isa<pdl::OperationOp>(innerOp.getDefiningOp()) &&
             "expected the source to reach the block from an inner operation");
      auto *innerPos = cast<OperationPosition>(valueToPosition.lookup(innerOp));
      OperationPosition *outerPos = builder.getParentOp(innerPos);
      LDBG() << "  * Upward to parent: " << outerOp;
      valueToPosition[outerOp] = outerPos;
      getTreePredicates(predList, outerOp, builder, valueToPosition, outerPos);
    }
  }

  BlockPosition *blockPos = getBlockPosition(blockOp, nonTreeState);

  // If the target is on the outer side, continue upward from the enclosing
  // operation.
  Value targetHop = targetParentMap.lookup(block).parent;
  if (regionOp && targetHop == regionOp.getResult()) {
    Value outerOp = regionOp.getParent();
    return {outerOp, valueToPosition.lookup(outerOp)};
  }

  // Otherwise, find the inner operation by iterating over the block.
  if (Position *pos = valueToPosition.lookup(targetHop))
    return {targetHop, pos};
  return {targetHop, visitDownward(predList, targetHop, builder,
                                   valueToPosition, blockPos, rootID)};
}

/// Given a pattern operation, build the set of matcher predicates necessary to
/// match this pattern.
static Value buildPredicateList(pdl::PatternOp pattern,
                                PredicateBuilder &builder,
                                std::vector<PositionalPredicate> &predList,
                                DenseMap<Value, Position *> &valueToPosition) {
  SmallVector<Value> roots = detectRoots(pattern);

  // Build the root ordering graph and compute the parent maps.
  RootOrderingGraph graph;
  ParentMaps parentMaps;
  buildCostGraph(roots, graph, parentMaps);
  LDBG() << "Graph:";
  for (auto &target : graph) {
    LDBG() << "  * " << target.first.getLoc() << " " << target.first;
    for (auto &source : target.second) {
      RootOrderingEntry &entry = source.second;
      LDBG() << "      <- " << source.first << ": " << entry.cost.first << ":"
             << entry.cost.second << " via " << entry.connector.getLoc();
    }
  }

  // Solve the optimal branching problem for each candidate root, or use the
  // provided one.
  Value bestRoot = pattern.getRewriter().getRoot();
  if (bestRoot && !canReachAllRoots(graph, roots, bestRoot))
    bestRoot = Value();
  OptimalBranching::EdgeList bestEdges;
  if (!bestRoot) {
    unsigned bestCost = 0;
    LDBG() << "Candidate roots:";
    for (Value root : roots) {
      if (!canReachAllRoots(graph, roots, root))
        continue;
      OptimalBranching solver(graph, root);
      unsigned cost = solver.solve();
      LDBG() << "  * " << root << ": " << cost;
      if (!bestRoot || bestCost > cost) {
        bestCost = cost;
        bestRoot = root;
        bestEdges = solver.preOrderTraversal(roots);
      }
    }
    // Block argument edges only lead from the op holding the block to the
    // users of its arguments, so a pattern can be connected yet have no root
    // that reaches every other candidate root.
    if (!bestRoot) {
      pattern.emitError("no root can reach every operation in the pattern; an "
                        "operation reached only through `pdl.block_arg` or "
                        "`pdl.block_args` must be reachable from the "
                        "operation holding the block")
              .attachNote()
          << "use `in %block` on operations nested in a region so they can "
             "be reached through their enclosing operations";
      return Value();
    }
  } else {
    OptimalBranching solver(graph, bestRoot);
    solver.solve();
    bestEdges = solver.preOrderTraversal(roots);
  }

  // Print the best solution.
  LDBG() << "Best tree:";
  for (const std::pair<Value, Value> &edge : bestEdges) {
    if (edge.second)
      LDBG() << "  * " << edge.first << " <- " << edge.second;
    else
      LDBG() << "  * " << edge.first;
  }

  LDBG() << "Calling key getTreePredicates (Value: " << bestRoot << ")";

  // The best root is the starting point for the traversal. Get the tree
  // predicates for the DAG rooted at bestRoot.
  getTreePredicates(predList, bestRoot, builder, valueToPosition,
                    builder.getRoot());

  NonTreeState nonTreeState{predList, builder, valueToPosition};

  // Traverse the selected optimal branching. For all edges in order, traverse
  // up starting from the connector, until the candidate root is reached, and
  // call getTreePredicates at every node along the way.
  for (const auto &it : llvm::enumerate(bestEdges)) {
    Value target = it.value().first;
    Value source = it.value().second;

    // Check if we already visited the target root. This happens in two cases:
    // 1) the initial root (bestRoot);
    // 2) a root that is dominated by (contained in the subtree rooted at) an
    //    already visited root.
    if (valueToPosition.count(target))
      continue;

    // Determine the connector.
    Value connector = graph[target][source].connector;
    assert(connector && "invalid edge");
    LDBG() << "  * Connector: " << connector.getLoc();
    DenseMap<Value, OpIndex> parentMap = parentMaps.lookup(target);

    // A block connector is a structural edge, which is traversed into or out
    // of the block first.
    Value value = connector;
    Position *pos = valueToPosition.lookup(connector);
    if (auto blockOp = connector.getDefiningOp<pdl::BlockOp>()) {
      std::tie(value, pos) = visitStructuralEdge(
          predList, blockOp, parentMaps.lookup(source), parentMap, builder,
          valueToPosition, nonTreeState, it.index());
    } else if (isa<pdl::BlockType>(connector.getType())) {
      // A constraint-returned block connector: resolve the constraint and
      // traverse downward into the target's inner operation.
      Position *blockPos = ensurePosition(connector, nonTreeState);
      Value targetHop = parentMap.lookup(connector).parent;
      value = targetHop;
      pos = valueToPosition.lookup(targetHop);
      if (!pos)
        pos = visitDownward(predList, targetHop, builder, valueToPosition,
                            blockPos, it.index());
    } else if (!pos && isa<pdl::BlockArgOp, pdl::BlockArgsOp>(
                           connector.getDefiningOp())) {
      // A block argument connector reached from its enclosing operation:
      // register the block argument position so upward traversal can iterate
      // over its users.
      pos = ensurePosition(connector, nonTreeState);
    }
    assert(pos && "connector has not been traversed yet");

    // Traverse from the connector upwards towards the target root.
    while (value != target) {
      OpIndex opIndex = parentMap.lookup(value);
      assert(opIndex.parent && "missing parent");
      visitUpward(predList, opIndex, builder, valueToPosition, pos, it.index());
      value = opIndex.parent;
    }
  }

  getNonTreePredicates(pattern, nonTreeState);

  return bestRoot;
}

//===----------------------------------------------------------------------===//
// Pattern Predicate Tree Merging
//===----------------------------------------------------------------------===//

namespace {

/// This class represents a specific predicate applied to a position, and
/// provides hashing and ordering operators. This class allows for computing a
/// frequence sum and ordering predicates based on a cost model.
struct OrderedPredicate {
  OrderedPredicate(const std::pair<Position *, Qualifier *> &ip)
      : position(ip.first), question(ip.second) {}
  OrderedPredicate(const PositionalPredicate &ip)
      : position(ip.position), question(ip.question) {}

  /// The position this predicate is applied to.
  Position *position;

  /// The question that is applied by this predicate onto the position.
  Qualifier *question;

  /// The first and second order benefit sums.
  /// The primary sum is the number of occurrences of this predicate among all
  /// of the patterns.
  unsigned primary = 0;
  /// The secondary sum is a squared summation of the primary sum of all of the
  /// predicates within each pattern that contains this predicate. This allows
  /// for favoring predicates that are more commonly shared within a pattern, as
  /// opposed to those shared across patterns.
  unsigned secondary = 0;

  /// The tie breaking ID, used to preserve a deterministic (insertion) order
  /// among all the predicates with the same priority, depth, and position /
  /// predicate dependency.
  unsigned id = 0;

  /// A map between a pattern operation and the answer to the predicate question
  /// within that pattern.
  DenseMap<Operation *, Qualifier *> patternToAnswer;

  /// Returns true if this predicate is ordered before `rhs`, based on the cost
  /// model.
  bool operator<(const OrderedPredicate &rhs) const {
    // Sort by:
    // * higher first and secondary order sums
    // * lower depth
    // * lower position dependency
    // * lower predicate dependency
    // * lower tie breaking ID
    auto *rhsPos = rhs.position;
    return std::make_tuple(primary, secondary, rhsPos->getOperationDepth(),
                           rhsPos->getKind(), rhs.question->getKind(), rhs.id) >
           std::make_tuple(rhs.primary, rhs.secondary,
                           position->getOperationDepth(), position->getKind(),
                           question->getKind(), id);
  }
};

/// A DenseMapInfo for OrderedPredicate based solely on the position and
/// question.
struct OrderedPredicateDenseInfo {
  static bool isEqual(const OrderedPredicate &lhs,
                      const OrderedPredicate &rhs) {
    return lhs.position == rhs.position && lhs.question == rhs.question;
  }
  static unsigned getHashValue(const OrderedPredicate &p) {
    return llvm::hash_combine(p.position, p.question);
  }
};

/// This class wraps a set of ordered predicates that are used within a specific
/// pattern operation.
struct OrderedPredicateList {
  OrderedPredicateList(pdl::PatternOp pattern, Value root)
      : pattern(pattern), root(root) {}

  pdl::PatternOp pattern;
  Value root;
  DenseSet<OrderedPredicate *> predicates;
};
} // namespace

/// Returns true if the given matcher refers to the same predicate as the given
/// ordered predicate. This means that the position and questions of the two
/// match.
static bool isSamePredicate(MatcherNode *node, OrderedPredicate *predicate) {
  return node->getPosition() == predicate->position &&
         node->getQuestion() == predicate->question;
}

/// Get or insert a child matcher for the given parent switch node, given a
/// predicate and parent pattern.
static std::unique_ptr<MatcherNode> &
getOrCreateChild(SwitchNode *node, OrderedPredicate *predicate,
                 pdl::PatternOp pattern) {
  assert(isSamePredicate(node, predicate) &&
         "expected matcher to equal the given predicate");

  auto it = predicate->patternToAnswer.find(pattern);
  assert(it != predicate->patternToAnswer.end() &&
         "expected pattern to exist in predicate");
  return node->getChildren()[it->second];
}

/// Build the matcher CFG by "pushing" patterns through by sorted predicate
/// order. A pattern will traverse as far as possible using common predicates
/// and then either diverge from the CFG or reach the end of a branch and start
/// creating new nodes.
static void propagatePattern(std::unique_ptr<MatcherNode> &node,
                             OrderedPredicateList &list,
                             std::vector<OrderedPredicate *>::iterator current,
                             std::vector<OrderedPredicate *>::iterator end) {
  if (current == end) {
    // We've hit the end of a pattern, so create a successful result node.
    node =
        std::make_unique<SuccessNode>(list.pattern, list.root, std::move(node));

    // If the pattern doesn't contain this predicate, ignore it.
  } else if (!list.predicates.contains(*current)) {
    propagatePattern(node, list, std::next(current), end);

    // If the current matcher node is invalid, create a new one for this
    // position and continue propagation.
  } else if (!node) {
    // Create a new node at this position and continue
    node = std::make_unique<SwitchNode>((*current)->position,
                                        (*current)->question);
    propagatePattern(
        getOrCreateChild(cast<SwitchNode>(&*node), *current, list.pattern),
        list, std::next(current), end);

    // If the matcher has already been created, and it is for this predicate we
    // continue propagation to the child.
  } else if (isSamePredicate(node.get(), *current)) {
    propagatePattern(
        getOrCreateChild(cast<SwitchNode>(&*node), *current, list.pattern),
        list, std::next(current), end);

    // If the matcher doesn't match the current predicate, insert a branch as
    // the common set of matchers has diverged.
  } else {
    propagatePattern(node->getFailureNode(), list, current, end);
  }
}

/// Fold any switch nodes nested under `node` to boolean nodes when possible.
/// `node` is updated in-place if it is a switch.
static void foldSwitchToBool(std::unique_ptr<MatcherNode> &node) {
  if (!node)
    return;

  if (SwitchNode *switchNode = dyn_cast<SwitchNode>(&*node)) {
    SwitchNode::ChildMapT &children = switchNode->getChildren();
    for (auto &it : children)
      foldSwitchToBool(it.second);

    // If the node only contains one child, collapse it into a boolean predicate
    // node.
    if (children.size() == 1) {
      auto *childIt = children.begin();
      node = std::make_unique<BoolNode>(
          node->getPosition(), node->getQuestion(), childIt->first,
          std::move(childIt->second), std::move(node->getFailureNode()));
    }
  } else if (BoolNode *boolNode = dyn_cast<BoolNode>(&*node)) {
    foldSwitchToBool(boolNode->getSuccessNode());
  }

  foldSwitchToBool(node->getFailureNode());
}

/// Insert an exit node at the end of the failure path of the `root`.
static void insertExitNode(std::unique_ptr<MatcherNode> *root) {
  while (*root)
    root = &(*root)->getFailureNode();
  *root = std::make_unique<ExitNode>();
}

/// Sorts the range begin/end with the partial order given by cmp.
template <typename Iterator, typename Compare>
static void stableTopologicalSort(Iterator begin, Iterator end, Compare cmp) {
  while (begin != end) {
    // Cannot compute sortBeforeOthers in the predicate of stable_partition
    // because stable_partition will not keep the [begin, end) range intact
    // while it runs.
    llvm::SmallPtrSet<typename Iterator::value_type, 16> sortBeforeOthers;
    for (auto i = begin; i != end; ++i) {
      if (std::none_of(begin, end, [&](auto const &b) { return cmp(b, *i); }))
        sortBeforeOthers.insert(*i);
    }

    auto const next = std::stable_partition(begin, end, [&](auto const &a) {
      return sortBeforeOthers.contains(a);
    });
    assert(next != begin && "not a partial ordering");
    begin = next;
  }
}

/// Returns true if 'b' depends on a result of 'a'.
static bool dependsOn(OrderedPredicate *a, OrderedPredicate *b) {
  // A predicate must come after the `is_not_null` guards on the ancestor
  // operations of the positions it reads: materializing a position (e.g.
  // through a chain of `get_parent_op`) dereferences each ancestor operation.
  // The cost ordering alone does not guarantee this when a pattern repeats a
  // nested predicate.
  if (isa<IsNotNullQuestion>(a->question) &&
      isa<OperationPosition>(a->position)) {
    auto isBelowA = [&](Position *p) {
      for (p = p ? p->getParent() : nullptr; p; p = p->getParent())
        if (p == a->position)
          return true;
      return false;
    };
    if (isBelowA(b->position))
      return true;
    if (auto *equalTo = dyn_cast<EqualToQuestion>(b->question))
      return isBelowA(equalTo->getValue());
    if (auto *parentBlock = dyn_cast<ParentBlockQuestion>(b->question))
      return isBelowA(parentBlock->getOtherPosition());
    if (auto *cqb = dyn_cast<ConstraintQuestion>(b->question))
      return llvm::any_of(cqb->getArgs(), isBelowA);
    return false;
  }

  auto *cqa = dyn_cast<ConstraintQuestion>(a->question);
  if (!cqa)
    return false;

  auto positionDependsOnA = [&](Position *p) {
    for (; p; p = p->getParent()) {
      if (auto *cp = dyn_cast<ConstraintPosition>(p))
        if (cp->getQuestion() == cqa)
          return true;
    }
    return false;
  };

  if (auto *cqb = dyn_cast<ConstraintQuestion>(b->question)) {
    // Does any argument of b use a?
    return positionDependsOnA(b->position) ||
           llvm::any_of(cqb->getArgs(), positionDependsOnA);
  }
  if (auto *equalTo = dyn_cast<EqualToQuestion>(b->question)) {
    return positionDependsOnA(b->position) ||
           positionDependsOnA(equalTo->getValue());
  }
  if (auto *parentBlock = dyn_cast<ParentBlockQuestion>(b->question)) {
    return positionDependsOnA(b->position) ||
           positionDependsOnA(parentBlock->getOtherPosition());
  }
  return positionDependsOnA(b->position);
}

/// Given a module containing PDL pattern operations, generate a matcher tree
/// using the patterns within the given module and return the root matcher node.
std::unique_ptr<MatcherNode>
MatcherNode::generateMatcherTree(ModuleOp module, PredicateBuilder &builder,
                                 DenseMap<Value, Position *> &valueToPosition) {
  // The set of predicates contained within the pattern operations of the
  // module.
  struct PatternPredicates {
    PatternPredicates(pdl::PatternOp pattern, Value root,
                      std::vector<PositionalPredicate> predicates)
        : pattern(pattern), root(root), predicates(std::move(predicates)) {}

    /// A pattern.
    pdl::PatternOp pattern;

    /// A root of the pattern chosen among the candidate roots in pdl.rewrite.
    Value root;

    /// The extracted predicates for this pattern and root.
    std::vector<PositionalPredicate> predicates;
  };

  SmallVector<PatternPredicates, 16> patternsAndPredicates;
  for (pdl::PatternOp pattern : module.getOps<pdl::PatternOp>()) {
    std::vector<PositionalPredicate> predicateList;
    Value root =
        buildPredicateList(pattern, builder, predicateList, valueToPosition);
    if (!root)
      return nullptr;
    patternsAndPredicates.emplace_back(pattern, root, std::move(predicateList));
  }

  // Associate a pattern result with each unique predicate.
  DenseSet<OrderedPredicate, OrderedPredicateDenseInfo> uniqued;
  for (auto &patternAndPredList : patternsAndPredicates) {
    for (auto &predicate : patternAndPredList.predicates) {
      auto it = uniqued.insert(predicate);
      it.first->patternToAnswer.try_emplace(patternAndPredList.pattern,
                                            predicate.answer);
      // Mark the insertion order (0-based indexing).
      if (it.second)
        it.first->id = uniqued.size() - 1;
    }
  }

  // Associate each pattern to a set of its ordered predicates for later lookup.
  std::vector<OrderedPredicateList> lists;
  lists.reserve(patternsAndPredicates.size());
  for (auto &patternAndPredList : patternsAndPredicates) {
    OrderedPredicateList list(patternAndPredList.pattern,
                              patternAndPredList.root);
    for (auto &predicate : patternAndPredList.predicates) {
      OrderedPredicate *orderedPredicate = &*uniqued.find(predicate);
      list.predicates.insert(orderedPredicate);

      // Increment the primary sum for each reference to a particular predicate.
      ++orderedPredicate->primary;
    }
    lists.push_back(std::move(list));
  }

  // For a particular pattern, get the total primary sum and add it to the
  // secondary sum of each predicate. Square the primary sums to emphasize
  // shared predicates within rather than across patterns.
  for (auto &list : lists) {
    unsigned total = 0;
    for (auto *predicate : list.predicates)
      total += predicate->primary * predicate->primary;
    for (auto *predicate : list.predicates)
      predicate->secondary += total;
  }

  // Sort the set of predicates now that the cost primary and secondary sums
  // have been computed.
  std::vector<OrderedPredicate *> ordered;
  ordered.reserve(uniqued.size());
  for (auto &ip : uniqued)
    ordered.push_back(&ip);
  llvm::sort(ordered, [](OrderedPredicate *lhs, OrderedPredicate *rhs) {
    return *lhs < *rhs;
  });

  // Mostly keep the now established order, but also ensure that
  // ConstraintQuestions come after the results they use.
  stableTopologicalSort(ordered.begin(), ordered.end(), dependsOn);

  // Build the matchers for each of the pattern predicate lists.
  std::unique_ptr<MatcherNode> root;
  for (OrderedPredicateList &list : lists)
    propagatePattern(root, list, ordered.begin(), ordered.end());

  // Collapse the graph and insert the exit node.
  foldSwitchToBool(root);
  insertExitNode(&root);
  return root;
}

//===----------------------------------------------------------------------===//
// MatcherNode
//===----------------------------------------------------------------------===//

MatcherNode::MatcherNode(TypeID matcherTypeID, Position *p, Qualifier *q,
                         std::unique_ptr<MatcherNode> failureNode)
    : position(p), question(q), failureNode(std::move(failureNode)),
      matcherTypeID(matcherTypeID) {}

//===----------------------------------------------------------------------===//
// BoolNode
//===----------------------------------------------------------------------===//

BoolNode::BoolNode(Position *position, Qualifier *question, Qualifier *answer,
                   std::unique_ptr<MatcherNode> successNode,
                   std::unique_ptr<MatcherNode> failureNode)
    : MatcherNode(TypeID::get<BoolNode>(), position, question,
                  std::move(failureNode)),
      answer(answer), successNode(std::move(successNode)) {}

//===----------------------------------------------------------------------===//
// SuccessNode
//===----------------------------------------------------------------------===//

SuccessNode::SuccessNode(pdl::PatternOp pattern, Value root,
                         std::unique_ptr<MatcherNode> failureNode)
    : MatcherNode(TypeID::get<SuccessNode>(), /*position=*/nullptr,
                  /*question=*/nullptr, std::move(failureNode)),
      pattern(pattern), root(root) {}

//===----------------------------------------------------------------------===//
// SwitchNode
//===----------------------------------------------------------------------===//

SwitchNode::SwitchNode(Position *position, Qualifier *question)
    : MatcherNode(TypeID::get<SwitchNode>(), position, question) {}
