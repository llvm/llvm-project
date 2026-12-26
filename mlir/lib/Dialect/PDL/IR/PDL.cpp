//===- PDL.cpp - Pattern Descriptor Language Dialect ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDL/IR/PDLOps.h"
#include "mlir/Dialect/PDL/IR/PDLTypes.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "llvm/ADT/TypeSwitch.h"
#include <optional>

using namespace mlir;
using namespace mlir::pdl;

#include "mlir/Dialect/PDL/IR/PDLOpsDialect.cpp.inc"

//===----------------------------------------------------------------------===//
// PDL Operations
//===----------------------------------------------------------------------===//

/// Returns true if the given operation is used by a "binding" pdl operation.
static bool hasBindingUse(Operation *op, DenseSet<Operation *> &visited) {
  if (!visited.insert(op).second)
    return false;
  for (OpOperand &use : op->getUses()) {
    Operation *user = use.getOwner();
    // Results, regions, blocks, and block arguments derived from this operation
    // are not binding by themselves; they must also be bound. An operation
    // placed `in` a block is binding, like any other operation user: it is
    // structurally bound itself (see `verifyHasBindingUse`), and connectivity
    // to the rest of the pattern is checked separately.
    if (isa<ResultOp, ResultsOp, RegionOp, BlockOp>(user)) {
      if (hasBindingUse(user, visited))
        return true;
      continue;
    }
    if (auto blockArgOp = dyn_cast<BlockArgOp>(user)) {
      if (use.get() != blockArgOp.getParent() || hasBindingUse(user, visited))
        return true;
      continue;
    }
    if (auto blockArgsOp = dyn_cast<BlockArgsOp>(user)) {
      if (use.get() != blockArgsOp.getParent() || hasBindingUse(user, visited))
        return true;
      continue;
    }
    return true;
  }
  return false;
}

static bool hasBindingUse(Operation *op) {
  DenseSet<Operation *> visited;
  return hasBindingUse(op, visited);
}

/// Returns success if the given operation is not in the main matcher body or
/// is used by a "binding" operation. On failure, emits an error.
static LogicalResult verifyHasBindingUse(Operation *op) {
  // If the parent is not a pattern, there is nothing to do.
  if (!llvm::isa_and_nonnull<PatternOp>(op->getParentOp()))
    return success();
  // An OperationOp with a parentBlock is structurally bound to its containing
  // block -- it is inherently connected to the pattern's match tree.
  if (auto opOp = dyn_cast<OperationOp>(op))
    if (opOp.getParentBlock())
      return success();
  if (hasBindingUse(op))
    return success();
  return op->emitOpError(
      "expected a bindable user when defined in the matcher body of a "
      "`pdl.pattern`");
}

/// Returns true if the given operation is nested directly within a
/// `pdl.rewrite`.
static bool isWithinRewrite(Operation *op) {
  return isa_and_nonnull<RewriteOp>(op->getParentOp());
}

/// Returns true if the given value is defined in the matcher body of a
/// `pdl.pattern`, i.e. outside of its `pdl.rewrite`.
static bool isDefinedInMatcher(Value value) {
  return isa_and_nonnull<PatternOp>(value.getParentRegion()->getParentOp());
}

/// Visits all the pdl.operand(s), pdl.result(s), pdl.operation(s),
/// pdl.region(s), pdl.block(s), and pdl.block_arg(s) connected to the given
/// operation.
static void visit(Operation *op, DenseSet<Operation *> &visited) {
  // If the parent is not a pattern, there is nothing to do.
  if (!isa<PatternOp>(op->getParentOp()) || isa<RewriteOp>(op))
    return;

  // Ignore if already visited.  Otherwise, mark as visited.
  if (!visited.insert(op).second)
    return;

  // Traverse the operands / parent.
  TypeSwitch<Operation *>(op)
      .Case([&visited](OperationOp operation) {
        for (Value operand : operation.getOperandValues())
          visit(operand.getDefiningOp(), visited);
        // Traverse the parent block if this operation is scoped.
        if (Value block = operation.getParentBlock())
          visit(block.getDefiningOp(), visited);
      })
      .Case<ResultOp, ResultsOp, RegionOp, BlockOp, BlockArgOp, BlockArgsOp>(
          [&visited](auto childOp) {
            visit(childOp.getParent().getDefiningOp(), visited);
          });

  // Traverse the users.
  for (Operation *user : op->getUsers())
    visit(user, visited);
}

//===----------------------------------------------------------------------===//
// pdl::ApplyNativeConstraintOp
//===----------------------------------------------------------------------===//

LogicalResult ApplyNativeConstraintOp::verify() {
  if (getNumOperands() == 0)
    return emitOpError("expected at least one argument");
  if (llvm::any_of(getResults(), [](OpResult result) {
        return isa<OperationType>(result.getType());
      })) {
    return emitOpError(
        "returning an operation from a constraint is not supported");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::ApplyNativeRewriteOp
//===----------------------------------------------------------------------===//

LogicalResult ApplyNativeRewriteOp::verify() {
  if (getNumOperands() == 0 && getNumResults() == 0)
    return emitOpError("expected at least one argument or result");
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::AttributeOp
//===----------------------------------------------------------------------===//

LogicalResult AttributeOp::verify() {
  Value attrType = getValueType();
  std::optional<Attribute> attrValue = getValue();

  if (!attrValue) {
    if (isa<RewriteOp>((*this)->getParentOp()))
      return emitOpError(
          "expected constant value when specified within a `pdl.rewrite`");
    return verifyHasBindingUse(*this);
  }
  if (attrType)
    return emitOpError("expected only one of [`type`, `value`] to be set");
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::BlockArgOp
//===----------------------------------------------------------------------===//

/// Verifies an operation extracting block arguments starting at `index` from
/// the block `parent`. When the parent `pdl.block` requires exactly N
/// arguments, `index` must be less than N, or equal to N if `allowIndexAtEnd`
/// is set (an empty trailing range).
static LogicalResult verifyBlockArgAccess(Operation *op, Value parent,
                                          std::optional<unsigned> index,
                                          bool allowIndexAtEnd) {
  if (isWithinRewrite(op)) {
    return op->emitOpError("cannot be used within a `pdl.rewrite`")
        .attachNote()
        .append("extract block arguments in the matcher");
  }
  auto blockOp = parent.getDefiningOp<BlockOp>();
  if (!index || !blockOp)
    return success();
  std::optional<unsigned> exactCount = blockOp.getExactArgCount();
  if (!exactCount)
    return success();
  if (*index > *exactCount || (*index == *exactCount && !allowIndexAtEnd)) {
    return op->emitOpError()
           << "index " << *index << " is out of range for a block with exactly "
           << *exactCount << " argument(s)";
  }
  return success();
}

LogicalResult BlockArgOp::verify() {
  return verifyBlockArgAccess(*this, getParent(), getIndex(),
                              /*allowIndexAtEnd=*/false);
}

//===----------------------------------------------------------------------===//
// pdl::BlockArgsOp
//===----------------------------------------------------------------------===//

LogicalResult BlockArgsOp::verify() {
  bool isRange = isa<RangeType>(getType());
  if (failed(
          verifyValueGroupResultType(*this, getIndex().has_value(), getType())))
    return failure();
  if (getValueType() && !isRange) {
    return emitOpError() << "expected `pdl.range<value>` result type when "
                            "a value type range constraint is specified, but "
                            "got: "
                         << getType();
  }
  return verifyBlockArgAccess(*this, getParent(), getIndex(),
                              /*allowIndexAtEnd=*/isRange);
}

//===----------------------------------------------------------------------===//
// pdl::BlockOp
//===----------------------------------------------------------------------===//

static ParseResult parseBlockArgCount(OpAsmParser &p, IntegerAttr &argCount,
                                      UnitAttr &argCountAtLeast) {
  if (failed(p.parseOptionalKeyword("args")))
    return success();
  if (p.parseLParen())
    return failure();
  Builder &builder = p.getBuilder();
  if (succeeded(p.parseOptionalKeyword("at_least")))
    argCountAtLeast = builder.getUnitAttr();
  int32_t count;
  if (p.parseInteger(count) || p.parseRParen())
    return failure();
  argCount = builder.getI32IntegerAttr(count);
  return success();
}

static void printBlockArgCount(OpAsmPrinter &p, BlockOp /*op*/,
                               IntegerAttr argCount, UnitAttr argCountAtLeast) {
  if (!argCount)
    return;
  p << " args(";
  if (argCountAtLeast)
    p << "at_least ";
  p << argCount.getInt() << ')';
}

LogicalResult BlockOp::verify() {
  if (isWithinRewrite(*this)) {
    return emitOpError("cannot be used within a `pdl.rewrite`")
        .attachNote()
        .append("navigate blocks in the matcher");
  }
  if (getArgCountAtLeast() && !getArgCount())
    return emitOpError("expected an argument count when `at_least` is set");
  if (auto regionOp = getParent().getDefiningOp<RegionOp>();
      regionOp && regionOp.getEmpty()) {
    return emitOpError("cannot navigate into a region that is required to be "
                       "empty")
               .attachNote(regionOp.getLoc())
           << "see region defined here";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::MoveBlockOp
//===----------------------------------------------------------------------===//

LogicalResult MoveBlockOp::verify() {
  if (!isDefinedInMatcher(getSourceBlock()))
    return emitOpError("expected the source block to be defined in the "
                       "matcher");
  if (!isDefinedInMatcher(getDestBlock()))
    return emitOpError("expected the destination block to be defined in the "
                       "matcher");
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::OperandOp
//===----------------------------------------------------------------------===//

LogicalResult OperandOp::verify() { return verifyHasBindingUse(*this); }

//===----------------------------------------------------------------------===//
// pdl::OperandsOp
//===----------------------------------------------------------------------===//

LogicalResult OperandsOp::verify() { return verifyHasBindingUse(*this); }

//===----------------------------------------------------------------------===//
// pdl::OperationOp
//===----------------------------------------------------------------------===//

static ParseResult parseOperationOpAttributes(
    OpAsmParser &p,
    SmallVectorImpl<OpAsmParser::UnresolvedOperand> &attrOperands,
    ArrayAttr &attrNamesAttr) {
  Builder &builder = p.getBuilder();
  SmallVector<Attribute, 4> attrNames;
  if (succeeded(p.parseOptionalLBrace())) {
    auto parseOperands = [&]() {
      StringAttr nameAttr;
      OpAsmParser::UnresolvedOperand operand;
      if (p.parseAttribute(nameAttr) || p.parseEqual() ||
          p.parseOperand(operand))
        return failure();
      attrNames.push_back(nameAttr);
      attrOperands.push_back(operand);
      return success();
    };
    if (p.parseCommaSeparatedList(parseOperands) || p.parseRBrace())
      return failure();
  }
  attrNamesAttr = builder.getArrayAttr(attrNames);
  return success();
}

static void printOperationOpAttributes(OpAsmPrinter &p, OperationOp op,
                                       OperandRange attrArgs,
                                       ArrayAttr attrNames) {
  if (attrNames.empty())
    return;
  p << " {";
  interleaveComma(llvm::seq<int>(0, attrNames.size()), p,
                  [&](int i) { p << attrNames[i] << " = " << attrArgs[i]; });
  p << '}';
}

/// Verifies that the result types of this operation, defined within a
/// `pdl.rewrite`, can be inferred.
static LogicalResult verifyResultTypesAreInferrable(OperationOp op,
                                                    OperandRange resultTypes) {
  // Functor that returns if the given use can be used to infer a type.
  Block *rewriterBlock = op->getBlock();
  auto canInferTypeFromUse = [&](OpOperand &use) {
    // If the use is within a ReplaceOp and isn't the operation being replaced
    // (i.e. is not the first operand of the replacement), we can infer a type.
    ReplaceOp replOpUser = dyn_cast<ReplaceOp>(use.getOwner());
    if (!replOpUser || use.getOperandNumber() == 0)
      return false;
    // Make sure the replaced operation was defined before this one.
    Operation *replacedOp = replOpUser.getOpValue().getDefiningOp();
    return replacedOp->getBlock() != rewriterBlock ||
           replacedOp->isBeforeInBlock(op);
  };

  // Check to see if the uses of the operation itself can be used to infer
  // types.
  if (llvm::any_of(op.getOp().getUses(), canInferTypeFromUse))
    return success();

  // Handle the case where the operation has no explicit result types.
  if (resultTypes.empty()) {
    // If we don't know the concrete operation, don't attempt any verification.
    // We can't make assumptions if we don't know the concrete operation.
    std::optional<StringRef> rawOpName = op.getOpName();
    if (!rawOpName)
      return success();
    std::optional<RegisteredOperationName> opName =
        RegisteredOperationName::lookup(*rawOpName, op.getContext());
    if (!opName)
      return success();

    // If no explicit result types were provided, check to see if the operation
    // expected at least one result. This doesn't cover all cases, but this
    // should cover many cases in which the user intended to infer the results
    // of an operation, but it isn't actually possible.
    bool expectedAtLeastOneResult =
        !opName->hasTrait<OpTrait::ZeroResults>() &&
        !opName->hasTrait<OpTrait::VariadicResults>();
    if (expectedAtLeastOneResult) {
      return op
          .emitOpError("must have inferable or constrained result types when "
                       "nested within `pdl.rewrite`")
          .attachNote()
          .append("operation is created in a non-inferrable context, but '",
                  *opName, "' does not implement InferTypeOpInterface");
    }
    return success();
  }

  // Otherwise, make sure each of the types can be inferred.
  for (const auto &it : llvm::enumerate(resultTypes)) {
    Operation *resultTypeOp = it.value().getDefiningOp();
    assert(resultTypeOp && "expected valid result type operation");

    // If the op was defined by a `apply_native_rewrite`, it is guaranteed to be
    // usable.
    if (isa<ApplyNativeRewriteOp>(resultTypeOp))
      continue;

    // If the type operation was defined in the matcher and constrains an
    // operand or the result of an input operation, it can be used.
    auto constrainsInput = [rewriterBlock](Operation *user) {
      return user->getBlock() != rewriterBlock &&
             isa<OperandOp, OperandsOp, OperationOp, BlockArgOp, BlockArgsOp>(
                 user);
    };
    if (TypeOp typeOp = dyn_cast<TypeOp>(resultTypeOp)) {
      if (typeOp.getConstantType() ||
          llvm::any_of(typeOp->getUsers(), constrainsInput))
        continue;
    } else if (TypesOp typeOp = dyn_cast<TypesOp>(resultTypeOp)) {
      if (typeOp.getConstantTypes() ||
          llvm::any_of(typeOp->getUsers(), constrainsInput))
        continue;
    }

    return op
        .emitOpError("must have inferable or constrained result types when "
                     "nested within `pdl.rewrite`")
        .attachNote()
        .append("result type #", it.index(), " was not constrained");
  }
  return success();
}

LogicalResult OperationOp::verify() {
  bool inRewrite = isWithinRewrite(*this);
  if (inRewrite && !getOpName())
    return emitOpError("must have an operation name when nested within "
                       "a `pdl.rewrite`");
  if (inRewrite && getParentBlock())
    return emitOpError("cannot specify a parent block when nested within "
                       "a `pdl.rewrite`");
  if (!inRewrite && getRegionCount())
    return emitOpError("can only specify a region count when nested within "
                       "a `pdl.rewrite`");
  if (!inRewrite && getInsertBeforeOp())
    return emitOpError("can only specify an insertion point when nested "
                       "within a `pdl.rewrite`");
  ArrayAttr attributeNames = getAttributeValueNamesAttr();
  auto attributeValues = getAttributeValues();
  if (attributeNames.size() != attributeValues.size()) {
    return emitOpError()
           << "expected the same number of attribute values and attribute "
              "names, got "
           << attributeNames.size() << " names and " << attributeValues.size()
           << " values";
  }

  // If the operation is within a rewrite body and doesn't have type inference,
  // ensure that the result types can be resolved.
  if (inRewrite && !mightHaveTypeInference()) {
    if (failed(verifyResultTypesAreInferrable(*this, getTypeValues())))
      return failure();
  }

  return verifyHasBindingUse(*this);
}

bool OperationOp::hasTypeInference() {
  if (std::optional<StringRef> rawOpName = getOpName()) {
    OperationName opName(*rawOpName, getContext());
    return opName.hasInterface<InferTypeOpInterface>();
  }
  return false;
}

bool OperationOp::mightHaveTypeInference() {
  if (std::optional<StringRef> rawOpName = getOpName()) {
    OperationName opName(*rawOpName, getContext());
    return opName.mightHaveInterface<InferTypeOpInterface>();
  }
  return false;
}

//===----------------------------------------------------------------------===//
// pdl::PatternOp
//===----------------------------------------------------------------------===//

LogicalResult PatternOp::verifyRegions() {
  Region &body = getBodyRegion();
  Operation *term = body.front().getTerminator();
  auto rewriteOp = dyn_cast<RewriteOp>(term);
  if (!rewriteOp) {
    return emitOpError("expected body to terminate with `pdl.rewrite`")
        .attachNote(term->getLoc())
        .append("see terminator defined here");
  }

  // Check that all values defined in the top-level pattern belong to the PDL
  // dialect.
  WalkResult result = body.walk([&](Operation *op) -> WalkResult {
    if (!isa_and_nonnull<PDLDialect>(op->getDialect())) {
      emitOpError("expected only `pdl` operations within the pattern body")
          .attachNote(op->getLoc())
          .append("see non-`pdl` operation defined here");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  // Check that there is at least one operation.
  if (body.front().getOps<OperationOp>().empty())
    return emitOpError("the pattern must contain at least one `pdl.operation`");

  // Determine if the operations within the pdl.pattern form a connected
  // component. This is determined by starting the search from the first
  // operand/result/operation and visiting their users / parents / operands.
  // We limit our attention to operations that have a user in pdl.rewrite,
  // those that do not will be detected via other means (expected bindable
  // user).
  bool first = true;
  DenseSet<Operation *> visited;
  auto checkConnected = [&](Operation &op) -> LogicalResult {
    if (first) {
      // For the first operation, invoke visit.
      visit(&op, visited);
      first = false;
    } else if (!visited.contains(&op)) {
      // For the subsequent operations, check if already visited.
      return emitOpError("the operations must form a connected component")
          .attachNote(op.getLoc())
          .append("see a disconnected value / operation here");
    }
    return success();
  };

  for (Operation &op : body.front()) {
    // The following are the operations forming the connected component.
    if (!isa<OperandOp, OperandsOp, ResultOp, ResultsOp, OperationOp, RegionOp,
             BlockOp, BlockArgOp, BlockArgsOp>(op))
      continue;

    // Determine if the operation has a user in `pdl.rewrite`.
    bool hasUserInRewrite = llvm::any_of(op.getUsers(), [](Operation *user) {
      Region *region = user->getParentRegion();
      return isa<RewriteOp>(user) ||
             (region && isa<RewriteOp>(region->getParentOp()));
    });

    // If the operation does not have a user in `pdl.rewrite`, ignore it.
    if (!hasUserInRewrite)
      continue;

    if (failed(checkConnected(op)))
      return failure();
  }

  // Also verify that every matcher `pdl.operation` is connected to the pattern,
  // even if it has no direct user in `pdl.rewrite`.
  for (OperationOp op : body.front().getOps<OperationOp>()) {
    if (failed(checkConnected(*op)))
      return failure();
  }

  return success();
}

void PatternOp::build(OpBuilder &builder, OperationState &state,
                      std::optional<uint16_t> benefit,
                      std::optional<StringRef> name) {
  build(builder, state, builder.getI16IntegerAttr(benefit.value_or(0)),
        name ? builder.getStringAttr(*name) : StringAttr(),
        /*sym_visibility=*/nullptr);
  state.regions[0]->emplaceBlock();
}

/// Returns the rewrite operation of this pattern.
RewriteOp PatternOp::getRewriter() {
  return cast<RewriteOp>(getBodyRegion().front().getTerminator());
}

/// The default dialect is `pdl`.
StringRef PatternOp::getDefaultDialect() {
  return PDLDialect::getDialectNamespace();
}

//===----------------------------------------------------------------------===//
// pdl::RangeOp
//===----------------------------------------------------------------------===//

static ParseResult parseRangeType(OpAsmParser &p, TypeRange argumentTypes,
                                  Type &resultType) {
  // If arguments were provided, infer the result type from the argument list.
  if (!argumentTypes.empty()) {
    resultType =
        p.getChecked<RangeType>(getRangeElementTypeOrSelf(argumentTypes[0]));
    return success(static_cast<bool>(resultType));
  }
  // Otherwise, parse the type as a trailing type.
  return p.parseColonType(resultType);
}

static void printRangeType(OpAsmPrinter &p, RangeOp op, TypeRange argumentTypes,
                           Type resultType) {
  if (argumentTypes.empty())
    p << ": " << resultType;
}

LogicalResult RangeOp::verify() {
  Type elementType = getType().getElementType();
  for (Type operandType : getOperandTypes()) {
    Type operandElementType = getRangeElementTypeOrSelf(operandType);
    if (operandElementType != elementType) {
      return emitOpError("expected operand to have element type ")
             << elementType << ", but got " << operandElementType;
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::RegionOp
//===----------------------------------------------------------------------===//

LogicalResult RegionOp::verify() {
  if (!isWithinRewrite(*this))
    return success();
  if (getEmpty())
    return emitOpError("cannot require an empty region within a "
                       "`pdl.rewrite`");

  // Within a rewrite, only regions of operations created by the rewrite may be
  // navigated.
  auto opOp = getParent().getDefiningOp<OperationOp>();
  if (!opOp || !isWithinRewrite(opOp)) {
    return emitOpError("within a `pdl.rewrite`, expected the parent to be a "
                       "`pdl.operation` created in the rewrite")
        .attachNote()
        .append("navigate regions of matched operations in the matcher");
  }
  unsigned regionCount = opOp.getRegionCount().value_or(0);
  if (getIndex() >= regionCount) {
    return emitOpError() << "index " << getIndex()
                         << " is out of range for an operation created with "
                         << regionCount << " region(s)";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::ReplaceOp
//===----------------------------------------------------------------------===//

LogicalResult ReplaceOp::verify() {
  if (getReplOperation() && !getReplValues().empty())
    return emitOpError() << "expected no replacement values to be provided"
                            " when the replacement operation is present";
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::ResultsOp
//===----------------------------------------------------------------------===//

static ParseResult parseResultsValueType(OpAsmParser &p, IntegerAttr index,
                                         Type &resultType) {
  if (!index) {
    resultType = RangeType::get(p.getBuilder().getType<ValueType>());
    return success();
  }
  if (p.parseArrow() || p.parseType(resultType))
    return failure();
  return success();
}

template <typename OpTy>
static void printResultsValueType(OpAsmPrinter &p, OpTy /*op*/,
                                  IntegerAttr index, Type resultType) {
  if (index)
    p << " -> " << resultType;
}

LogicalResult ResultsOp::verify() {
  return verifyValueGroupResultType(*this, getIndex().has_value(), getType());
}

//===----------------------------------------------------------------------===//
// pdl::RewriteOp
//===----------------------------------------------------------------------===//

LogicalResult RewriteOp::verifyRegions() {
  Region &rewriteRegion = getBodyRegion();

  // Handle the case where the rewrite is external.
  if (getName()) {
    if (!rewriteRegion.empty()) {
      return emitOpError()
             << "expected rewrite region to be empty when rewrite is external";
    }
    return success();
  }

  // Otherwise, check that the rewrite region only contains a single block.
  if (rewriteRegion.empty()) {
    return emitOpError() << "expected rewrite region to be non-empty if "
                            "external name is not specified";
  }

  // Check that no additional arguments were provided.
  if (!getExternalArgs().empty()) {
    return emitOpError() << "expected no external arguments when the "
                            "rewrite is specified inline";
  }

  return success();
}

/// The default dialect is `pdl`.
StringRef RewriteOp::getDefaultDialect() {
  return PDLDialect::getDialectNamespace();
}

//===----------------------------------------------------------------------===//
// pdl::TakeRegionOp
//===----------------------------------------------------------------------===//

LogicalResult TakeRegionOp::verify() {
  if (!isDefinedInMatcher(getSourceRegion()))
    return emitOpError("expected the source region to be defined in the "
                       "matcher");
  Value dest = getDestRegion();
  if (!isDefinedInMatcher(dest) && !dest.getDefiningOp<RegionOp>()) {
    return emitOpError("expected the destination region to be defined in the "
                       "matcher or to be a region of an operation created in "
                       "the rewrite");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::TypeOp
//===----------------------------------------------------------------------===//

LogicalResult TypeOp::verify() {
  if (!getConstantTypeAttr())
    return verifyHasBindingUse(*this);
  return success();
}

//===----------------------------------------------------------------------===//
// pdl::TypesOp
//===----------------------------------------------------------------------===//

LogicalResult TypesOp::verify() {
  if (!getConstantTypesAttr())
    return verifyHasBindingUse(*this);
  return success();
}

//===----------------------------------------------------------------------===//
// TableGen'd op method definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "mlir/Dialect/PDL/IR/PDLOps.cpp.inc"
