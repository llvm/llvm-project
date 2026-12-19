//===- BufferDeallocationOpInterface.cpp ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Bufferization/IR/BufferDeallocationOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SetOperations.h"

//===----------------------------------------------------------------------===//
// BufferDeallocationOpInterface
//===----------------------------------------------------------------------===//

namespace mlir {
namespace bufferization {

#include "mlir/Dialect/Bufferization/IR/BufferDeallocationOpInterface.cpp.inc"

} // namespace bufferization
} // namespace mlir

using namespace mlir;
using namespace bufferization;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

static Value buildBoolValue(OpBuilder &builder, Location loc, bool value) {
  return arith::ConstantOp::create(builder, loc, builder.getBoolAttr(value));
}

//===----------------------------------------------------------------------===//
// Ownership
//===----------------------------------------------------------------------===//

Ownership::Ownership(Value indicator)
    : indicator(indicator), state(State::Unique) {}

Ownership Ownership::getUnknown() {
  Ownership unknown;
  unknown.indicator = Value();
  unknown.state = State::Unknown;
  return unknown;
}
Ownership Ownership::getUnique(Value indicator) { return Ownership(indicator); }
Ownership Ownership::getUninitialized() { return Ownership(); }

bool Ownership::isUninitialized() const {
  return state == State::Uninitialized;
}
bool Ownership::isUnique() const { return state == State::Unique; }
bool Ownership::isUnknown() const { return state == State::Unknown; }

Value Ownership::getIndicator() const {
  assert(isUnique() && "must have unique ownership to get the indicator");
  return indicator;
}

Ownership Ownership::getCombined(Ownership other) const {
  if (other.isUninitialized())
    return *this;
  if (isUninitialized())
    return other;

  if (!isUnique() || !other.isUnique())
    return getUnknown();

  // Since we create a new constant i1 value for (almost) each use-site, we
  // should compare the actual value rather than just the SSA Value to avoid
  // unnecessary invalidations.
  if (isEqualConstantIntOrValue(indicator, other.indicator))
    return *this;

  // Return the join of the lattice if the indicator of both ownerships cannot
  // be merged.
  return getUnknown();
}

void Ownership::combine(Ownership other) { *this = getCombined(other); }

//===----------------------------------------------------------------------===//
// DeallocationState
//===----------------------------------------------------------------------===//

DeallocationState::DeallocationState(Operation *op,
                                     SymbolTableCollection &symbolTables,
                                     RegisteredOperationName allocationOp)
    : symbolTable(symbolTables), allocationOp(allocationOp), liveness(op) {
  assert(allocationOp.hasInterface<AllocationOpInterface>() &&
         "expected an allocation operation implementing AllocationOpInterface");
}

bool DeallocationState::isSupportedBuffer(Value value) const {
  return allocationOp.getInterface<AllocationOpInterface>()->supportsBufferType(
      value.getType());
}

void DeallocationState::updateOwnership(Value buffer, Ownership ownership,
                                        Block *block) {
  // In most cases we care about the block where the value is defined.
  if (block == nullptr)
    block = buffer.getParentBlock();

  // Update ownership of current buffer itself.
  ownershipMap[{buffer, block}].combine(ownership);
}

void DeallocationState::resetOwnerships(ValueRange buffers, Block *block) {
  for (Value val : buffers)
    ownershipMap[{val, block}] = Ownership::getUninitialized();
}

Ownership DeallocationState::getOwnership(Value buffer, Block *block) const {
  return ownershipMap.lookup({buffer, block});
}

void DeallocationState::addBufferToDeallocate(Value buffer, Block *block) {
  buffersToDeallocatePerBlock[block].push_back(buffer);
}

void DeallocationState::dropBufferToDeallocate(Value buffer, Block *block) {
  llvm::erase(buffersToDeallocatePerBlock[block], buffer);
}

void DeallocationState::mapValue(Value oldValue, Value newValue) {
  valueMapping[oldValue] = newValue;
}

void DeallocationState::getLiveBuffersIn(Block *block,
                                         SmallVectorImpl<Value> &buffers) {
  SmallVector<Value> liveBuffers;
  for (Value val : liveness.getLiveIn(block)) {
    // Translate any value that was replaced (e.g., by appendOpResults) to its
    // current equivalent before checking whether it is a supported buffer.
    if (Value mapped = valueMapping.lookup(val))
      val = mapped;
    if (isSupportedBuffer(val))
      liveBuffers.push_back(val);
  }
  llvm::sort(liveBuffers, ValueComparator());
  buffers.append(liveBuffers);
}

FailureOr<std::pair<Value, Value>>
DeallocationState::getBufferWithUniqueOwnership(OpBuilder &builder,
                                                Value buffer, Block *block) {
  auto iter = ownershipMap.find({buffer, block});
  assert(iter != ownershipMap.end() &&
         "Value must already have been registered in the ownership map");

  Ownership ownership = iter->second;
  if (ownership.isUnique())
    return std::make_pair(buffer, ownership.getIndicator());

  // Instead of inserting a clone operation we could also insert a dealloc
  // operation earlier in the block and use the updated ownerships returned by
  // the op for the retained values. Alternatively, we could insert code to
  // check aliasing at runtime and use this information to combine two unique
  // ownerships more intelligently to not end up with an 'Unknown' ownership in
  // the first place.
  FailureOr<Value> clone = buildClone(builder, buffer);
  if (failed(clone))
    return failure();
  Value condition = buildBoolValue(builder, buffer.getLoc(), true);
  Value newBuffer = *clone;
  updateOwnership(newBuffer, condition);
  buffersToDeallocatePerBlock[newBuffer.getParentBlock()].push_back(newBuffer);
  return std::make_pair(newBuffer, condition);
}

FailureOr<Value> DeallocationState::buildClone(OpBuilder &builder,
                                               Value buffer) const {
  std::optional<Value> clone =
      allocationOp.getInterface<AllocationOpInterface>()->buildClone(builder,
                                                                     buffer);
  if (!clone)
    return emitError(buffer.getLoc())
           << "unable to build a clone for a buffer of type "
           << buffer.getType();
  assert(clone->getType() == buffer.getType() &&
         "expected a clone of the type of the buffer");
  return *clone;
}

void DeallocationState::getBuffersToRetain(
    Block *fromBlock, Block *toBlock, ValueRange destOperands,
    SmallVectorImpl<Value> &toRetain) const {
  for (Value operand : destOperands) {
    if (!isSupportedBuffer(operand))
      continue;
    toRetain.push_back(operand);
  }

  // Translate any value replaced during the transformation (e.g., when an op
  // was cloned with extra results via appendOpResults) before checking whether
  // it is a supported buffer. The liveness analysis is computed once and may
  // contain stale values after IR modifications.
  auto translateValue = [&](Value val) -> Value {
    if (Value mapped = valueMapping.lookup(val))
      return mapped;
    return val;
  };

  SmallPtrSet<Value, 16> liveOut;
  for (auto val : liveness.getLiveOut(fromBlock)) {
    val = translateValue(val);
    if (isSupportedBuffer(val))
      liveOut.insert(val);
  }

  if (toBlock) {
    SmallPtrSet<Value, 16> liveIn;
    for (auto val : liveness.getLiveIn(toBlock)) {
      val = translateValue(val);
      if (isSupportedBuffer(val))
        liveIn.insert(val);
    }
    llvm::set_intersect(liveOut, liveIn);
  }

  // liveOut has non-deterministic order because it was constructed by iterating
  // over a hash-set.
  SmallVector<Value> retainedByLiveness(liveOut.begin(), liveOut.end());
  llvm::sort(retainedByLiveness, ValueComparator());
  toRetain.append(retainedByLiveness);
}

LogicalResult DeallocationState::getBuffersAndConditionsToDeallocate(
    OpBuilder &builder, Location loc, Block *block,
    SmallVectorImpl<Value> &buffers, SmallVectorImpl<Value> &conditions) const {

  for (auto [i, buffer] :
       llvm::enumerate(buffersToDeallocatePerBlock.lookup(block))) {
    Ownership ownership = ownershipMap.lookup({buffer, block});
    if (!ownership.isUnique())
      return emitError(buffer.getLoc(), "buffer does not have valid ownership");

    // The base buffer of a buffer that is not a memref cannot be extracted: it
    // is deallocated as it is, even if it is a view.
    if (!isa<BaseMemRefType>(buffer.getType())) {
      buffers.push_back(buffer);
      conditions.push_back(ownership.getIndicator());
      continue;
    }

    // Simply cast unranked MemRefs to ranked memrefs with 0 dimensions such
    // that we can call extract_strided_metadata on it.
    if (auto unrankedMemRefTy = dyn_cast<UnrankedMemRefType>(buffer.getType()))
      buffer = memref::ReinterpretCastOp::create(
          builder, loc, buffer,
          /*offset=*/builder.getIndexAttr(0),
          /*sizes=*/ArrayRef<OpFoldResult>{},
          /*strides=*/ArrayRef<OpFoldResult>{});

    // Use the `memref.extract_strided_metadata` operation to get the base
    // memref. This is needed because the same MemRef that was produced by the
    // alloc operation has to be passed to the dealloc operation. Passing
    // subviews, etc. to a dealloc operation is not allowed.
    buffers.push_back(
        memref::ExtractStridedMetadataOp::create(builder, loc, buffer)
            .getResult(0));
    conditions.push_back(ownership.getIndicator());
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ValueComparator
//===----------------------------------------------------------------------===//

bool ValueComparator::operator()(const Value &lhs, const Value &rhs) const {
  if (lhs == rhs)
    return false;

  // Block arguments are less than results.
  bool lhsIsBBArg = isa<BlockArgument>(lhs);
  if (lhsIsBBArg != isa<BlockArgument>(rhs)) {
    return lhsIsBBArg;
  }

  Region *lhsRegion;
  Region *rhsRegion;
  if (lhsIsBBArg) {
    auto lhsBBArg = llvm::cast<BlockArgument>(lhs);
    auto rhsBBArg = llvm::cast<BlockArgument>(rhs);
    if (lhsBBArg.getArgNumber() != rhsBBArg.getArgNumber()) {
      return lhsBBArg.getArgNumber() < rhsBBArg.getArgNumber();
    }
    lhsRegion = lhsBBArg.getParentRegion();
    rhsRegion = rhsBBArg.getParentRegion();
    assert(lhsRegion != rhsRegion &&
           "lhsRegion == rhsRegion implies lhs == rhs");
  } else if (lhs.getDefiningOp() == rhs.getDefiningOp()) {
    return llvm::cast<OpResult>(lhs).getResultNumber() <
           llvm::cast<OpResult>(rhs).getResultNumber();
  } else {
    lhsRegion = lhs.getDefiningOp()->getParentRegion();
    rhsRegion = rhs.getDefiningOp()->getParentRegion();
    if (lhsRegion == rhsRegion) {
      Block *lhsBlock = lhs.getDefiningOp()->getBlock();
      Block *rhsBlock = rhs.getDefiningOp()->getBlock();
      if (lhsBlock == rhsBlock) {
        return lhs.getDefiningOp()->isBeforeInBlock(rhs.getDefiningOp());
      }
      return lhsBlock->computeBlockNumber() < rhsBlock->computeBlockNumber();
    }
  }

  // lhsRegion != rhsRegion, so if we look at their ancestor chain, they
  // - have different heights
  // - or there's a spot where their region numbers differ
  // - or their parent regions are the same and their parent ops are
  //   different.
  while (lhsRegion && rhsRegion) {
    if (lhsRegion->getRegionNumber() != rhsRegion->getRegionNumber()) {
      return lhsRegion->getRegionNumber() < rhsRegion->getRegionNumber();
    }
    if (lhsRegion->getParentRegion() == rhsRegion->getParentRegion()) {
      Block *lhsParentOpBlock = lhsRegion->getParentOp()->getBlock();
      Block *rhsParentOpBlock = rhsRegion->getParentOp()->getBlock();
      if (lhsParentOpBlock == rhsParentOpBlock) {
        return lhsRegion->getParentOp()->isBeforeInBlock(
            rhsRegion->getParentOp());
      }
      return lhsParentOpBlock->computeBlockNumber() <
             rhsParentOpBlock->computeBlockNumber();
    }
    lhsRegion = lhsRegion->getParentRegion();
    rhsRegion = rhsRegion->getParentRegion();
  }
  if (rhsRegion)
    return true;
  assert(lhsRegion && "this should only happen if lhs == rhs");
  return false;
}

//===----------------------------------------------------------------------===//
// Implementation utilities
//===----------------------------------------------------------------------===//

FailureOr<Operation *> deallocation_impl::insertDeallocOpForReturnLike(
    DeallocationState &state, Operation *op, ValueRange operands,
    SmallVectorImpl<Value> &updatedOperandOwnerships) {
  assert(op->hasTrait<OpTrait::IsTerminator>() && "must be a terminator");
  assert(!op->hasSuccessors() && "must not have any successors");
  // Collect the values to deallocate and retain and use them to create the
  // dealloc operation.
  OpBuilder builder(op);
  Block *block = op->getBlock();
  SmallVector<Value> buffers, conditions, toRetain;
  if (failed(state.getBuffersAndConditionsToDeallocate(
          builder, op->getLoc(), block, buffers, conditions)))
    return failure();

  state.getBuffersToRetain(block, /*toBlock=*/nullptr, operands, toRetain);
  if (buffers.empty() && toRetain.empty())
    return op;

  auto deallocOp = bufferization::DeallocOp::create(
      builder, op->getLoc(), buffers, conditions, toRetain);

  // We want to replace the current ownership of the retained values with the
  // result values of the dealloc operation as they are always unique.
  state.resetOwnerships(deallocOp.getRetained(), block);
  for (auto [retained, ownership] :
       llvm::zip(deallocOp.getRetained(), deallocOp.getUpdatedConditions()))
    state.updateOwnership(retained, ownership, block);

  unsigned numBufferOperands = llvm::count_if(operands, [&](Value operand) {
    return state.isSupportedBuffer(operand);
  });
  auto newOperandOwnerships =
      deallocOp.getUpdatedConditions().take_front(numBufferOperands);
  updatedOperandOwnerships.append(newOperandOwnerships.begin(),
                                  newOperandOwnerships.end());

  return op;
}
