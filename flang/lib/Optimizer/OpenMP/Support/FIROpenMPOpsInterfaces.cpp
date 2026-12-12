//===-- FIROpenMPOpsInterfaces.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// This file implements FIR operation interfaces, which may be attached
/// to OpenMP dialect operations.
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Dialect/FIROperationMoveOpInterface.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/Dialect/FortranVariableInterface.h"
#include "flang/Optimizer/OpenMP/Support/RegisterOpenMPExtensions.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "llvm/ADT/TypeSwitch.h"

namespace {
/// Helper template that must be specialized for each operation.
/// The methods are declared just for documentation.
template <typename OP, typename Enable = void>
struct OperationMoveModel {
  // Returns true if it is allowed to move the given 'candidate'
  // operation from the 'descendant' operation into operation 'op'.
  // If 'candidate' is nullptr, then the caller is querying whether
  // any operation from any descendant can be moved into 'op' operation.
  bool canMoveFromDescendant(mlir::Operation *op, mlir::Operation *descendant,
                             mlir::Operation *candidate) const;

  // Returns true if it is allowed to move the given 'candidate'
  // operation out of operation 'op'. If 'candidate' is nullptr,
  // then the caller is querying whether any operation can be moved
  // out of 'op' operation.
  bool canMoveOutOf(mlir::Operation *op, mlir::Operation *candidate) const;
};

// Helpers to check if T is one of Ts.
template <typename T, typename... Ts>
struct is_any_type : std::disjunction<std::is_same<T, Ts>...> {};

template <typename T, typename... Ts>
struct is_any_omp_op
    : std::integral_constant<
          bool, is_any_type<typename std::remove_cv<T>::type, Ts...>::value> {};

template <typename T, typename... Ts>
constexpr bool is_any_omp_op_v = is_any_omp_op<T, Ts...>::value;

/// OperationMoveModel specialization for OMP_LOOP_WRAPPER_OPS.
template <typename OP>
struct OperationMoveModel<
    OP,
    typename std::enable_if<is_any_omp_op_v<OP, OMP_LOOP_WRAPPER_OPS>>::type>
    : public fir::OperationMoveOpInterface::ExternalModel<
          OperationMoveModel<OP>, OP> {
  bool canMoveFromDescendant(mlir::Operation *op, mlir::Operation *descendant,
                             mlir::Operation *candidate) const {
    // Operations cannot be moved from descendants of LoopWrapperInterface
    // operation into the LoopWrapperInterface operation.
    return false;
  }
  bool canMoveOutOf(mlir::Operation *op, mlir::Operation *candidate) const {
    // The LoopWrapperInterface operations are only supposed to contain
    // a loop operation, and it is probably okay to move operations
    // from the descendant loop operation out of the LoopWrapperInterface
    // operation. For now, return false to be conservative.
    return false;
  }
};

/// OperationMoveModel specialization for OMP_OUTLINEABLE_OPS.
template <typename OP>
struct OperationMoveModel<
    OP, typename std::enable_if<is_any_omp_op_v<OP, OMP_OUTLINEABLE_OPS>>::type>
    : public fir::OperationMoveOpInterface::ExternalModel<
          OperationMoveModel<OP>, OP> {
  bool canMoveFromDescendant(mlir::Operation *op, mlir::Operation *descendant,
                             mlir::Operation *candidate) const {
    // Operations can be moved from descendants of OutlineableOpenMPOpInterface
    // operation into the OutlineableOpenMPOpInterface operation.
    return true;
  }
  bool canMoveOutOf(mlir::Operation *op, mlir::Operation *candidate) const {
    // Operations cannot be moved out of OutlineableOpenMPOpInterface operation.
    return false;
  }
};

// Helper to call attachInterface<OperationMoveModel> for all Ts
// (types of operations).
template <typename... Ts>
void attachInterfaces(mlir::MLIRContext *ctx) {
  (Ts::template attachInterface<OperationMoveModel<Ts>>(*ctx), ...);
}
} // anonymous namespace

static fir::StoredSource valueOf(mlir::OpOperand &operand) {
  return {fir::StoredSourceKind::Operand, &operand, {}};
}

static fir::StoredSource contentsOf(mlir::OpOperand &operand) {
  return {fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
          &operand,
          {}};
}

// The data of the variable at operand, which is one dereference of an address
// or of a descriptor. The data of a descriptor in memory is two dereferences
// of its address.
static fir::StoredSource dataOf(mlir::OpOperand &operand) {
  if (fir::isBoxAddress(operand.get().getType()))
    return {};
  return contentsOf(operand);
}

static llvm::MutableArrayRef<mlir::OpOperand>
operandsOf(mlir::OperandRange range) {
  return {range.getBase(), range.size()};
}

// The copy of the variable at operand, which no operand names, may receive the
// data of the variable or another value, e.g. an initial value.
static void storeCopyIn(mlir::OpOperand &var,
                        llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  stored.push_back({dataOf(var), {fir::StoreLocation{}}});
  stored.push_back({{}, {fir::StoreLocation{}}});
}

// As storeCopyIn, and the variable may receive the data of the copy.
static void storeCopyInOut(mlir::OpOperand &var,
                           llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  storeCopyIn(var, stored);
  stored.push_back({{}, {fir::StoreLocation{&var}}});
}

// The omp.map.info operations in the body of an omp.iterator describe the
// mappings of variables that only the iterator names.
static void
storeIteratedMappings(mlir::MutableOperandRange iterators,
                      llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  for (mlir::OpOperand &iterator : iterators) {
    stored.push_back({{}, {fir::StoreLocation{}}});
    stored.push_back({{}, {fir::StoreLocation{&iterator}}});
  }
}

// With a nowait clause, the task that the operation makes may access a mapped
// variable after the operation, through the address that the runtime keeps.
static void
storeDeferredMappings(llvm::ArrayRef<mlir::MutableOperandRange> mappings,
                      llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  for (mlir::MutableOperandRange range : mappings)
    for (mlir::OpOperand &mapping : range)
      stored.push_back({valueOf(mapping), {fir::StoreLocation{}}});
}

// A construct makes copies of the variables in its clauses: the private copy
// in a private or linear clause, the accumulators in a reduction clause, and
// the device copy in a map, has_device_addr or is_device_ptr clause, which an
// omp.map.info operation describes. The variable in a linear clause receives
// the last value of its copy, the variable in a reduction clause receives the
// value that the combiner computes from its data and the data of the
// accumulators, and a mapped variable may receive the data of its device copy.
// Without a nowait clause, the runtime keeps the address of a mapped variable
// only to find the device copy, and the device copy of a pointer receives the
// device address of its target, so a mapping stores no address. A
// use_device_ptr clause gives the region a new pointer to the device copy of
// the target. The operations in the region do the other stores.
static void
getClauseStoredValues(mlir::Operation *op,
                      llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  if (auto clauses = mlir::dyn_cast<mlir::omp::BlockArgOpenMPOpInterface>(op)) {
    for (mlir::OpOperand &var : operandsOf(clauses.getPrivateVars()))
      storeCopyIn(var, stored);
    for (mlir::OpOperand &var : operandsOf(clauses.getLinearVars()))
      storeCopyInOut(var, stored);
    for (mlir::OperandRange vars :
         {clauses.getReductionVars(), clauses.getInReductionVars(),
          clauses.getTaskReductionVars()}) {
      for (mlir::OpOperand &var : operandsOf(vars)) {
        storeCopyInOut(var, stored);
        stored.push_back({dataOf(var), {fir::StoreLocation{&var}}});
      }
    }
    for (mlir::OpOperand &var : operandsOf(clauses.getHasDeviceAddrVars()))
      storeCopyInOut(var, stored);
    if (!clauses.getUseDevicePtrVars().empty())
      stored.push_back({{}, {fir::StoreLocation{}}});
  }
  if (auto mapping = mlir::dyn_cast<mlir::omp::MapClauseOwningOpInterface>(op))
    for (mlir::OpOperand &var : mapping.getMapVarsMutable())
      storeCopyInOut(var, stored);
}

static void
getOmpStoredValues(mlir::Operation *op,
                   llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  getClauseStoredValues(op, stored);
  llvm::TypeSwitch<mlir::Operation *>(op)
      .Case<mlir::omp::SimdOp, mlir::omp::WsloopOp>([&](auto loop) {
        // The copy of the variable in a linear clause receives values computed
        // from the step.
        for (mlir::OpOperand &step : loop.getLinearStepVarsMutable())
          stored.push_back({valueOf(step), {fir::StoreLocation{}}});
      })
      .Case([&](mlir::omp::SingleOp single) {
        // The variable in a copyprivate clause receives the data of the
        // variable of the thread that executed the region.
        for (mlir::OpOperand &var : single.getCopyprivateVarsMutable())
          stored.push_back({{}, {fir::StoreLocation{&var}}});
      })
      .Case([&](mlir::omp::TaskOp task) {
        // The variable in a detach clause receives a new event handle.
        for (mlir::OpOperand &event : task.getEventHandleMutable())
          stored.push_back({{}, {fir::StoreLocation{&event}}});
      })
      .Case([&](mlir::omp::TargetOp target) {
        for (mlir::OpOperand &var : target.getIsDevicePtrVarsMutable())
          storeCopyInOut(var, stored);
        storeIteratedMappings(target.getMapIteratedMutable(), stored);
        if (target.getNowait())
          storeDeferredMappings({target.getMapVarsMutable(),
                                 target.getHasDeviceAddrVarsMutable(),
                                 target.getIsDevicePtrVarsMutable(),
                                 target.getMapIteratedMutable()},
                                stored);
      })
      .Case([&](mlir::omp::TargetDataOp data) {
        storeIteratedMappings(data.getMapIteratedMutable(), stored);
      })
      .Case<mlir::omp::TargetEnterDataOp, mlir::omp::TargetExitDataOp,
            mlir::omp::TargetUpdateOp>([&](auto data) {
        storeIteratedMappings(data.getMapIteratedMutable(), stored);
        if (data.getNowait())
          storeDeferredMappings(
              {data.getMapVarsMutable(), data.getMapIteratedMutable()}, stored);
      })
      .Case([&](mlir::omp::ThreadprivateOp threadprivate) {
        // The copy of the executing thread, which no operand names, may
        // receive the data of the variable.
        stored.push_back({dataOf(threadprivate.getSymAddrMutable()),
                          {fir::StoreLocation{}}});
      })
      .Case([&](mlir::omp::AtomicReadOp read) {
        stored.push_back({contentsOf(read.getXMutable()),
                          {fir::StoreLocation{&read.getVMutable()}}});
      })
      .Case([&](mlir::omp::AtomicWriteOp write) {
        stored.push_back({valueOf(write.getExprMutable()),
                          {fir::StoreLocation{&write.getXMutable()}}});
      })
      .Case<mlir::omp::AtomicCompareOp, mlir::omp::AtomicUpdateOp>(
          [&](auto update) {
            // The region computes the new value from the old one.
            stored.push_back({{}, {fir::StoreLocation{&update.getXMutable()}}});
          });
}

namespace {
/// External model of FortranObjectStoreOpInterface for the OpenMP operations
/// that may use the address of a variable. omp.map.info, omp.flush and
/// omp.taskwait store nothing.
template <typename Op>
struct StoreModel
    : public fir::FortranObjectStoreOpInterface::ExternalModel<StoreModel<Op>,
                                                               Op> {
  void getStoredValues(mlir::Operation *op,
                       llvm::SmallVectorImpl<fir::StoredValue> &stored) const {
    getOmpStoredValues(op, stored);
  }
};

template <typename... Ts>
void attachStoreModels(mlir::MLIRContext *ctx) {
  (Ts::template attachInterface<StoreModel<Ts>>(*ctx), ...);
}
} // anonymous namespace

void fir::omp::registerOpInterfacesExtensions(mlir::DialectRegistry &registry) {
  registry.addExtension(
      +[](mlir::MLIRContext *ctx, mlir::omp::OpenMPDialect *dialect) {
        attachInterfaces<OMP_LOOP_WRAPPER_OPS>(ctx);
        attachInterfaces<OMP_OUTLINEABLE_OPS>(ctx);
        attachStoreModels<
            mlir::omp::AtomicCompareOp, mlir::omp::AtomicReadOp,
            mlir::omp::AtomicUpdateOp, mlir::omp::AtomicWriteOp,
            mlir::omp::DistributeOp, mlir::omp::FlushOp, mlir::omp::LoopOp,
            mlir::omp::MapInfoOp, mlir::omp::ParallelOp, mlir::omp::ScopeOp,
            mlir::omp::SectionsOp, mlir::omp::SimdOp, mlir::omp::SingleOp,
            mlir::omp::TargetDataOp, mlir::omp::TargetEnterDataOp,
            mlir::omp::TargetExitDataOp, mlir::omp::TargetOp,
            mlir::omp::TargetUpdateOp, mlir::omp::TaskgroupOp,
            mlir::omp::TaskloopContextOp, mlir::omp::TaskOp,
            mlir::omp::TaskwaitOp, mlir::omp::TeamsOp,
            mlir::omp::ThreadprivateOp, mlir::omp::WsloopOp>(ctx);
      });
}
