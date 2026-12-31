//===- OpenACCUtils.h - OpenACC Utilities -----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCUTILS_H_
#define MLIR_DIALECT_OPENACC_OPENACCUTILS_H_

#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Remarks.h"
#include "mlir/IR/ValueRange.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include <optional>
#include <string>

namespace mlir {
class DominanceInfo;
class PostDominanceInfo;
namespace acc {
/// Unfuses fused locations, returning the last sub-location.
Location unfuseLoc(Location loc);

/// Returns file:line:column location information when available. Fused
/// locations are unfused and, for a call site, the callee is preferred over the
/// caller. Returns std::nullopt when there is none, unless
/// \p errorOnInvalidLocation is set, in which case it is a fatal error.
std::optional<FileLineColLoc> getFileLineColLoc(Location loc,
                                                bool errorOnInvalidLocation);

/// Used to obtain the enclosing compute construct operation that contains
/// the provided `region`. Returns nullptr if no compute construct operation
/// is found. The returned operation is one of types defined by
/// `ACC_COMPUTE_CONSTRUCT_OPS`.
mlir::Operation *getEnclosingComputeOp(mlir::Region &region);

/// If `v` is not a block argument of an `acc.compute_region` body, returns
/// nullptr. Otherwise maps the block argument to its operand and returns it.
mlir::Value getACCOperandForBlockArg(mlir::Value v);

/// If `operand` is a `launch` or `ins` operand of an `acc.compute_region`,
/// returns the body block argument it is threaded to; otherwise nullptr.
/// Unlike `ComputeRegionOp::getBlockArg`, duplicate operands are distinguished.
mlir::BlockArgument getACCBlockArgForOperand(mlir::OpOperand &operand);

/// If `v` is not a block argument of an `acc.compute_region` body, returns
/// nullptr. Otherwise maps the block argument to its operand and returns the
/// defining operation if it is one of `ACC_DATA_ENTRY_OPS`.
mlir::Operation *getACCDataClauseOpForBlockArg(mlir::Value v);

/// Returns true if this value is only used by `acc.private` operations in the
/// `region`.
bool isOnlyUsedByPrivateClauses(mlir::Value val, mlir::Region &region);

/// Returns true if this value is only used by `acc.reduction` operations in
/// the `region`.
bool isOnlyUsedByReductionClauses(mlir::Value val, mlir::Region &region);

/// Looks for an OpenACC default attribute on the current operation `op` or in
/// a parent operation which encloses `op`. This is useful because OpenACC
/// specification notes that a visible default clause is the nearest default
/// clause appearing on the compute construct or a lexically containing data
/// construct.
std::optional<ClauseDefaultValue> getDefaultAttr(mlir::Operation *op);

/// Get the type category of an OpenACC variable.
mlir::acc::VariableTypeCategory getTypeCategory(mlir::Value var);

/// Attempts to extract the variable name from a value by walking through
/// view-like operations until an `acc.var_name` attribute, the name of a data
/// clause operation, or the symbol a global is addressed through is found.
/// Returns empty string if no name is found.
std::string getVariableName(mlir::Value v);

/// Returns a placeholder string for use as an acc.var_name attribute value when
/// the actual variable name is not yet known at the point of IR construction.
/// The placeholder is meant to be replaced with the real name at a later
/// lowering stage.
/// For example, recipe init regions may attach this to ops at recipe-generation
/// time, and ACCRecipeMaterialization will subsequently replace the placeholder
/// with the actual variable name on all marked ops after inlining the recipe
/// into the compute construct.
llvm::StringLiteral getVarNamePlaceholder();

/// Get the recipe name for a given recipe kind and type.
/// Returns an empty string if not possible to generate a recipe name.
std::string getRecipeName(mlir::acc::RecipeKind kind, mlir::Type type);

/// Returns the firstprivate recipe named \p recipeName in \p module. When none
/// exists, creates one at the start of \p module and populates it from \p var.
/// \p varName names the allocation in the init region. \p bounds are the
/// subscripts of an array section. Returns nullopt when \p var cannot be
/// privatized.
std::optional<mlir::acc::FirstprivateRecipeOp>
getOrCreateFirstprivateRecipe(mlir::OpBuilder &builder, mlir::Location loc,
                              mlir::ModuleOp module, llvm::StringRef recipeName,
                              mlir::Value var, llvm::StringRef varName = "",
                              mlir::ValueRange bounds = {});

// Get the base entity from partial entity access. This is used for getting
// the base `struct` from an operation that only accesses a field or the
// base `array` from an operation that only accesses a subarray.
mlir::Value getBaseEntity(mlir::Value val);

/// Look up \p symbol in the `gpu.module`s of the module enclosing \p user.
/// A `gpu.module` is its own symbol table, so `lookupNearestSymbolFrom` from
/// a user outside of it does not find definitions placed inside.
mlir::Operation *lookupSymbolInGPUModules(mlir::Operation *user,
                                          mlir::SymbolRefAttr symbol);

/// Check if a symbol use is valid for use in an OpenACC region.
/// This includes looking for various attributes such as `acc.routine_info`
/// and `acc.declare` attributes.
/// \param user The operation using the symbol
/// \param symbol The symbol reference being used
/// \param definingOpPtr Optional output parameter to receive the defining op
/// \return true if the symbol use is valid, false otherwise
bool isValidSymbolUse(mlir::Operation *user, mlir::SymbolRefAttr symbol,
                      mlir::Operation **definingOpPtr = nullptr);

/// Check if a value represents device data.
/// This checks if the value represents device data via the
/// MappableType, PointerLikeType, and GlobalVariableOpInterface interfaces,
/// and whether the defining operation carries `acc.declare` with the deviceptr
/// clause.
/// \param val The value to check
/// \param symbolTables Optional cache of symbol tables used to resolve global
///        symbols. Callers that query many values should pass one: without it
///        every lookup scans the whole module.
/// \return true if the value is device data, false otherwise
bool isDeviceAccessibleValue(
    mlir::Value val, mlir::SymbolTableCollection *symbolTables = nullptr);

/// Check if a value is backed by memory that is residing in the current device,
/// and therefore requires no runtime mapping or attach.
///
/// This is stricter than isDeviceAccessibleValue: isDeviceAccessibleValue
/// answers device accessibility (whether the current device can reach the
/// storage, regardless of where it physically resides), whereas this answers
/// device residence (whether the storage physically lives in device memory).
/// Storage that is accessible but physically shared with the host may migrate
/// on demand, so it is not in device memory: it must still be mapped so the
/// runtime can attach rather than be treated as already resident.
/// \param val The value to check
/// \param symbolTables Optional cache of symbol tables used to resolve global
///        symbols (see isDeviceAccessibleValue).
/// \return true if the value is in device memory, false otherwise
bool isInDeviceMemoryValue(mlir::Value val,
                           mlir::SymbolTableCollection *symbolTables = nullptr);

/// Check if a value use is valid in an OpenACC region.
/// This is true if:
/// - The value is produced by an ACC data entry operation
/// - The value is device data
/// - The value is only used by private clauses in the region
/// \param val The value to check
/// \param region The OpenACC region
/// \param symbolTables Optional cache of symbol tables used to resolve global
///        symbols (see isDeviceAccessibleValue).
/// \return true if the value use is valid, false otherwise
bool isValidValueUse(mlir::Value val, mlir::Region &region,
                     mlir::SymbolTableCollection *symbolTables = nullptr);

/// Collects all data clauses that dominate the compute construct.
/// This includes data clauses from:
/// - The compute construct itself
/// - Enclosing data constructs
/// - Applicable declare directives (those that dominate and post-dominate)
/// This is used to determine if a variable is already covered by an existing
/// data clause.
/// \param computeConstructOp The compute construct operation
/// \param domInfo Dominance information
/// \param postDomInfo Post-dominance information
/// \return Vector of data clause values that dominate the compute construct
llvm::SmallVector<mlir::Value>
getDominatingDataClauses(mlir::Operation *computeConstructOp,
                         mlir::DominanceInfo &domInfo,
                         mlir::PostDominanceInfo &postDomInfo);

/// Returns true if `op` is in a branch that does not execute on the target.
/// `deviceTypes` lists the `acc_device_t` values for which `acc.on_device` is
/// true. That branch is the `then` of a constant `acc.on_device` outside the
/// list, or the `else` of one in the list. A non-constant operand is ignored.
/// An empty list returns false.
bool isInOffTargetBranch(mlir::Operation *op,
                         llvm::ArrayRef<int64_t> deviceTypes);

/// Emit an OpenACC remark with lazy message generation.
///
/// The messageFn is only invoked if remarks are enabled, allowing callers
/// to avoid constructing expensive messages when remarks are disabled.
///
/// \param op The operation to emit the remark for.
/// \param messageFn A callable that returns the remark message.
/// \param category Optional category for the remark. Defaults to "openacc".
/// \return An in-flight remark object that can be used to append
///         additional information to the remark.
remark::detail::InFlightRemark
emitRemark(mlir::Operation *op, const std::function<std::string()> &messageFn,
           llvm::StringRef category = "openacc");

/// Emit an OpenACC remark for the given operation with the given message.
///
/// \param op The operation to emit the remark for.
/// \param message The remark message.
/// \param category Optional category for the remark. Defaults to "openacc".
/// \return An in-flight remark object that can be used to append
///         additional information to the remark.
inline remark::detail::InFlightRemark
emitRemark(mlir::Operation *op, const llvm::Twine &message,
           llvm::StringRef category = "openacc") {
  return emitRemark(
      op, std::function<std::string()>([msg = message.str()]() { return msg; }),
      category);
}

/// Follow `arith.index_cast` and `arith.index_castui` to the value being cast.
inline mlir::Value stripIndexCasts(mlir::Value value) {
  while (mlir::isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(
      value.getDefiningOp()))
    value = value.getDefiningOp()->getOperand(0);
  return value;
}

/// Return true when every gang, worker, and vector size on `op` is the
/// constant 1.
template <typename ComputeOpT>
bool isGangWorkerVectorAllOne(ComputeOpT op) {
  auto numGangs = op.getNumGangsValues();
  if (numGangs.empty())
    return false;
  for (mlir::Value gangSize : numGangs) {
    if (!mlir::isConstantIntValue(stripIndexCasts(gangSize), 1))
      return false;
  }
  mlir::Value numWorkers = op.getNumWorkersValue();
  if (!numWorkers)
    return false;
  mlir::Value vectorLength = op.getVectorLengthValue();
  if (!vectorLength)
    return false;
  return mlir::isConstantIntValue(stripIndexCasts(numWorkers), 1) &&
         mlir::isConstantIntValue(stripIndexCasts(vectorLength), 1);
}
} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_OPENACCUTILS_H_
