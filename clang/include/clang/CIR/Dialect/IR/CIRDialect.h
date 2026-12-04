//===- CIRDialect.h - CIR dialect -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the CIR dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRDIALECT_H
#define CLANG_CIR_DIALECT_IR_CIRDIALECT_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIROpsDialect.h.inc"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/Interfaces/CIRLoopOpInterface.h"
#include "clang/CIR/Interfaces/CIROpInterfaces.h"
#include "clang/CIR/MissingFeatures.h"

#include "llvm/TargetParser/Triple.h"

#include <optional>

using BuilderCallbackRef =
    llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>;
using BuilderOpStateCallbackRef = llvm::function_ref<void(
    mlir::OpBuilder &, mlir::Location, mlir::OperationState &)>;

namespace cir {
void buildTerminatedBody(mlir::OpBuilder &builder, mlir::Location loc);

/// Calls `callback` with the function and label of each block address `op`
/// holds: a `cir.block_address`, or the `#cir.block_addr_info` and
/// `#cir.block_addr_diff` (both labels) in a `cir.global` or `cir.const`.
void walkBlockAddressLabels(
    mlir::Operation *op,
    llvm::function_ref<void(mlir::StringAttr func, cir::LabelAttr label)>
        callback);

/// The process floating-point environment, including its rounding mode and
/// exception state.
struct FloatingPointEnvironmentResource
    : public mlir::SideEffects::Resource::Base<
          FloatingPointEnvironmentResource> {
  mlir::StringRef getName() const final { return "FloatingPointEnvironment"; }
  bool isAddressable() const final { return false; }
};

template <typename ConcreteType>
class FenvOpTrait : public mlir::OpTrait::TraitBase<ConcreteType, FenvOpTrait> {
public:
  mlir::Speculation::Speculatability getSpeculatability() {
    // An unconstrained operation, and one that can ignore exceptions, cannot
    // trap, and nothing may rely on the exception flags it raises, so
    // speculation is safe.
    cir::FenvAttr fenv = getFenvOp().getFenvAttr();
    if (!fenv || fenv.canIgnoreExceptions())
      return mlir::Speculation::Speculatable;

    return mlir::Speculation::NotSpeculatable;
  }

  void getEffects(
      llvm::SmallVectorImpl<mlir::MemoryEffects::EffectInstance> &effects) {
    if (!getFenvOp().getFenvAttr())
      return;
    // A constrained operation is modelled as reading the floating-point
    // control state and writing the status flags. The write keeps it ordered
    // against environment changes even when its exceptions can be ignored.
    effects.emplace_back(mlir::MemoryEffects::Read::get(),
                         FloatingPointEnvironmentResource::get());
    effects.emplace_back(mlir::MemoryEffects::Write::get(),
                         FloatingPointEnvironmentResource::get());
  }

private:
  ConcreteType getFenvOp() {
    return mlir::cast<ConcreteType>(this->getOperation());
  }
};

/// The properties of \p Op with every ODS-declared default applied.  The
/// aggregate op builders that take a `Properties` struct do not apply those
/// defaults themselves, so callers of those builders have to do it here.
template <typename Op>
typename Op::Properties getDefaultProperties(mlir::MLIRContext *context) {
  typename Op::Properties properties{};
  Op::populateDefaultProperties(
      mlir::OperationName(Op::getOperationName(), context), properties);
  return properties;
}

/// Look up the RecordLayoutAttr for a named record in the module's
/// cir.record_layouts dictionary.  Asserts if the entry is missing.
RecordLayoutAttr getRecordLayout(mlir::ModuleOp mod, mlir::StringAttr name);

/// Same lookup as getRecordLayout, but returns a null attribute instead of
/// asserting when the record has no layout entry.
RecordLayoutAttr tryGetRecordLayout(mlir::ModuleOp mod, mlir::StringAttr name);

/// Attempts to construct an llvm::Triple from a module's cir.triple attribute.
std::optional<llvm::Triple> getTripleFromModule(mlir::ModuleOp mod);

//===----------------------------------------------------------------------===//
// Offload container helpers
//===----------------------------------------------------------------------===//

/// Whether `module` is an offload container, i.e. carries the
/// `cir.offload.container` unit attribute.
bool isOffloadContainer(mlir::ModuleOp module);

/// Whether `module` is an offload container in linked form: host symbols are
/// direct children and launches are `cir.offload.launch` ops.
bool isLinkedOffloadContainer(mlir::ModuleOp module);

/// The host module held by the offload container `container`, that is the
/// first nested module. Asserts that `container` carries the
/// `cir.offload.container` unit attribute.
mlir::ModuleOp getOffloadContainerHostModule(mlir::ModuleOp container);

/// The device modules held by the offload container `container`, that is every
/// nested module after the host. Asserts that `container` carries the
/// `cir.offload.container` unit attribute.
llvm::SmallVector<mlir::ModuleOp>
getOffloadContainerDeviceModules(mlir::ModuleOp container);

/// The runtime module of the linked container `container`: the host module
/// with only the launch and allocation machinery left in it. Null if none.
mlir::ModuleOp getOffloadRuntimeModule(mlir::ModuleOp container);

/// Whether `op` is the runtime module of a linked container.
bool isOffloadRuntimeModule(mlir::Operation *op);
} // namespace cir

// TableGen'erated files for MLIR dialects require that a macro be defined when
// they are included.  GET_OP_CLASSES tells the file to define the classes for
// the operations of that dialect.
#define GET_OP_CLASSES
#include "clang/CIR/Dialect/IR/CIROps.h.inc"

namespace cir {
/// The alloca that defines \p addr, looking through casts that preserve the
/// underlying storage.  Null when the chain does not end at an alloca.
///
/// Use the result only to inspect the allocation, such as its alignment or
/// its allocated type.  Addressing has to keep using \p addr, whose type and
/// address space may differ from the alloca's own result.
AllocaOp getUnderlyingAlloca(mlir::Value addr);

/// Whether the C++ vtables of \p module use the relative layout.
bool usesRelativeVTables(mlir::ModuleOp mod);

/// The size in bytes of an entry of a C++ vtable in the module that
/// \p dataLayout is the data layout of.
uint64_t getVTableEntrySize(mlir::MLIRContext *ctx,
                            const mlir::DataLayout &dataLayout);

/// Add the unit attribute \p kind to \p op.
void setUnitAttr(mlir::Operation *op, UnitAttrKind kind);

/// Add the unit attribute \p kind to \p attrs.
void setUnitAttr(mlir::NamedAttrList &attrs, mlir::MLIRContext *ctx,
                 UnitAttrKind kind);

/// Return true if \p op has the unit attribute \p kind.
bool hasUnitAttr(mlir::Operation *op, UnitAttrKind kind);

/// Remove the unit attribute \p kind from \p op, if present.
void removeUnitAttr(mlir::Operation *op, UnitAttrKind kind);

/// Remove the unit attribute \p kind from \p attrs, if present.
void removeUnitAttr(mlir::NamedAttrList &attrs, UnitAttrKind kind);
} // namespace cir

#endif // CLANG_CIR_DIALECT_IR_CIRDIALECT_H
