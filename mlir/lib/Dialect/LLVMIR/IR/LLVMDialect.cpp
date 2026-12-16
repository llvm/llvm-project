//===- LLVMDialect.cpp - LLVM IR dialect registration ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the LLVM IR dialect in MLIR and registers it. The ops are
// defined by the source file of their op partition, e.g. LLVMArithOps.cpp.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"

#include "LLVMDialectBytecode.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlowDialectInterface.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMInterfaces.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/InliningUtils.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/Error.h"

using namespace mlir;
using namespace mlir::LLVM;

#include "mlir/Dialect/LLVMIR/LLVMOpsDialect.cpp.inc"

//===----------------------------------------------------------------------===//
// LLVMDialect initialization, type parsing, and registration.
//===----------------------------------------------------------------------===//

namespace {
struct LLVMSCFToControlFlowInterface : SCFToControlFlowDialectInterface {
  using SCFToControlFlowDialectInterface::SCFToControlFlowDialectInterface;

  bool shouldPropagateLoopAttribute(NamedAttribute attr) const override {
    return isa<LoopAnnotationAttr>(attr.getValue());
  }
};

struct LLVMDataLayoutInterface : DataLayoutDialectInterface {
  using DataLayoutDialectInterface::DataLayoutDialectInterface;

  LogicalResult verifyEntry(DataLayoutEntryInterface entry,
                            Location loc) const override {
    StringRef key = cast<StringAttr>(entry.getKey()).getValue();
    if (key == LLVMDialect::kVectorElementAlignment) {
      if (isa<UnitAttr>(entry.getValue()))
        return success();
      return emitError(loc) << entry << " requires a unit attribute";
    }
    if (key.consume_front(LLVMDialect::kPointerPropertiesPrefix)) {
      unsigned addressSpace;
      auto properties = dyn_cast<DictionaryAttr>(entry.getValue());
      if (!properties || key.getAsInteger(10, addressSpace) ||
          !llvm::isUInt<24>(addressSpace))
        return emitError(loc) << "invalid pointer properties entry " << entry;
      for (NamedAttribute property : properties) {
        StringRef name = property.getName().getValue();
        if (name == "name") {
          auto value = dyn_cast<StringAttr>(property.getValue());
          if (value && !value.getValue().empty() &&
              value.getValue().find_first_of(":-") == StringRef::npos)
            continue;
        } else if (name == "all_ones_null" ||
                   (addressSpace != 0 &&
                    (name == "external_state" || name == "unstable"))) {
          if (isa<UnitAttr>(property.getValue()))
            continue;
        }
        return emitError(loc) << "invalid pointer property " << name;
      }
      return success();
    }
    if (key.consume_front(LLVMDialect::kVectorAlignmentPrefix) ||
        key.consume_front(LLVMDialect::kFloatAlignmentPrefix)) {
      unsigned width = 0;
      auto alignments = dyn_cast<DenseI64ArrayAttr>(entry.getValue());
      if (!key.getAsInteger(10, width) && width != 0 &&
          llvm::isUInt<24>(width) && alignments && alignments.size() == 2) {
        auto [abi, preferred] = std::pair(alignments[0], alignments[1]);
        auto validAlignment = [](int64_t bits) {
          return bits >= 8 && llvm::isUInt<16>(bits) &&
                 llvm::isPowerOf2_64(bits);
        };
        if (validAlignment(abi) && validAlignment(preferred) &&
            abi <= preferred)
          return success();
      }
      return emitError(loc) << "invalid data layout alignment entry " << entry;
    }
    return emitError(loc) << "unknown LLVM data layout entry " << entry;
  }
};
} // namespace

void LLVMDialect::initialize() {
  addInterfaces<LLVMSCFToControlFlowInterface, LLVMDataLayoutInterface>();

  // clang-format off
  addTypes<LLVMVoidType,
           LLVMLabelType,
           LLVMMetadataType>();
  // clang-format on

  // Support unknown operations because not all LLVM operations are registered.
  allowUnknownOperations();
  declarePromisedInterface<DialectInlinerInterface, LLVMDialect>();
  detail::addBytecodeInterface(this);
}

LogicalResult LLVMDialect::verifyDataLayoutString(
    StringRef descr, llvm::function_ref<void(const Twine &)> reportError) {
  llvm::Expected<llvm::DataLayout> maybeDataLayout =
      llvm::DataLayout::parse(descr);
  if (maybeDataLayout)
    return success();

  std::string message;
  llvm::raw_string_ostream messageStream(message);
  llvm::logAllUnhandledErrors(maybeDataLayout.takeError(), messageStream);
  reportError("invalid data layout descriptor: " + message);
  return failure();
}

/// Verify LLVM dialect attributes.
LogicalResult LLVMDialect::verifyOperationAttribute(Operation *op,
                                                    NamedAttribute attr) {
  // If the data layout attribute is present, it must use the LLVM data layout
  // syntax. Try parsing it and report errors in case of failure. Users of this
  // attribute may assume it is well-formed and can pass it to the (asserting)
  // llvm::DataLayout constructor.
  if (attr.getName() != LLVM::LLVMDialect::getDataLayoutAttrName())
    return success();
  if (auto stringAttr = llvm::dyn_cast<StringAttr>(attr.getValue()))
    return verifyDataLayoutString(
        stringAttr.getValue(),
        [op](const Twine &message) { op->emitOpError() << message.str(); });

  return op->emitOpError() << "expected '"
                           << LLVM::LLVMDialect::getDataLayoutAttrName()
                           << "' to be a string attributes";
}

LogicalResult LLVMDialect::verifyParameterAttribute(Operation *op,
                                                    Type paramType,
                                                    NamedAttribute paramAttr) {
  // LLVM attribute may be attached to a result of operation that has not been
  // converted to LLVM dialect yet, so the result may have a type with unknown
  // representation in LLVM dialect type space. In this case we cannot verify
  // whether the attribute may be
  bool verifyValueType = isCompatibleType(paramType);
  StringAttr name = paramAttr.getName();

  auto checkUnitAttrType = [&]() -> LogicalResult {
    if (!llvm::isa<UnitAttr>(paramAttr.getValue()))
      return op->emitError() << name << " should be a unit attribute";
    return success();
  };
  auto checkTypeAttrType = [&]() -> LogicalResult {
    if (!llvm::isa<TypeAttr>(paramAttr.getValue()))
      return op->emitError() << name << " should be a type attribute";
    return success();
  };
  auto checkIntegerAttrType = [&]() -> LogicalResult {
    if (!llvm::isa<IntegerAttr>(paramAttr.getValue()))
      return op->emitError() << name << " should be an integer attribute";
    return success();
  };
  auto checkPointerType = [&]() -> LogicalResult {
    if (!llvm::isa<LLVMPointerType>(paramType))
      return op->emitError()
             << name << " attribute attached to non-pointer LLVM type";
    return success();
  };
  auto checkIntegerType = [&]() -> LogicalResult {
    if (!llvm::isa<IntegerType>(paramType))
      return op->emitError()
             << name << " attribute attached to non-integer LLVM type";
    return success();
  };
  auto checkPointerTypeMatches = [&]() -> LogicalResult {
    if (failed(checkPointerType()))
      return failure();

    return success();
  };

  // Check a unit attribute that is attached to a pointer value.
  if (name == LLVMDialect::getNoAliasAttrName() ||
      name == LLVMDialect::getReadonlyAttrName() ||
      name == LLVMDialect::getReadnoneAttrName() ||
      name == LLVMDialect::getWriteOnlyAttrName() ||
      name == LLVMDialect::getNestAttrName() ||
      name == LLVMDialect::getNoFreeAttrName() ||
      name == LLVMDialect::getNoFreeObjAttrName() ||
      name == LLVMDialect::getNonNullAttrName()) {
    if (failed(checkUnitAttrType()))
      return failure();
    if (verifyValueType && failed(checkPointerType()))
      return failure();
    return success();
  }

  // verifyCaptureAttrs checks the argument dictionary.
  if (name == LLVMDialect::getCapturesAttrName() ||
      name == LLVM::detail::kNoCaptureAttrName)
    return verifyValueType ? checkPointerType() : success();

  // Check a type attribute that is attached to a pointer value.
  if (name == LLVMDialect::getStructRetAttrName() ||
      name == LLVMDialect::getByValAttrName() ||
      name == LLVMDialect::getByRefAttrName() ||
      name == LLVMDialect::getElementTypeAttrName() ||
      name == LLVMDialect::getInAllocaAttrName() ||
      name == LLVMDialect::getPreallocatedAttrName()) {
    if (failed(checkTypeAttrType()))
      return failure();
    if (verifyValueType && failed(checkPointerTypeMatches()))
      return failure();
    return success();
  }

  // Check a unit attribute that is attached to an integer value.
  if (name == LLVMDialect::getSExtAttrName() ||
      name == LLVMDialect::getZExtAttrName() ||
      name == LLVMDialect::getNoExtAttrName()) {
    if (failed(checkUnitAttrType()))
      return failure();
    if (verifyValueType && failed(checkIntegerType()))
      return failure();
    return success();
  }

  // Check an integer attribute that is attached to a pointer value.
  if (name == LLVMDialect::getAlignAttrName() ||
      name == LLVMDialect::getDereferenceableAttrName() ||
      name == LLVMDialect::getDereferenceableOrNullAttrName()) {
    if (failed(checkIntegerAttrType()))
      return failure();
    if (verifyValueType && failed(checkPointerType()))
      return failure();
    return success();
  }

  // Check an integer attribute that is attached to a pointer value.
  if (name == LLVMDialect::getStackAlignmentAttrName()) {
    if (failed(checkIntegerAttrType()))
      return failure();
    return success();
  }

  // Check a unit attribute that can be attached to arbitrary types.
  if (name == LLVMDialect::getNoUndefAttrName() ||
      name == LLVMDialect::getInRegAttrName() ||
      name == LLVMDialect::getReturnedAttrName())
    return checkUnitAttrType();

  return success();
}

static LogicalResult verifyCaptureAttrs(Operation *op, DictionaryAttr attrs,
                                        TypeRange resultTypes) {
  Attribute attr = attrs.get(LLVMDialect::getCapturesAttrName());
  if (Attribute legacy = attrs.get(LLVM::detail::kNoCaptureAttrName)) {
    if (attr)
      return op->emitOpError("llvm.captures and llvm.nocapture cannot be used "
                             "on the same argument");
    if (!llvm::isa<UnitAttr>(legacy))
      return op->emitError("\"llvm.nocapture\" should be a unit attribute");
  }
  if (!attr)
    return success();
  auto captures = llvm::dyn_cast<CapturesAttr>(attr);
  if (!captures)
    return op->emitError("\"llvm.captures\" should be a captures attribute");

  // LLVM IR requires a pointer result only if 'ret' allows capturing a
  // component that 'other' does not. For example, 'address' includes
  // 'address_is_null', so captures(address, ret: address_is_null) is valid
  // even for a void function.
  llvm::CaptureComponents returnOnly = captures.getRet() & ~captures.getOther();
  if (returnOnly == llvm::CaptureComponents::None)
    return success();

  // Defer the check if the result types still need conversion to LLVM.
  if (resultTypes.empty() || (resultTypes.size() == 1 &&
                              LLVMDialect::isCompatibleType(resultTypes[0]) &&
                              !llvm::isa<LLVMPointerType>(resultTypes[0])))
    return op->emitOpError(
        "return-only capture components require a pointer result");
  return success();
}

LogicalResult mlir::LLVM::detail::verifyCallCaptureAttrs(Operation *op,
                                                         ArrayAttr argAttrs) {
  if (argAttrs)
    for (auto attrs : argAttrs.getAsRange<DictionaryAttr>())
      if (failed(verifyCaptureAttrs(op, attrs, op->getResultTypes())))
        return failure();
  return success();
}

/// Verify LLVMIR function argument attributes.
LogicalResult LLVMDialect::verifyRegionArgAttribute(Operation *op,
                                                    unsigned regionIdx,
                                                    unsigned argIdx,
                                                    NamedAttribute argAttr) {
  auto funcOp = dyn_cast<FunctionOpInterface>(op);
  if (!funcOp)
    return success();
  if ((argAttr.getName() == getCapturesAttrName() ||
       argAttr.getName() == LLVM::detail::kNoCaptureAttrName) &&
      failed(verifyCaptureAttrs(op, funcOp.getArgAttrDict(argIdx),
                                funcOp.getResultTypes())))
    return failure();
  Type argType = funcOp.getArgumentTypes()[argIdx];

  return verifyParameterAttribute(op, argType, argAttr);
}

LogicalResult LLVMDialect::verifyRegionResultAttribute(Operation *op,
                                                       unsigned regionIdx,
                                                       unsigned resIdx,
                                                       NamedAttribute resAttr) {
  auto funcOp = dyn_cast<FunctionOpInterface>(op);
  if (!funcOp)
    return success();
  Type resType = funcOp.getResultTypes()[resIdx];

  // Check to see if this function has a void return with a result attribute
  // to it. It isn't clear what semantics we would assign to that.
  if (llvm::isa<LLVMVoidType>(resType))
    return op->emitError() << "cannot attach result attributes to functions "
                              "with a void return";

  // Check to see if this attribute is allowed as a result attribute. Only
  // explicitly forbidden LLVM attributes will cause an error.
  auto name = resAttr.getName();
  if (name == LLVMDialect::getAllocAlignAttrName() ||
      name == LLVMDialect::getAllocatedPointerAttrName() ||
      name == LLVMDialect::getByValAttrName() ||
      name == LLVMDialect::getByRefAttrName() ||
      name == LLVMDialect::getCapturesAttrName() ||
      name == LLVMDialect::getInAllocaAttrName() ||
      name == LLVMDialect::getNestAttrName() ||
      name == LLVM::detail::kNoCaptureAttrName ||
      name == LLVMDialect::getNoFreeAttrName() ||
      name == LLVMDialect::getPreallocatedAttrName() ||
      name == LLVMDialect::getReadnoneAttrName() ||
      name == LLVMDialect::getReadonlyAttrName() ||
      name == LLVMDialect::getReturnedAttrName() ||
      name == LLVMDialect::getStackAlignmentAttrName() ||
      name == LLVMDialect::getStructRetAttrName() ||
      name == LLVMDialect::getWriteOnlyAttrName())
    return op->emitError() << name << " is not a valid result attribute";
  return verifyParameterAttribute(op, resType, resAttr);
}

Operation *LLVMDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                            Type type, Location loc) {
  // If this was folded from an operation other than llvm.mlir.constant, it
  // should be materialized as such. Note that an llvm.mlir.zero may fold into
  // a builtin zero attribute and thus will materialize as a llvm.mlir.constant.
  if (auto symbol = dyn_cast<FlatSymbolRefAttr>(value))
    if (isa<LLVM::LLVMPointerType>(type))
      return LLVM::AddressOfOp::create(builder, loc, type, symbol);
  if (isa<LLVM::UndefAttr>(value))
    return LLVM::UndefOp::create(builder, loc, type);
  if (isa<LLVM::PoisonAttr>(value))
    return LLVM::PoisonOp::create(builder, loc, type);
  if (isa<LLVM::ZeroAttr>(value))
    return LLVM::ZeroOp::create(builder, loc, type);
  if (isa<LLVM::MDStringAttr, LLVM::MDConstantAttr, LLVM::MDGlobalValueAttr,
          LLVM::MDNodeAttr>(value))
    if (isa<LLVM::LLVMMetadataType>(type))
      return LLVM::MetadataAsValueOp::create(builder, loc, type, value);
  // Otherwise try materializing it as a regular llvm.mlir.constant op.
  return LLVM::ConstantOp::materialize(builder, value, type, loc);
}
