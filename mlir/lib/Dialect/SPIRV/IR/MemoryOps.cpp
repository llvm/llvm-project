//===- MemoryOps.cpp - MLIR SPIR-V Memory Ops  ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines the memory operations in the SPIR-V dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SPIRV/IR/SPIRVEnums.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"

#include "SPIRVOpUtils.h"
#include "SPIRVParsingUtils.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVTypes.h"
#include "mlir/IR/Diagnostics.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Casting.h"

using namespace mlir::spirv::AttrNames;

namespace mlir::spirv {

/// Parses optional memory access (a.k.a. memory operand) attributes attached to
/// a memory access operand/pointer. Specifically, parses the following syntax:
///     (`[` memory-access `]`)?
/// where:
///     memory-access ::= `"None"` | `"Volatile"` | `"Aligned", `
///         integer-literal | `"NonTemporal"`
template <typename MemoryOpTy>
ParseResult parseMemoryAccessAttributes(OpAsmParser &parser,
                                        OperationState &state) {
  // Parse an optional list of attributes staring with '['
  if (parser.parseOptionalLSquare()) {
    // Nothing to do
    return success();
  }

  spirv::MemoryAccess memoryAccessAttr;
  StringAttr memoryAccessAttrName =
      MemoryOpTy::getMemoryAccessAttrName(state.name);
  if (spirv::parseEnumStrAttr<spirv::MemoryAccessAttr>(
          memoryAccessAttr, parser, state, memoryAccessAttrName))
    return failure();

  if (spirv::bitEnumContainsAll(memoryAccessAttr,
                                spirv::MemoryAccess::Aligned)) {
    // Parse integer attribute for alignment.
    Attribute alignmentAttr;
    StringAttr alignmentAttrName = MemoryOpTy::getAlignmentAttrName(state.name);
    Type i32Type = parser.getBuilder().getIntegerType(32);
    if (parser.parseComma() ||
        parser.parseAttribute(alignmentAttr, i32Type, alignmentAttrName,
                              state.attributes)) {
      return failure();
    }
  }
  return parser.parseRSquare();
}

// TODO Make sure to merge this and the previous function into one template
// parameterized by memory access attribute name and alignment. Doing so now
// results in VS2017 in producing an internal error (at the call site) that's
// not detailed enough to understand what is happening.
template <typename MemoryOpTy>
static ParseResult parseSourceMemoryAccessAttributes(OpAsmParser &parser,
                                                     OperationState &state) {
  // Parse an optional list of attributes staring with '['
  if (parser.parseOptionalLSquare()) {
    // Nothing to do
    return success();
  }

  spirv::MemoryAccess memoryAccessAttr;
  StringRef memoryAccessAttrName =
      MemoryOpTy::getSourceMemoryAccessAttrName(state.name);
  if (spirv::parseEnumStrAttr<spirv::MemoryAccessAttr>(
          memoryAccessAttr, parser, state, memoryAccessAttrName))
    return failure();

  if (spirv::bitEnumContainsAll(memoryAccessAttr,
                                spirv::MemoryAccess::Aligned)) {
    // Parse integer attribute for alignment.
    Attribute alignmentAttr;
    StringAttr alignmentAttrName =
        MemoryOpTy::getSourceAlignmentAttrName(state.name);
    Type i32Type = parser.getBuilder().getIntegerType(32);
    if (parser.parseComma() ||
        parser.parseAttribute(alignmentAttr, i32Type, alignmentAttrName,
                              state.attributes)) {
      return failure();
    }
  }
  return parser.parseRSquare();
}

// TODO Make sure to merge this and the previous function into one template
// parameterized by memory access attribute name and alignment. Doing so now
// results in VS2017 in producing an internal error (at the call site) that's
// not detailed enough to understand what is happening.
template <typename MemoryOpTy>
static void printSourceMemoryAccessAttribute(
    MemoryOpTy memoryOp, OpAsmPrinter &printer,
    SmallVectorImpl<StringRef> &elidedAttrs,
    std::optional<spirv::MemoryAccess> memoryAccessAtrrValue = std::nullopt,
    std::optional<uint32_t> alignmentAttrValue = std::nullopt) {

  // Print optional memory access attribute.
  if (auto memAccess =
          (memoryAccessAtrrValue ? memoryAccessAtrrValue
                                 : memoryOp.getSourceMemoryAccess())) {
    elidedAttrs.push_back(memoryOp.getSourceMemoryAccessAttrName());

    printer << ", [\"" << stringifyMemoryAccess(*memAccess) << "\"";

    if (spirv::bitEnumContainsAll(*memAccess, spirv::MemoryAccess::Aligned)) {
      // Print integer alignment attribute.
      if (auto alignment =
              (alignmentAttrValue ? alignmentAttrValue
                                  : memoryOp.getSourceAlignment())) {
        elidedAttrs.push_back(memoryOp.getSourceAlignmentAttrName());
        printer << ", " << *alignment;
      }
    }
    printer << "]";
  }
  elidedAttrs.push_back(spirv::attributeName<spirv::StorageClass>());
}

template <typename MemoryOpTy>
static void printMemoryAccessAttribute(
    MemoryOpTy memoryOp, OpAsmPrinter &printer,
    SmallVectorImpl<StringRef> &elidedAttrs,
    std::optional<spirv::MemoryAccess> memoryAccessAtrrValue = std::nullopt,
    std::optional<uint32_t> alignmentAttrValue = std::nullopt) {
  // Print optional memory access attribute.
  if (auto memAccess = (memoryAccessAtrrValue ? memoryAccessAtrrValue
                                              : memoryOp.getMemoryAccess())) {
    elidedAttrs.push_back(memoryOp.getMemoryAccessAttrName());

    printer << " [\"" << stringifyMemoryAccess(*memAccess) << "\"";

    if (spirv::bitEnumContainsAll(*memAccess, spirv::MemoryAccess::Aligned)) {
      // Print integer alignment attribute.
      if (auto alignment = (alignmentAttrValue ? alignmentAttrValue
                                               : memoryOp.getAlignment())) {
        elidedAttrs.push_back(memoryOp.getAlignmentAttrName());
        printer << ", " << *alignment;
      }
    }
    printer << "]";
  }
  elidedAttrs.push_back(spirv::attributeName<spirv::StorageClass>());
}

template <typename LoadStoreOpTy>
static LogicalResult verifyLoadStorePtrAndValTypes(LoadStoreOpTy op, Value ptr,
                                                   Value val) {
  // ODS already checks ptr is a pointer. For a typed pointer, just check that
  // the pointee type of the pointer and the type of the value are the same
  //
  // TODO: Check that the value type satisfies restrictions of
  // SPIR-V OpLoad/OpStore operations
  if (auto ptrType = dyn_cast<spirv::PointerType>(ptr.getType())) {
    if (val.getType() != ptrType.getPointeeType())
      return op.emitOpError("mismatch in result type and pointer type");
    return success();
  }
  // Untyped pointers must still not access types like none that no typed
  // pointer can point to.
  if (!isa<spirv::SPIRVType>(val.getType()))
    return op.emitOpError("cannot access a value of type ")
           << val.getType() << " through an untyped pointer";
  return success();
}

namespace {
/// Whether the pointer a memory operands mask applies to is read through,
/// written through, or both.
enum class MemoryAccessKind { Read, Write, ReadWrite };
} // namespace

/// Verifies the memory operands mask `memAccessAttr` of `op` and its companion
/// alignment attribute `alignmentAttr`. `kind` tells how the pointer the mask
/// applies to is accessed.
static LogicalResult
verifyMemoryAccessAttribute(Operation *op,
                            spirv::MemoryAccessAttr memAccessAttr,
                            Attribute alignmentAttr, MemoryAccessKind kind) {
  // ODS checks for attributes values. Just need to verify that if the
  // memory-access attribute is Aligned, then the alignment attribute must be
  // present.
  if (!memAccessAttr) {
    // Alignment attribute shouldn't be present if memory access attribute is
    // not present.
    if (alignmentAttr) {
      return op->emitOpError(
          "invalid alignment specification without aligned memory access "
          "specification");
    }
    return success();
  }

  spirv::MemoryAccess memAccess = memAccessAttr.getValue();

  // MakePointerAvailable applies to writes through the pointer.
  if (kind == MemoryAccessKind::Read &&
      spirv::bitEnumContainsAll(memAccess,
                                spirv::MemoryAccess::MakePointerAvailable)) {
    return op->emitOpError(
        "not compatible with memory operand 'MakePointerAvailable'");
  }

  // MakePointerVisible applies to reads through the pointer.
  if (kind == MemoryAccessKind::Write &&
      spirv::bitEnumContainsAll(memAccess,
                                spirv::MemoryAccess::MakePointerVisible)) {
    return op->emitOpError(
        "not compatible with memory operand 'MakePointerVisible'");
  }

  if (spirv::bitEnumContainsAny(memAccess,
                                spirv::MemoryAccess::MakePointerAvailable |
                                    spirv::MemoryAccess::MakePointerVisible) &&
      !spirv::bitEnumContainsAll(memAccess,
                                 spirv::MemoryAccess::NonPrivatePointer)) {
    return op->emitOpError(
        "memory operand 'MakePointerAvailable' or 'MakePointerVisible' "
        "requires 'NonPrivatePointer' to also be specified");
  }

  if (spirv::bitEnumContainsAll(memAccess, spirv::MemoryAccess::Aligned)) {
    if (!alignmentAttr) {
      return op->emitOpError("missing alignment value");
    }
  } else {
    if (alignmentAttr) {
      return op->emitOpError(
          "invalid alignment specification with non-aligned memory access "
          "specification");
    }
  }
  return success();
}

/// Verifies the default (non-Source) memory operands mask of `memoryOp`.
template <typename MemoryOpTy>
static LogicalResult verifyMemoryAccessAttribute(MemoryOpTy memoryOp,
                                                 MemoryAccessKind kind) {
  return verifyMemoryAccessAttribute(memoryOp.getOperation(),
                                     memoryOp.getMemoryAccessAttr(),
                                     memoryOp.getAlignmentAttr(), kind);
}

//===----------------------------------------------------------------------===//
// spirv.AccessChainOp
//===----------------------------------------------------------------------===//

/// Returns null after emitting an error.
static Type
getIndexedType(Type resultType, ValueRange indices,
               function_ref<InFlightDiagnostic(StringRef)> emitErrorFn) {
  int32_t index = 0;

  for (auto indexSSA : indices) {
    auto cType = dyn_cast<spirv::CompositeType>(resultType);
    if (!cType) {
      emitErrorFn("cannot extract from non-composite type ")
          << resultType << " with index " << index;
      return nullptr;
    }
    index = 0;
    if (isa<spirv::StructType>(resultType)) {
      Operation *op = indexSSA.getDefiningOp();
      if (!op) {
        emitErrorFn("index must be an integer spirv.Constant to access "
                    "element of spirv.struct");
        return nullptr;
      }

      // TODO: this should be relaxed to allow
      // integer literals of other bitwidths.
      if (failed(spirv::extractValueFromConstOp(op, index))) {
        emitErrorFn("index must be an integer spirv.Constant to access "
                    "element of spirv.struct, but provided ")
            << op->getName();
        return nullptr;
      }
      if (index < 0 || static_cast<uint64_t>(index) >= cType.getNumElements()) {
        emitErrorFn("index ") << index << " out of bounds for " << resultType;
        return nullptr;
      }
    }
    resultType = cType.getElementType(index);
  }
  return resultType;
}

static Type getElementPtrType(Type type, ValueRange indices, Location baseLoc) {
  auto errorFn = [&](StringRef err) -> InFlightDiagnostic {
    return emitError(baseLoc, "'spirv.AccessChain' op ") << err;
  };
  auto ptrType = dyn_cast<spirv::PointerType>(type);
  if (!ptrType) {
    errorFn("expected a pointer to composite type, but provided ") << type;
    return nullptr;
  }

  Type resultType = getIndexedType(ptrType.getPointeeType(), indices, errorFn);
  if (!resultType)
    return nullptr;
  return spirv::PointerType::get(resultType, ptrType.getStorageClass());
}

void AccessChainOp::build(OpBuilder &builder, OperationState &state,
                          Value basePtr, ValueRange indices) {
  auto type = getElementPtrType(basePtr.getType(), indices, state.location);
  assert(type && "Unable to deduce return type based on basePtr and indices");
  build(builder, state, type, basePtr, indices);
}

template <typename Op>
static LogicalResult verifyAccessChain(Op accessChainOp, ValueRange indices) {
  auto resultType = getElementPtrType(accessChainOp.getBasePtr().getType(),
                                      indices, accessChainOp.getLoc());
  if (!resultType)
    return failure();

  auto providedResultType =
      dyn_cast<spirv::PointerType>(accessChainOp.getType());
  if (!providedResultType)
    return accessChainOp.emitOpError(
               "result type must be a pointer, but provided")
           << providedResultType;

  if (resultType != providedResultType)
    return accessChainOp.emitOpError("invalid result type: expected ")
           << resultType << ", but provided " << providedResultType;

  return success();
}

LogicalResult AccessChainOp::verify() {
  return verifyAccessChain(*this, getIndices());
}

//===----------------------------------------------------------------------===//
// spirv.InBoundsAccessChainOp
//===----------------------------------------------------------------------===//

void InBoundsAccessChainOp::build(OpBuilder &builder, OperationState &state,
                                  Value basePtr, ValueRange indices) {
  Type type = getElementPtrType(basePtr.getType(), indices, state.location);
  assert(type && "Unable to deduce return type based on basePtr and indices");
  build(builder, state, type, basePtr, indices);
}

LogicalResult InBoundsAccessChainOp::verify() {
  return verifyAccessChain(*this, getIndices());
}

//===----------------------------------------------------------------------===//
// spirv.KHR.Untyped*AccessChainOp
//===----------------------------------------------------------------------===//

template <typename Op>
static LogicalResult verifyUntypedAccessChain(Op op,
                                              bool allowPointerBaseType) {
  Type baseType = op.getBaseType();
  if (isa<NoneType>(baseType))
    return op.emitOpError("base type cannot be void");
  if (!allowPointerBaseType &&
      isa<spirv::PointerType, spirv::UntypedPointerType>(baseType))
    return op.emitOpError("base type must not be a pointer type");

  Type basePtrType = op.getBasePtr().getType();
  spirv::StorageClass baseStorageClass =
      isa<spirv::UntypedPointerType>(basePtrType)
          ? cast<spirv::UntypedPointerType>(basePtrType).getStorageClass()
          : cast<spirv::PointerType>(basePtrType).getStorageClass();
  spirv::StorageClass resultStorageClass =
      cast<spirv::UntypedPointerType>(op.getType()).getStorageClass();
  if (resultStorageClass != baseStorageClass)
    return op.emitOpError("result storage class '")
           << spirv::stringifyStorageClass(resultStorageClass)
           << "' must match base storage class '"
           << spirv::stringifyStorageClass(baseStorageClass) << "'";

  if (resultStorageClass != spirv::StorageClass::Function &&
      resultStorageClass != spirv::StorageClass::Private &&
      containsMicroscalingType(baseType, /*subByteOnly=*/true))
    return op.emitOpError(
        "FP4 and FP6 types require Function or Private storage");

  return failure(!getIndexedType(baseType, op.getIndices(), [&](StringRef err) {
    return op.emitOpError(err);
  }));
}

LogicalResult KHRUntypedAccessChainOp::verify() {
  return verifyUntypedAccessChain(*this, /*allowPointerBaseType=*/false);
}

LogicalResult KHRUntypedInBoundsAccessChainOp::verify() {
  return verifyUntypedAccessChain(*this, /*allowPointerBaseType=*/false);
}

LogicalResult KHRUntypedPtrAccessChainOp::verify() {
  return verifyUntypedAccessChain(*this, /*allowPointerBaseType=*/true);
}

LogicalResult KHRUntypedInBoundsPtrAccessChainOp::verify() {
  return verifyUntypedAccessChain(*this, /*allowPointerBaseType=*/true);
}

//===----------------------------------------------------------------------===//
// spirv.LoadOp
//===----------------------------------------------------------------------===//

void LoadOp::build(OpBuilder &builder, OperationState &state, Value basePtr,
                   MemoryAccessAttr memoryAccess, IntegerAttr alignment) {
  auto ptrType = cast<spirv::PointerType>(basePtr.getType());
  build(builder, state, ptrType.getPointeeType(), basePtr, memoryAccess,
        alignment);
}

ParseResult LoadOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand ptrInfo;
  Type elementType;

  // Untyped pointer form spells out the pointer type instead of the storage
  // class.
  OptionalParseResult untypedPtr = parser.parseOptionalOperand(ptrInfo);
  if (untypedPtr.has_value()) {
    spirv::UntypedPointerType ptrType;
    if (failed(*untypedPtr) ||
        parseMemoryAccessAttributes<LoadOp>(parser, result) ||
        parser.parseOptionalAttrDict(result.attributes) ||
        parser.parseColonType(ptrType) || parser.parseArrow() ||
        parser.parseType(elementType) ||
        parser.resolveOperand(ptrInfo, ptrType, result.operands))
      return failure();
    result.addTypes(elementType);
    return success();
  }

  // Parse the storage class specification
  spirv::StorageClass storageClass;
  if (parseEnumStrAttr(storageClass, parser) || parser.parseOperand(ptrInfo) ||
      parseMemoryAccessAttributes<LoadOp>(parser, result) ||
      parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() ||
      parser.parseType(elementType)) {
    return failure();
  }

  auto ptrType = spirv::PointerType::get(elementType, storageClass);
  if (parser.resolveOperand(ptrInfo, ptrType, result.operands)) {
    return failure();
  }

  result.addTypes(elementType);
  return success();
}

void LoadOp::print(OpAsmPrinter &printer) {
  SmallVector<StringRef, 4> elidedAttrs;
  auto ptrType = dyn_cast<spirv::PointerType>(getPtr().getType());
  if (ptrType)
    printer << " \"" << stringifyStorageClass(ptrType.getStorageClass())
            << "\"";
  printer << " " << getPtr();

  printMemoryAccessAttribute(*this, printer, elidedAttrs);

  printer.printOptionalAttrDict(
      (*this)->getDiscardableAttrDictionary().getValue(), elidedAttrs);
  printer << " : ";
  if (!ptrType)
    printer << getPtr().getType() << " -> ";
  printer << getType();
}

LogicalResult LoadOp::verify() {
  // SPIR-V spec : "Result Type is the type of the loaded object. It must be a
  // type with fixed size; i.e., it cannot be, nor include, any
  // OpTypeRuntimeArray types."
  if (failed(verifyLoadStorePtrAndValTypes(*this, getPtr(), getValue()))) {
    return failure();
  }
  return verifyMemoryAccessAttribute(*this, MemoryAccessKind::Read);
}

//===----------------------------------------------------------------------===//
// spirv.StoreOp
//===----------------------------------------------------------------------===//

ParseResult StoreOp::parse(OpAsmParser &parser, OperationState &result) {
  SmallVector<OpAsmParser::UnresolvedOperand, 2> operandInfo;
  auto loc = parser.getCurrentLocation();
  Type elementType;

  // Untyped pointer form spells out the pointer type instead of the storage
  // class.
  OpAsmParser::UnresolvedOperand ptrInfo;
  OptionalParseResult untypedPtr = parser.parseOptionalOperand(ptrInfo);
  if (untypedPtr.has_value()) {
    OpAsmParser::UnresolvedOperand valueInfo;
    spirv::UntypedPointerType ptrType;
    if (failed(*untypedPtr) || parser.parseComma() ||
        parser.parseOperand(valueInfo) ||
        parseMemoryAccessAttributes<StoreOp>(parser, result) ||
        parser.parseColonType(ptrType) || parser.parseComma() ||
        parser.parseType(elementType) ||
        parser.parseOptionalAttrDict(result.attributes) ||
        parser.resolveOperands({ptrInfo, valueInfo}, {ptrType, elementType},
                               loc, result.operands))
      return failure();
    return success();
  }

  // Parse the storage class specification
  spirv::StorageClass storageClass;
  if (parseEnumStrAttr(storageClass, parser) ||
      parser.parseOperandList(operandInfo, 2) ||
      parseMemoryAccessAttributes<StoreOp>(parser, result) ||
      parser.parseColon() || parser.parseType(elementType)) {
    return failure();
  }

  auto ptrType = spirv::PointerType::get(elementType, storageClass);
  if (parser.resolveOperands(operandInfo, {ptrType, elementType}, loc,
                             result.operands)) {
    return failure();
  }
  return success();
}

void StoreOp::print(OpAsmPrinter &printer) {
  SmallVector<StringRef, 4> elidedAttrs;
  auto ptrType = dyn_cast<spirv::PointerType>(getPtr().getType());
  if (ptrType)
    printer << " \"" << stringifyStorageClass(ptrType.getStorageClass())
            << "\"";
  printer << " " << getPtr() << ", " << getValue();

  printMemoryAccessAttribute(*this, printer, elidedAttrs);

  printer << " : ";
  if (!ptrType)
    printer << getPtr().getType() << ", ";
  printer << getValue().getType();
  printer.printOptionalAttrDict(
      (*this)->getDiscardableAttrDictionary().getValue(), elidedAttrs);
}

LogicalResult StoreOp::verify() {
  // SPIR-V spec : "Pointer is the pointer to store through. Its type must be a
  // pointer type. If its type is OpTypePointer, the Type operand must be the
  // same as the type of Object."
  if (failed(verifyLoadStorePtrAndValTypes(*this, getPtr(), getValue())))
    return failure();
  return verifyMemoryAccessAttribute(*this, MemoryAccessKind::Write);
}

//===----------------------------------------------------------------------===//
// spirv.CopyMemory
//===----------------------------------------------------------------------===//

void CopyMemoryOp::print(OpAsmPrinter &printer) {
  printer << ' ';

  StringRef targetStorageClass = stringifyStorageClass(
      cast<spirv::PointerType>(getTarget().getType()).getStorageClass());
  printer << " \"" << targetStorageClass << "\" " << getTarget() << ", ";

  StringRef sourceStorageClass = stringifyStorageClass(
      cast<spirv::PointerType>(getSource().getType()).getStorageClass());
  printer << " \"" << sourceStorageClass << "\" " << getSource();

  SmallVector<StringRef, 4> elidedAttrs;
  printMemoryAccessAttribute(*this, printer, elidedAttrs);
  printSourceMemoryAccessAttribute(*this, printer, elidedAttrs,
                                   getSourceMemoryAccess(),
                                   getSourceAlignment());

  printer.printOptionalAttrDict(
      (*this)->getDiscardableAttrDictionary().getValue(), elidedAttrs);

  Type pointeeType =
      cast<spirv::PointerType>(getTarget().getType()).getPointeeType();
  printer << " : " << pointeeType;
}

ParseResult CopyMemoryOp::parse(OpAsmParser &parser, OperationState &result) {
  spirv::StorageClass targetStorageClass;
  OpAsmParser::UnresolvedOperand targetPtrInfo;

  spirv::StorageClass sourceStorageClass;
  OpAsmParser::UnresolvedOperand sourcePtrInfo;

  Type elementType;

  if (parseEnumStrAttr(targetStorageClass, parser) ||
      parser.parseOperand(targetPtrInfo) || parser.parseComma() ||
      parseEnumStrAttr(sourceStorageClass, parser) ||
      parser.parseOperand(sourcePtrInfo) ||
      parseMemoryAccessAttributes<CopyMemoryOp>(parser, result)) {
    return failure();
  }

  if (!parser.parseOptionalComma()) {
    // Parse 2nd memory access attributes.
    if (parseSourceMemoryAccessAttributes<CopyMemoryOp>(parser, result)) {
      return failure();
    }
  }

  if (parser.parseColon() || parser.parseType(elementType))
    return failure();

  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  auto targetPtrType = spirv::PointerType::get(elementType, targetStorageClass);
  auto sourcePtrType = spirv::PointerType::get(elementType, sourceStorageClass);

  if (parser.resolveOperand(targetPtrInfo, targetPtrType, result.operands) ||
      parser.resolveOperand(sourcePtrInfo, sourcePtrType, result.operands)) {
    return failure();
  }

  return success();
}

LogicalResult CopyMemoryOp::verify() {
  Type targetType =
      cast<spirv::PointerType>(getTarget().getType()).getPointeeType();

  Type sourceType =
      cast<spirv::PointerType>(getSource().getType()).getPointeeType();

  if (targetType != sourceType)
    return emitOpError("both operands must be pointers to the same type");

  // A lone mask applies to both operands. Only the first of two masks is
  // Target-only.
  MemoryAccessKind targetKind = getSourceMemoryAccess()
                                    ? MemoryAccessKind::Write
                                    : MemoryAccessKind::ReadWrite;
  if (failed(verifyMemoryAccessAttribute(*this, targetKind)))
    return failure();

  return verifyMemoryAccessAttribute(
      getOperation(), getSourceMemoryAccessAttr(), getSourceAlignmentAttr(),
      MemoryAccessKind::Read);
}

//===----------------------------------------------------------------------===//
// spirv.InBoundsPtrAccessChainOp
//===----------------------------------------------------------------------===//

void InBoundsPtrAccessChainOp::build(OpBuilder &builder, OperationState &state,
                                     Value basePtr, Value element,
                                     ValueRange indices) {
  auto type = getElementPtrType(basePtr.getType(), indices, state.location);
  assert(type && "Unable to deduce return type based on basePtr and indices");
  build(builder, state, type, basePtr, element, indices);
}

LogicalResult InBoundsPtrAccessChainOp::verify() {
  return verifyAccessChain(*this, getIndices());
}

//===----------------------------------------------------------------------===//
// spirv.PtrAccessChainOp
//===----------------------------------------------------------------------===//

void PtrAccessChainOp::build(OpBuilder &builder, OperationState &state,
                             Value basePtr, Value element, ValueRange indices) {
  auto type = getElementPtrType(basePtr.getType(), indices, state.location);
  assert(type && "Unable to deduce return type based on basePtr and indices");
  build(builder, state, type, basePtr, element, indices);
}

LogicalResult PtrAccessChainOp::verify() {
  return verifyAccessChain(*this, getIndices());
}

//===----------------------------------------------------------------------===//
// spirv.Variable
//===----------------------------------------------------------------------===//

ParseResult VariableOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parse optional initializer
  std::optional<OpAsmParser::UnresolvedOperand> initInfo;
  if (succeeded(parser.parseOptionalKeyword("init"))) {
    initInfo = OpAsmParser::UnresolvedOperand();
    if (parser.parseLParen() || parser.parseOperand(*initInfo) ||
        parser.parseRParen())
      return failure();
  }

  if (parseVariableDecorations(parser, result)) {
    return failure();
  }

  // Parse result pointer type
  Type type;
  if (parser.parseColon())
    return failure();
  auto loc = parser.getCurrentLocation();
  if (parser.parseType(type))
    return failure();

  auto ptrType = dyn_cast<spirv::PointerType>(type);
  if (!ptrType)
    return parser.emitError(loc, "expected spirv.ptr type");
  result.addTypes(ptrType);

  // Resolve the initializer operand
  if (initInfo) {
    if (parser.resolveOperand(*initInfo, ptrType.getPointeeType(),
                              result.operands))
      return failure();
  }

  auto attr = parser.getBuilder().getAttr<spirv::StorageClassAttr>(
      ptrType.getStorageClass());
  result.addAttribute(spirv::attributeName<spirv::StorageClass>(), attr);

  return success();
}

void VariableOp::print(OpAsmPrinter &printer) {
  SmallVector<StringRef, 4> elidedAttrs{
      spirv::attributeName<spirv::StorageClass>()};
  // Print optional initializer
  if (getNumOperands() != 0)
    printer << " init(" << getInitializer() << ")";

  printVariableDecorations(*this, printer, elidedAttrs);
  printer << " : " << getType();
}

LogicalResult VariableOp::verify() {
  // SPIR-V spec: "Storage Class is the Storage Class of the memory holding the
  // object. It cannot be Generic. It must be the same as the Storage Class
  // operand of the Result Type."
  if (getStorageClass() != spirv::StorageClass::Function) {
    return emitOpError(
        "can only be used to model function-level variables. Use "
        "spirv.GlobalVariable for module-level variables.");
  }

  auto pointerType = cast<spirv::PointerType>(getPointer().getType());
  if (getStorageClass() != pointerType.getStorageClass())
    return emitOpError(
        "storage class must match result pointer's storage class");

  if (getNumOperands() != 0) {
    // SPIR-V spec: "Initializer must be an <id> from a constant instruction or
    // a global (module scope) OpVariable instruction".
    auto *initOp = getOperand(0).getDefiningOp();
    if (!initOp || !isa<spirv::ConstantOp,    // for normal constant
                        spirv::ReferenceOfOp, // for spec constant
                        spirv::AddressOfOp>(initOp))
      return emitOpError("initializer must be the result of a "
                         "constant or spirv.GlobalVariable op");
  }

  auto getDecorationAttr = [op = getOperation()](spirv::Decoration decoration) {
    return op->getDiscardableAttr(spirv::getDecorationString(decoration));
  };

  // TODO: generate these strings using ODS.
  for (auto decoration :
       {spirv::Decoration::DescriptorSet, spirv::Decoration::Binding,
        spirv::Decoration::BuiltIn}) {
    if (auto attr = getDecorationAttr(decoration))
      return emitOpError("cannot have '")
             << spirv::getDecorationString(decoration)
             << "' attribute (only allowed in spirv.GlobalVariable)";
  }

  if (failed(verifyPhysicalStorageBufferDecorations(getOperation(),
                                                    getPointeeType())))
    return failure();

  return success();
}

//===----------------------------------------------------------------------===//
// spirv.ArrayLength
//===----------------------------------------------------------------------===//

LogicalResult ArrayLengthOp::verify() {
  auto ptrType = cast<spirv::PointerType>(getStructure().getType());
  auto structType = cast<spirv::StructType>(ptrType.getPointeeType());
  size_t numElements = structType.getNumElements();
  if (numElements == 0 ||
      !isa<spirv::RuntimeArrayType>(structType.getElementType(numElements - 1)))
    return emitOpError("expected struct whose last member is a runtime array");
  if (getArrayMember() != numElements - 1)
    return emitOpError("array member index must be the last struct member (")
           << (numElements - 1) << "), got " << getArrayMember();
  return success();
}
} // namespace mlir::spirv
