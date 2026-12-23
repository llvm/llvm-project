//===- SPIRVToLLVM.cpp - SPIR-V to LLVM Patterns --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements patterns to convert SPIR-V dialect to LLVM dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/SPIRVToLLVM/SPIRVToLLVM.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/SPIRVCommon/AttrToLLVMConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVEnums.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Dialect/SPIRV/Utils/LayoutUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"

#define DEBUG_TYPE "spirv-to-llvm-pattern"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Utility functions
//===----------------------------------------------------------------------===//

/// Returns true if the given type is a signed integer or vector type.
static bool isSignedIntegerOrVector(Type type) {
  if (type.isSignedInteger())
    return true;
  if (auto vecType = dyn_cast<VectorType>(type))
    return vecType.getElementType().isSignedInteger();
  return false;
}

/// Returns true if the given type is an unsigned integer or vector type
static bool isUnsignedIntegerOrVector(Type type) {
  if (type.isUnsignedInteger())
    return true;
  if (auto vecType = dyn_cast<VectorType>(type))
    return vecType.getElementType().isUnsignedInteger();
  return false;
}

/// Returns the width of an integer or of the element type of an integer vector,
/// if applicable.
static std::optional<uint64_t> getIntegerOrVectorElementWidth(Type type) {
  if (auto intType = dyn_cast<IntegerType>(type))
    return intType.getWidth();
  if (auto vecType = dyn_cast<VectorType>(type))
    if (auto intType = dyn_cast<IntegerType>(vecType.getElementType()))
      return intType.getWidth();
  return std::nullopt;
}

/// Returns the bit width of integer, float or vector of float or integer values
static unsigned getBitWidth(Type type) {
  assert((type.isIntOrFloat() || isa<VectorType>(type)) &&
         "bitwidth is not supported for this type");
  if (type.isIntOrFloat())
    return type.getIntOrFloatBitWidth();
  auto vecType = dyn_cast<VectorType>(type);
  auto elementType = vecType.getElementType();
  assert(elementType.isIntOrFloat() &&
         "only integers and floats have a bitwidth");
  return elementType.getIntOrFloatBitWidth();
}

/// Returns the bit width of LLVMType integer or vector.
static unsigned getLLVMTypeBitWidth(Type type) {
  if (auto vecTy = dyn_cast<VectorType>(type))
    type = vecTy.getElementType();
  return cast<IntegerType>(type).getWidth();
}

/// Creates `llvm.mlir.constant` with a scalar or vector integer value,
/// broadcasting `scalarAttr` across the vector if `srcType` is a vector.
static Value createIntegerConstant(Location loc, Type srcType, Type dstType,
                                   PatternRewriter &rewriter,
                                   IntegerAttr scalarAttr) {
  scalarAttr = rewriter.getIntegerAttr(getElementTypeOrSelf(dstType),
                                       scalarAttr.getValue());
  if (isa<VectorType>(srcType))
    return LLVM::ConstantOp::create(
        rewriter, loc, dstType,
        SplatElementsAttr::get(cast<VectorType>(dstType), scalarAttr));
  return LLVM::ConstantOp::create(rewriter, loc, dstType, scalarAttr);
}

/// Creates `llvm.mlir.constant` with all bits set for the given type.
static Value createConstantAllBitsSet(Location loc, Type srcType, Type dstType,
                                      PatternRewriter &rewriter) {
  auto integerType = cast<IntegerType>(
      isa<VectorType>(srcType) ? cast<VectorType>(srcType).getElementType()
                               : srcType);
  return createIntegerConstant(loc, srcType, dstType, rewriter,
                               rewriter.getIntegerAttr(integerType, -1));
}

/// Creates `llvm.mlir.constant` with a floating-point scalar or vector value.
static Value createFPConstant(Location loc, Type srcType, Type dstType,
                              PatternRewriter &rewriter, double value) {
  if (auto vecType = dyn_cast<VectorType>(srcType)) {
    auto floatType = cast<FloatType>(vecType.getElementType());
    return LLVM::ConstantOp::create(
        rewriter, loc, dstType,
        SplatElementsAttr::get(vecType,
                               rewriter.getFloatAttr(floatType, value)));
  }
  auto floatType = cast<FloatType>(srcType);
  return LLVM::ConstantOp::create(rewriter, loc, dstType,
                                  rewriter.getFloatAttr(floatType, value));
}

/// Utility function for bitfield ops:
///   - `BitFieldInsert`
///   - `BitFieldSExtract`
///   - `BitFieldUExtract`
/// Truncates or extends the value. If the bitwidth of the value is the same as
/// `llvmType` bitwidth, the value remains unchanged.
static Value optionallyTruncateOrExtend(Location loc, Value value,
                                        Type llvmType,
                                        PatternRewriter &rewriter) {
  auto srcType = value.getType();
  unsigned targetBitWidth = getLLVMTypeBitWidth(llvmType);
  unsigned valueBitWidth = LLVM::isCompatibleType(srcType)
                               ? getLLVMTypeBitWidth(srcType)
                               : getBitWidth(srcType);

  if (valueBitWidth < targetBitWidth)
    return LLVM::ZExtOp::create(rewriter, loc, llvmType, value);
  // If the bit widths of `Count` and `Offset` are greater than the bit width
  // of the target type, they are truncated. Truncation is safe since `Count`
  // and `Offset` must be no more than 64 for op behaviour to be defined. Hence,
  // both values can be expressed in 8 bits.
  if (valueBitWidth > targetBitWidth)
    return LLVM::TruncOp::create(rewriter, loc, llvmType, value);
  return value;
}

/// Broadcasts the value to vector with `numElements` number of elements.
static Value broadcast(Location loc, Value toBroadcast, unsigned numElements,
                       const TypeConverter &typeConverter,
                       ConversionPatternRewriter &rewriter) {
  auto vectorType = VectorType::get(numElements, toBroadcast.getType());
  auto llvmVectorType = typeConverter.convertType(vectorType);
  auto llvmI32Type = typeConverter.convertType(rewriter.getIntegerType(32));
  Value broadcasted = LLVM::PoisonOp::create(rewriter, loc, llvmVectorType);
  for (unsigned i = 0; i < numElements; ++i) {
    auto index = LLVM::ConstantOp::create(rewriter, loc, llvmI32Type,
                                          rewriter.getI32IntegerAttr(i));
    broadcasted = LLVM::InsertElementOp::create(
        rewriter, loc, llvmVectorType, broadcasted, toBroadcast, index);
  }
  return broadcasted;
}

/// Broadcasts the value. If `srcType` is a scalar, the value remains unchanged.
static Value optionallyBroadcast(Location loc, Value value, Type srcType,
                                 const TypeConverter &typeConverter,
                                 ConversionPatternRewriter &rewriter) {
  if (auto vectorType = dyn_cast<VectorType>(srcType)) {
    unsigned numElements = vectorType.getNumElements();
    return broadcast(loc, value, numElements, typeConverter, rewriter);
  }
  return value;
}

/// Utility function for bitfield ops: `BitFieldInsert`, `BitFieldSExtract` and
/// `BitFieldUExtract`.
/// Broadcast `Offset` and `Count` to match the type of `Base`. If `Base` is of
/// a vector type, construct a vector that has:
///  - same number of elements as `Base`
///  - each element has the type that is the same as the type of `Offset` or
///    `Count`
///  - each element has the same value as `Offset` or `Count`
/// Then cast `Offset` and `Count` if their bit width is different
/// from `Base` bit width.
static Value processCountOrOffset(Location loc, Value value, Type srcType,
                                  Type dstType, const TypeConverter &converter,
                                  ConversionPatternRewriter &rewriter) {
  Value broadcasted =
      optionallyBroadcast(loc, value, srcType, converter, rewriter);
  return optionallyTruncateOrExtend(loc, broadcasted, dstType, rewriter);
}

/// Creates LLVM dialect constant with the given value.
static Value createI32ConstantOf(Location loc, PatternRewriter &rewriter,
                                 unsigned value) {
  return LLVM::ConstantOp::create(
      rewriter, loc, IntegerType::get(rewriter.getContext(), 32),
      rewriter.getIntegerAttr(rewriter.getI32Type(), value));
}

/// Utility for `spirv.Load` and `spirv.Store` conversion.
static LogicalResult replaceWithLoadOrStore(Operation *op, ValueRange operands,
                                            ConversionPatternRewriter &rewriter,
                                            const TypeConverter &typeConverter,
                                            unsigned alignment, bool isVolatile,
                                            bool isNonTemporal) {
  if (auto loadOp = dyn_cast<spirv::LoadOp>(op)) {
    auto dstType = typeConverter.convertType(loadOp.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        loadOp, dstType, spirv::LoadOpAdaptor(operands).getPtr(), alignment,
        isVolatile, isNonTemporal);
    return success();
  }
  auto storeOp = cast<spirv::StoreOp>(op);
  spirv::StoreOpAdaptor adaptor(operands);
  rewriter.replaceOpWithNewOp<LLVM::StoreOp>(storeOp, adaptor.getValue(),
                                             adaptor.getPtr(), alignment,
                                             isVolatile, isNonTemporal);
  return success();
}

//===----------------------------------------------------------------------===//
// Type conversion
//===----------------------------------------------------------------------===//

/// Converts SPIR-V array type to LLVM array. Natural stride (according to
/// `VulkanLayoutUtils`) is also mapped to LLVM array. This has to be respected
/// when converting ops that manipulate array types.
static std::optional<Type> convertArrayType(spirv::ArrayType type,
                                            TypeConverter &converter) {
  unsigned stride = type.getArrayStride();
  Type elementType = type.getElementType();
  auto sizeInBytes = cast<spirv::SPIRVType>(elementType).getSizeInBytes();
  if (stride != 0 && (!sizeInBytes || *sizeInBytes != stride))
    return std::nullopt;

  auto llvmElementType = converter.convertType(elementType);
  if (!llvmElementType)
    return std::nullopt;
  if (stride != 0 && DataLayout().getTypeAllocSize(llvmElementType) !=
                         llvm::TypeSize::getFixed(stride))
    return std::nullopt;

  unsigned numElements = type.getNumElements();
  return LLVM::LLVMArrayType::get(llvmElementType, numElements);
}

/// Converts SPIR-V pointer type to LLVM pointer. Pointer's storage class is not
/// modelled at the moment.
static Type convertPointerType(spirv::PointerType type,
                               const TypeConverter &converter,
                               spirv::ClientAPI clientAPI) {
  unsigned addressSpace =
      storageClassToAddressSpace(clientAPI, type.getStorageClass());
  return LLVM::LLVMPointerType::get(type.getContext(), addressSpace);
}

/// Converts SPIR-V runtime array to LLVM array. Since LLVM allows indexing over
/// the bounds, the runtime array is converted to a 0-sized LLVM array. There is
/// no modelling of array stride at the moment.
static std::optional<Type> convertRuntimeArrayType(spirv::RuntimeArrayType type,
                                                   TypeConverter &converter) {
  if (type.getArrayStride() != 0)
    return std::nullopt;
  auto elementType = converter.convertType(type.getElementType());
  if (!elementType)
    return std::nullopt;
  return LLVM::LLVMArrayType::get(elementType, 0);
}

/// Converts SPIR-V struct to LLVM struct. There is no support of structs with
/// member decorations. Also, only natural offset (according to
/// `VulkanLayoutUtils`) is supported.
static Type convertStructType(spirv::StructType type,
                              const TypeConverter &converter) {
  SmallVector<spirv::StructType::MemberDecorationInfo, 4> memberDecorations;
  type.getMemberDecorations(memberDecorations);
  if (!memberDecorations.empty())
    return nullptr;
  if (type.hasOffset() && type != VulkanLayoutUtils::decorateType(type))
    return nullptr;

  SmallVector<Type> elementsVector;
  if (failed(converter.convertTypes(type.getElementTypes(), elementsVector)))
    return nullptr;
  // LLVM pads and aligns some vectors more than Vulkan, e.g. vector<3xf32>.
  if (type.hasOffset()) {
    DataLayout layout;
    for (unsigned i = 1, e = type.getNumElements(); i < e; ++i) {
      uint64_t offset = type.getMemberOffset(i);
      if (offset - type.getMemberOffset(i - 1) <
              layout.getTypeAllocSize(elementsVector[i - 1]).getFixedValue() ||
          offset % layout.getTypeABIAlignment(elementsVector[i]) != 0)
        return nullptr;
    }
  }
  return LLVM::LLVMStructType::getLiteral(
      type.getContext(), elementsVector,
      /*isPacked=*/type.hasDecoration(spirv::Decoration::CPacked));
}

/// Returns true if `type` is, or (transitively) includes, a runtime array.
/// Such types have no fixed size, so they cannot be copied with a static byte
/// count; the SPIR-V spec also forbids them as the copied type of
/// `OpCopyMemory`.
static bool containsRuntimeArray(Type type) {
  if (isa<spirv::RuntimeArrayType>(type))
    return true;
  if (auto arrayType = dyn_cast<spirv::ArrayType>(type))
    return containsRuntimeArray(arrayType.getElementType());
  if (auto structType = dyn_cast<spirv::StructType>(type))
    return llvm::any_of(structType.getElementTypes(), containsRuntimeArray);
  return false;
}

/// Converts only the attributes that affect the ABI. The others are hints.
static FailureOr<DictionaryAttr>
convertFuncParamAttrs(DictionaryAttr attrs, Type type,
                      const TypeConverter &converter) {
  Builder builder(attrs.getContext());
  auto paramAttrs = attrs.getAs<ArrayAttr>(spirv::getFuncParamAttrName());
  if (!paramAttrs)
    return builder.getDictionaryAttr({});

  auto has = [&](spirv::FunctionParameterAttribute attr) {
    return llvm::is_contained(
        paramAttrs,
        spirv::FunctionParameterAttributeAttr::get(attrs.getContext(), attr));
  };
  NamedAttrList converted;
  if (has(spirv::FunctionParameterAttribute::Zext))
    converted.set(LLVM::LLVMDialect::getZExtAttrName(), builder.getUnitAttr());
  if (has(spirv::FunctionParameterAttribute::Sext))
    converted.set(LLVM::LLVMDialect::getSExtAttrName(), builder.getUnitAttr());

  bool isByVal = has(spirv::FunctionParameterAttribute::ByVal);
  bool isSret = has(spirv::FunctionParameterAttribute::Sret);
  // LLVM rejects byval together with sret.
  if (isByVal && isSret)
    return failure();
  if (isByVal || isSret) {
    Type spirvPointeeType = cast<spirv::PointerType>(type).getPointeeType();
    // LLVM would copy only the statically sized part.
    if (isByVal && containsRuntimeArray(spirvPointeeType))
      return failure();
    Type pointeeType = converter.convertType(spirvPointeeType);
    if (!pointeeType)
      return failure();
    converted.set(isByVal ? LLVM::LLVMDialect::getByValAttrName()
                          : LLVM::LLVMDialect::getStructRetAttrName(),
                  TypeAttr::get(pointeeType));
    // This affects the ABI too. LLVM only accepts powers of two.
    auto alignment =
        attrs.getAs<IntegerAttr>(spirv::getFuncParamAlignmentAttrName());
    if (alignment && !alignment.getValue().isZero())
      converted.set(LLVM::LLVMDialect::getAlignAttrName(),
                    builder.getI64IntegerAttr(
                        int64_t(1) << alignment.getValue().countr_zero()));
  }
  return converted.getDictionary(attrs.getContext());
}

/// Returns null if no attributes are left.
static FailureOr<ArrayAttr>
convertFuncParamAttrs(ArrayAttr attrs, TypeRange types,
                      const TypeConverter &converter) {
  if (!attrs)
    return ArrayAttr();

  SmallVector<Attribute> converted;
  for (auto [dict, type] :
       llvm::zip_equal(attrs.getAsRange<DictionaryAttr>(), types)) {
    FailureOr<DictionaryAttr> convertedDict =
        convertFuncParamAttrs(dict, type, converter);
    if (failed(convertedDict))
      return failure();
    converted.push_back(*convertedDict);
  }
  if (llvm::all_of(converted, [](Attribute dict) {
        return cast<DictionaryAttr>(dict).empty();
      }))
    return ArrayAttr();
  return ArrayAttr::get(attrs.getContext(), converted);
}

//===----------------------------------------------------------------------===//
// Operation conversion
//===----------------------------------------------------------------------===//

namespace {

template <typename TargetOp, typename SourceOp>
static LogicalResult
collectAttrsForConversion(SourceOp op,
                          typename TargetOp::Properties &properties,
                          SmallVectorImpl<NamedAttribute> &discardableAttrs) {
  NamedAttrList attrs(op->getDiscardableAttrDictionary());
  if (auto sourceProperties =
          dyn_cast_or_null<DictionaryAttr>(op->getPropertiesAsAttribute()))
    attrs.append(sourceProperties.getValue());

  if constexpr (std::is_same_v<typename TargetOp::Properties,
                               EmptyProperties>) {
    llvm::append_range(discardableAttrs, attrs);
    return success();
  }

  TargetOp::populateDefaultProperties(
      OperationName(TargetOp::getOperationName(), op->getContext()),
      properties);
  if (failed(TargetOp::setPropertiesFromAttr(
          properties, attrs.getDictionary(op->getContext()),
          [&]() { return op.emitError("failed to convert properties"); })))
    return failure();

  auto convertedProperties = dyn_cast_or_null<DictionaryAttr>(
      TargetOp::getPropertiesAsAttr(op->getContext(), properties));
  for (NamedAttribute attr : attrs) {
    StringRef name = attr.getName().getValue();
    bool isProperty = convertedProperties && convertedProperties.contains(name);
    if (name == "operand_segment_sizes")
      isProperty |= convertedProperties &&
                    convertedProperties.contains("operandSegmentSizes");
    if (name == "result_segment_sizes")
      isProperty |= convertedProperties &&
                    convertedProperties.contains("resultSegmentSizes");
    if (!isProperty)
      discardableAttrs.push_back(attr);
  }
  return success();
}

template <typename SPIRVOp, bool InBounds>
class AccessChainPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dstType =
        this->getTypeConverter()->convertType(op.getComponentPtr().getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    if (op.getIndices().empty()) {
      rewriter.replaceOp(op, adaptor.getBasePtr());
      return success();
    }
    auto elementType = this->getTypeConverter()->convertType(
        cast<spirv::PointerType>(op.getBasePtr().getType()).getPointeeType());
    if (!elementType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    // To use GEP we need to add a first 0 index to go through the pointer.
    auto indices = llvm::to_vector<4>(adaptor.getIndices());
    Type indexType = op.getIndices().front().getType();
    auto llvmIndexType = this->getTypeConverter()->convertType(indexType);
    if (!llvmIndexType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    Value zero =
        LLVM::ConstantOp::create(rewriter, op.getLoc(), llvmIndexType,
                                 rewriter.getIntegerAttr(llvmIndexType, 0));
    indices.insert(indices.begin(), zero);

    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
        op, dstType, elementType, adaptor.getBasePtr(), indices,
        InBounds ? LLVM::GEPNoWrapFlags::inbounds : LLVM::GEPNoWrapFlags::none);
    return success();
  }
};

/// Converts `spirv.PtrAccessChain` and `spirv.InBoundsPtrAccessChain` to
/// `llvm.getelementptr`, using `element` as the first index and preserving
/// `inbounds` for the latter.
template <typename SPIRVOp, bool InBounds>
class PtrAccessChainPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto baseType = cast<spirv::PointerType>(op.getBasePtr().getType());
    // These storage classes may use a pointer ArrayStride decoration, which
    // the SPIR-V dialect cannot represent.
    switch (baseType.getStorageClass()) {
    case spirv::StorageClass::Uniform:
    case spirv::StorageClass::StorageBuffer:
    case spirv::StorageClass::PushConstant:
    case spirv::StorageClass::PhysicalStorageBuffer:
      return rewriter.notifyMatchFailure(
          op, "pointer ArrayStride is not supported for this storage class");
    default:
      break;
    }

    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    auto elementType =
        this->getTypeConverter()->convertType(baseType.getPointeeType());
    if (!elementType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    SmallVector<Value, 4> indices;
    indices.push_back(adaptor.getElement());
    llvm::append_range(indices, adaptor.getIndices());

    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
        op, dstType, elementType, adaptor.getBasePtr(), indices,
        InBounds ? LLVM::GEPNoWrapFlags::inbounds : LLVM::GEPNoWrapFlags::none);
    return success();
  }
};

class AddressOfPattern : public SPIRVToLLVMConversion<spirv::AddressOfOp> {
public:
  using SPIRVToLLVMConversion<spirv::AddressOfOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::AddressOfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dstType = getTypeConverter()->convertType(op.getPointer().getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    rewriter.replaceOpWithNewOp<LLVM::AddressOfOp>(op, dstType,
                                                   op.getVariable());
    return success();
  }
};

class ConstantFunctionPointerPattern
    : public SPIRVToLLVMConversion<spirv::INTELConstantFunctionPointerOp> {
public:
  using SPIRVToLLVMConversion<
      spirv::INTELConstantFunctionPointerOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::INTELConstantFunctionPointerOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    rewriter.replaceOpWithNewOp<LLVM::AddressOfOp>(op, dstType,
                                                   op.getFunction());
    return success();
  }
};

class BitFieldInsertPattern
    : public SPIRVToLLVMConversion<spirv::BitFieldInsertOp> {
public:
  using SPIRVToLLVMConversion<spirv::BitFieldInsertOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::BitFieldInsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = op.getType();
    auto dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    Location loc = op.getLoc();

    // Process `Offset` and `Count`: broadcast and extend/truncate if needed.
    Value offset = processCountOrOffset(loc, op.getOffset(), srcType, dstType,
                                        *getTypeConverter(), rewriter);
    Value count = processCountOrOffset(loc, op.getCount(), srcType, dstType,
                                       *getTypeConverter(), rewriter);

    // Low mask [0, Count - 1]; `Size - Count` is in range for Count >= 1.
    auto elementType = cast<IntegerType>(getElementTypeOrSelf(srcType));
    Value minusOne = createConstantAllBitsSet(loc, srcType, dstType, rewriter);
    Value size = createIntegerConstant(
        loc, srcType, dstType, rewriter,
        rewriter.getIntegerAttr(elementType, getBitWidth(srcType)));
    Value sizeMinusCount =
        LLVM::SubOp::create(rewriter, loc, dstType, size, count);
    Value lowMask =
        LLVM::LShrOp::create(rewriter, loc, dstType, minusOne, sizeMinusCount);

    // Field mask [Offset, Offset + Count - 1] and its negation for `Base`.
    Value fieldMask =
        LLVM::ShlOp::create(rewriter, loc, dstType, lowMask, offset);
    Value baseMask =
        LLVM::XOrOp::create(rewriter, loc, dstType, fieldMask, minusOne);

    // Clear the field in `Base` and `or` in the masked, shifted `Insert`.
    Value baseAndMask =
        LLVM::AndOp::create(rewriter, loc, dstType, op.getBase(), baseMask);
    Value insertShiftedByOffset =
        LLVM::ShlOp::create(rewriter, loc, dstType, op.getInsert(), offset);
    Value insertAndMask = LLVM::AndOp::create(rewriter, loc, dstType,
                                              insertShiftedByOffset, fieldMask);
    Value result =
        LLVM::OrOp::create(rewriter, loc, dstType, baseAndMask, insertAndMask);

    // Count 0 shifts by Size (poison in LLVM); the spec requires `Base` then.
    Value zero = createIntegerConstant(loc, srcType, dstType, rewriter,
                                       rewriter.getIntegerAttr(elementType, 0));
    Type i1Type = rewriter.getI1Type();
    auto vecSrcType = dyn_cast<VectorType>(srcType);
    Type cmpType =
        vecSrcType ? VectorType::get(vecSrcType.getShape(), i1Type) : i1Type;
    Value countIsZero = LLVM::ICmpOp::create(
        rewriter, loc, cmpType, LLVM::ICmpPredicate::eq, count, zero);
    rewriter.replaceOpWithNewOp<LLVM::SelectOp>(op, dstType, countIsZero,
                                                op.getBase(), result);
    return success();
  }
};

/// Converts SPIR-V ConstantOp with scalar or vector type.
class ConstantScalarAndVectorPattern
    : public SPIRVToLLVMConversion<spirv::ConstantOp> {
public:
  using SPIRVToLLVMConversion<spirv::ConstantOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::ConstantOp constOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = constOp.getType();
    if (!isa<VectorType>(srcType) && !srcType.isIntOrFloat())
      return failure();

    auto dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(constOp, "type conversion failed");

    // SPIR-V constant can be a signed/unsigned integer, which has to be
    // casted to signless integer when converting to LLVM dialect. Removing the
    // sign bit may have unexpected behaviour. However, it is better to handle
    // it case-by-case, given that the purpose of the conversion is not to
    // cover all possible corner cases.
    if (isSignedIntegerOrVector(srcType) ||
        isUnsignedIntegerOrVector(srcType)) {
      auto signlessType = rewriter.getIntegerType(getBitWidth(srcType));

      if (isa<VectorType>(srcType)) {
        auto dstElementsAttr = cast<DenseIntElementsAttr>(constOp.getValue());
        rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(
            constOp, dstType,
            dstElementsAttr.mapValues(
                signlessType, [&](const APInt &value) { return value; }));
        return success();
      }
      auto srcAttr = cast<IntegerAttr>(constOp.getValue());
      auto dstAttr = rewriter.getIntegerAttr(signlessType, srcAttr.getValue());
      rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(constOp, dstType, dstAttr);
      return success();
    }
    LLVM::ConstantOp::Properties properties{};
    SmallVector<NamedAttribute> discardableAttrs;
    if (failed(collectAttrsForConversion<LLVM::ConstantOp>(constOp, properties,
                                                           discardableAttrs)))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(
        constOp, dstType, adaptor.getOperands(), properties, discardableAttrs);
    return success();
  }
};

/// Returns true if `createCompositeConstant` can materialize `value`.
static bool isSupportedCompositeValue(Attribute value) {
  if (auto arrayAttr = dyn_cast<ArrayAttr>(value))
    return llvm::all_of(arrayAttr, isSupportedCompositeValue);
  return isa<IntegerAttr, FloatAttr, DenseElementsAttr, spirv::NullAttr>(value);
}

/// Requires `srcType` to convert to an LLVM type.
static Value createCompositeConstant(Location loc, Attribute value,
                                     Type srcType,
                                     const TypeConverter &converter,
                                     PatternRewriter &rewriter) {
  Type dstType = converter.convertType(srcType);
  auto arrayAttr = dyn_cast<ArrayAttr>(value);
  // Poison would leave the only value of an empty struct undefined.
  if (isa<spirv::NullAttr>(value) || (arrayAttr && arrayAttr.empty()))
    return LLVM::ZeroOp::create(rewriter, loc, dstType);
  if (auto intAttr = dyn_cast<IntegerAttr>(value))
    return LLVM::ConstantOp::create(rewriter, loc, dstType, intAttr.getValue());
  if (isa<FloatAttr>(value))
    return LLVM::ConstantOp::create(rewriter, loc, dstType, value);

  auto arrayType = dyn_cast<spirv::ArrayType>(srcType);
  if (arrayAttr && arrayType && arrayType.getElementType().isIntOrFloat())
    value = DenseElementsAttr::get(
        RankedTensorType::get({arrayType.getNumElements()},
                              arrayType.getElementType()),
        arrayAttr.getValue());

  if (auto denseAttr = dyn_cast<DenseElementsAttr>(value)) {
    // LLVM expects signless integers and the shape of nested LLVM arrays.
    // Floats keep their type even if it lowers to an integer, e.g. f8.
    ShapedType shapedType = dyn_cast<VectorType>(dstType);
    if (!shapedType) {
      SmallVector<int64_t> shape;
      Type elementType = dstType;
      while (auto llvmArrayType = dyn_cast<LLVM::LLVMArrayType>(elementType)) {
        shape.push_back(llvmArrayType.getNumElements());
        elementType = llvmArrayType.getElementType();
      }
      shapedType = RankedTensorType::get(shape, elementType);
    }
    if (isa<FloatType>(denseAttr.getElementType()))
      shapedType = shapedType.clone(denseAttr.getElementType());
    else if (denseAttr.getElementType() != shapedType.getElementType())
      denseAttr = cast<DenseIntElementsAttr>(denseAttr).mapValues(
          shapedType.getElementType(), [](const APInt &v) { return v; });
    return LLVM::ConstantOp::create(rewriter, loc, dstType,
                                    denseAttr.reshape(shapedType));
  }

  auto compositeType = cast<spirv::CompositeType>(srcType);
  Value result = LLVM::PoisonOp::create(rewriter, loc, dstType);
  for (auto [idx, element] : llvm::enumerate(arrayAttr)) {
    Value elementValue = createCompositeConstant(
        loc, element, compositeType.getElementType(idx), converter, rewriter);
    result =
        LLVM::InsertValueOp::create(rewriter, loc, result, elementValue, idx);
  }
  return result;
}

/// Converts SPIR-V ConstantOp with array or struct type.
class ConstantCompositePattern
    : public SPIRVToLLVMConversion<spirv::ConstantOp> {
public:
  using SPIRVToLLVMConversion<spirv::ConstantOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::ConstantOp constOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = constOp.getType();
    Attribute value = constOp.getValue();
    if (!isa<spirv::ArrayType, spirv::StructType>(srcType) ||
        isa<spirv::NullAttr>(value))
      return failure();
    if (!getTypeConverter()->convertType(srcType))
      return rewriter.notifyMatchFailure(constOp, "type conversion failed");
    if (!isSupportedCompositeValue(value))
      return rewriter.notifyMatchFailure(constOp, "unsupported value");

    rewriter.replaceOp(constOp,
                       createCompositeConstant(constOp.getLoc(), value, srcType,
                                               *getTypeConverter(), rewriter));
    return success();
  }
};

/// Converts SPIR-V ConstantOp with a null value to llvm.mlir.zero.
class ConstantNullPattern : public SPIRVToLLVMConversion<spirv::ConstantOp> {
public:
  using SPIRVToLLVMConversion<spirv::ConstantOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::ConstantOp constOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<spirv::NullAttr>(constOp.getValue()))
      return failure();

    Type dstType = getTypeConverter()->convertType(constOp.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(constOp, "type conversion failed");
    rewriter.replaceOpWithNewOp<LLVM::ZeroOp>(constOp, dstType);
    return success();
  }
};

/// Inlines the op wrapped by SPIR-V SpecConstantOperationOp, which is then
/// converted by its own pattern.
class SpecConstantOperationPattern
    : public SPIRVToLLVMConversion<spirv::SpecConstantOperationOp> {
public:
  using SPIRVToLLVMConversion<
      spirv::SpecConstantOperationOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::SpecConstantOperationOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Block &body = op.getBody().front();
    auto yieldOp = cast<spirv::YieldOp>(body.getTerminator());
    Value result = yieldOp.getOperand();
    rewriter.eraseOp(yieldOp);
    rewriter.inlineBlockBefore(&body, op);
    rewriter.replaceOp(op, result);
    return success();
  }
};

class BitFieldSExtractPattern
    : public SPIRVToLLVMConversion<spirv::BitFieldSExtractOp> {
public:
  using SPIRVToLLVMConversion<spirv::BitFieldSExtractOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::BitFieldSExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = op.getType();
    auto dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    Location loc = op.getLoc();

    // Process `Offset` and `Count`: broadcast and extend/truncate if needed.
    Value offset = processCountOrOffset(loc, op.getOffset(), srcType, dstType,
                                        *getTypeConverter(), rewriter);
    Value count = processCountOrOffset(loc, op.getCount(), srcType, dstType,
                                       *getTypeConverter(), rewriter);

    // Create a constant that holds the size of the `Base`.
    IntegerType integerType;
    if (auto vecType = dyn_cast<VectorType>(srcType))
      integerType = cast<IntegerType>(vecType.getElementType());
    else
      integerType = cast<IntegerType>(srcType);

    auto baseSize = rewriter.getIntegerAttr(integerType, getBitWidth(srcType));
    Value size =
        isa<VectorType>(srcType)
            ? LLVM::ConstantOp::create(
                  rewriter, loc, dstType,
                  SplatElementsAttr::get(cast<ShapedType>(srcType), baseSize))
            : LLVM::ConstantOp::create(rewriter, loc, dstType, baseSize);

    // Shift `Base` left by [sizeof(Base) - (Count + Offset)], so that the bit
    // at Offset + Count - 1 is the most significant bit now.
    Value countPlusOffset =
        LLVM::AddOp::create(rewriter, loc, dstType, count, offset);
    Value amountToShiftLeft =
        LLVM::SubOp::create(rewriter, loc, dstType, size, countPlusOffset);
    Value baseShiftedLeft = LLVM::ShlOp::create(
        rewriter, loc, dstType, op.getBase(), amountToShiftLeft);

    // Shift the result right, filling the bits with the sign bit.
    Value amountToShiftRight =
        LLVM::AddOp::create(rewriter, loc, dstType, offset, amountToShiftLeft);
    Value result = LLVM::AShrOp::create(rewriter, loc, dstType, baseShiftedLeft,
                                        amountToShiftRight);

    // Count 0 shifts by Size (poison in LLVM); the spec requires 0 then.
    Value zero = createIntegerConstant(loc, srcType, dstType, rewriter,
                                       rewriter.getIntegerAttr(integerType, 0));
    Type i1Type = rewriter.getI1Type();
    auto vecSrcType = dyn_cast<VectorType>(srcType);
    Type cmpType =
        vecSrcType ? VectorType::get(vecSrcType.getShape(), i1Type) : i1Type;
    Value countIsZero = LLVM::ICmpOp::create(
        rewriter, loc, cmpType, LLVM::ICmpPredicate::eq, count, zero);
    rewriter.replaceOpWithNewOp<LLVM::SelectOp>(op, dstType, countIsZero, zero,
                                                result);
    return success();
  }
};

class BitFieldUExtractPattern
    : public SPIRVToLLVMConversion<spirv::BitFieldUExtractOp> {
public:
  using SPIRVToLLVMConversion<spirv::BitFieldUExtractOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::BitFieldUExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = op.getType();
    auto dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    Location loc = op.getLoc();

    // Process `Offset` and `Count`: broadcast and extend/truncate if needed.
    Value offset = processCountOrOffset(loc, op.getOffset(), srcType, dstType,
                                        *getTypeConverter(), rewriter);
    Value count = processCountOrOffset(loc, op.getCount(), srcType, dstType,
                                       *getTypeConverter(), rewriter);

    // Low mask [0, Count - 1]; `Size - Count` is in range for Count >= 1.
    auto elementType = cast<IntegerType>(getElementTypeOrSelf(srcType));
    Value minusOne = createConstantAllBitsSet(loc, srcType, dstType, rewriter);
    Value size = createIntegerConstant(
        loc, srcType, dstType, rewriter,
        rewriter.getIntegerAttr(elementType, getBitWidth(srcType)));
    Value sizeMinusCount =
        LLVM::SubOp::create(rewriter, loc, dstType, size, count);
    Value mask =
        LLVM::LShrOp::create(rewriter, loc, dstType, minusOne, sizeMinusCount);

    // Shift `Base` by `Offset` and apply the mask on it.
    Value shiftedBase =
        LLVM::LShrOp::create(rewriter, loc, dstType, op.getBase(), offset);
    Value result =
        LLVM::AndOp::create(rewriter, loc, dstType, shiftedBase, mask);

    // Count 0 shifts by Size (poison in LLVM); the spec requires 0 then.
    Value zero = createIntegerConstant(loc, srcType, dstType, rewriter,
                                       rewriter.getIntegerAttr(elementType, 0));
    Type i1Type = rewriter.getI1Type();
    auto vecSrcType = dyn_cast<VectorType>(srcType);
    Type cmpType =
        vecSrcType ? VectorType::get(vecSrcType.getShape(), i1Type) : i1Type;
    Value countIsZero = LLVM::ICmpOp::create(
        rewriter, loc, cmpType, LLVM::ICmpPredicate::eq, count, zero);
    rewriter.replaceOpWithNewOp<LLVM::SelectOp>(op, dstType, countIsZero, zero,
                                                result);
    return success();
  }
};

class BranchConversionPattern : public SPIRVToLLVMConversion<spirv::BranchOp> {
public:
  using SPIRVToLLVMConversion<spirv::BranchOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::BranchOp branchOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::BrOp>(branchOp, adaptor.getOperands(),
                                            branchOp.getTarget());
    return success();
  }
};

class BranchConditionalConversionPattern
    : public SPIRVToLLVMConversion<spirv::BranchConditionalOp> {
public:
  using SPIRVToLLVMConversion<
      spirv::BranchConditionalOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::BranchConditionalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // If branch weights exist, map them to 32-bit integer vector.
    DenseI32ArrayAttr branchWeights = nullptr;
    if (auto weights = op.getBranchWeights()) {
      SmallVector<int32_t> weightValues;
      for (auto weight : weights->getAsRange<IntegerAttr>())
        weightValues.push_back(weight.getInt());
      branchWeights = DenseI32ArrayAttr::get(getContext(), weightValues);
    }

    rewriter.replaceOpWithNewOp<LLVM::CondBrOp>(
        op, adaptor.getCondition(), adaptor.getTrueTargetOperands(),
        adaptor.getFalseTargetOperands(), branchWeights, op.getTrueBlock(),
        op.getFalseBlock());
    return success();
  }
};

class SwitchConversionPattern : public SPIRVToLLVMConversion<spirv::SwitchOp> {
public:
  using SPIRVToLLVMConversion<spirv::SwitchOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::SwitchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Literals have the selector type, which may be signed or unsigned. Retype
    // them to the signless converted selector type.
    DenseIntElementsAttr caseValues;
    if (std::optional<DenseIntElementsAttr> literals = op.getLiterals())
      caseValues = cast<DenseIntElementsAttr>(
          literals->bitcast(adaptor.getSelector().getType()));
    if (!caseValues && !op.getTargets().empty())
      return rewriter.notifyMatchFailure(op, "targets without literals");

    rewriter.replaceOpWithNewOp<LLVM::SwitchOp>(
        op, adaptor.getSelector(), op.getDefaultTarget(),
        adaptor.getDefaultOperands(), caseValues, op.getTargets(),
        adaptor.getTargetOperands());
    return success();
  }
};

class CompositeConstructPattern
    : public SPIRVToLLVMConversion<spirv::CompositeConstructOp> {
public:
  using SPIRVToLLVMConversion<
      spirv::CompositeConstructOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CompositeConstructOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value result = LLVM::PoisonOp::create(rewriter, loc, dstType);
    if (!isa<VectorType>(dstType)) {
      for (auto [index, constituent] :
           llvm::enumerate(adaptor.getConstituents()))
        result = LLVM::InsertValueOp::create(
            rewriter, loc, result, constituent,
            ArrayRef<int64_t>{static_cast<int64_t>(index)});
      rewriter.replaceOp(op, result);
      return success();
    }

    unsigned position = 0;
    auto insert = [&](Value element) {
      Value index = createI32ConstantOf(loc, rewriter, position++);
      result = LLVM::InsertElementOp::create(rewriter, loc, dstType, result,
                                             element, index);
    };
    for (Value constituent : adaptor.getConstituents()) {
      auto vecType = dyn_cast<VectorType>(constituent.getType());
      if (!vecType) {
        insert(constituent);
        continue;
      }
      for (unsigned i : llvm::seq<unsigned>(vecType.getNumElements())) {
        Value index = createI32ConstantOf(loc, rewriter, i);
        insert(LLVM::ExtractElementOp::create(
            rewriter, loc, vecType.getElementType(), constituent, index));
      }
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Converts `spirv.getCompositeExtract` to `llvm.extractvalue` if the container
/// type is an aggregate type (struct or array). Otherwise, converts to
/// `llvm.extractelement` that operates on vectors.
class CompositeExtractPattern
    : public SPIRVToLLVMConversion<spirv::CompositeExtractOp> {
public:
  using SPIRVToLLVMConversion<spirv::CompositeExtractOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CompositeExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Type containerType = op.getComposite().getType();
    if (isa<VectorType>(containerType)) {
      Location loc = op.getLoc();
      IntegerAttr value = cast<IntegerAttr>(op.getIndices()[0]);
      Value index = createI32ConstantOf(loc, rewriter, value.getInt());
      rewriter.replaceOpWithNewOp<LLVM::ExtractElementOp>(
          op, dstType, adaptor.getComposite(), index);
      return success();
    }

    rewriter.replaceOpWithNewOp<LLVM::ExtractValueOp>(
        op, adaptor.getComposite(),
        LLVM::convertArrayToIndices(op.getIndices()));
    return success();
  }
};

/// Converts `spirv.getCompositeInsert` to `llvm.insertvalue` if the container
/// type is an aggregate type (struct or array). Otherwise, converts to
/// `llvm.insertelement` that operates on vectors.
class CompositeInsertPattern
    : public SPIRVToLLVMConversion<spirv::CompositeInsertOp> {
public:
  using SPIRVToLLVMConversion<spirv::CompositeInsertOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CompositeInsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Type containerType = op.getComposite().getType();
    if (isa<VectorType>(containerType)) {
      Location loc = op.getLoc();
      IntegerAttr value = cast<IntegerAttr>(op.getIndices()[0]);
      Value index = createI32ConstantOf(loc, rewriter, value.getInt());
      rewriter.replaceOpWithNewOp<LLVM::InsertElementOp>(
          op, dstType, adaptor.getComposite(), adaptor.getObject(), index);
      return success();
    }

    rewriter.replaceOpWithNewOp<LLVM::InsertValueOp>(
        op, adaptor.getComposite(), adaptor.getObject(),
        LLVM::convertArrayToIndices(op.getIndices()));
    return success();
  }
};

/// Converts `spirv.CopyObject` by forwarding its operand.
class CopyObjectPattern : public SPIRVToLLVMConversion<spirv::CopyObjectOp> {
public:
  using SPIRVToLLVMConversion<spirv::CopyObjectOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CopyObjectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getOperand());
    return success();
  }
};

/// Converts SPIR-V operations that have straightforward LLVM equivalent
/// into LLVM dialect operations.
template <typename SPIRVOp, typename LLVMOp>
class DirectConversionPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    typename LLVMOp::Properties properties{};
    SmallVector<NamedAttribute> discardableAttrs;
    if (failed(collectAttrsForConversion<LLVMOp>(op, properties,
                                                 discardableAttrs)))
      return failure();
    rewriter.template replaceOpWithNewOp<LLVMOp>(
        op, dstType, adaptor.getOperands(), properties, discardableAttrs);
    return success();
  }
};

/// Converts SPIR-V extended arithmetic ops (`spirv.IAddCarry`,
/// `spirv.ISubBorrow`) that produce a two-member struct of {low-order bits,
/// carry/borrow} into the matching LLVM `*.with.overflow` intrinsic. The
/// intrinsic yields an `i1` carry/borrow, which is zero-extended to the full
/// component width and re-packed into the SPIR-V result struct.
template <typename SPIRVOp, typename LLVMOp>
class ArithmeticWithOverflowPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Type operandType = adaptor.getOperand1().getType();
    Type overflowType = rewriter.getI1Type();
    if (auto vecType = dyn_cast<VectorType>(operandType))
      overflowType = VectorType::get(vecType.getShape(), overflowType);

    Type intrType = LLVM::LLVMStructType::getLiteral(
        rewriter.getContext(), {operandType, overflowType});
    Value intrResult = LLVMOp::create(
        rewriter, loc, intrType, adaptor.getOperand1(), adaptor.getOperand2());
    Value lowBits = LLVM::ExtractValueOp::create(rewriter, loc, intrResult, 0);
    Value overflow = LLVM::ExtractValueOp::create(rewriter, loc, intrResult, 1);
    overflow = LLVM::ZExtOp::create(rewriter, loc, operandType, overflow);

    Value result = LLVM::PoisonOp::create(rewriter, loc, dstType);
    result = LLVM::InsertValueOp::create(rewriter, loc, result, lowBits,
                                         ArrayRef<int64_t>{0});
    result = LLVM::InsertValueOp::create(rewriter, loc, result, overflow,
                                         ArrayRef<int64_t>{1});
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Converts `spirv.SMulExtended` and `spirv.UMulExtended` by multiplying
/// operands extended to twice the width and packing the low and high halves
/// into the SPIR-V result struct.
template <typename SPIRVOp, typename LLVMExtOp>
class MulExtendedPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Type operandType = adaptor.getOperand1().getType();
    unsigned bitwidth = getLLVMTypeBitWidth(operandType);
    IntegerType wideElemType = rewriter.getIntegerType(bitwidth * 2);
    Type wideType = wideElemType;
    if (auto vecType = dyn_cast<VectorType>(operandType))
      wideType = VectorType::get(vecType.getShape(), wideElemType);

    Value lhs =
        LLVMExtOp::create(rewriter, loc, wideType, adaptor.getOperand1());
    Value rhs =
        LLVMExtOp::create(rewriter, loc, wideType, adaptor.getOperand2());
    Value mul = LLVM::MulOp::create(rewriter, loc, wideType, lhs, rhs);
    Value low = LLVM::TruncOp::create(rewriter, loc, operandType, mul);
    Value shift =
        createIntegerConstant(loc, wideType, wideType, rewriter,
                              rewriter.getIntegerAttr(wideElemType, bitwidth));
    Value high = LLVM::LShrOp::create(rewriter, loc, mul, shift);
    high = LLVM::TruncOp::create(rewriter, loc, operandType, high);

    Value result = LLVM::PoisonOp::create(rewriter, loc, dstType);
    result = LLVM::InsertValueOp::create(rewriter, loc, result, low,
                                         ArrayRef<int64_t>{0});
    result = LLVM::InsertValueOp::create(rewriter, loc, result, high,
                                         ArrayRef<int64_t>{1});
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Erases `spirv.EntryPoint`. The function of a Kernel entry point gets the
/// `spir_kernel` calling convention if it is already converted.
class EntryPointPattern : public SPIRVToLLVMConversion<spirv::EntryPointOp> {
public:
  using SPIRVToLLVMConversion<spirv::EntryPointOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::EntryPointOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // SPIR-V forbids calling entry points, so call sites keep the default CC.
    if (op.getExecutionModel() == spirv::ExecutionModel::Kernel) {
      if (auto fn = SymbolTable::lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(
              op, op.getFnAttr())) {
        if (fn.getNumArguments() != 0 &&
            fn.getArgAttr(0, LLVM::LLVMDialect::getStructRetAttrName()))
          return rewriter.notifyMatchFailure(
              op, "LLVM does not allow sret on kernels");
        rewriter.modifyOpInPlace(
            fn, [&] { fn.setCConv(LLVM::cconv::CConv::SPIR_KERNEL); });
      }
    }
    rewriter.eraseOp(op);
    return success();
  }
};

/// Converts `spirv.ExecutionMode` and `spirv.ExecutionModeId` into a global
/// struct constant that holds execution mode information.
template <typename SPIRVOp>
class ExecutionModePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ArrayRef<Attribute> values = op.getValues().getValue();
    std::string targetTypeSuffix;
    if constexpr (std::is_same_v<SPIRVOp, spirv::ExecutionModeIdOp>) {
      if (op.getExecutionMode() != spirv::ExecutionMode::FPFastMathDefault)
        return rewriter.notifyMatchFailure(op, "unsupported execution mode");
      // Name the global after the Target Type, an entry point may have one
      // FPFastMathDefault per float type.
      llvm::raw_string_ostream(targetTypeSuffix)
          << "_" << cast<TypeAttr>(values.front()).getValue();
      values = values.drop_front();
    }

    // First, create the global struct's name that would be associated with
    // this entry point's execution mode. We set it to be:
    //   __spv__{SPIR-V module name}_{function name}_execution_mode_info_{mode}
    // with a `_{N}` suffix if taken, as some modes may repeat per entry point.
    ModuleOp moduleOp = op->template getParentOfType<ModuleOp>();
    spirv::ExecutionModeAttr executionModeAttr = op.getExecutionModeAttr();
    std::string moduleName;
    if (moduleOp.getName().has_value())
      moduleName = "_" + moduleOp.getName()->str();
    else
      moduleName = "";
    std::string executionModeInfoName = llvm::formatv(
        "__spv_{0}_{1}_execution_mode_info_{2}{3}", moduleName,
        op.getFn().str(), static_cast<uint32_t>(executionModeAttr.getValue()),
        targetTypeSuffix);
    if (moduleOp.lookupSymbol(executionModeInfoName)) {
      unsigned uniquingCounter = 0;
      executionModeInfoName =
          SymbolTable::generateSymbolName<64>(
              executionModeInfoName,
              [&](StringRef name) { return moduleOp.lookupSymbol(name); },
              uniquingCounter)
              .str();
    }

    MLIRContext *context = rewriter.getContext();
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(moduleOp.getBody());

    // Create a struct type, corresponding to the C struct below.
    // struct {
    //   int32_t executionMode;
    //   int32_t values[];          // optional values
    // };
    auto llvmI32Type = IntegerType::get(context, 32);
    SmallVector<Type, 2> fields;
    fields.push_back(llvmI32Type);
    if (!values.empty()) {
      auto arrayType = LLVM::LLVMArrayType::get(llvmI32Type, values.size());
      fields.push_back(arrayType);
    }
    auto structType = LLVM::LLVMStructType::getLiteral(context, fields);

    // Create `llvm.mlir.global` with initializer region containing one block.
    auto global = LLVM::GlobalOp::create(
        rewriter, UnknownLoc::get(context), structType, /*isConstant=*/true,
        LLVM::Linkage::External, executionModeInfoName, Attribute(),
        /*alignment=*/0);
    Location loc = global.getLoc();
    Region &region = global.getInitializerRegion();
    Block *block = rewriter.createBlock(&region);

    // Initialize the struct and set the execution mode value.
    rewriter.setInsertionPointToStart(block);
    Value structValue = LLVM::PoisonOp::create(rewriter, loc, structType);
    Value executionMode = LLVM::ConstantOp::create(
        rewriter, loc, llvmI32Type,
        rewriter.getI32IntegerAttr(
            static_cast<uint32_t>(executionModeAttr.getValue())));
    SmallVector<int64_t> position{0};
    structValue = LLVM::InsertValueOp::create(rewriter, loc, structValue,
                                              executionMode, position);

    // Insert extra operands if they exist into execution mode info struct.
    for (unsigned i = 0, e = values.size(); i < e; ++i) {
      auto attr = values[i];
      Value entry = LLVM::ConstantOp::create(rewriter, loc, llvmI32Type, attr);
      structValue = LLVM::InsertValueOp::create(
          rewriter, loc, structValue, entry, ArrayRef<int64_t>({1, i}));
    }
    LLVM::ReturnOp::create(rewriter, loc, ArrayRef<Value>({structValue}));
    rewriter.eraseOp(op);
    return success();
  }
};

/// Converts `spirv.GlobalVariable` to `llvm.mlir.global`. Note that SPIR-V
/// global returns a pointer, whereas in LLVM dialect the global holds an actual
/// value. This difference is handled by `spirv.mlir.addressof` and
/// `llvm.mlir.addressof`ops that both return a pointer.
class GlobalVariablePattern
    : public SPIRVToLLVMConversion<spirv::GlobalVariableOp> {
public:
  template <typename... Args>
  GlobalVariablePattern(spirv::ClientAPI clientAPI, Args &&...args)
      : SPIRVToLLVMConversion<spirv::GlobalVariableOp>(
            std::forward<Args>(args)...),
        clientAPI(clientAPI) {}

  LogicalResult
  matchAndRewrite(spirv::GlobalVariableOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Currently, there is no support of initialization with a constant value in
    // SPIR-V dialect. Specialization constants are not considered as well.
    if (op.getInitializer())
      return failure();

    auto srcType = dyn_cast<spirv::PointerType>(op.getType());
    if (!srcType)
      return rewriter.notifyMatchFailure(op, "untyped pointer not supported");
    auto dstType = getTypeConverter()->convertType(srcType.getPointeeType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    // Input, Output and Private have one copy per invocation but lower to a
    // single global.
    // This is okay because multiple invocations are not supported yet.
    auto storageClass = srcType.getStorageClass();
    switch (storageClass) {
    case spirv::StorageClass::CrossWorkgroup:
    case spirv::StorageClass::Input:
    case spirv::StorageClass::Private:
    case spirv::StorageClass::Output:
    case spirv::StorageClass::StorageBuffer:
    case spirv::StorageClass::UniformConstant:
    case spirv::StorageClass::Workgroup:
      break;
    default:
      return failure();
    }

    // LLVM dialect spec: "If the global value is a constant, storing into it is
    // not allowed.". This corresponds to SPIR-V 'Input' and 'UniformConstant'
    // storage class that is read-only.
    bool isConstant = (storageClass == spirv::StorageClass::Input) ||
                      (storageClass == spirv::StorageClass::UniformConstant);
    // SPIR-V spec: "By default, functions and global variables are private to a
    // module and cannot be accessed by other modules. However, a module may be
    // written to export or import functions and global (module scope)
    // variables.". Therefore, map 'Private' and 'Workgroup' storage classes to
    // private linkage, the others to external linkage.
    auto linkage = storageClass == spirv::StorageClass::Private ||
                           storageClass == spirv::StorageClass::Workgroup
                       ? LLVM::Linkage::Private
                       : LLVM::Linkage::External;
    StringAttr locationAttrName = op.getLocationAttrName();
    IntegerAttr locationAttr = op.getLocationAttr();
    auto newGlobalOp = rewriter.replaceOpWithNewOp<LLVM::GlobalOp>(
        op, dstType, isConstant, linkage, op.getSymName(), Attribute(),
        /*alignment=*/0, storageClassToAddressSpace(clientAPI, storageClass));

    // Attach location attribute if applicable
    if (locationAttr)
      newGlobalOp->setDiscardableAttr(locationAttrName, locationAttr);

    return success();
  }

private:
  spirv::ClientAPI clientAPI;
};

/// Converts SPIR-V cast ops that do not have straightforward LLVM
/// equivalent in LLVM dialect.
template <typename SPIRVOp, typename LLVMExtOp, typename LLVMTruncOp>
class IndirectCastPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Type fromType = op.getOperand().getType();
    Type toType = op.getType();

    auto dstType = this->getTypeConverter()->convertType(toType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    if (getBitWidth(fromType) < getBitWidth(toType)) {
      rewriter.template replaceOpWithNewOp<LLVMExtOp>(op, dstType,
                                                      adaptor.getOperands());
      return success();
    }
    if (getBitWidth(fromType) > getBitWidth(toType)) {
      rewriter.template replaceOpWithNewOp<LLVMTruncOp>(op, dstType,
                                                        adaptor.getOperands());
      return success();
    }
    return failure();
  }
};

template <typename SPIRVOp>
class FunctionCallPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  FunctionCallPattern(MLIRContext *context,
                      const LLVMTypeConverter &typeConverter,
                      SymbolTableCollection *symbolTables = nullptr)
      : SPIRVToLLVMConversion<SPIRVOp>(context, typeConverter),
        symbolTables(symbolTables) {}

  LogicalResult
  matchAndRewrite(SPIRVOp callOp, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LLVM::CallOp::Properties properties{};
    SmallVector<NamedAttribute> discardableAttrs;
    if (failed(collectAttrsForConversion<LLVM::CallOp>(callOp, properties,
                                                       discardableAttrs)))
      return failure();
    properties.operandSegmentSizes = {
        static_cast<int32_t>(adaptor.getOperands().size()), 0};
    properties.op_bundle_sizes = rewriter.getDenseI32ArrayAttr({});
    if constexpr (std::is_same_v<SPIRVOp, spirv::FunctionCallOp>)
      if (failed(setCalleeAttrs(callOp, properties)))
        return rewriter.notifyMatchFailure(callOp, "type conversion failed");

    if (callOp.getNumResults() == 0) {
      rewriter.replaceOpWithNewOp<LLVM::CallOp>(callOp, TypeRange(),
                                                adaptor.getOperands(),
                                                properties, discardableAttrs);
      return success();
    }

    // Function returns a single result.
    Type dstType = this->getTypeConverter()->convertType(callOp.getType(0));
    if (!dstType)
      return rewriter.notifyMatchFailure(callOp, "type conversion failed");
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        callOp, dstType, adaptor.getOperands(), properties, discardableAttrs);
    return success();
  }

private:
  /// ABI attributes must match the callee, which may be converted already.
  LogicalResult setCalleeAttrs(spirv::FunctionCallOp callOp,
                               LLVM::CallOp::Properties &properties) const {
    Operation *callee = callOp.resolveCallableInTable(symbolTables);
    FailureOr<ArrayAttr> argAttrs = ArrayAttr(), resAttrs = ArrayAttr();
    if (auto funcOp = dyn_cast_or_null<spirv::FuncOp>(callee)) {
      const TypeConverter &converter = *this->getTypeConverter();
      argAttrs = convertFuncParamAttrs(funcOp.getArgAttrsAttr(),
                                       funcOp.getArgumentTypes(), converter);
      resAttrs = convertFuncParamAttrs(funcOp.getResAttrsAttr(),
                                       funcOp.getResultTypes(), converter);
    } else if (auto funcOp = dyn_cast_or_null<LLVM::LLVMFuncOp>(callee)) {
      argAttrs = funcOp.getArgAttrsAttr();
      resAttrs = funcOp.getResAttrsAttr();
    }
    if (failed(argAttrs) || failed(resAttrs))
      return failure();
    properties.arg_attrs = *argAttrs;
    properties.res_attrs = *resAttrs;
    return success();
  }

  SymbolTableCollection *symbolTables;
};

/// Converts SPIR-V floating-point comparisons to llvm.fcmp "predicate"
template <typename SPIRVOp, LLVM::FCmpPredicate predicate>
class FComparePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    rewriter.template replaceOpWithNewOp<LLVM::FCmpOp>(
        op, dstType, predicate, op.getOperand1(), op.getOperand2());
    return success();
  }
};

/// Converts SPIR-V integer comparisons to llvm.icmp "predicate"
template <typename SPIRVOp, LLVM::ICmpPredicate predicate>
class IComparePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    rewriter.template replaceOpWithNewOp<LLVM::ICmpOp>(
        op, dstType, predicate, adaptor.getOperand1(), adaptor.getOperand2());
    return success();
  }
};

/// Converts SPIR-V floating-point classification ops (`spirv.IsInf`,
/// `spirv.IsNan`, `spirv.IsFinite`, `spirv.IsNormal`) to
/// `llvm.intr.is.fpclass` with the matching `llvm::FPClassTest` mask. The
/// intrinsic tests the operand per component, like the SPIR-V ops, and yields
/// `i1` or a vector of `i1`.
template <typename SPIRVOp, llvm::FPClassTest classMask>
class FPClassPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    rewriter.template replaceOpWithNewOp<LLVM::IsFPClass>(
        op, dstType, adaptor.getOperand(), classMask);
    return success();
  }
};

template <typename SPIRVOp>
class InverseSqrtPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = op.getType();
    auto dstType = this->getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value one = createFPConstant(loc, srcType, dstType, rewriter, 1.0);
    Value sqrt = LLVM::SqrtOp::create(rewriter, loc, dstType, op.getOperand());
    rewriter.template replaceOpWithNewOp<LLVM::FDivOp>(op, dstType, one, sqrt);
    return success();
  }
};

/// Converts `spirv.VectorTimesScalar` to a broadcast of the scalar followed by
/// an `llvm.fmul`.
class VectorTimesScalarPattern
    : public SPIRVToLLVMConversion<spirv::VectorTimesScalarOp> {
public:
  using SPIRVToLLVMConversion<
      spirv::VectorTimesScalarOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::VectorTimesScalarOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = op.getType();
    Type dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    unsigned numElements = op.getVector().getType().getNumElements();
    Value broadcasted = broadcast(op.getLoc(), adaptor.getScalar(), numElements,
                                  *getTypeConverter(), rewriter);
    rewriter.replaceOpWithNewOp<LLVM::FMulOp>(op, dstType, adaptor.getVector(),
                                              broadcasted);
    return success();
  }
};

/// Converts `spirv.Dot` to `llvm.fmul` followed by an ordered
/// `llvm.intr.vector.reduce.fadd`.
class DotPattern : public SPIRVToLLVMConversion<spirv::DotOp> {
public:
  using SPIRVToLLVMConversion<spirv::DotOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value mul = LLVM::FMulOp::create(rewriter, loc, adaptor.getVector1(),
                                     adaptor.getVector2());
    // -0.0 is the identity of fadd.
    Value start = createFPConstant(loc, op.getType(), dstType, rewriter, -0.0);
    rewriter.replaceOpWithNewOp<LLVM::vector_reduce_fadd>(op, dstType, start,
                                                          mul);
    return success();
  }
};

/// Converts `spirv.SNegate` to `0 - x`.
class SNegatePattern : public SPIRVToLLVMConversion<spirv::SNegateOp> {
public:
  using SPIRVToLLVMConversion<spirv::SNegateOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::SNegateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = op.getType();
    Type dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    IntegerAttr zeroAttr = rewriter.getIntegerAttr(
        cast<IntegerType>(getElementTypeOrSelf(srcType)), 0);
    Value zero =
        createIntegerConstant(loc, srcType, dstType, rewriter, zeroAttr);
    rewriter.replaceOpWithNewOp<LLVM::SubOp>(op, dstType, zero,
                                             adaptor.getOperand());
    return success();
  }
};

/// Converts the GL and CL clamp ops into a nested min/max sequence, following
/// the op semantics `min(max(x, minVal), maxVal)`.
template <typename SPIRVOp, typename LLVMMinOp, typename LLVMMaxOp>
class ClampPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value max = LLVMMaxOp::create(rewriter, loc, dstType, adaptor.getX(),
                                  adaptor.getY());
    rewriter.template replaceOpWithNewOp<LLVMMinOp>(op, dstType, max,
                                                    adaptor.getZ());
    return success();
  }
};

/// Converts `spirv.FMod` to `x - y * floor(x / y)`. The SPIR-V op requires the
/// result to take the sign of the divisor, whereas `llvm.frem` keeps the sign
/// of the dividend, so `frem` cannot be used directly.
class FModPattern : public SPIRVToLLVMConversion<spirv::FModOp> {
public:
  using SPIRVToLLVMConversion<spirv::FModOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::FModOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value lhs = adaptor.getOperand1();
    Value rhs = adaptor.getOperand2();
    Value div = LLVM::FDivOp::create(rewriter, loc, dstType, lhs, rhs);
    Value floored = LLVM::FFloorOp::create(rewriter, loc, dstType, div);
    Value scaled = LLVM::FMulOp::create(rewriter, loc, dstType, rhs, floored);
    rewriter.replaceOpWithNewOp<LLVM::FSubOp>(op, dstType, lhs, scaled);
    return success();
  }
};

/// Converts `spirv.SMod` to a signed remainder corrected to take the sign of
/// the divisor. `llvm.srem` keeps the sign of the dividend, so the result is
/// adjusted by adding the divisor when the remainder is non-zero and its sign
/// differs from the divisor's.
class SModPattern : public SPIRVToLLVMConversion<spirv::SModOp> {
public:
  using SPIRVToLLVMConversion<spirv::SModOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::SModOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = op.getType();
    Type dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value lhs = adaptor.getOperand1();
    Value rhs = adaptor.getOperand2();
    Type i1Type = rewriter.getI1Type();
    auto vecSrcType = dyn_cast<VectorType>(srcType);
    Type cmpType =
        vecSrcType ? VectorType::get(vecSrcType.getShape(), i1Type) : i1Type;

    Value rem = LLVM::SRemOp::create(rewriter, loc, dstType, lhs, rhs);
    IntegerAttr zeroAttr = rewriter.getIntegerAttr(
        cast<IntegerType>(getElementTypeOrSelf(srcType)), 0);
    Value zero =
        createIntegerConstant(loc, srcType, dstType, rewriter, zeroAttr);

    Value remNonZero = LLVM::ICmpOp::create(rewriter, loc, cmpType,
                                            LLVM::ICmpPredicate::ne, rem, zero);
    Value remNeg = LLVM::ICmpOp::create(rewriter, loc, cmpType,
                                        LLVM::ICmpPredicate::slt, rem, zero);
    Value rhsNeg = LLVM::ICmpOp::create(rewriter, loc, cmpType,
                                        LLVM::ICmpPredicate::slt, rhs, zero);
    Value signMismatch =
        LLVM::XOrOp::create(rewriter, loc, cmpType, remNeg, rhsNeg);
    Value needsAdjust =
        LLVM::AndOp::create(rewriter, loc, cmpType, remNonZero, signMismatch);

    Value adjusted = LLVM::AddOp::create(rewriter, loc, dstType, rem, rhs);
    rewriter.replaceOpWithNewOp<LLVM::SelectOp>(op, dstType, needsAdjust,
                                                adjusted, rem);
    return success();
  }
};

/// Converts `spirv.Load` and `spirv.Store` to LLVM dialect.
template <typename SPIRVOp>
class LoadStorePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    using spirv::MemoryAccess;
    constexpr MemoryAccess supportedMask = MemoryAccess::Aligned |
                                           MemoryAccess::Volatile |
                                           MemoryAccess::Nontemporal;
    MemoryAccess memoryAccess =
        op.getMemoryAccess().value_or(MemoryAccess::None);
    if ((memoryAccess & ~supportedMask) != MemoryAccess::None)
      return rewriter.notifyMatchFailure(
          op, "unsupported memory access attributes");

    unsigned alignment = op.getAlignment().value_or(0);
    bool isVolatile =
        spirv::bitEnumContainsAny(memoryAccess, MemoryAccess::Volatile);
    bool isNonTemporal =
        spirv::bitEnumContainsAny(memoryAccess, MemoryAccess::Nontemporal);
    return replaceWithLoadOrStore(op, adaptor.getOperands(), rewriter,
                                  *this->getTypeConverter(), alignment,
                                  isVolatile, isNonTemporal);
  }
};

/// Converts `spirv.CopyMemory` to `llvm.intr.memcpy`.
class CopyMemoryPattern : public SPIRVToLLVMConversion<spirv::CopyMemoryOp> {
public:
  using SPIRVToLLVMConversion<spirv::CopyMemoryOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CopyMemoryOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type pointeeType =
        cast<spirv::PointerType>(op.getTarget().getType()).getPointeeType();
    // The op verifier does not reject runtime arrays, so check here. Note that
    // a struct containing a runtime array still converts to an LLVM type with
    // a well-defined (but meaningless here) size.
    if (containsRuntimeArray(pointeeType))
      return rewriter.notifyMatchFailure(op, "pointee has no static size");

    Type dstPointeeType = getTypeConverter()->convertType(pointeeType);
    if (!dstPointeeType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    // SPIR-V types have no scalable components, so the size is always fixed.
    uint64_t byteSize =
        DataLayout::closest(op).getTypeSize(dstPointeeType).getFixedValue();

    // In SPIR-V < 1.4, a single memory-operands mask applies to both Target
    // and Source; in SPIR-V >= 1.4, a second mask (if present) applies to
    // Source while the first applies to Target.
    using spirv::MemoryAccess;
    constexpr MemoryAccess supportedMask = MemoryAccess::Aligned |
                                           MemoryAccess::Volatile |
                                           MemoryAccess::Nontemporal;
    MemoryAccess targetAccess =
        op.getMemoryAccess().value_or(MemoryAccess::None);
    bool hasSourceAccess = op.getSourceMemoryAccess().has_value();
    MemoryAccess sourceAccess =
        hasSourceAccess ? *op.getSourceMemoryAccess() : targetAccess;
    if (((targetAccess | sourceAccess) & ~supportedMask) != MemoryAccess::None)
      return rewriter.notifyMatchFailure(
          op, "unsupported memory access attributes");

    bool isVolatile = spirv::bitEnumContainsAny(targetAccess | sourceAccess,
                                                MemoryAccess::Volatile);
    uint32_t targetAlign =
        spirv::bitEnumContainsAny(targetAccess, MemoryAccess::Aligned)
            ? op.getAlignment().value_or(0)
            : 0;
    uint32_t sourceAlign =
        spirv::bitEnumContainsAny(sourceAccess, MemoryAccess::Aligned)
            ? (hasSourceAccess ? op.getSourceAlignment().value_or(0)
                               : targetAlign)
            : 0;

    Location loc = op.getLoc();
    Value size = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                          rewriter.getI64IntegerAttr(byteSize));
    auto memcpy = rewriter.replaceOpWithNewOp<LLVM::MemcpyOp>(
        op, adaptor.getTarget(), adaptor.getSource(), size, isVolatile);

    if (targetAlign || sourceAlign) {
      auto makeAlignDict = [&](uint32_t align) {
        if (!align)
          return rewriter.getDictionaryAttr({});
        return rewriter.getDictionaryAttr(
            {rewriter.getNamedAttr(LLVM::LLVMDialect::getAlignAttrName(),
                                   rewriter.getI64IntegerAttr(align))});
      };
      memcpy.setArgAttrsAttr(rewriter.getArrayAttr(
          {makeAlignDict(targetAlign), makeAlignDict(sourceAlign),
           rewriter.getDictionaryAttr({})}));
    }
    return success();
  }
};

/// Returns the syncscope that clang emits for `scope` on SPIR-V targets.
static std::optional<StringRef> getSyncScope(spirv::Scope scope) {
  switch (scope) {
  case spirv::Scope::CrossDevice:
    return "";
  case spirv::Scope::Device:
    return "device";
  case spirv::Scope::Workgroup:
    return "workgroup";
  case spirv::Scope::Subgroup:
    return "subgroup";
  case spirv::Scope::Invocation:
    return "singlethread";
  default:
    return std::nullopt;
  }
}

/// Maps only the ordering bits.
static LLVM::AtomicOrdering
getAtomicOrdering(spirv::MemorySemantics semantics) {
  using spirv::MemorySemantics;
  constexpr MemorySemantics orderingMask =
      MemorySemantics::Acquire | MemorySemantics::Release |
      MemorySemantics::AcquireRelease | MemorySemantics::SequentiallyConsistent;
  switch (semantics & orderingMask) {
  case MemorySemantics::None:
    return LLVM::AtomicOrdering::monotonic;
  case MemorySemantics::Acquire:
    return LLVM::AtomicOrdering::acquire;
  case MemorySemantics::Release:
    return LLVM::AtomicOrdering::release;
  case MemorySemantics::AcquireRelease:
    return LLVM::AtomicOrdering::acq_rel;
  case MemorySemantics::SequentiallyConsistent:
    return LLVM::AtomicOrdering::seq_cst;
  default:
    llvm_unreachable("verifier rejects multiple ordering bits");
  }
}

static bool isVolatile(spirv::MemorySemantics semantics) {
  return spirv::bitEnumContainsAny(semantics, spirv::MemorySemantics::Volatile);
}

template <typename SPIRVOp, LLVM::AtomicBinOp binOp>
class AtomicRMWPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<StringRef> syncScope = getSyncScope(op.getMemoryScope());
    if (!syncScope)
      return rewriter.notifyMatchFailure(op, "unsupported scope");

    Value value;
    if constexpr (llvm::is_one_of<SPIRVOp, spirv::AtomicIIncrementOp,
                                  spirv::AtomicIDecrementOp>::value) {
      Type dstType = this->getTypeConverter()->convertType(op.getType());
      if (!dstType)
        return rewriter.notifyMatchFailure(op, "type conversion failed");
      value = LLVM::ConstantOp::create(rewriter, op.getLoc(), dstType, 1);
    } else {
      value = adaptor.getValue();
    }

    rewriter.replaceOpWithNewOp<LLVM::AtomicRMWOp>(
        op, binOp, adaptor.getPointer(), value,
        getAtomicOrdering(op.getSemantics()), *syncScope,
        /*alignment=*/0, isVolatile(op.getSemantics()));
    return success();
  }
};

/// Weak is lowered as strong since SPIR-V gives both the same semantics.
template <typename SPIRVOp>
class AtomicCompareExchangePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<StringRef> syncScope = getSyncScope(op.getMemoryScope());
    LLVM::AtomicOrdering successOrdering =
        getAtomicOrdering(op.getEqualSemantics());
    LLVM::AtomicOrdering failureOrdering =
        getAtomicOrdering(op.getUnequalSemantics());
    if (!syncScope || failureOrdering == LLVM::AtomicOrdering::release ||
        failureOrdering == LLVM::AtomicOrdering::acq_rel)
      return rewriter.notifyMatchFailure(op, "unsupported scope or semantics");

    auto cmpXchg = LLVM::AtomicCmpXchgOp::create(
        rewriter, op.getLoc(), adaptor.getPointer(), adaptor.getComparator(),
        adaptor.getValue(), successOrdering, failureOrdering, *syncScope,
        /*alignment=*/0, /*isWeak=*/false,
        isVolatile(op.getEqualSemantics() | op.getUnequalSemantics()));
    rewriter.replaceOpWithNewOp<LLVM::ExtractValueOp>(op, cmpXchg, 0);
    return success();
  }
};

template <typename SPIRVOp>
class AtomicLoadStorePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool isLoad = std::is_same_v<SPIRVOp, spirv::AtomicLoadOp>;
    std::optional<StringRef> syncScope = getSyncScope(op.getMemoryScope());
    LLVM::AtomicOrdering ordering = getAtomicOrdering(op.getSemantics());
    LLVM::AtomicOrdering invalidOrdering =
        isLoad ? LLVM::AtomicOrdering::release : LLVM::AtomicOrdering::acquire;
    if (!syncScope || ordering == invalidOrdering ||
        ordering == LLVM::AtomicOrdering::acq_rel)
      return rewriter.notifyMatchFailure(op, "unsupported scope or semantics");

    // Atomic values are scalar integers or floats, aligned to their size.
    Type pointeeType =
        cast<spirv::PointerType>(op.getPointer().getType()).getPointeeType();
    unsigned alignment = pointeeType.getIntOrFloatBitWidth() / 8;

    if constexpr (isLoad) {
      Type dstType = this->getTypeConverter()->convertType(op.getType());
      if (!dstType)
        return rewriter.notifyMatchFailure(op, "type conversion failed");
      rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
          op, dstType, adaptor.getPointer(), alignment,
          isVolatile(op.getSemantics()), /*isNonTemporal=*/false,
          /*isInvariant=*/false, /*isInvariantGroup=*/false,
          /*isNoundef=*/false, ordering, *syncScope);
    } else {
      rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
          op, adaptor.getValue(), adaptor.getPointer(), alignment,
          isVolatile(op.getSemantics()), /*isNonTemporal=*/false,
          /*isInvariantGroup=*/false, ordering, *syncScope);
    }
    return success();
  }
};

/// Converts `spirv.Not` and `spirv.LogicalNot` into LLVM dialect.
template <typename SPIRVOp>
class NotPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp notOp, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = notOp.getType();
    auto dstType = this->getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(notOp, "type conversion failed");

    Location loc = notOp.getLoc();
    Value mask = createConstantAllBitsSet(loc, srcType, dstType, rewriter);
    rewriter.template replaceOpWithNewOp<LLVM::XOrOp>(notOp, dstType,
                                                      notOp.getOperand(), mask);
    return success();
  }
};

/// A template pattern that erases the given `SPIRVOp`.
template <typename SPIRVOp>
class ErasePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

class ReturnPattern : public SPIRVToLLVMConversion<spirv::ReturnOp> {
public:
  using SPIRVToLLVMConversion<spirv::ReturnOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::ReturnOp returnOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(returnOp, ArrayRef<Type>(),
                                                ArrayRef<Value>());
    return success();
  }
};

class ReturnValuePattern : public SPIRVToLLVMConversion<spirv::ReturnValueOp> {
public:
  using SPIRVToLLVMConversion<spirv::ReturnValueOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::ReturnValueOp returnValueOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(returnValueOp, ArrayRef<Type>(),
                                                adaptor.getOperands());
    return success();
  }
};

class UnreachablePattern : public SPIRVToLLVMConversion<spirv::UnreachableOp> {
public:
  using SPIRVToLLVMConversion<spirv::UnreachableOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::UnreachableOp unreachableOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<LLVM::UnreachableOp>(unreachableOp);
    return success();
  }
};

/// Converts `spirv.LifetimeStart` and `spirv.LifetimeStop`. The LLVM
/// intrinsics take no size and only accept an alloca, so markers on other
/// pointers or on part of an alloca are dropped.
template <typename SPIRVOp, typename LLVMOp>
class LifetimePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value ptr = adaptor.getPointer();
    auto alloca = ptr.getDefiningOp<LLVM::AllocaOp>();
    uint32_t size = op.getSize();
    if (alloca && (size == 0 || size == DataLayout::closest(op)
                                            .getTypeSize(alloca.getElemType())
                                            .getFixedValue()))
      rewriter.replaceOpWithNewOp<LLVMOp>(op, ptr);
    else
      rewriter.eraseOp(op);
    return success();
  }
};

static LLVM::LLVMFuncOp
lookupOrCreateSPIRVFn(Operation *symbolTable, StringRef name,
                      ArrayRef<Type> paramTypes, Type resultType,
                      bool convergent = true, bool isVarArg = false,
                      bool noReturn = false) {
  auto func = dyn_cast_or_null<LLVM::LLVMFuncOp>(
      SymbolTable::lookupSymbolIn(symbolTable, name));
  if (func)
    return func;

  OpBuilder b(symbolTable->getRegion(0));
  func = LLVM::LLVMFuncOp::create(
      b, symbolTable->getLoc(), name,
      LLVM::LLVMFunctionType::get(resultType, paramTypes, isVarArg));
  func.setCConv(LLVM::cconv::CConv::SPIR_FUNC);
  func.setConvergent(convergent);
  func.setNoUnwind(true);
  func.setWillReturn(!noReturn);
  func.setNoreturn(noReturn);
  return func;
}

static LLVM::CallOp createSPIRVBuiltinCall(Location loc, OpBuilder &builder,
                                           LLVM::LLVMFuncOp func,
                                           ValueRange args) {
  auto call = LLVM::CallOp::create(builder, loc, func, args);
  call.setCConv(func.getCConv());
  call.setConvergentAttr(func.getConvergentAttr());
  call.setNoUnwindAttr(func.getNoUnwindAttr());
  call.setWillReturnAttr(func.getWillReturnAttr());
  call.setNoreturnAttr(func.getNoreturnAttr());
  return call;
}

template <typename BarrierOpTy>
class ControlBarrierPattern : public SPIRVToLLVMConversion<BarrierOpTy> {
public:
  using OpAdaptor = typename SPIRVToLLVMConversion<BarrierOpTy>::OpAdaptor;

  using SPIRVToLLVMConversion<BarrierOpTy>::SPIRVToLLVMConversion;

  static constexpr StringRef getFuncName();

  LogicalResult
  matchAndRewrite(BarrierOpTy controlBarrierOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr StringRef funcName = getFuncName();
    Operation *symbolTable =
        controlBarrierOp->template getParentWithTrait<OpTrait::SymbolTable>();

    Type i32 = rewriter.getI32Type();

    Type voidTy = rewriter.getType<LLVM::LLVMVoidType>();
    LLVM::LLVMFuncOp func =
        lookupOrCreateSPIRVFn(symbolTable, funcName, {i32, i32, i32}, voidTy);

    Location loc = controlBarrierOp->getLoc();
    Value execution = LLVM::ConstantOp::create(
        rewriter, loc, i32, static_cast<int32_t>(adaptor.getExecutionScope()));
    Value memory = LLVM::ConstantOp::create(
        rewriter, loc, i32, static_cast<int32_t>(adaptor.getMemoryScope()));
    Value semantics = LLVM::ConstantOp::create(
        rewriter, loc, i32, static_cast<int32_t>(adaptor.getMemorySemantics()));

    auto call = createSPIRVBuiltinCall(loc, rewriter, func,
                                       {execution, memory, semantics});

    rewriter.replaceOp(controlBarrierOp, call);
    return success();
  }
};

class MemoryBarrierPattern
    : public SPIRVToLLVMConversion<spirv::MemoryBarrierOp> {
public:
  using SPIRVToLLVMConversion<spirv::MemoryBarrierOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::MemoryBarrierOp memoryBarrierOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Operation *symbolTable =
        memoryBarrierOp->getParentWithTrait<OpTrait::SymbolTable>();

    Type i32 = rewriter.getI32Type();

    Type voidTy = rewriter.getType<LLVM::LLVMVoidType>();
    LLVM::LLVMFuncOp func =
        lookupOrCreateSPIRVFn(symbolTable, "_Z21__spirv_MemoryBarrierii",
                              {i32, i32}, voidTy, /*convergent=*/false);

    Location loc = memoryBarrierOp->getLoc();
    Value memory = LLVM::ConstantOp::create(
        rewriter, loc, i32, static_cast<int32_t>(adaptor.getMemoryScope()));
    Value semantics = LLVM::ConstantOp::create(
        rewriter, loc, i32, static_cast<int32_t>(adaptor.getMemorySemantics()));

    auto call =
        createSPIRVBuiltinCall(loc, rewriter, func, {memory, semantics});

    rewriter.replaceOp(memoryBarrierOp, call);
    return success();
  }
};

namespace {

StringRef getTypeMangling(Type type, bool isSigned) {
  return llvm::TypeSwitch<Type, StringRef>(type)
      .Case([](Float16Type) { return "Dh"; })
      .Case([](Float32Type) { return "f"; })
      .Case([](Float64Type) { return "d"; })
      .Case([isSigned](IntegerType intTy) {
        switch (intTy.getWidth()) {
        case 1:
          return "b";
        case 8:
          return (isSigned) ? "a" : "c";
        case 16:
          return (isSigned) ? "s" : "t";
        case 32:
          return (isSigned) ? "i" : "j";
        case 64:
          return (isSigned) ? "l" : "m";
        default:
          llvm_unreachable("Unsupported integer width");
        }
      })
      .DefaultUnreachable("No mangling defined");
}

template <typename ReduceOp>
constexpr StringLiteral getGroupFuncName();

template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupIAddOp>() {
  return "_Z17__spirv_GroupIAddii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupFAddOp>() {
  return "_Z17__spirv_GroupFAddii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupSMinOp>() {
  return "_Z17__spirv_GroupSMinii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupUMinOp>() {
  return "_Z17__spirv_GroupUMinii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupFMinOp>() {
  return "_Z17__spirv_GroupFMinii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupSMaxOp>() {
  return "_Z17__spirv_GroupSMaxii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupUMaxOp>() {
  return "_Z17__spirv_GroupUMaxii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupFMaxOp>() {
  return "_Z17__spirv_GroupFMaxii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformIAddOp>() {
  return "_Z27__spirv_GroupNonUniformIAddii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformFAddOp>() {
  return "_Z27__spirv_GroupNonUniformFAddii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformIMulOp>() {
  return "_Z27__spirv_GroupNonUniformIMulii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformFMulOp>() {
  return "_Z27__spirv_GroupNonUniformFMulii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformSMinOp>() {
  return "_Z27__spirv_GroupNonUniformSMinii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformUMinOp>() {
  return "_Z27__spirv_GroupNonUniformUMinii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformFMinOp>() {
  return "_Z27__spirv_GroupNonUniformFMinii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformSMaxOp>() {
  return "_Z27__spirv_GroupNonUniformSMaxii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformUMaxOp>() {
  return "_Z27__spirv_GroupNonUniformUMaxii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformFMaxOp>() {
  return "_Z27__spirv_GroupNonUniformFMaxii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformBitwiseAndOp>() {
  return "_Z33__spirv_GroupNonUniformBitwiseAndii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformBitwiseOrOp>() {
  return "_Z32__spirv_GroupNonUniformBitwiseOrii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformBitwiseXorOp>() {
  return "_Z33__spirv_GroupNonUniformBitwiseXorii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformLogicalAndOp>() {
  return "_Z33__spirv_GroupNonUniformLogicalAndii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformLogicalOrOp>() {
  return "_Z32__spirv_GroupNonUniformLogicalOrii";
}
template <>
constexpr StringLiteral getGroupFuncName<spirv::GroupNonUniformLogicalXorOp>() {
  return "_Z33__spirv_GroupNonUniformLogicalXorii";
}
} // namespace

template <typename ReduceOp, bool Signed = false, bool NonUniform = false>
class GroupReducePattern : public SPIRVToLLVMConversion<ReduceOp> {
public:
  using SPIRVToLLVMConversion<ReduceOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(ReduceOp op, typename ReduceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Type retTy = op.getResult().getType();
    if (!retTy.isIntOrFloat()) {
      return failure();
    }
    SmallString<36> funcName = getGroupFuncName<ReduceOp>();
    funcName += getTypeMangling(retTy, false);

    Type i32Ty = rewriter.getI32Type();
    SmallVector<Type> paramTypes{i32Ty, i32Ty, retTy};
    if constexpr (NonUniform) {
      if (adaptor.getClusterSize()) {
        funcName += "j";
        paramTypes.push_back(i32Ty);
      }
    }

    Operation *symbolTable =
        op->template getParentWithTrait<OpTrait::SymbolTable>();

    LLVM::LLVMFuncOp func =
        lookupOrCreateSPIRVFn(symbolTable, funcName, paramTypes, retTy);

    Location loc = op.getLoc();
    Value scope = LLVM::ConstantOp::create(
        rewriter, loc, i32Ty,
        static_cast<int32_t>(adaptor.getExecutionScope()));
    Value groupOp = LLVM::ConstantOp::create(
        rewriter, loc, i32Ty,
        static_cast<int32_t>(adaptor.getGroupOperation()));
    SmallVector<Value> operands{scope, groupOp};
    operands.append(adaptor.getOperands().begin(), adaptor.getOperands().end());

    auto call = createSPIRVBuiltinCall(loc, rewriter, func, operands);
    rewriter.replaceOp(op, call);
    return success();
  }
};

template <>
constexpr StringRef
ControlBarrierPattern<spirv::ControlBarrierOp>::getFuncName() {
  return "_Z22__spirv_ControlBarrieriii";
}

template <>
constexpr StringRef
ControlBarrierPattern<spirv::INTELControlBarrierArriveOp>::getFuncName() {
  return "_Z33__spirv_ControlBarrierArriveINTELiii";
}

template <>
constexpr StringRef
ControlBarrierPattern<spirv::INTELControlBarrierWaitOp>::getFuncName() {
  return "_Z31__spirv_ControlBarrierWaitINTELiii";
}

class KHRAbortPattern : public SPIRVToLLVMConversion<spirv::KHRAbortOp> {
public:
  using SPIRVToLLVMConversion<spirv::KHRAbortOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::KHRAbortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value message = adaptor.getMessage();
    Type messageTy = message.getType();
    if (!isa<IntegerType, Float16Type, Float32Type, Float64Type>(messageTy))
      return rewriter.notifyMatchFailure(op, "unsupported message type");

    SmallString<24> funcName("_Z16__spirv_AbortKHR");
    funcName += getTypeMangling(messageTy, /*isSigned=*/false);

    Operation *symbolTable = op->getParentWithTrait<OpTrait::SymbolTable>();
    Type voidTy = rewriter.getType<LLVM::LLVMVoidType>();
    LLVM::LLVMFuncOp func =
        lookupOrCreateSPIRVFn(symbolTable, funcName, messageTy, voidTy,
                              /*convergent=*/false, /*isVarArg=*/false,
                              /*noReturn=*/true);
    // The module may already declare this symbol with another signature.
    if (func.getFunctionType() !=
        LLVM::LLVMFunctionType::get(voidTy, messageTy))
      return rewriter.notifyMatchFailure(op, "AbortKHR signature mismatch");

    createSPIRVBuiltinCall(op.getLoc(), rewriter, func, message);
    rewriter.replaceOpWithNewOp<LLVM::UnreachableOp>(op);
    return success();
  }
};

/// Converts `spirv.mlir.loop` to LLVM dialect. All blocks within selection
/// should be reachable for conversion to succeed. The structure of the loop in
/// LLVM dialect will be the following:
///
///      +------------------------------------+
///      | <code before spirv.mlir.loop>        |
///      | llvm.br ^header                    |
///      +------------------------------------+
///                           |
///   +----------------+      |
///   |                |      |
///   |                V      V
///   |  +------------------------------------+
///   |  | ^header:                           |
///   |  |   <header code>                    |
///   |  |   llvm.cond_br %cond, ^body, ^exit |
///   |  +------------------------------------+
///   |                    |
///   |                    |----------------------+
///   |                    |                      |
///   |                    V                      |
///   |  +------------------------------------+   |
///   |  | ^body:                             |   |
///   |  |   <body code>                      |   |
///   |  |   llvm.br ^continue                |   |
///   |  +------------------------------------+   |
///   |                    |                      |
///   |                    V                      |
///   |  +------------------------------------+   |
///   |  | ^continue:                         |   |
///   |  |   <continue code>                  |   |
///   |  |   llvm.br ^header                  |   |
///   |  +------------------------------------+   |
///   |               |                           |
///   +---------------+    +----------------------+
///                        |
///                        V
///      +------------------------------------+
///      | ^exit:                             |
///      |   llvm.br ^remaining               |
///      +------------------------------------+
///                        |
///                        V
///      +------------------------------------+
///      | ^remaining:                        |
///      |   <code after spirv.mlir.loop>       |
///      +------------------------------------+
///
class LoopPattern : public SPIRVToLLVMConversion<spirv::LoopOp> {
public:
  using SPIRVToLLVMConversion<spirv::LoopOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::LoopOp loopOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // There is no support of loop control at the moment.
    if (loopOp.getLoopControl() != spirv::LoopControl::None)
      return failure();

    // `spirv.mlir.loop` with empty region is redundant and should be erased.
    if (loopOp.getBody().empty()) {
      rewriter.eraseOp(loopOp);
      return success();
    }

    Location loc = loopOp.getLoc();

    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(loopOp.getResultTypes(),
                                                resultTypes)))
      return rewriter.notifyMatchFailure(loopOp, "failed to convert type");

    // Split the current block after `spirv.mlir.loop`. The remaining ops will
    // be used in `endBlock`.
    Block *currentBlock = rewriter.getBlock();
    auto position = Block::iterator(loopOp);
    Block *endBlock = rewriter.splitBlock(currentBlock, position);
    for (Type ty : resultTypes)
      endBlock->addArgument(ty, loc);

    // Remove entry block and create a branch in the current block going to the
    // header block.
    Block *entryBlock = loopOp.getEntryBlock();
    assert(entryBlock->getOperations().size() == 1);
    auto brOp = dyn_cast<spirv::BranchOp>(entryBlock->getOperations().front());
    if (!brOp)
      return failure();
    Block *headerBlock = loopOp.getHeaderBlock();
    rewriter.setInsertionPointToEnd(currentBlock);
    LLVM::BrOp::create(rewriter, loc, brOp.getBlockArguments(), headerBlock);
    rewriter.eraseBlock(entryBlock);

    // Branch from merge block to end block.
    Block *mergeBlock = loopOp.getMergeBlock();
    Operation *terminator = mergeBlock->getTerminator();
    ValueRange terminatorOperands = terminator->getOperands();
    rewriter.setInsertionPointToEnd(mergeBlock);
    LLVM::BrOp::create(rewriter, loc, terminatorOperands, endBlock);

    rewriter.inlineRegionBefore(loopOp.getBody(), endBlock);
    rewriter.replaceOp(loopOp, endBlock->getArguments());
    return success();
  }
};

/// Converts `spirv.mlir.selection`. All blocks within selection should be
/// reachable for conversion to succeed.
class SelectionPattern : public SPIRVToLLVMConversion<spirv::SelectionOp> {
public:
  using SPIRVToLLVMConversion<spirv::SelectionOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::SelectionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // There is no support for `Flatten` or `DontFlatten` selection control at
    // the moment. This are just compiler hints and can be performed during the
    // optimization passes.
    if (op.getSelectionControl() != spirv::SelectionControl::None)
      return failure();

    // `spirv.mlir.selection` with empty region is redundant and is erased.
    if (op.getBody().empty()) {
      rewriter.eraseOp(op);
      return success();
    }

    Location loc = op.getLoc();

    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return rewriter.notifyMatchFailure(op, "failed to convert type");

    // Split the current block after `spirv.mlir.selection`. The remaining ops
    // will be used in `continueBlock`.
    auto *currentBlock = rewriter.getInsertionBlock();
    rewriter.setInsertionPointAfter(op);
    auto position = rewriter.getInsertionPoint();
    auto *continueBlock = rewriter.splitBlock(currentBlock, position);

    // Add arguments to the continue block for selections that yield values.
    for (Type ty : resultTypes)
      continueBlock->addArgument(ty, loc);

    // Branch from merge block to continue block.
    auto *mergeBlock = op.getMergeBlock();
    Operation *terminator = mergeBlock->getTerminator();
    ValueRange terminatorOperands = terminator->getOperands();
    rewriter.setInsertionPointToEnd(mergeBlock);
    LLVM::BrOp::create(rewriter, loc, terminatorOperands, continueBlock);

    // Header ops, including the terminator, are converted by their own
    // patterns.
    Block *headerBlock = op.getHeaderBlock();
    rewriter.inlineRegionBefore(op.getBody(), continueBlock);
    rewriter.mergeBlocks(headerBlock, currentBlock);
    rewriter.replaceOp(op, continueBlock->getArguments());
    return success();
  }
};

/// Converts SPIR-V shift ops to LLVM shift ops. Since LLVM dialect
/// puts a restriction on `Shift` and `Base` to have the same bit width,
/// `Shift` is zero or sign extended to match this specification. Cases when
/// `Shift` bit width > `Base` bit width are considered to be illegal.
template <typename SPIRVOp, typename LLVMOp>
class ShiftPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Type op1Type = op.getOperand1().getType();
    Type op2Type = op.getOperand2().getType();

    if (op1Type == op2Type) {
      rewriter.template replaceOpWithNewOp<LLVMOp>(op, dstType,
                                                   adaptor.getOperands());
      return success();
    }

    std::optional<uint64_t> dstTypeWidth =
        getIntegerOrVectorElementWidth(dstType);
    std::optional<uint64_t> op2TypeWidth =
        getIntegerOrVectorElementWidth(op2Type);

    if (!dstTypeWidth || !op2TypeWidth)
      return failure();

    Location loc = op.getLoc();
    Value extended;
    if (op2TypeWidth < dstTypeWidth) {
      if (isUnsignedIntegerOrVector(op2Type)) {
        extended =
            LLVM::ZExtOp::create(rewriter, loc, dstType, adaptor.getOperand2());
      } else {
        extended =
            LLVM::SExtOp::create(rewriter, loc, dstType, adaptor.getOperand2());
      }
    } else if (op2TypeWidth == dstTypeWidth) {
      extended = adaptor.getOperand2();
    } else {
      return failure();
    }

    Value result =
        LLVMOp::create(rewriter, loc, dstType, adaptor.getOperand1(), extended);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// `llvm.intr.abs` requires an `is_int_min_poison` immarg that `spirv.GL.SAbs`
// and `spirv.CL.s_abs` do not carry; default to `false` to preserve SPIR-V's
// well-defined behavior on INT_MIN.
template <typename SPIRVOp>
class SAbsPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    rewriter.template replaceOpWithNewOp<LLVM::AbsOp>(
        op, dstType, adaptor.getOperand(), /*is_int_min_poison=*/false);
    return success();
  }
};

/// Converts `spirv.CL.clz` and `spirv.CL.ctz` to `llvm.intr.ctlz` and
/// `llvm.intr.cttz`.
template <typename SPIRVOp, typename LLVMOp>
class CountZerosPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = this->getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    rewriter.template replaceOpWithNewOp<LLVMOp>(op, dstType,
                                                 adaptor.getOperand(),
                                                 /*is_zero_poison=*/false);
    return success();
  }
};

/// Converts `spirv.GL.Fract` to `x - floor(x)`.
class FractPattern : public SPIRVToLLVMConversion<spirv::GLFractOp> {
public:
  using SPIRVToLLVMConversion<spirv::GLFractOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::GLFractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value operand = adaptor.getOperand();
    Value floored = LLVM::FFloorOp::create(rewriter, loc, dstType, operand);
    rewriter.replaceOpWithNewOp<LLVM::FSubOp>(op, dstType, operand, floored);
    return success();
  }
};

/// Converts `spirv.GL.FMix` to `x * (1 - a) + y * a` as specified by
/// GL.std.450.
class GLFMixPattern : public SPIRVToLLVMConversion<spirv::GLFMixOp> {
public:
  using SPIRVToLLVMConversion<spirv::GLFMixOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::GLFMixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value x = adaptor.getX();
    Value y = adaptor.getY();
    Value a = adaptor.getA();
    Value one = createFPConstant(loc, op.getType(), dstType, rewriter, 1.0);
    Value oneMinusA = LLVM::FSubOp::create(rewriter, loc, dstType, one, a);
    Value lhs = LLVM::FMulOp::create(rewriter, loc, dstType, x, oneMinusA);
    Value rhs = LLVM::FMulOp::create(rewriter, loc, dstType, y, a);
    rewriter.replaceOpWithNewOp<LLVM::FAddOp>(op, dstType, lhs, rhs);
    return success();
  }
};

/// Converts `spirv.GL.Asinh` to `log(x + sqrt(x * x + 1))` and `spirv.GL.Acosh`
/// to `log(x + sqrt(x * x - 1))`, the formulas Vulkan inherits their precision
/// from.
template <typename SPIRVOp>
class GLAsinhAcoshPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = op.getType();
    Type dstType = this->getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value x = adaptor.getOperand();
    double c = std::is_same_v<SPIRVOp, spirv::GLAsinhOp> ? 1.0 : -1.0;
    Value cst = createFPConstant(loc, srcType, dstType, rewriter, c);
    Value sq = LLVM::FMulOp::create(rewriter, loc, dstType, x, x);
    Value rad = LLVM::FAddOp::create(rewriter, loc, dstType, sq, cst);
    Value root = LLVM::SqrtOp::create(rewriter, loc, dstType, rad);
    Value sum = LLVM::FAddOp::create(rewriter, loc, dstType, x, root);
    rewriter.replaceOpWithNewOp<LLVM::LogOp>(op, dstType, sum);
    return success();
  }
};

/// Converts `spirv.CL.mix` to `fma(a, y - x, x)`. The OpenCL spec defines
/// mix as `x + (y - x) * a` and explicitly permits FMA contractions.
class CLMixPattern : public SPIRVToLLVMConversion<spirv::CLMixOp> {
public:
  using SPIRVToLLVMConversion<spirv::CLMixOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CLMixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value x = adaptor.getX();
    Value y = adaptor.getY();
    Value a = adaptor.getZ();
    Value diff = LLVM::FSubOp::create(rewriter, loc, dstType, y, x);
    rewriter.replaceOpWithNewOp<LLVM::FMAOp>(op, dstType, a, diff, x);
    return success();
  }
};

/// Converts `spirv.CL.sincos` to `llvm.intr.sincos`, storing the cosine to
/// `cosval` and returning the sine.
class CLSincosPattern : public SPIRVToLLVMConversion<spirv::CLSincosOp> {
public:
  using SPIRVToLLVMConversion<spirv::CLSincosOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CLSincosOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    auto structType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(),
                                                       {dstType, dstType});
    Value sincos =
        LLVM::SincosOp::create(rewriter, loc, structType, adaptor.getX());
    Value sin = LLVM::ExtractValueOp::create(rewriter, loc, sincos, 0);
    Value cos = LLVM::ExtractValueOp::create(rewriter, loc, sincos, 1);
    LLVM::StoreOp::create(rewriter, loc, cos, adaptor.getCosval());
    rewriter.replaceOp(op, sin);
    return success();
  }
};

/// Converts `spirv.CL.printf` to a call to the variadic OpenCL `printf`.
class CLPrintfPattern : public SPIRVToLLVMConversion<spirv::CLPrintfOp> {
public:
  using SPIRVToLLVMConversion<spirv::CLPrintfOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::CLPrintfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Operation *symbolTable = op->getParentWithTrait<OpTrait::SymbolTable>();
    Type formatType = adaptor.getFormat().getType();
    LLVM::LLVMFuncOp func =
        lookupOrCreateSPIRVFn(symbolTable, "printf", {formatType}, dstType,
                              /*convergent=*/false, /*isVarArg=*/true);
    // The module may already declare printf with another signature. Calling
    // it would produce an invalid llvm.call.
    if (func.getFunctionType() !=
        LLVM::LLVMFunctionType::get(dstType, formatType, /*isVarArg=*/true))
      return rewriter.notifyMatchFailure(op, "printf signature mismatch");
    rewriter.replaceOp(op, createSPIRVBuiltinCall(op.getLoc(), rewriter, func,
                                                  adaptor.getOperands()));
    return success();
  }
};

// Converts spirv.GL.Radians (scale = pi/180) and spirv.GL.Degrees
// (scale = 180/pi) by multiplying the operand by a compile-time constant.
template <typename SPIRVOp>
class ScalePattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  template <typename... Args>
  ScalePattern(double scale, Args &&...args)
      : SPIRVToLLVMConversion<SPIRVOp>(std::forward<Args>(args)...),
        scale(scale) {}

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = op.getType();
    Type dstType = this->getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value factor = createFPConstant(loc, srcType, dstType, rewriter, scale);
    rewriter.replaceOpWithNewOp<LLVM::FMulOp>(op, dstType, adaptor.getOperand(),
                                              factor);
    return success();
  }

private:
  double scale;
};

/// Converts `spirv.GL.FSign`/`spirv.GL.SSign` to a sign(x) sequence that maps
/// the operand to -1/0/1 using two comparisons and two selects. The `isFloat`
/// flag selects between floating-point and integer comparisons/constants.
template <typename SPIRVOp, bool isFloat>
class SignPattern : public SPIRVToLLVMConversion<SPIRVOp> {
public:
  using SPIRVToLLVMConversion<SPIRVOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(SPIRVOp op, typename SPIRVOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = op.getType();
    Type dstType = this->getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");

    Location loc = op.getLoc();
    Value operand = adaptor.getOperand();
    auto vecSrcType = dyn_cast<VectorType>(srcType);
    Type i1Type = rewriter.getI1Type();
    Type cmpType =
        vecSrcType ? VectorType::get(vecSrcType.getShape(), i1Type) : i1Type;

    Value zero, one, minusOne, gt, lt;
    if constexpr (isFloat) {
      zero = createFPConstant(loc, srcType, dstType, rewriter, 0.0);
      one = createFPConstant(loc, srcType, dstType, rewriter, 1.0);
      minusOne = createFPConstant(loc, srcType, dstType, rewriter, -1.0);
      gt = LLVM::FCmpOp::create(rewriter, loc, cmpType,
                                LLVM::FCmpPredicate::ogt, operand, zero);
      lt = LLVM::FCmpOp::create(rewriter, loc, cmpType,
                                LLVM::FCmpPredicate::olt, operand, zero);
    } else {
      auto intElemType = cast<IntegerType>(getElementTypeOrSelf(srcType));
      zero = createIntegerConstant(loc, srcType, dstType, rewriter,
                                   rewriter.getIntegerAttr(intElemType, 0));
      one = createIntegerConstant(loc, srcType, dstType, rewriter,
                                  rewriter.getIntegerAttr(intElemType, 1));
      minusOne = createConstantAllBitsSet(loc, srcType, dstType, rewriter);
      gt = LLVM::ICmpOp::create(rewriter, loc, cmpType,
                                LLVM::ICmpPredicate::sgt, operand, zero);
      lt = LLVM::ICmpOp::create(rewriter, loc, cmpType,
                                LLVM::ICmpPredicate::slt, operand, zero);
    }

    Value negOrZero =
        LLVM::SelectOp::create(rewriter, loc, dstType, lt, minusOne, zero);
    rewriter.replaceOpWithNewOp<LLVM::SelectOp>(op, dstType, gt, one,
                                                negOrZero);
    return success();
  }
};

class VariablePattern : public SPIRVToLLVMConversion<spirv::VariableOp> {
public:
  using SPIRVToLLVMConversion<spirv::VariableOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::VariableOp varOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = varOp.getType();
    auto pointerTo = cast<spirv::PointerType>(srcType).getPointeeType();
    auto init = varOp.getInitializer();

    auto dstType = getTypeConverter()->convertType(srcType);
    if (!dstType)
      return rewriter.notifyMatchFailure(varOp, "type conversion failed");

    Location loc = varOp.getLoc();
    Value size = createI32ConstantOf(loc, rewriter, 1);
    if (!init) {
      auto elementType = getTypeConverter()->convertType(pointerTo);
      if (!elementType)
        return rewriter.notifyMatchFailure(varOp, "type conversion failed");
      rewriter.replaceOpWithNewOp<LLVM::AllocaOp>(varOp, dstType, elementType,
                                                  size);
      return success();
    }
    auto elementType = getTypeConverter()->convertType(pointerTo);
    if (!elementType)
      return rewriter.notifyMatchFailure(varOp, "type conversion failed");
    Value allocated =
        LLVM::AllocaOp::create(rewriter, loc, dstType, elementType, size);
    LLVM::StoreOp::create(rewriter, loc, adaptor.getInitializer(), allocated);
    rewriter.replaceOp(varOp, allocated);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// BitcastOp conversion
//===----------------------------------------------------------------------===//

class BitcastConversionPattern
    : public SPIRVToLLVMConversion<spirv::BitcastOp> {
public:
  using SPIRVToLLVMConversion<spirv::BitcastOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::BitcastOp bitcastOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dstType = getTypeConverter()->convertType(bitcastOp.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(bitcastOp, "type conversion failed");

    // LLVM's opaque pointers do not require bitcasts.
    if (isa<LLVM::LLVMPointerType>(dstType)) {
      rewriter.replaceOp(bitcastOp, adaptor.getOperand());
      return success();
    }

    LLVM::BitcastOp::Properties properties{};
    SmallVector<NamedAttribute> discardableAttrs;
    if (failed(collectAttrsForConversion<LLVM::BitcastOp>(bitcastOp, properties,
                                                          discardableAttrs)))
      return failure();
    rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(bitcastOp, dstType,
                                                 adaptor.getOperands(),
                                                 properties, discardableAttrs);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// FuncOp conversion
//===----------------------------------------------------------------------===//

class FuncConversionPattern : public SPIRVToLLVMConversion<spirv::FuncOp> {
public:
  FuncConversionPattern(MLIRContext *context,
                        const LLVMTypeConverter &typeConverter,
                        SymbolTableCollection *symbolTables)
      : SPIRVToLLVMConversion<spirv::FuncOp>(context, typeConverter),
        symbolTables(symbolTables) {}

  LogicalResult
  matchAndRewrite(spirv::FuncOp funcOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    // Convert function signature. At the moment LLVMType converter is enough
    // for currently supported types.
    auto funcType = funcOp.getFunctionType();
    TypeConverter::SignatureConversion signatureConverter(
        funcType.getNumInputs());
    auto llvmType = static_cast<const LLVMTypeConverter *>(getTypeConverter())
                        ->convertFunctionSignature(
                            funcType, /*isVariadic=*/false,
                            /*useBarePtrCallConv=*/false, signatureConverter);
    if (!llvmType)
      return failure();

    FailureOr<ArrayAttr> argAttrs = convertFuncParamAttrs(
        funcOp.getArgAttrsAttr(), funcType.getInputs(), *getTypeConverter());
    FailureOr<ArrayAttr> resAttrs = convertFuncParamAttrs(
        funcOp.getResAttrsAttr(), funcType.getResults(), *getTypeConverter());
    if (failed(argAttrs) || failed(resAttrs))
      return rewriter.notifyMatchFailure(funcOp, "type conversion failed");
    // Sret is only valid on the first parameter.
    if (funcType.getNumResults() != 0 && *argAttrs &&
        cast<DictionaryAttr>((*argAttrs)[0])
            .contains(LLVM::LLVMDialect::getStructRetAttrName()))
      return rewriter.notifyMatchFailure(
          funcOp, "LLVM requires functions with sret to return void");

    // Create a new `LLVMFuncOp`
    Location loc = funcOp.getLoc();
    StringRef name = funcOp.getName();
    auto newFuncOp = LLVM::LLVMFuncOp::create(rewriter, loc, name, llvmType);
    newFuncOp.setArgAttrsAttr(*argAttrs);
    newFuncOp.setResAttrsAttr(*resAttrs);

    // Convert SPIR-V Function Control to equivalent LLVM function attribute
    auto setMemoryEffects = [&](LLVM::ModRefInfo info) {
      newFuncOp.setMemoryEffectsAttr(LLVM::MemoryEffectsAttr::get(
          funcOp.getContext(), info, info, info, info, info, info));
    };
    spirv::FunctionControl control = funcOp.getFunctionControl();
    bool isInline =
        spirv::bitEnumContainsAny(control, spirv::FunctionControl::Inline);
    bool isDontInline =
        spirv::bitEnumContainsAny(control, spirv::FunctionControl::DontInline);
    // LLVM rejects alwaysinline together with noinline.
    if (isInline != isDontInline) {
      newFuncOp.setAlwaysInline(isInline);
      newFuncOp.setNoInline(isDontInline);
    }
    if (spirv::bitEnumContainsAny(control, spirv::FunctionControl::Const))
      setMemoryEffects(LLVM::ModRefInfo::NoModRef);
    else if (spirv::bitEnumContainsAny(control, spirv::FunctionControl::Pure))
      setMemoryEffects(LLVM::ModRefInfo::Ref);

    rewriter.inlineRegionBefore(funcOp.getBody(), newFuncOp.getBody(),
                                newFuncOp.end());
    if (failed(rewriter.convertRegionTypes(
            &newFuncOp.getBody(), *getTypeConverter(), &signatureConverter))) {
      return failure();
    }
    // A failed pattern deletes newFuncOp, so only add it when nothing can fail.
    if (symbolTables) {
      SymbolTable &symbolTable = symbolTables->getSymbolTable(
          funcOp->getParentWithTrait<OpTrait::SymbolTable>());
      symbolTable.remove(funcOp);
      symbolTable.insert(newFuncOp);
    }
    rewriter.eraseOp(funcOp);
    return success();
  }

private:
  SymbolTableCollection *symbolTables;
};

//===----------------------------------------------------------------------===//
// ModuleOp conversion
//===----------------------------------------------------------------------===//

class ModuleConversionPattern : public SPIRVToLLVMConversion<spirv::ModuleOp> {
public:
  using SPIRVToLLVMConversion<spirv::ModuleOp>::SPIRVToLLVMConversion;

  LogicalResult
  matchAndRewrite(spirv::ModuleOp spvModuleOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Create the module with an empty body region instead of using
    // ModuleOp::create, which adds a body block that would have to be erased.
    // If the conversion is rolled back, such a block is unlinked from the new
    // op but never deleted.
    OperationState state(spvModuleOp.getLoc(), ModuleOp::getOperationName());
    if (std::optional<StringRef> name = spvModuleOp.getName())
      state.addAttribute(SymbolTable::getSymbolAttrName(),
                         rewriter.getStringAttr(*name));
    state.addRegion();
    auto newModuleOp = cast<ModuleOp>(rewriter.create(state));
    rewriter.inlineRegionBefore(spvModuleOp.getRegion(),
                                newModuleOp.getBodyRegion(),
                                newModuleOp.getBodyRegion().end());
    rewriter.eraseOp(spvModuleOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// VectorShuffleOp conversion
//===----------------------------------------------------------------------===//

class VectorShufflePattern
    : public SPIRVToLLVMConversion<spirv::VectorShuffleOp> {
public:
  using SPIRVToLLVMConversion<spirv::VectorShuffleOp>::SPIRVToLLVMConversion;
  LogicalResult
  matchAndRewrite(spirv::VectorShuffleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto components = adaptor.getComponents();
    auto vector1 = adaptor.getVector1();
    auto vector2 = adaptor.getVector2();
    int vector1Size = cast<VectorType>(vector1.getType()).getNumElements();
    int vector2Size = cast<VectorType>(vector2.getType()).getNumElements();
    if (vector1Size == vector2Size) {
      rewriter.replaceOpWithNewOp<LLVM::ShuffleVectorOp>(
          op, vector1, vector2,
          LLVM::convertArrayToIndices<int32_t>(components));
      return success();
    }

    auto dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(op, "type conversion failed");
    auto scalarType = cast<VectorType>(dstType).getElementType();
    auto componentsArray = components.getValue();
    auto *context = rewriter.getContext();
    auto llvmI32Type = IntegerType::get(context, 32);
    Value targetOp = LLVM::PoisonOp::create(rewriter, loc, dstType);
    for (unsigned i = 0; i < componentsArray.size(); i++) {
      if (!isa<IntegerAttr>(componentsArray[i]))
        return op.emitError("unable to support non-constant component");

      int indexVal = cast<IntegerAttr>(componentsArray[i]).getInt();
      if (indexVal == -1)
        continue;

      int offsetVal = 0;
      Value baseVector = vector1;
      if (indexVal >= vector1Size) {
        offsetVal = vector1Size;
        baseVector = vector2;
      }

      Value dstIndex = LLVM::ConstantOp::create(
          rewriter, loc, llvmI32Type,
          rewriter.getIntegerAttr(rewriter.getI32Type(), i));
      Value index = LLVM::ConstantOp::create(
          rewriter, loc, llvmI32Type,
          rewriter.getIntegerAttr(rewriter.getI32Type(), indexVal - offsetVal));

      auto extractOp = LLVM::ExtractElementOp::create(rewriter, loc, scalarType,
                                                      baseVector, index);
      targetOp = LLVM::InsertElementOp::create(rewriter, loc, dstType, targetOp,
                                               extractOp, dstIndex);
    }
    rewriter.replaceOp(op, targetOp);
    return success();
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Pattern population
//===----------------------------------------------------------------------===//

void mlir::populateSPIRVToLLVMTypeConversion(LLVMTypeConverter &typeConverter,
                                             spirv::ClientAPI clientAPI) {
  typeConverter.addConversion([&](spirv::ArrayType type) {
    return convertArrayType(type, typeConverter);
  });
  typeConverter.addConversion([&, clientAPI](spirv::PointerType type) {
    return convertPointerType(type, typeConverter, clientAPI);
  });
  typeConverter.addConversion([&](spirv::RuntimeArrayType type) {
    return convertRuntimeArrayType(type, typeConverter);
  });
  typeConverter.addConversion([&](spirv::StructType type) {
    return convertStructType(type, typeConverter);
  });
}

void mlir::populateSPIRVToLLVMConversionPatterns(
    const LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    spirv::ClientAPI clientAPI, SymbolTableCollection *symbolTables) {
  MLIRContext *ctx = patterns.getContext();
  // Arithmetic ops
  patterns
      .add<DirectConversionPattern<spirv::IAddOp, LLVM::AddOp>,
           DirectConversionPattern<spirv::IMulOp, LLVM::MulOp>,
           DirectConversionPattern<spirv::ISubOp, LLVM::SubOp>,
           DirectConversionPattern<spirv::FAddOp, LLVM::FAddOp>,
           DirectConversionPattern<spirv::FDivOp, LLVM::FDivOp>,
           DirectConversionPattern<spirv::FMulOp, LLVM::FMulOp>,
           DirectConversionPattern<spirv::FNegateOp, LLVM::FNegOp>,
           DirectConversionPattern<spirv::FRemOp, LLVM::FRemOp>,
           DirectConversionPattern<spirv::FSubOp, LLVM::FSubOp>,
           DirectConversionPattern<spirv::SDivOp, LLVM::SDivOp>,
           DirectConversionPattern<spirv::SRemOp, LLVM::SRemOp>,
           DirectConversionPattern<spirv::UDivOp, LLVM::UDivOp>,
           DirectConversionPattern<spirv::UModOp, LLVM::URemOp>, FModPattern,
           SModPattern, VectorTimesScalarPattern, DotPattern, SNegatePattern,
           ArithmeticWithOverflowPattern<spirv::IAddCarryOp,
                                         LLVM::UAddWithOverflowOp>,
           ArithmeticWithOverflowPattern<spirv::ISubBorrowOp,
                                         LLVM::USubWithOverflowOp>,
           MulExtendedPattern<spirv::SMulExtendedOp, LLVM::SExtOp>,
           MulExtendedPattern<spirv::UMulExtendedOp, LLVM::ZExtOp>>(
          ctx, typeConverter);

  // Atomic ops
  patterns
      .add<AtomicRMWPattern<spirv::AtomicAndOp, LLVM::AtomicBinOp::_and>,
           AtomicRMWPattern<spirv::AtomicExchangeOp, LLVM::AtomicBinOp::xchg>,
           AtomicRMWPattern<spirv::AtomicIAddOp, LLVM::AtomicBinOp::add>,
           AtomicRMWPattern<spirv::AtomicIDecrementOp, LLVM::AtomicBinOp::sub>,
           AtomicRMWPattern<spirv::AtomicIIncrementOp, LLVM::AtomicBinOp::add>,
           AtomicRMWPattern<spirv::AtomicISubOp, LLVM::AtomicBinOp::sub>,
           AtomicRMWPattern<spirv::AtomicOrOp, LLVM::AtomicBinOp::_or>,
           AtomicRMWPattern<spirv::AtomicSMaxOp, LLVM::AtomicBinOp::max>,
           AtomicRMWPattern<spirv::AtomicSMinOp, LLVM::AtomicBinOp::min>,
           AtomicRMWPattern<spirv::AtomicUMaxOp, LLVM::AtomicBinOp::umax>,
           AtomicRMWPattern<spirv::AtomicUMinOp, LLVM::AtomicBinOp::umin>,
           AtomicRMWPattern<spirv::AtomicXorOp, LLVM::AtomicBinOp::_xor>,
           AtomicRMWPattern<spirv::EXTAtomicFAddOp, LLVM::AtomicBinOp::fadd>,
           AtomicCompareExchangePattern<spirv::AtomicCompareExchangeOp>,
           AtomicCompareExchangePattern<spirv::AtomicCompareExchangeWeakOp>,
           AtomicLoadStorePattern<spirv::AtomicLoadOp>,
           AtomicLoadStorePattern<spirv::AtomicStoreOp>>(ctx, typeConverter);

  // Bitwise ops
  patterns.add<BitFieldInsertPattern, BitFieldUExtractPattern,
               BitFieldSExtractPattern,
               DirectConversionPattern<spirv::BitCountOp, LLVM::CtPopOp>,
               DirectConversionPattern<spirv::BitReverseOp, LLVM::BitReverseOp>,
               DirectConversionPattern<spirv::BitwiseAndOp, LLVM::AndOp>,
               DirectConversionPattern<spirv::BitwiseOrOp, LLVM::OrOp>,
               DirectConversionPattern<spirv::BitwiseXorOp, LLVM::XOrOp>,
               NotPattern<spirv::NotOp>>(ctx, typeConverter);

  // Cast ops
  patterns.add<
      BitcastConversionPattern,
      DirectConversionPattern<spirv::ConvertFToSOp, LLVM::FPToSIOp>,
      DirectConversionPattern<spirv::ConvertFToUOp, LLVM::FPToUIOp>,
      DirectConversionPattern<spirv::ConvertSToFOp, LLVM::SIToFPOp>,
      DirectConversionPattern<spirv::ConvertUToFOp, LLVM::UIToFPOp>,
      IndirectCastPattern<spirv::FConvertOp, LLVM::FPExtOp, LLVM::FPTruncOp>,
      IndirectCastPattern<spirv::SConvertOp, LLVM::SExtOp, LLVM::TruncOp>,
      IndirectCastPattern<spirv::UConvertOp, LLVM::ZExtOp, LLVM::TruncOp>,
      DirectConversionPattern<spirv::ConvertPtrToUOp, LLVM::PtrToIntOp>,
      DirectConversionPattern<spirv::ConvertUToPtrOp, LLVM::IntToPtrOp>,
      DirectConversionPattern<spirv::PtrCastToGenericOp, LLVM::AddrSpaceCastOp>,
      DirectConversionPattern<spirv::GenericCastToPtrOp, LLVM::AddrSpaceCastOp>,
      DirectConversionPattern<spirv::GenericCastToPtrExplicitOp,
                              LLVM::AddrSpaceCastOp>>(ctx, typeConverter);

  // Comparison ops
  patterns.add<
      IComparePattern<spirv::IEqualOp, LLVM::ICmpPredicate::eq>,
      IComparePattern<spirv::INotEqualOp, LLVM::ICmpPredicate::ne>,
      FComparePattern<spirv::FOrdEqualOp, LLVM::FCmpPredicate::oeq>,
      FComparePattern<spirv::FOrdGreaterThanOp, LLVM::FCmpPredicate::ogt>,
      FComparePattern<spirv::FOrdGreaterThanEqualOp, LLVM::FCmpPredicate::oge>,
      FComparePattern<spirv::FOrdLessThanEqualOp, LLVM::FCmpPredicate::ole>,
      FComparePattern<spirv::FOrdLessThanOp, LLVM::FCmpPredicate::olt>,
      FComparePattern<spirv::FOrdNotEqualOp, LLVM::FCmpPredicate::one>,
      FComparePattern<spirv::FUnordEqualOp, LLVM::FCmpPredicate::ueq>,
      FComparePattern<spirv::FUnordGreaterThanOp, LLVM::FCmpPredicate::ugt>,
      FComparePattern<spirv::FUnordGreaterThanEqualOp,
                      LLVM::FCmpPredicate::uge>,
      FComparePattern<spirv::FUnordLessThanEqualOp, LLVM::FCmpPredicate::ule>,
      FComparePattern<spirv::FUnordLessThanOp, LLVM::FCmpPredicate::ult>,
      FComparePattern<spirv::FUnordNotEqualOp, LLVM::FCmpPredicate::une>,
      FComparePattern<spirv::OrderedOp, LLVM::FCmpPredicate::ord>,
      FComparePattern<spirv::UnorderedOp, LLVM::FCmpPredicate::uno>,
      IComparePattern<spirv::SGreaterThanOp, LLVM::ICmpPredicate::sgt>,
      IComparePattern<spirv::SGreaterThanEqualOp, LLVM::ICmpPredicate::sge>,
      IComparePattern<spirv::SLessThanEqualOp, LLVM::ICmpPredicate::sle>,
      IComparePattern<spirv::SLessThanOp, LLVM::ICmpPredicate::slt>,
      IComparePattern<spirv::UGreaterThanOp, LLVM::ICmpPredicate::ugt>,
      IComparePattern<spirv::UGreaterThanEqualOp, LLVM::ICmpPredicate::uge>,
      IComparePattern<spirv::ULessThanEqualOp, LLVM::ICmpPredicate::ule>,
      IComparePattern<spirv::ULessThanOp, LLVM::ICmpPredicate::ult>>(
      ctx, typeConverter);

  // Constant op
  patterns.add<ConstantCompositePattern, ConstantNullPattern,
               ConstantScalarAndVectorPattern, SpecConstantOperationPattern>(
      ctx, typeConverter);

  // Control Flow ops
  patterns.add<BranchConversionPattern, BranchConditionalConversionPattern,
               SwitchConversionPattern,
               FunctionCallPattern<spirv::INTELFunctionPointerCallOp>,
               LoopPattern, SelectionPattern, ErasePattern<spirv::MergeOp>,
               LifetimePattern<spirv::LifetimeStartOp, LLVM::LifetimeStartOp>,
               LifetimePattern<spirv::LifetimeStopOp, LLVM::LifetimeEndOp>>(
      ctx, typeConverter);
  patterns.add<FunctionCallPattern<spirv::FunctionCallOp>>(ctx, typeConverter,
                                                           symbolTables);

  // Entry points and execution mode are handled separately.
  patterns.add<EntryPointPattern, ExecutionModePattern<spirv::ExecutionModeOp>,
               ExecutionModePattern<spirv::ExecutionModeIdOp>>(ctx,
                                                               typeConverter);

  // GLSL extended instruction set ops
  patterns.add<DirectConversionPattern<spirv::GLCeilOp, LLVM::FCeilOp>,
               DirectConversionPattern<spirv::GLCosOp, LLVM::CosOp>,
               DirectConversionPattern<spirv::GLExpOp, LLVM::ExpOp>,
               DirectConversionPattern<spirv::GLExp2Op, LLVM::Exp2Op>,
               DirectConversionPattern<spirv::GLFAbsOp, LLVM::FAbsOp>,
               DirectConversionPattern<spirv::GLFloorOp, LLVM::FFloorOp>,
               DirectConversionPattern<spirv::GLFmaOp, LLVM::FMAOp>,
               ClampPattern<spirv::GLFClampOp, LLVM::MinNumOp, LLVM::MaxNumOp>,
               ClampPattern<spirv::GLSClampOp, LLVM::SMinOp, LLVM::SMaxOp>,
               ClampPattern<spirv::GLUClampOp, LLVM::UMinOp, LLVM::UMaxOp>,
               DirectConversionPattern<spirv::GLFMaxOp, LLVM::MaxNumOp>,
               DirectConversionPattern<spirv::GLFMinOp, LLVM::MinNumOp>,
               DirectConversionPattern<spirv::GLNMaxOp, LLVM::MaxNumOp>,
               DirectConversionPattern<spirv::GLNMinOp, LLVM::MinNumOp>,
               DirectConversionPattern<spirv::GLLdexpOp, LLVM::LoadExpOp>,
               DirectConversionPattern<spirv::GLLogOp, LLVM::LogOp>,
               DirectConversionPattern<spirv::GLLog2Op, LLVM::Log2Op>,
               DirectConversionPattern<spirv::GLPowOp, LLVM::PowOp>,
               DirectConversionPattern<spirv::GLRoundOp, LLVM::RoundOp>,
               DirectConversionPattern<spirv::GLRoundEvenOp, LLVM::RoundEvenOp>,
               DirectConversionPattern<spirv::GLSinOp, LLVM::SinOp>,
               DirectConversionPattern<spirv::GLSinhOp, LLVM::SinhOp>,
               DirectConversionPattern<spirv::GLCoshOp, LLVM::CoshOp>,
               DirectConversionPattern<spirv::GLSMaxOp, LLVM::SMaxOp>,
               DirectConversionPattern<spirv::GLSMinOp, LLVM::SMinOp>,
               DirectConversionPattern<spirv::GLSqrtOp, LLVM::SqrtOp>,
               DirectConversionPattern<spirv::GLUMaxOp, LLVM::UMaxOp>,
               DirectConversionPattern<spirv::GLUMinOp, LLVM::UMinOp>,
               DirectConversionPattern<spirv::GLTruncOp, LLVM::FTruncOp>,
               DirectConversionPattern<spirv::GLAsinOp, LLVM::ASinOp>,
               DirectConversionPattern<spirv::GLAcosOp, LLVM::ACosOp>,
               DirectConversionPattern<spirv::GLAtanOp, LLVM::ATanOp>,
               DirectConversionPattern<spirv::GLAtan2Op, LLVM::ATan2Op>,
               DirectConversionPattern<spirv::GLTanOp, LLVM::TanOp>,
               DirectConversionPattern<spirv::GLTanhOp, LLVM::TanhOp>,
               InverseSqrtPattern<spirv::GLInverseSqrtOp>,
               SAbsPattern<spirv::GLSAbsOp>, FractPattern,
               SignPattern<spirv::GLFSignOp, /*isFloat=*/true>,
               SignPattern<spirv::GLSSignOp, /*isFloat=*/false>, GLFMixPattern,
               GLAsinhAcoshPattern<spirv::GLAsinhOp>,
               GLAsinhAcoshPattern<spirv::GLAcoshOp>>(ctx, typeConverter);

  // OpenCL extended instruction set ops
  patterns
      .add<DirectConversionPattern<spirv::CLCeilOp, LLVM::FCeilOp>,
           DirectConversionPattern<spirv::CLCosOp, LLVM::CosOp>,
           DirectConversionPattern<spirv::CLExpOp, LLVM::ExpOp>,
           DirectConversionPattern<spirv::CLExp2Op, LLVM::Exp2Op>,
           DirectConversionPattern<spirv::CLExp10Op, LLVM::Exp10Op>,
           DirectConversionPattern<spirv::CLFAbsOp, LLVM::FAbsOp>,
           DirectConversionPattern<spirv::CLFloorOp, LLVM::FFloorOp>,
           DirectConversionPattern<spirv::CLFmaOp, LLVM::FMAOp>,
           DirectConversionPattern<spirv::CLMadOp, LLVM::FMulAddOp>,
           DirectConversionPattern<spirv::CLFMaxOp, LLVM::MaxNumOp>,
           DirectConversionPattern<spirv::CLFMinOp, LLVM::MinNumOp>,
           DirectConversionPattern<spirv::CLLdexpOp, LLVM::LoadExpOp>,
           DirectConversionPattern<spirv::CLLogOp, LLVM::LogOp>,
           DirectConversionPattern<spirv::CLLog2Op, LLVM::Log2Op>,
           DirectConversionPattern<spirv::CLLog10Op, LLVM::Log10Op>,
           DirectConversionPattern<spirv::CLPowOp, LLVM::PowOp>,
           DirectConversionPattern<spirv::CLRintOp, LLVM::RintOp>,
           DirectConversionPattern<spirv::CLRoundOp, LLVM::RoundOp>,
           DirectConversionPattern<spirv::CLSinOp, LLVM::SinOp>,
           DirectConversionPattern<spirv::CLSinhOp, LLVM::SinhOp>,
           DirectConversionPattern<spirv::CLCoshOp, LLVM::CoshOp>,
           DirectConversionPattern<spirv::CLTanOp, LLVM::TanOp>,
           DirectConversionPattern<spirv::CLTanhOp, LLVM::TanhOp>,
           DirectConversionPattern<spirv::CLAsinOp, LLVM::ASinOp>,
           DirectConversionPattern<spirv::CLAcosOp, LLVM::ACosOp>,
           DirectConversionPattern<spirv::CLAtanOp, LLVM::ATanOp>,
           DirectConversionPattern<spirv::CLAtan2Op, LLVM::ATan2Op>,
           DirectConversionPattern<spirv::CLSqrtOp, LLVM::SqrtOp>,
           DirectConversionPattern<spirv::CLNativeCosOp, LLVM::CosOp>,
           DirectConversionPattern<spirv::CLNativeExpOp, LLVM::ExpOp>,
           DirectConversionPattern<spirv::CLNativeExp2Op, LLVM::Exp2Op>,
           DirectConversionPattern<spirv::CLNativeLogOp, LLVM::LogOp>,
           DirectConversionPattern<spirv::CLNativeLog2Op, LLVM::Log2Op>,
           DirectConversionPattern<spirv::CLNativeLog10Op, LLVM::Log10Op>,
           DirectConversionPattern<spirv::CLNativeSinOp, LLVM::SinOp>,
           DirectConversionPattern<spirv::CLNativeSqrtOp, LLVM::SqrtOp>,
           DirectConversionPattern<spirv::CLTruncOp, LLVM::FTruncOp>,
           DirectConversionPattern<spirv::CLCopysignOp, LLVM::CopySignOp>,
           DirectConversionPattern<spirv::CLFmodOp, LLVM::FRemOp>,
           DirectConversionPattern<spirv::CLSMaxOp, LLVM::SMaxOp>,
           DirectConversionPattern<spirv::CLSMinOp, LLVM::SMinOp>,
           DirectConversionPattern<spirv::CLUMaxOp, LLVM::UMaxOp>,
           DirectConversionPattern<spirv::CLUMinOp, LLVM::UMinOp>,
           DirectConversionPattern<spirv::CLSAddSatOp, LLVM::SAddSat>,
           DirectConversionPattern<spirv::CLUAddSatOp, LLVM::UAddSat>,
           DirectConversionPattern<spirv::CLSSubSatOp, LLVM::SSubSat>,
           DirectConversionPattern<spirv::CLUSubSatOp, LLVM::USubSat>,
           CLMixPattern, CLSincosPattern, InverseSqrtPattern<spirv::CLRsqrtOp>,
           SAbsPattern<spirv::CLSAbsOp>,
           ClampPattern<spirv::CLFClampOp, LLVM::MinNumOp, LLVM::MaxNumOp>,
           ClampPattern<spirv::CLSClampOp, LLVM::SMinOp, LLVM::SMaxOp>,
           ClampPattern<spirv::CLUClampOp, LLVM::UMinOp, LLVM::UMaxOp>,
           CountZerosPattern<spirv::CLClzOp, LLVM::CountLeadingZerosOp>,
           CountZerosPattern<spirv::CLCtzOp, LLVM::CountTrailingZerosOp>,
           CLPrintfPattern>(ctx, typeConverter);

  // Logical ops
  patterns
      .add<DirectConversionPattern<spirv::LogicalAndOp, LLVM::AndOp>,
           DirectConversionPattern<spirv::LogicalOrOp, LLVM::OrOp>,
           DirectConversionPattern<spirv::AnyOp, LLVM::vector_reduce_or>,
           DirectConversionPattern<spirv::AllOp, LLVM::vector_reduce_and>,
           IComparePattern<spirv::LogicalEqualOp, LLVM::ICmpPredicate::eq>,
           IComparePattern<spirv::LogicalNotEqualOp, LLVM::ICmpPredicate::ne>,
           NotPattern<spirv::LogicalNotOp>,
           FPClassPattern<spirv::IsInfOp, llvm::fcInf>,
           FPClassPattern<spirv::IsNanOp, llvm::fcNan>,
           FPClassPattern<spirv::IsFiniteOp, llvm::fcFinite>,
           FPClassPattern<spirv::IsNormalOp, llvm::fcNormal>>(ctx,
                                                              typeConverter);

  // Memory ops
  patterns.add<
      AccessChainPattern<spirv::AccessChainOp, /*InBounds=*/false>,
      AccessChainPattern<spirv::InBoundsAccessChainOp, /*InBounds=*/true>,
      PtrAccessChainPattern<spirv::PtrAccessChainOp, /*InBounds=*/false>,
      PtrAccessChainPattern<spirv::InBoundsPtrAccessChainOp, /*InBounds=*/true>,
      IComparePattern<spirv::PtrEqualOp, LLVM::ICmpPredicate::eq>,
      IComparePattern<spirv::PtrNotEqualOp, LLVM::ICmpPredicate::ne>,
      AddressOfPattern, ConstantFunctionPointerPattern, CopyMemoryPattern,
      LoadStorePattern<spirv::LoadOp>, LoadStorePattern<spirv::StoreOp>,
      VariablePattern>(ctx, typeConverter);

  // Miscellaneous ops
  patterns.add<CompositeConstructPattern, CompositeExtractPattern,
               CompositeInsertPattern, CopyObjectPattern,
               DirectConversionPattern<spirv::SelectOp, LLVM::SelectOp>,
               DirectConversionPattern<spirv::UndefOp, LLVM::UndefOp>,
               DirectConversionPattern<spirv::VectorExtractDynamicOp,
                                       LLVM::ExtractElementOp>,
               DirectConversionPattern<spirv::VectorInsertDynamicOp,
                                       LLVM::InsertElementOp>,
               VectorShufflePattern>(ctx, typeConverter);

  // Shift ops
  patterns.add<ShiftPattern<spirv::ShiftRightArithmeticOp, LLVM::AShrOp>,
               ShiftPattern<spirv::ShiftRightLogicalOp, LLVM::LShrOp>,
               ShiftPattern<spirv::ShiftLeftLogicalOp, LLVM::ShlOp>>(
      ctx, typeConverter);

  // Return ops
  patterns.add<ReturnPattern, ReturnValuePattern>(ctx, typeConverter);

  // Unreachable op
  patterns.add<UnreachablePattern>(ctx, typeConverter);

  // Abort op
  patterns.add<KHRAbortPattern>(ctx, typeConverter);

  // Barrier ops
  patterns.add<ControlBarrierPattern<spirv::ControlBarrierOp>,
               ControlBarrierPattern<spirv::INTELControlBarrierArriveOp>,
               ControlBarrierPattern<spirv::INTELControlBarrierWaitOp>,
               MemoryBarrierPattern>(ctx, typeConverter);

  // Group reduction operations
  patterns.add<
      GroupReducePattern<spirv::GroupIAddOp>,
      GroupReducePattern<spirv::GroupFAddOp>,
      GroupReducePattern<spirv::GroupFMinOp>,
      GroupReducePattern<spirv::GroupUMinOp>,
      GroupReducePattern<spirv::GroupSMinOp, /*Signed=*/true>,
      GroupReducePattern<spirv::GroupFMaxOp>,
      GroupReducePattern<spirv::GroupUMaxOp>,
      GroupReducePattern<spirv::GroupSMaxOp, /*Signed=*/true>,
      GroupReducePattern<spirv::GroupNonUniformIAddOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformFAddOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformIMulOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformFMulOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformSMinOp, /*Signed=*/true,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformUMinOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformFMinOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformSMaxOp, /*Signed=*/true,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformUMaxOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformFMaxOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformBitwiseAndOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformBitwiseOrOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformBitwiseXorOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformLogicalAndOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformLogicalOrOp, /*Signed=*/false,
                         /*NonUniform=*/true>,
      GroupReducePattern<spirv::GroupNonUniformLogicalXorOp, /*Signed=*/false,
                         /*NonUniform=*/true>>(ctx, typeConverter);

  // Global variable op
  patterns.add<GlobalVariablePattern>(clientAPI, ctx, typeConverter);

  // GLSL radians op
  // pi / 180
  patterns.add<ScalePattern<spirv::GLRadiansOp>>(0.017453292519943295, ctx,
                                                 typeConverter);

  // GLSL degrees ops
  // 180 / pi
  patterns.add<ScalePattern<spirv::GLDegreesOp>>(57.29577951308232, ctx,
                                                 typeConverter);
}

void mlir::populateSPIRVToLLVMFunctionConversionPatterns(
    const LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    SymbolTableCollection *symbolTables) {
  patterns.add<FuncConversionPattern>(patterns.getContext(), typeConverter,
                                      symbolTables);
}

void mlir::populateSPIRVToLLVMModuleConversionPatterns(
    const LLVMTypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<ModuleConversionPattern>(patterns.getContext(), typeConverter);
}

//===----------------------------------------------------------------------===//
// Pre-conversion hooks
//===----------------------------------------------------------------------===//

/// Hook for descriptor set and binding number encoding.
void mlir::encodeBindAttribute(ModuleOp moduleOp) {
  auto spvModules = moduleOp.getOps<spirv::ModuleOp>();
  for (auto spvModule : spvModules) {
    spvModule.walk([&](spirv::GlobalVariableOp op) {
      IntegerAttr descriptorSet = op.getDescriptorSetAttr();
      IntegerAttr binding = op.getBindingAttr();
      // For every global variable in the module, get the ones with descriptor
      // set and binding numbers.
      if (descriptorSet && binding) {
        // Encode these numbers into the variable's symbolic name. If the
        // SPIR-V module has a name, add it at the beginning.
        auto moduleAndName =
            spvModule.getName().has_value()
                ? spvModule.getName()->str() + "_" + op.getSymName().str()
                : op.getSymName().str();
        std::string name =
            llvm::formatv("{0}_descriptor_set{1}_binding{2}", moduleAndName,
                          std::to_string(descriptorSet.getInt()),
                          std::to_string(binding.getInt()));
        auto nameAttr = StringAttr::get(op->getContext(), name);

        // Replace all symbol uses and set the new symbol name. Finally, remove
        // descriptor set and binding attributes.
        if (failed(SymbolTable::replaceAllSymbolUses(op, nameAttr, spvModule)))
          op.emitError("unable to replace all symbol uses for ") << name;
        SymbolTable::setSymbolName(op, nameAttr);
        op.removeDescriptorSetAttr();
        op.removeBindingAttr();
      }
    });
  }
}
