//===- UnifyAliasedResourcePass.cpp - Pass to Unify Aliased Resources -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that unifies access of multiple aliased resources
// into access of one single resource.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SPIRV/Transforms/Passes.h"

#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVTypes.h"
#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Alignment.h"
#include <iterator>

#define GEN_PASS_DEF_SPIRVUNIFYALIASEDRESOURCEPASS
#include "mlir/Dialect/SPIRV/Transforms/Passes.h.inc"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Utility functions
//===----------------------------------------------------------------------===//

using Descriptor = std::pair<uint32_t, uint32_t>; // (set #, binding #)
using AliasedResourceMap =
    DenseMap<Descriptor, SmallVector<spirv::GlobalVariableOp>>;

/// Collects all aliased resources in the given SPIR-V `moduleOp`.
static AliasedResourceMap collectAliasedResources(spirv::ModuleOp moduleOp) {
  AliasedResourceMap aliasedResources;
  moduleOp->walk([&aliasedResources](spirv::GlobalVariableOp varOp) {
    if (varOp->getDiscardableAttrOfType<UnitAttr>("aliased")) {
      std::optional<uint32_t> set = varOp.getDescriptorSet();
      std::optional<uint32_t> binding = varOp.getBinding();
      if (set && binding)
        aliasedResources[{*set, *binding}].push_back(varOp);
    }
  });
  return aliasedResources;
}

/// Returns the element type if the given `type` is a runtime array resource:
/// `!spirv.ptr<!spirv.struct<!spirv.rtarray<...>>>`. Returns null type
/// otherwise.
static Type getRuntimeArrayElementType(Type type) {
  auto ptrType = dyn_cast<spirv::PointerType>(type);
  if (!ptrType)
    return {};

  auto structType = dyn_cast<spirv::StructType>(ptrType.getPointeeType());
  if (!structType || structType.getNumElements() != 1)
    return {};

  auto rtArrayType =
      dyn_cast<spirv::RuntimeArrayType>(structType.getElementType(0));
  if (!rtArrayType)
    return {};

  return rtArrayType.getElementType();
}

/// Given a list of resource element `types`, returns the index of the canonical
/// resource that all resources should be unified into. Returns std::nullopt if
/// unable to unify.
static std::optional<int>
deduceCanonicalResource(ArrayRef<spirv::SPIRVType> types, bool preferScalar) {
  // scalarNumBits: contains all resources' scalar types' bit counts.
  // vectorNumBits: only contains resources whose element types are vectors.
  // vectorIndices: each vector's original index in `types`.
  SmallVector<int> scalarNumBits, vectorNumBits, vectorIndices;
  scalarNumBits.reserve(types.size());
  vectorNumBits.reserve(types.size());
  vectorIndices.reserve(types.size());

  for (const auto &indexedTypes : llvm::enumerate(types)) {
    spirv::SPIRVType type = indexedTypes.value();
    assert(type.isScalarOrVector());
    // MXINT8 resources require updates to the bit-width queries and scalar
    // checks in the rewrite patterns. Leave these resource sets unchanged.
    Type scalarType = type;
    if (auto vectorType = dyn_cast<VectorType>(type))
      scalarType = vectorType.getElementType();
    if (!scalarType.isIntOrFloat())
      return std::nullopt;

    if (auto vectorType = dyn_cast<VectorType>(type)) {
      if (vectorType.getNumElements() % 2 != 0)
        return std::nullopt; // Odd-sized vector has special layout
                             // requirements.

      std::optional<int64_t> numBytes = type.getSizeInBytes();
      if (!numBytes)
        return std::nullopt;

      scalarNumBits.push_back(
          vectorType.getElementType().getIntOrFloatBitWidth());
      vectorNumBits.push_back(*numBytes * 8);
      vectorIndices.push_back(indexedTypes.index());
    } else {
      scalarNumBits.push_back(type.getIntOrFloatBitWidth());
    }
  }

  // A WGSL vector-component write may update the whole vector. Preserve
  // independent scalar memory locations when scalar and vector views alias.
  if (preferScalar) {
    std::optional<int> scalarIndex;
    for (auto [index, type] : llvm::enumerate(types)) {
      if (type.isIntOrFloat() &&
          (!scalarIndex || scalarNumBits[index] < scalarNumBits[*scalarIndex]))
        scalarIndex = index;
    }
    if (scalarIndex) {
      int bits = scalarNumBits[*scalarIndex];
      // Reuse scalar-sized lanes; leave mixed-width packing to the existing
      // canonicalization rules below.
      if (llvm::all_of(scalarNumBits, [&](int value) { return value == bits; }))
        return scalarIndex;
    }
  }

  if (!vectorNumBits.empty()) {
    // Choose the *vector* with the smallest bitwidth as the canonical resource,
    // so that we can still keep vectorized load/store and avoid partial updates
    // to large vectors.
    auto *minVal = llvm::min_element(vectorNumBits);
    // Make sure that the canonical resource's bitwidth is divisible by others.
    // With out this, we cannot properly adjust the index later.
    if (llvm::any_of(vectorNumBits,
                     [&](int bits) { return bits % *minVal != 0; }))
      return std::nullopt;

    // Require all scalar type bit counts to be a multiple of the chosen
    // vector's primitive type to avoid reading/writing subcomponents.
    int index = vectorIndices[std::distance(vectorNumBits.begin(), minVal)];
    int baseNumBits = scalarNumBits[index];
    if (llvm::any_of(scalarNumBits,
                     [&](int bits) { return bits % baseNumBits != 0; }))
      return std::nullopt;

    return index;
  }

  // All element types are scalars. Then choose the smallest bitwidth as the
  // cannonical resource to avoid subcomponent load/store.
  auto *minVal = llvm::min_element(scalarNumBits);
  if (llvm::any_of(scalarNumBits,
                   [minVal](int64_t bit) { return bit % *minVal != 0; }))
    return std::nullopt;
  return std::distance(scalarNumBits.begin(), minVal);
}

static bool areSameBitwidthScalarOrVectorType(Type a, Type b) {
  if (auto va = dyn_cast<VectorType>(a)) {
    auto vb = dyn_cast<VectorType>(b);
    return vb && va.getNumElements() * va.getElementTypeBitWidth() ==
                     vb.getNumElements() * vb.getElementTypeBitWidth();
  }
  return a.isIntOrFloat() && b.isIntOrFloat() &&
         a.getIntOrFloatBitWidth() == b.getIntOrFloatBitWidth();
}

//===----------------------------------------------------------------------===//
// Analysis
//===----------------------------------------------------------------------===//

namespace {
/// A class for analyzing aliased resources.
///
/// Resources are expected to be spirv.GlobalVarible that has a descriptor set
/// and binding number. Such resources are of the type
/// `!spirv.ptr<!spirv.struct<...>>` per Vulkan requirements.
///
/// Right now, we only support the case that there is a single runtime array
/// inside the struct.
class ResourceAliasAnalysis {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ResourceAliasAnalysis)

  explicit ResourceAliasAnalysis(Operation *, bool preferScalar);

  /// Returns true if the given `op` can be rewritten to use a canonical
  /// resource.
  bool shouldUnify(Operation *op) const;

  /// Returns all descriptors and their corresponding aliased resources.
  const AliasedResourceMap &getResourceMap() const { return resourceMap; }

  /// Returns the canonical resource for the given descriptor/variable.
  spirv::GlobalVariableOp
  getCanonicalResource(const Descriptor &descriptor) const;
  spirv::GlobalVariableOp
  getCanonicalResource(spirv::GlobalVariableOp varOp) const;

  /// Returns the element type for the given variable.
  spirv::SPIRVType getElementType(spirv::GlobalVariableOp varOp) const;

private:
  bool preferScalar;

  /// Given the descriptor and aliased resources bound to it, analyze whether we
  /// can unify them and record if so.
  void recordIfUnifiable(const Descriptor &descriptor,
                         ArrayRef<spirv::GlobalVariableOp> resources);

  /// Mapping from a descriptor to all aliased resources bound to it.
  AliasedResourceMap resourceMap;

  /// Mapping from a descriptor to the chosen canonical resource.
  DenseMap<Descriptor, spirv::GlobalVariableOp> canonicalResourceMap;

  /// Mapping from an aliased resource to its descriptor.
  DenseMap<spirv::GlobalVariableOp, Descriptor> descriptorMap;

  /// Mapping from an aliased resource to its element (scalar/vector) type.
  DenseMap<spirv::GlobalVariableOp, spirv::SPIRVType> elementTypeMap;
};
} // namespace

ResourceAliasAnalysis::ResourceAliasAnalysis(Operation *root, bool preferScalar)
    : preferScalar(preferScalar) {
  // Collect all aliased resources first and put them into different sets
  // according to the descriptor.
  AliasedResourceMap aliasedResources =
      collectAliasedResources(cast<spirv::ModuleOp>(root));

  // For each resource set, determine whether its views can share a canonical
  // storage representation.
  for (const auto &descriptorResource : aliasedResources) {
    recordIfUnifiable(descriptorResource.first, descriptorResource.second);
  }
}

bool ResourceAliasAnalysis::shouldUnify(Operation *op) const {
  if (!op)
    return false;

  if (auto varOp = dyn_cast<spirv::GlobalVariableOp>(op)) {
    auto canonicalOp = getCanonicalResource(varOp);
    return canonicalOp && varOp != canonicalOp;
  }
  if (auto addressOp = dyn_cast<spirv::AddressOfOp>(op)) {
    auto moduleOp = addressOp->getParentOfType<spirv::ModuleOp>();
    auto *varOp =
        SymbolTable::lookupSymbolIn(moduleOp, addressOp.getVariable());
    return shouldUnify(varOp);
  }

  if (auto acOp = dyn_cast<spirv::AccessChainOp>(op))
    return shouldUnify(acOp.getBasePtr().getDefiningOp());
  if (auto loadOp = dyn_cast<spirv::LoadOp>(op))
    return shouldUnify(loadOp.getPtr().getDefiningOp());
  if (auto storeOp = dyn_cast<spirv::StoreOp>(op))
    return shouldUnify(storeOp.getPtr().getDefiningOp());

  return false;
}

spirv::GlobalVariableOp ResourceAliasAnalysis::getCanonicalResource(
    const Descriptor &descriptor) const {
  auto varIt = canonicalResourceMap.find(descriptor);
  if (varIt == canonicalResourceMap.end())
    return {};
  return varIt->second;
}

spirv::GlobalVariableOp ResourceAliasAnalysis::getCanonicalResource(
    spirv::GlobalVariableOp varOp) const {
  auto descriptorIt = descriptorMap.find(varOp);
  if (descriptorIt == descriptorMap.end())
    return {};
  return getCanonicalResource(descriptorIt->second);
}

spirv::SPIRVType
ResourceAliasAnalysis::getElementType(spirv::GlobalVariableOp varOp) const {
  auto it = elementTypeMap.find(varOp);
  if (it == elementTypeMap.end())
    return {};
  return it->second;
}

void ResourceAliasAnalysis::recordIfUnifiable(
    const Descriptor &descriptor, ArrayRef<spirv::GlobalVariableOp> resources) {
  // Collect the element types for all resources in the current set.
  SmallVector<spirv::SPIRVType> elementTypes;
  for (spirv::GlobalVariableOp resource : resources) {
    Type elementType = getRuntimeArrayElementType(resource.getType());
    if (!elementType)
      return; // Unexpected resource variable type.

    auto type = cast<spirv::SPIRVType>(elementType);
    if (!type.isScalarOrVector())
      return; // Unexpected resource element type.

    elementTypes.push_back(type);
  }

  std::optional<int> index =
      deduceCanonicalResource(elementTypes, preferScalar);
  if (!index)
    return;

  // Update internal data structures for later use.
  resourceMap[descriptor].assign(resources.begin(), resources.end());
  canonicalResourceMap[descriptor] = resources[*index];
  for (const auto &resource : llvm::enumerate(resources)) {
    descriptorMap[resource.value()] = descriptor;
    elementTypeMap[resource.value()] = elementTypes[resource.index()];
  }
}

//===----------------------------------------------------------------------===//
// Patterns
//===----------------------------------------------------------------------===//

template <typename OpTy>
class ConvertAliasResource : public OpConversionPattern<OpTy> {
public:
  ConvertAliasResource(const ResourceAliasAnalysis &analysis,
                       MLIRContext *context, PatternBenefit benefit = 1)
      : OpConversionPattern<OpTy>(context, benefit), analysis(analysis) {}

protected:
  const ResourceAliasAnalysis &analysis;
};

struct ConvertVariable : public ConvertAliasResource<spirv::GlobalVariableOp> {
  using ConvertAliasResource::ConvertAliasResource;

  LogicalResult
  matchAndRewrite(spirv::GlobalVariableOp varOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The canonical variable serves every aliased view. Keep an access
    // restriction only when it also holds for the view being removed.
    auto canonicalOp = analysis.getCanonicalResource(varOp);
    rewriter.modifyOpInPlace(canonicalOp, [&] {
      for (StringRef attr : {"non_readable", "non_writable"}) {
        if (!varOp->getDiscardableAttr(attr))
          canonicalOp->removeDiscardableAttr(attr);
      }
    });
    // Just remove the aliased resource. Users will be rewritten to use the
    // canonical one.
    rewriter.eraseOp(varOp);
    return success();
  }
};

struct ConvertAddressOf : public ConvertAliasResource<spirv::AddressOfOp> {
  using ConvertAliasResource::ConvertAliasResource;

  LogicalResult
  matchAndRewrite(spirv::AddressOfOp addressOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Rewrite the AddressOf op to get the address of the canoncical resource.
    auto moduleOp = addressOp->getParentOfType<spirv::ModuleOp>();
    auto srcVarOp = cast<spirv::GlobalVariableOp>(
        SymbolTable::lookupSymbolIn(moduleOp, addressOp.getVariable()));
    auto dstVarOp = analysis.getCanonicalResource(srcVarOp);
    rewriter.replaceOpWithNewOp<spirv::AddressOfOp>(addressOp, dstVarOp);
    return success();
  }
};

struct ConvertAccessChain : public ConvertAliasResource<spirv::AccessChainOp> {
  using ConvertAliasResource::ConvertAliasResource;

  LogicalResult
  matchAndRewrite(spirv::AccessChainOp acOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto addressOp = acOp.getBasePtr().getDefiningOp<spirv::AddressOfOp>();
    if (!addressOp)
      return rewriter.notifyMatchFailure(acOp, "base ptr not addressof op");

    auto moduleOp = acOp->getParentOfType<spirv::ModuleOp>();
    auto srcVarOp = cast<spirv::GlobalVariableOp>(
        SymbolTable::lookupSymbolIn(moduleOp, addressOp.getVariable()));
    auto dstVarOp = analysis.getCanonicalResource(srcVarOp);

    spirv::SPIRVType srcElemType = analysis.getElementType(srcVarOp);
    spirv::SPIRVType dstElemType = analysis.getElementType(dstVarOp);

    if (srcElemType == dstElemType ||
        areSameBitwidthScalarOrVectorType(srcElemType, dstElemType)) {
      // We have the same bitwidth for source and destination element types.
      // Thie indices keep the same.
      rewriter.replaceOpWithNewOp<spirv::AccessChainOp>(
          acOp, adaptor.getBasePtr(), adaptor.getIndices());
      return success();
    }

    Location loc = acOp.getLoc();

    if (srcElemType.isIntOrFloat() && isa<VectorType>(dstElemType)) {
      // The source indices are for a buffer with scalar element types. Rewrite
      // them into a buffer with vector element types. We need to scale the last
      // index for the vector as a whole, then add one level of index for inside
      // the vector.
      std::optional<int64_t> srcBytes = srcElemType.getSizeInBytes();
      std::optional<int64_t> dstBytes = dstElemType.getSizeInBytes();
      if (!srcBytes || !dstBytes)
        return rewriter.notifyMatchFailure(acOp, "unknown element byte size");
      int srcNumBytes = *srcBytes;
      int dstNumBytes = *dstBytes;
      assert(dstNumBytes >= srcNumBytes && dstNumBytes % srcNumBytes == 0);

      auto indices = llvm::to_vector<4>(acOp.getIndices());
      Value oldIndex = indices.back();
      Type indexType = oldIndex.getType();

      int ratio = dstNumBytes / srcNumBytes;
      auto ratioValue = spirv::ConstantOp::create(
          rewriter, loc, indexType, rewriter.getIntegerAttr(indexType, ratio));

      indices.back() =
          spirv::SDivOp::create(rewriter, loc, indexType, oldIndex, ratioValue);
      indices.push_back(spirv::SModOp::create(rewriter, loc, indexType,
                                              oldIndex, ratioValue));

      rewriter.replaceOpWithNewOp<spirv::AccessChainOp>(
          acOp, adaptor.getBasePtr(), indices);
      return success();
    }

    if ((srcElemType.isIntOrFloat() && dstElemType.isIntOrFloat()) ||
        (isa<VectorType>(srcElemType) &&
         (isa<VectorType>(dstElemType) || dstElemType.isIntOrFloat()))) {
      // The source indices are for a buffer with larger bitwidth scalar/vector
      // element types. Rewrite them into a buffer with smaller bitwidth element
      // types. We only need to scale the last index.
      std::optional<int64_t> srcBytes = srcElemType.getSizeInBytes();
      std::optional<int64_t> dstBytes = dstElemType.getSizeInBytes();
      if (!srcBytes || !dstBytes)
        return rewriter.notifyMatchFailure(acOp, "unknown element byte size");
      int srcNumBytes = *srcBytes;
      int dstNumBytes = *dstBytes;
      assert(srcNumBytes >= dstNumBytes && srcNumBytes % dstNumBytes == 0);

      auto indices = llvm::to_vector<4>(acOp.getIndices());
      Value oldIndex = indices.back();
      Type indexType = oldIndex.getType();

      int ratio = srcNumBytes / dstNumBytes;
      auto ratioValue = spirv::ConstantOp::create(
          rewriter, loc, indexType, rewriter.getIntegerAttr(indexType, ratio));

      indices.back() =
          spirv::IMulOp::create(rewriter, loc, indexType, oldIndex, ratioValue);

      rewriter.replaceOpWithNewOp<spirv::AccessChainOp>(
          acOp, adaptor.getBasePtr(), indices);
      return success();
    }

    return rewriter.notifyMatchFailure(
        acOp, "unsupported src/dst types for spirv.AccessChain");
  }
};

struct ConvertLoad : public ConvertAliasResource<spirv::LoadOp> {
  using ConvertAliasResource::ConvertAliasResource;

  LogicalResult
  matchAndRewrite(spirv::LoadOp loadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcPtrType = cast<spirv::PointerType>(loadOp.getPtr().getType());
    auto srcElemType = cast<spirv::SPIRVType>(srcPtrType.getPointeeType());
    auto dstPtrType = cast<spirv::PointerType>(adaptor.getPtr().getType());
    auto dstElemType = cast<spirv::SPIRVType>(dstPtrType.getPointeeType());

    Location loc = loadOp.getLoc();
    auto newLoadOp = spirv::LoadOp::create(rewriter, loc, adaptor.getPtr());
    if (srcElemType == dstElemType) {
      rewriter.replaceOp(loadOp, newLoadOp->getResults());
      return success();
    }

    if (areSameBitwidthScalarOrVectorType(srcElemType, dstElemType)) {
      auto castOp = spirv::BitcastOp::create(rewriter, loc, srcElemType,
                                             newLoadOp.getValue());
      rewriter.replaceOp(loadOp, castOp->getResults());

      return success();
    }

    if ((srcElemType.isIntOrFloat() && dstElemType.isIntOrFloat()) ||
        (isa<VectorType>(srcElemType) &&
         (isa<VectorType>(dstElemType) || dstElemType.isIntOrFloat()))) {
      // The source and destination have scalar types of different bitwidths, or
      // vector types of different component counts. For such cases, we load
      // multiple smaller bitwidth values and construct a larger bitwidth one.

      std::optional<int64_t> srcBytes = srcElemType.getSizeInBytes();
      std::optional<int64_t> dstBytes = dstElemType.getSizeInBytes();
      if (!srcBytes || !dstBytes)
        return rewriter.notifyMatchFailure(loadOp, "unknown element byte size");
      int srcNumBytes = *srcBytes;
      int dstNumBytes = *dstBytes;
      assert(srcNumBytes > dstNumBytes && srcNumBytes % dstNumBytes == 0);
      int ratio = srcNumBytes / dstNumBytes;
      if (ratio > 4)
        return rewriter.notifyMatchFailure(loadOp, "more than 4 components");

      SmallVector<Value> components;
      components.reserve(ratio);
      components.push_back(newLoadOp);

      auto acOp = adaptor.getPtr().getDefiningOp<spirv::AccessChainOp>();
      if (!acOp)
        return rewriter.notifyMatchFailure(loadOp, "ptr not spirv.AccessChain");

      auto indices = llvm::to_vector<4>(acOp.getIndices());
      Type indexType = indices.back().getType();
      Value oneValue = spirv::ConstantOp::getOne(indexType, loc, rewriter);
      for (int i = 1; i < ratio; ++i) {
        // Load all subsequent components belonging to this element.
        indices.back() = spirv::IAddOp::create(rewriter, loc, indexType,
                                               indices.back(), oneValue);
        auto componentAcOp = spirv::AccessChainOp::create(
            rewriter, loc, acOp.getBasePtr(), indices);
        // Assuming little endian, this reads lower-ordered bits of the number
        // to lower-numbered components of the vector.
        components.push_back(
            spirv::LoadOp::create(rewriter, loc, componentAcOp));
      }

      // Create a vector of the components and then cast back to the larger
      // bitwidth element type. For spirv.bitcast, the lower-numbered components
      // of the vector map to lower-ordered bits of the larger bitwidth element
      // type.

      Type vectorType = srcElemType;
      if (!isa<VectorType>(srcElemType))
        vectorType = VectorType::get({ratio}, dstElemType);

      // Match each component to the source vector element type before
      // reconstructing the loaded vector.
      if (auto srcElemVecType = dyn_cast<VectorType>(srcElemType)) {
        Type dstPrimitiveType = dstElemType;
        if (auto dstElemVecType = dyn_cast<VectorType>(dstElemType))
          dstPrimitiveType = dstElemVecType.getElementType();
        if (srcElemVecType.getElementType() != dstPrimitiveType) {
          int64_t count =
              dstNumBytes / (srcElemVecType.getElementTypeBitWidth() / 8);

          // Make sure not to create 1-element vectors, which are illegal in
          // SPIR-V.
          Type castType = srcElemVecType.getElementType();
          if (count > 1)
            castType = VectorType::get({count}, castType);

          for (Value &c : components)
            c = spirv::BitcastOp::create(rewriter, loc, castType, c);
        }
      }
      Value vectorValue = spirv::CompositeConstructOp::create(
          rewriter, loc, vectorType, components);

      if (!isa<VectorType>(srcElemType))
        vectorValue =
            spirv::BitcastOp::create(rewriter, loc, srcElemType, vectorValue);
      rewriter.replaceOp(loadOp, vectorValue);
      return success();
    }

    return rewriter.notifyMatchFailure(
        loadOp, "unsupported src/dst types for spirv.Load");
  }
};

struct ConvertStore : public ConvertAliasResource<spirv::StoreOp> {
  using ConvertAliasResource::ConvertAliasResource;

  LogicalResult
  matchAndRewrite(spirv::StoreOp storeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcElemType =
        cast<spirv::PointerType>(storeOp.getPtr().getType()).getPointeeType();
    auto dstElemType =
        cast<spirv::PointerType>(adaptor.getPtr().getType()).getPointeeType();
    Location loc = storeOp.getLoc();
    Value value = adaptor.getValue();
    auto srcVector = dyn_cast<VectorType>(srcElemType);
    auto dstVector = dyn_cast<VectorType>(dstElemType);
    if (srcVector && (dstVector || dstElemType.isIntOrFloat()) &&
        srcElemType != dstElemType) {
      Type dstComponentType =
          dstVector ? dstVector.getElementType() : dstElemType;
      unsigned count = dstVector ? dstVector.getNumElements() : 1;
      if (srcVector.getElementTypeBitWidth() !=
              dstComponentType.getIntOrFloatBitWidth() ||
          srcVector.getNumElements() % count != 0)
        return rewriter.notifyMatchFailure(storeOp,
                                           "incompatible vector types");
      auto acOp = adaptor.getPtr().getDefiningOp<spirv::AccessChainOp>();
      if (!acOp)
        return rewriter.notifyMatchFailure(storeOp,
                                           "ptr not spirv.AccessChain");
      if (srcVector.getElementType() != dstComponentType)
        value = spirv::BitcastOp::create(
            rewriter, loc,
            VectorType::get(srcVector.getShape(), dstComponentType), value);
      unsigned ratio = srcVector.getNumElements() / count;
      unsigned bytes = count * dstComponentType.getIntOrFloatBitWidth() / 8;

      // Split the value into elements matching the canonical resource and store
      // them at consecutive indices. Adjust each store's alignment for
      // its byte offset from the original pointer.
      auto getPart = [&](unsigned i) -> Value {
        if (!dstVector)
          return spirv::CompositeExtractOp::create(
              rewriter, loc, dstElemType, value,
              rewriter.getI32ArrayAttr({static_cast<int32_t>(i)}));
        if (ratio == 1)
          return value;
        SmallVector<int32_t> components;
        for (unsigned j = 0; j < count; ++j)
          components.push_back(i * count + j);
        return spirv::VectorShuffleOp::create(
            rewriter, loc, dstVector, value, value,
            rewriter.getI32ArrayAttr(components));
      };
      auto firstStore = spirv::StoreOp::create(
          rewriter, loc, adaptor.getPtr(), getPart(0),
          storeOp.getMemoryAccessAttr(), storeOp.getAlignmentAttr());
      firstStore->setDiscardableAttrs(storeOp->getDiscardableAttrDictionary());
      for (unsigned i = 1; i < ratio; ++i) {
        Value part = getPart(i);
        SmallVector<Value> indices = llvm::to_vector(acOp.getIndices());
        Type indexType = indices.back().getType();
        auto offset = spirv::ConstantOp::create(
            rewriter, loc, indexType, rewriter.getIntegerAttr(indexType, i));
        indices.back() = spirv::IAddOp::create(rewriter, loc, indexType,
                                               indices.back(), offset);
        Value ptr = spirv::AccessChainOp::create(rewriter, loc,
                                                 acOp.getBasePtr(), indices);
        IntegerAttr alignment = storeOp.getAlignmentAttr();
        if (alignment)
          alignment = rewriter.getI32IntegerAttr(
              llvm::commonAlignment(llvm::Align(alignment.getInt()), i * bytes)
                  .value());
        auto store = spirv::StoreOp::create(
            rewriter, loc, ptr, part, storeOp.getMemoryAccessAttr(), alignment);
        store->setDiscardableAttrs(storeOp->getDiscardableAttrDictionary());
      }
      rewriter.eraseOp(storeOp);
      return success();
    }
    if (srcElemType != dstElemType) {
      if (!srcElemType.isIntOrFloat() || !dstElemType.isIntOrFloat())
        return rewriter.notifyMatchFailure(storeOp, "not scalar type");
      if (!areSameBitwidthScalarOrVectorType(srcElemType, dstElemType))
        return rewriter.notifyMatchFailure(storeOp, "different bitwidth");
      value = spirv::BitcastOp::create(rewriter, loc, dstElemType, value);
    }
    auto newStore = rewriter.replaceOpWithNewOp<spirv::StoreOp>(
        storeOp, adaptor.getPtr(), value, storeOp.getMemoryAccessAttr(),
        storeOp.getAlignmentAttr());
    newStore->setDiscardableAttrs(storeOp->getDiscardableAttrDictionary());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {
class UnifyAliasedResourcePass final
    : public spirv::impl::SPIRVUnifyAliasedResourcePassBase<
          UnifyAliasedResourcePass> {
public:
  explicit UnifyAliasedResourcePass(spirv::GetTargetEnvFn getTargetEnv)
      : getTargetEnvFn(std::move(getTargetEnv)) {}

  void runOnOperation() override;

private:
  spirv::GetTargetEnvFn getTargetEnvFn;
};

void UnifyAliasedResourcePass::runOnOperation() {
  spirv::ModuleOp moduleOp = getOperation();
  MLIRContext *context = &getContext();

  spirv::TargetEnvAttr targetEnv = getTargetEnvFn
                                       ? getTargetEnvFn(moduleOp)
                                       : spirv::lookupTargetEnv(moduleOp);
  if (getTargetEnvFn) {
    // This pass is only needed for targeting WebGPU, Metal, or layering
    // Vulkan on Metal via MoltenVK, where we need to translate SPIR-V into
    // WGSL or MSL. The translation has limitations.
    spirv::ClientAPI clientAPI = targetEnv.getClientAPI();
    bool isVulkanOnAppleDevices =
        clientAPI == spirv::ClientAPI::Vulkan &&
        targetEnv.getVendorID() == spirv::Vendor::Apple;
    if (clientAPI != spirv::ClientAPI::WebGPU &&
        clientAPI != spirv::ClientAPI::Metal && !isVulkanOnAppleDevices)
      return;
  }

  // WGSL treats a vector-component write as an access to the whole vector.
  // Use scalar storage for mixed scalar/vector aliases to keep independent
  // scalar stores from racing with each other.
  bool preferScalar =
      targetEnv && targetEnv.getClientAPI() == spirv::ClientAPI::WebGPU;
  ResourceAliasAnalysis analysis(moduleOp, preferScalar);

  ConversionTarget target(*context);
  target.addDynamicallyLegalOp<spirv::GlobalVariableOp, spirv::AddressOfOp,
                               spirv::AccessChainOp, spirv::LoadOp,
                               spirv::StoreOp>(
      [&analysis](Operation *op) { return !analysis.shouldUnify(op); });
  target.addLegalDialect<spirv::SPIRVDialect>();

  // Run patterns to rewrite usages of non-canonical resources.
  RewritePatternSet patterns(context);
  patterns.add<ConvertVariable, ConvertAddressOf, ConvertAccessChain,
               ConvertLoad, ConvertStore>(analysis, context);
  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns))))
    return signalPassFailure();

  // Drop aliased attribute if we only have one single bound resource for a
  // descriptor. We need to re-collect the map here given in the above the
  // conversion is best effort; certain sets may not be converted.
  AliasedResourceMap resourceMap =
      collectAliasedResources(cast<spirv::ModuleOp>(moduleOp));
  for (const auto &dr : resourceMap) {
    const auto &resources = dr.second;
    if (resources.size() == 1)
      resources.front()->removeDiscardableAttr("aliased");
  }
}
} // namespace

std::unique_ptr<mlir::OperationPass<spirv::ModuleOp>>
spirv::createUnifyAliasedResourcePass(spirv::GetTargetEnvFn getTargetEnv) {
  return std::make_unique<UnifyAliasedResourcePass>(std::move(getTargetEnv));
}
