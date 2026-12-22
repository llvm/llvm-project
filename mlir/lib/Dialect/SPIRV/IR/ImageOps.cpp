//===- ImageOps.cpp - MLIR SPIR-V Image Ops  ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines the image operations in the SPIR-V dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Common utility functions
//===----------------------------------------------------------------------===//

static bool isCoreFloat(Type type) {
  return isa<Float16Type, Float32Type, Float64Type>(type);
}

static int64_t getNumComponents(Type type) {
  if (auto vector = dyn_cast<VectorType>(type))
    return vector.getNumElements();
  return 1;
}

static spirv::ImageType getImageType(Value image) {
  Type type = image.getType();
  if (auto sampledImage = dyn_cast<spirv::SampledImageType>(type))
    type = sampledImage.getImageType();
  return cast<spirv::ImageType>(type);
}

// TODO: In the future we should model image operands better, so we can move
// some verification into ODS.
static LogicalResult verifyImageOperands(Operation *imageOp, Value image,
                                         Value coordinate,
                                         spirv::ImageOperandsAttr attr,
                                         Operation::operand_range operands) {
  spirv::ImageType imageType = getImageType(image);
  bool hasSample = attr && spirv::bitEnumContainsAny(
                               attr.getValue(), spirv::ImageOperands::Sample);
  if (imageType.getSamplingInfo() == spirv::ImageSamplingInfo::MultiSampled &&
      !hasSample)
    return imageOp->emitError("multisampled images require the Sample operand");

  if (!attr) {
    if (operands.empty())
      return success();

    return imageOp->emitError("the Image Operands should encode what operands "
                              "follow, as per Image Operands");
  }

  if (spirv::bitEnumContainsAll(attr.getValue(),
                                spirv::ImageOperands::Lod |
                                    spirv::ImageOperands::Grad))
    return imageOp->emitError(
        "it is invalid to set both the Lod and Grad bits");

  size_t index = 0;

  // The order we process operands is important. In case of multiple argument
  // taking operands, the arguments are ordered starting with operands having
  // smaller-numbered bits first.
  if (spirv::bitEnumContainsAny(attr.getValue(), spirv::ImageOperands::Bias)) {
    if (!isa<spirv::ImplicitLodOpInterface>(imageOp))
      return imageOp->emitError(
          "Bias is only valid with implicit-lod instructions");

    if (index + 1 > operands.size())
      return imageOp->emitError("Bias operand requires 1 argument");

    if (!isCoreFloat(operands[index].getType()))
      return imageOp->emitError("Bias must be a floating-point type scalar");

    if (!llvm::is_contained({spirv::Dim::Dim1D, spirv::Dim::Dim2D,
                             spirv::Dim::Dim3D, spirv::Dim::Cube},
                            imageType.getDim()))
      return imageOp->emitError(
          "Bias must only be used with an image type that has "
          "a dim operand of 1D, 2D, 3D, or Cube");

    if (imageType.getSamplingInfo() != spirv::ImageSamplingInfo::SingleSampled)
      return imageOp->emitError("Bias must only be used with an image type "
                                "that has a MS operand of 0");

    ++index;
  }

  if (spirv::bitEnumContainsAny(attr.getValue(), spirv::ImageOperands::Lod)) {
    if (!isa<spirv::ExplicitLodOpInterface>(imageOp) &&
        !isa<spirv::FetchOpInterface>(imageOp))
      return imageOp->emitError(
          "Lod is only valid with explicit-lod and fetch instructions");

    if (index + 1 > operands.size())
      return imageOp->emitError("Lod operand requires 1 argument");

    if (isa<spirv::SamplingOpInterface>(imageOp)) {
      if (!isCoreFloat(operands[index].getType()))
        return imageOp->emitError("for sampling operations, Lod must be a "
                                  "floating-point type scalar");
    } else if (!isa<IntegerType>(operands[index].getType())) {
      return imageOp->emitError(
          "for fetch operations, Lod must be an integer type scalar");
    }

    if (!llvm::is_contained({spirv::Dim::Dim1D, spirv::Dim::Dim2D,
                             spirv::Dim::Dim3D, spirv::Dim::Cube},
                            imageType.getDim()))
      return imageOp->emitError(
          "Lod must only be used with an image type that has "
          "a dim operand of 1D, 2D, 3D, or Cube");

    if (imageType.getSamplingInfo() != spirv::ImageSamplingInfo::SingleSampled)
      return imageOp->emitError("Lod must only be used with an image type that "
                                "has a MS operand of 0");

    ++index;
  }

  // Neither gradients nor offsets include the array layer.
  int64_t numCoordComponents = getNumComponents(coordinate.getType());
  if (imageType.getArrayedInfo() == spirv::ImageArrayedInfo::Arrayed)
    --numCoordComponents;

  if (spirv::bitEnumContainsAny(attr.getValue(), spirv::ImageOperands::Grad)) {
    if (!isa<spirv::ExplicitLodOpInterface>(imageOp))
      return imageOp->emitError(
          "Grad is only valid with explicit-lod instructions");

    if (index + 2 > operands.size())
      return imageOp->emitError(
          "Grad operand requires 2 arguments (scalars or vectors)");

    if (imageType.getSamplingInfo() != spirv::ImageSamplingInfo::SingleSampled)
      return imageOp->emitError("Grad must only be used with an image type "
                                "that has a MS operand of 0");

    auto dXVector = dyn_cast<mlir::VectorType>(operands[index].getType());
    auto dYVector = dyn_cast<mlir::VectorType>(operands[index + 1].getType());
    if (dXVector && dYVector) {
      if (dXVector.getNumElements() != dYVector.getNumElements() ||
          dXVector.getNumElements() != numCoordComponents)
        return imageOp->emitError(
            "number of components of each Grad argument must equal the number "
            "of components in coordinate, minus the array layer component, if "
            "present");

      if (!isCoreFloat(dXVector.getElementType()) ||
          !isCoreFloat(dYVector.getElementType()))
        return imageOp->emitError(
            "Grad arguments must be a vector of floating-point type");
    } else if (isCoreFloat(operands[index].getType()) &&
               isCoreFloat(operands[index + 1].getType())) {
      if (numCoordComponents != 1)
        return imageOp->emitError(
            "number of components of each Grad argument must equal the number "
            "of components in coordinate, minus the array layer component, if "
            "present");
    } else {
      return imageOp->emitError(
          "Grad arguments must be a scalar or vector of floating-point type");
    }

    index += 2;
  }

  if (spirv::bitEnumContainsAny(attr.getValue(),
                                spirv::ImageOperands::ConstOffset)) {
    if (spirv::bitEnumContainsAny(attr.getValue(),
                                  spirv::ImageOperands::Offset |
                                      spirv::ImageOperands::ConstOffsets))
      return imageOp->emitError(
          "ConstOffset cannot be combined with Offset or ConstOffsets");
    if (imageType.getDim() == spirv::Dim::Cube)
      return imageOp->emitError("ConstOffset is invalid for cube images");
    if (index == operands.size())
      return imageOp->emitError("ConstOffset operand requires 1 argument");

    Value offset = operands[index++];
    if (!isa_and_present<spirv::ConstantOp, spirv::ReferenceOfOp,
                         spirv::SpecConstantOperationOp>(
            offset.getDefiningOp()))
      return imageOp->emitError("ConstOffset must be a constant instruction");
    if (!getElementTypeOrSelf(offset).isInteger(32))
      return imageOp->emitError(
          "ConstOffset must be a 32-bit integer scalar or vector");

    if (getNumComponents(offset.getType()) != numCoordComponents)
      return imageOp->emitError("ConstOffset must have one component per "
                                "coordinate excluding the array layer");
  }

  if (hasSample) {
    if (!isa<spirv::FetchOpInterface, spirv::ImageReadOp, spirv::ImageWriteOp>(
            imageOp))
      return imageOp->emitError(
          "Sample is only valid with image fetch, read and write instructions");
    if (imageType.getSamplingInfo() != spirv::ImageSamplingInfo::MultiSampled)
      return imageOp->emitError("Sample requires a multisampled image");
    if (index == operands.size())
      return imageOp->emitError("Sample operand requires 1 argument");
    if (!operands[index++].getType().isInteger(32))
      return imageOp->emitError("Sample must be a 32-bit integer scalar");
  }

  if (spirv::bitEnumContainsAll(attr.getValue(),
                                spirv::ImageOperands::SignExtend |
                                    spirv::ImageOperands::ZeroExtend))
    return imageOp->emitError(
        "it is invalid to set both the sign extend and zero extend operands");

  if (spirv::bitEnumContainsAny(attr.getValue(),
                                spirv::ImageOperands::SignExtend |
                                    spirv::ImageOperands::ZeroExtend)) {
    mlir::Type texelValueTy;
    // TODO : Support sparse images when the relevant ops are added. Per spec
    // "for sparse images, the texel value type is the second member of the
    // result type."
    if (auto imgWriteOp = dyn_cast<spirv::ImageWriteOp>(imageOp))
      texelValueTy = imgWriteOp.getTexel().getType();
    else
      texelValueTy = imageOp->getResult(0).getType();

    mlir::Type elemTy = texelValueTy;
    if (auto vecTy = dyn_cast<mlir::VectorType>(texelValueTy))
      elemTy = vecTy.getElementType();

    if (auto intTy = dyn_cast<mlir::IntegerType>(elemTy)) {
      // ZeroExtend has a single additional constraint over SignExtend
      if (spirv::bitEnumContainsAny(attr.getValue(),
                                    spirv::ImageOperands::ZeroExtend) &&
          intTy.isSigned())
        return imageOp->emitError("texel type must be unsigned or signless "
                                  "when ZeroExtend is present");
    } else {
      return imageOp->emitError(
          "texel type must be a scalar or vector of integer type");
    }
  }

  // TODO: Add the validation rules for the following Image Operands.
  constexpr spirv::ImageOperands unsupportedOperands =
      spirv::ImageOperands::Offset | spirv::ImageOperands::ConstOffsets |
      spirv::ImageOperands::MinLod | spirv::ImageOperands::MakeTexelAvailable |
      spirv::ImageOperands::MakeTexelVisible;

  if (spirv::bitEnumContainsAny(attr.getValue(), unsupportedOperands))
    return imageOp->emitError("unsupported image operands: ")
           << stringifyImageOperands(attr.getValue() & unsupportedOperands);

  if (index < operands.size())
    return imageOp->emitError(
        "too many image operand arguments have been provided");

  return success();
}

//===----------------------------------------------------------------------===//
// spirv.ImageGather
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageGatherOp::verify() {
  spirv::ImageType image = getImageType(getSampledImage());
  int64_t components = image.getDim() == spirv::Dim::Cube ? 3 : 2;
  if (image.getArrayedInfo() == spirv::ImageArrayedInfo::Arrayed)
    ++components;
  if (getNumComponents(getCoordinate().getType()) < components)
    return emitOpError("expected at least ")
           << components << " coordinate components";

  return verifyImageOperands(*this, getSampledImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageDrefGather
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageDrefGatherOp::verify() {
  return verifyImageOperands(*this, getSampledImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageReadOp
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageReadOp::verify() {
  // TODO: Do we need check for: "If the Arrayed operand is 1, then additional
  // capabilities may be required; e.g., ImageCubeArray, or ImageMSArray."?

  // TODO: Ideally it should be somewhere verified that "If the Image Dim
  // operand is not SubpassData, the Image Format must not be Unknown, unless
  // the StorageImageReadWithoutFormat Capability was declared." This function
  // however may not be the suitable place for such verification.

  return verifyImageOperands(*this, getImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageWriteOp
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageWriteOp::verify() {
  // TODO: Do we need check for: "If the Arrayed operand is 1, then additional
  // capabilities may be required; e.g., ImageCubeArray, or ImageMSArray."?

  // TODO: Ideally it should be somewhere verified that "The Image Format must
  // not be Unknown, unless the StorageImageWriteWithoutFormat Capability was
  // declared." This function however may not be the suitable place for such
  // verification.

  return verifyImageOperands(*this, getImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageQuerySize
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageQuerySizeOp::verify() {
  spirv::ImageType imageType = cast<spirv::ImageType>(getImage().getType());
  Type resultType = getResult().getType();

  spirv::Dim dim = imageType.getDim();
  spirv::ImageSamplingInfo samplingInfo = imageType.getSamplingInfo();
  spirv::ImageSamplerUseInfo samplerInfo = imageType.getSamplerUseInfo();
  switch (dim) {
  case spirv::Dim::Dim1D:
  case spirv::Dim::Dim2D:
  case spirv::Dim::Dim3D:
  case spirv::Dim::Cube:
    if (samplingInfo != spirv::ImageSamplingInfo::MultiSampled &&
        samplerInfo != spirv::ImageSamplerUseInfo::SamplerUnknown &&
        samplerInfo != spirv::ImageSamplerUseInfo::NoSampler)
      return emitError(
          "if Dim is 1D, 2D, 3D, or Cube, "
          "it must also have either an MS of 1 or a Sampled of 0 or 2");
    break;
  case spirv::Dim::Buffer:
  case spirv::Dim::Rect:
    break;
  default:
    return emitError("the Dim operand of the image type must "
                     "be 1D, 2D, 3D, Buffer, Cube, or Rect");
  }

  unsigned componentNumber = 0;
  switch (dim) {
  case spirv::Dim::Dim1D:
  case spirv::Dim::Buffer:
    componentNumber = 1;
    break;
  case spirv::Dim::Dim2D:
  case spirv::Dim::Cube:
  case spirv::Dim::Rect:
    componentNumber = 2;
    break;
  case spirv::Dim::Dim3D:
    componentNumber = 3;
    break;
  default:
    break;
  }

  if (imageType.getArrayedInfo() == spirv::ImageArrayedInfo::Arrayed)
    componentNumber += 1;

  unsigned resultComponentNumber = 1;
  if (auto resultVectorType = dyn_cast<VectorType>(resultType))
    resultComponentNumber = resultVectorType.getNumElements();

  if (componentNumber != resultComponentNumber)
    return emitError("expected the result to have ")
           << componentNumber << " component(s), but found "
           << resultComponentNumber << " component(s)";

  return success();
}

//===----------------------------------------------------------------------===//
// spirv.ImageSampleImplicitLod
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageSampleImplicitLodOp::verify() {
  return verifyImageOperands(*this, getSampledImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageSampleExplicitLod
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageSampleExplicitLodOp::verify() {
  // TODO: It should be verified somewhere that: "Unless the Kernel capability
  // is declared, it [Coordinate] must be floating point."

  return verifyImageOperands(*this, getSampledImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageSampleProjDrefImplicitLod
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageSampleProjDrefImplicitLodOp::verify() {
  return verifyImageOperands(*this, getSampledImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageFetchOp
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageFetchOp::verify() {
  return verifyImageOperands(*this, getImage(), getCoordinate(),
                             getImageOperandsAttr(), getOperandArguments());
}

//===----------------------------------------------------------------------===//
// spirv.ImageTexelPointer
//===----------------------------------------------------------------------===//

LogicalResult spirv::ImageTexelPointerOp::verify() {
  auto imagePtr = cast<spirv::PointerType>(getImage().getType());
  auto image = dyn_cast<spirv::ImageType>(imagePtr.getPointeeType());
  if (!image)
    return emitOpError("expected a pointer to an image");

  auto resultPtr = cast<spirv::PointerType>(getResult().getType());
  if (resultPtr.getStorageClass() != spirv::StorageClass::Image)
    return emitOpError("expected result pointer in the Image storage class");
  if (!isa<IntegerType, FloatType, NoneType>(resultPtr.getPointeeType()))
    return emitOpError("expected result to point to a scalar number or void");
  if (resultPtr.getPointeeType() != image.getElementType())
    return emitOpError("result pointee type must match the image sampled type");

  int64_t components = 0;
  switch (image.getDim()) {
  case spirv::Dim::Dim1D:
  case spirv::Dim::Buffer:
    components = 1;
    break;
  case spirv::Dim::Dim2D:
  case spirv::Dim::Rect:
    components = 2;
    break;
  case spirv::Dim::Dim3D:
  case spirv::Dim::Cube:
    components = 3;
    break;
  case spirv::Dim::SubpassData:
    return emitOpError("cannot form a texel pointer into a SubpassData image");
  }
  // For cube arrays the third component encodes both face and layer.
  if (image.getArrayedInfo() == spirv::ImageArrayedInfo::Arrayed &&
      image.getDim() != spirv::Dim::Cube)
    ++components;
  if (getNumComponents(getCoordinate().getType()) != components)
    return emitOpError("expected ") << components << " coordinate component(s)";

  if (image.getSamplingInfo() == spirv::ImageSamplingInfo::SingleSampled &&
      !matchPattern(getSample(), m_Zero()))
    return emitOpError("expected a zero sample for a single-sampled image");

  return success();
}
