//====- LowerToLLVM.cpp - Lowering from CIR to LLVMIR ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements lowering of CIR operations to LLVMIR.
//
//===----------------------------------------------------------------------===//

#include "LowerToLLVM.h"
#include "LowerToLLVMMetadata.h"
#include "LowerToLLVMOffloadPrintf.h"
#include "LowerToLLVMOpenCLMetadata.h"

#include <array>
#include <optional>

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/OpenMPToLLVM/ConvertOpenMPToLLVM.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/OpenMP/Transforms/Passes.h"
#include "mlir/Dialect/Ptr/IR/MemorySpaceInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Types.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDataLayout.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"
#include "clang/CIR/LoweringHelpers.h"
#include "clang/CIR/MissingFeatures.h"
#include "clang/CIR/Passes.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/AtomicScope.h"

using namespace cir;
using namespace llvm;

namespace cir {
namespace direct {

//===----------------------------------------------------------------------===//
// Helper Methods
//===----------------------------------------------------------------------===//

namespace {
/// If the given type is a vector or matrix type, return its element type.
/// Otherwise return the given type unchanged.
mlir::Type elementTypeIfVectorOrMatrix(mlir::Type type) {
  return llvm::TypeSwitch<mlir::Type, mlir::Type>(type)
      .Case<cir::VectorType, cir::MatrixType, mlir::VectorType>(
          [](auto p) { return p.getElementType(); })
      .Default([](mlir::Type p) { return p; });
}
} // namespace

static constexpr char kTypeConversionErrorMsg[] =
    "ClangIR lowering NYI: cannot convert ";

static mlir::InFlightDiagnostic emitTypeConversionError(mlir::Operation *op,
                                                        mlir::Type type) {
  return op->emitError() << kTypeConversionErrorMsg << type;
}

static mlir::InFlightDiagnostic emitTypeConversionError(mlir::Location loc,
                                                        mlir::Type type) {
  return mlir::emitError(loc) << kTypeConversionErrorMsg << type;
}

/// Alignment to use for a memory access whose op carries no explicit alignment.
/// For _BitInt the storage integer iM's ABI alignment (e.g. i128's 16)
/// over-aligns the value, so use the _BitInt language alignment (e.g. 8).
/// An SVE count lowers to target("aarch64.svcount"), which the MLIR data
/// layout cannot size, so it also uses its language alignment.
static uint64_t getMemoryFallbackAlignment(mlir::Operation *op,
                                           mlir::Type cirType,
                                           mlir::Type llvmMemType,
                                           const mlir::DataLayout &dataLayout) {
  if (cir::isBitIntType(cirType) || mlir::isa<cir::SveCountType>(cirType))
    return cir::CIRDataLayout(op->getParentOfType<mlir::ModuleOp>())
        .getTypeLanguageAlignment(cirType);
  return dataLayout.getTypeABIAlignment(llvmMemType);
}

static mlir::Value createIntCast(mlir::OpBuilder &bld, mlir::Value src,
                                 mlir::IntegerType dstTy,
                                 bool isSigned = false) {
  mlir::Type srcTy = src.getType();
  assert(mlir::isa<mlir::IntegerType>(srcTy));

  unsigned srcWidth = mlir::cast<mlir::IntegerType>(srcTy).getWidth();
  unsigned dstWidth = mlir::cast<mlir::IntegerType>(dstTy).getWidth();
  mlir::Location loc = src.getLoc();

  if (dstWidth > srcWidth && isSigned)
    return mlir::LLVM::SExtOp::create(bld, loc, dstTy, src);
  if (dstWidth > srcWidth)
    return mlir::LLVM::ZExtOp::create(bld, loc, dstTy, src);
  if (dstWidth < srcWidth)
    return mlir::LLVM::TruncOp::create(bld, loc, dstTy, src);
  return mlir::LLVM::BitcastOp::create(bld, loc, dstTy, src);
}

/// Cast a _BitInt(N) value between its literal width iN and its padded
/// in-memory storage iM (sign/zero-extend to memory per signedness so the
/// padding bits are well-defined, truncate back on load; matches classic
/// CodeGen).  Callers must first rule out the unsupported byte-array storage
/// form (isSplitStorageBitInt / a null convertTypeForMemory result).
static mlir::Value
castBitIntMemoryStorage(mlir::ConversionPatternRewriter &rewriter,
                        const mlir::DataLayout &dataLayout, cir::IntType intTy,
                        mlir::Value value, bool toMemory) {
  unsigned storageBits = intTy.getStorageTypeWidth(dataLayout);
  if (storageBits == intTy.getWidth())
    return value;
  unsigned dstBits = toMemory ? storageBits : intTy.getWidth();
  return createIntCast(rewriter, value, rewriter.getIntegerType(dstBits),
                       /*isSigned=*/toMemory && intTy.isSigned());
}

static mlir::LLVM::Visibility
lowerCIRVisibilityToLLVMVisibility(cir::VisibilityKind visibilityKind) {
  switch (visibilityKind) {
  case cir::VisibilityKind::Default:
    return ::mlir::LLVM::Visibility::Default;
  case cir::VisibilityKind::Hidden:
    return ::mlir::LLVM::Visibility::Hidden;
  case cir::VisibilityKind::Protected:
    return ::mlir::LLVM::Visibility::Protected;
  }
  llvm_unreachable("fully covered switch");
}

static mlir::Value
emitBoolVecConversion(mlir::ConversionPatternRewriter &rewriter,
                      mlir::Value srcVec, unsigned numElementsDst) {
  auto srcTy = mlir::cast<mlir::VectorType>(srcVec.getType());
  unsigned numElementsSrc = srcTy.getNumElements();
  if (numElementsSrc == numElementsDst)
    return srcVec;

  SmallVector<int32_t, 8> mask(numElementsDst, -1);
  for (unsigned i : llvm::seq(std::min(numElementsDst, numElementsSrc)))
    mask[i] = i;

  mlir::Location loc = srcVec.getLoc();
  auto poison = mlir::LLVM::PoisonOp::create(rewriter, loc, srcVec.getType());
  return mlir::LLVM::ShuffleVectorOp::create(rewriter, loc, srcVec, poison,
                                             mask);
}

/// Convert \p value between a fixed-length vector and a scalable vector of
/// type \p dstTy. The two have the same element type, or one is a fixed-length
/// vector of i8 predicate bytes and the other a scalable vector of i1
/// predicate lanes.
static mlir::Value emitFixedScalableVectorCast(mlir::OpBuilder &builder,
                                               mlir::Location loc,
                                               mlir::Value value,
                                               mlir::VectorType dstTy) {
  auto srcTy = mlir::cast<mlir::VectorType>(value.getType());
  assert(srcTy.isScalable() != dstTy.isScalable() &&
         "expected one fixed-length and one scalable vector");
  assert((srcTy.getElementType() == dstTy.getElementType() ||
          (srcTy.getElementType().isInteger(8) &&
           dstTy.getElementType().isInteger(1)) ||
          (srcTy.getElementType().isInteger(1) &&
           dstTy.getElementType().isInteger(8))) &&
         "fixed/scalable bitcast requires matching element types or an "
         "i8/i1 predicate conversion");
  auto zero = builder.getI64IntegerAttr(0);

  if (!srcTy.isScalable()) {
    // Fixed predicates use i8 elements, while their scalable type uses i1
    // elements. Insert into a scalable i8 vector, bitcast it to i1
    // elements, and extract the destination type if the element count
    // was rounded up to a multiple of 8.
    bool isPredicate = dstTy.getElementType().isInteger(1) &&
                       srcTy.getElementType().isInteger(8);
    mlir::VectorType insertTy = dstTy;
    if (isPredicate) {
      int64_t numBytes = llvm::divideCeil(dstTy.getDimSize(0), 8);
      insertTy =
          mlir::VectorType::get(numBytes, srcTy.getElementType(), {true});
    }

    mlir::Value poison = mlir::LLVM::PoisonOp::create(builder, loc, insertTy);
    mlir::Value result =
        mlir::LLVM::vector_insert::create(builder, loc, poison, value, zero);
    if (isPredicate) {
      auto paddedTy = mlir::VectorType::get(insertTy.getDimSize(0) * 8,
                                            dstTy.getElementType(), {true});
      result = mlir::LLVM::BitcastOp::create(builder, loc, paddedTy, result);
      if (paddedTy != dstTy)
        result = mlir::LLVM::vector_extract::create(builder, loc, dstTy, result,
                                                    zero);
    }
    return result;
  }

  mlir::Value source = value;
  // Convert a scalable i1 predicate to scalable i8 before extracting its
  // fixed i8 representation.
  if (srcTy.getElementType().isInteger(1) &&
      dstTy.getElementType().isInteger(8)) {
    int64_t size = srcTy.getDimSize(0);
    if (size % 8 != 0) {
      auto paddedTy = mlir::VectorType::get(llvm::alignTo(size, 8),
                                            srcTy.getElementType(), {true});
      mlir::Value padded = mlir::LLVM::ZeroOp::create(builder, loc, paddedTy);
      source =
          mlir::LLVM::vector_insert::create(builder, loc, padded, source, zero);
      size = llvm::alignTo(size, 8);
    }
    auto byteVecTy =
        mlir::VectorType::get(size / 8, dstTy.getElementType(), {true});
    source = mlir::LLVM::BitcastOp::create(builder, loc, byteVecTy, source);
  }

  return mlir::LLVM::vector_extract::create(builder, loc, dstTy, source, zero);
}

/// Emits the value from memory as expected by its users. Should be called when
/// the memory represetnation of a CIR type is not equal to its scalar
/// representation.
static mlir::Value emitFromMemory(mlir::ConversionPatternRewriter &rewriter,
                                  const mlir::TypeConverter &converter,
                                  mlir::DataLayout const &dataLayout,
                                  cir::LoadOp op, mlir::Value value) {
  // TODO(cir): Handle other types similarly to clang's codegen EmitFromMemory
  if (auto boolTy = mlir::dyn_cast<cir::BoolType>(op.getType())) {
    // Create a cast value from specified size in datalayout to i1
    assert(value.getType().isInteger(dataLayout.getTypeSizeInBits(boolTy)));
    return createIntCast(rewriter, value, rewriter.getI1Type());
  }

  // Convert the `iN` back to boolean vectors
  if (auto vecTy = mlir::dyn_cast<cir::VectorType>(op.getType())) {
    if (mlir::isa<cir::BoolType>(vecTy.getElementType())) {
      if (vecTy.isScalable())
        return value;
      auto rawIntTy = mlir::cast<mlir::IntegerType>(value.getType());
      auto paddedVecTy = cir::VectorType::getFixed(vecTy.getElementType(),
                                                   rawIntTy.getWidth());
      mlir::Type mlirVecTy = converter.convertType(paddedVecTy);
      // Bitcast iP --> <P x i1>.
      auto v = mlir::LLVM::BitcastOp::create(rewriter, value.getLoc(),
                                             mlirVecTy, value);
      // Shuffle <P x i1> --> <N x i1> (N is the actual bit size).
      return emitBoolVecConversion(rewriter, v, vecTy.getFixedSize());
    }
  }

  // Truncate the padded storage integer back to the _BitInt's literal width.
  if (auto intTy = mlir::dyn_cast<cir::IntType>(op.getType());
      cir::isBitIntType(intTy))
    return castBitIntMemoryStorage(rewriter, dataLayout, intTy, value,
                                   /*toMemory=*/false);

  return value;
}

/// Emits a value to memory with the expected scalar type. Should be called when
/// the memory represetnation of a CIR type is not equal to its scalar
/// representation.
static mlir::Value emitToMemory(mlir::ConversionPatternRewriter &rewriter,
                                mlir::DataLayout const &dataLayout,
                                mlir::Type origType, mlir::Value value) {

  // TODO(cir): Handle other types similarly to clang's codegen EmitToMemory
  if (auto boolTy = mlir::dyn_cast<cir::BoolType>(origType)) {
    // Create zext of value from i1 to i8
    mlir::IntegerType memType =
        rewriter.getIntegerType(dataLayout.getTypeSizeInBits(boolTy));
    return createIntCast(rewriter, value, memType);
  }

  // Boolean vectors use:
  //  * `iN` for fixed-width vectors,
  //  * `<vscale x N x i1>` for scalable vectors,
  // as storage type.
  if (auto vecTy = mlir::dyn_cast<cir::VectorType>(origType)) {
    if (mlir::isa<cir::BoolType>(vecTy.getElementType())) {
      mlir::Type resultTy;
      if (vecTy.isScalable())
        resultTy =
            mlir::VectorType::get(vecTy.getSize().getKnownMinValue(),
                                  vecTy.getElementType(), vecTy.isScalable());
      else {
        resultTy = mlir::IntegerType::get(origType.getContext(),
                                          vecTy.getBoolStorageWidth());
        value =
            emitBoolVecConversion(rewriter, value, vecTy.getBoolStorageWidth());
      }
      return mlir::LLVM::BitcastOp::create(rewriter, value.getLoc(), resultTy,
                                           value);
    }
  }

  // Sign/zero-extend the _BitInt value to its padded storage integer.
  if (auto intTy = mlir::dyn_cast<cir::IntType>(origType);
      cir::isBitIntType(intTy))
    return castBitIntMemoryStorage(rewriter, dataLayout, intTy, value,
                                   /*toMemory=*/true);

  return value;
}

mlir::LLVM::Linkage convertLinkage(cir::GlobalLinkageKind linkage) {
  using CIR = cir::GlobalLinkageKind;
  using LLVM = mlir::LLVM::Linkage;

  switch (linkage) {
  case CIR::AppendingLinkage:
    return LLVM::Appending;
  case CIR::AvailableExternallyLinkage:
    return LLVM::AvailableExternally;
  case CIR::CommonLinkage:
    return LLVM::Common;
  case CIR::ExternalLinkage:
    return LLVM::External;
  case CIR::ExternalWeakLinkage:
    return LLVM::ExternWeak;
  case CIR::InternalLinkage:
    return LLVM::Internal;
  case CIR::LinkOnceAnyLinkage:
    return LLVM::Linkonce;
  case CIR::LinkOnceODRLinkage:
    return LLVM::LinkonceODR;
  case CIR::PrivateLinkage:
    return LLVM::Private;
  case CIR::WeakAnyLinkage:
    return LLVM::Weak;
  case CIR::WeakODRLinkage:
    return LLVM::WeakODR;
  };
  llvm_unreachable("Unknown CIR linkage type");
}

static mlir::LLVM::CConv convertCallingConv(cir::CallingConv callingConv) {
  using CIR = cir::CallingConv;
  using LLVM = mlir::LLVM::CConv;

  switch (callingConv) {
  case CIR::C:
    return LLVM::C;
  case CIR::PreserveMost:
    return LLVM::PreserveMost;
  case CIR::PreserveAll:
    return LLVM::PreserveAll;
  case CIR::PreserveNone:
    return LLVM::PreserveNone;
  case CIR::PTXKernel:
    return LLVM::PTX_Kernel;
  case CIR::SpirFunction:
    return LLVM::SPIR_FUNC;
  case CIR::SpirKernel:
    return LLVM::SPIR_KERNEL;
  case CIR::X86_64_SysV:
    return LLVM::X86_64_SysV;
  case CIR::Win64:
    return LLVM::Win64;
  case CIR::X86_VectorCall:
    return LLVM::X86_VectorCall;
  case CIR::AMDGPUKernel:
    return LLVM::AMDGPU_KERNEL;
  case CIR::AArch64VectorCall:
    return LLVM::AArch64_VectorCall;
  }
  llvm_unreachable("Unknown calling convention");
}

static mlir::LLVM::TailCallKind convertTailCallKind(cir::TailCallKind kind) {
  using CIR = cir::TailCallKind;
  using LLVM = mlir::LLVM::TailCallKind;

  switch (kind) {
  case CIR::None:
    return LLVM::None;
  case CIR::Tail:
    return LLVM::Tail;
  case CIR::MustTail:
    return LLVM::MustTail;
  case CIR::NoTail:
    return LLVM::NoTail;
  }
  llvm_unreachable("Unknown tail call kind");
}

static mlir::LLVM::uwtable::UWTableKind
convertUWTableKind(cir::UnwindTableKind kind) {
  using CIR = cir::UnwindTableKind;
  using LLVM = mlir::LLVM::uwtable::UWTableKind;

  switch (kind) {
  case CIR::None:
    return LLVM::None;
  case CIR::Sync:
    return LLVM::Sync;
  case CIR::Async:
    return LLVM::Async;
  }
  llvm_unreachable("Unknown CIR unwind table kind");
}

static mlir::LLVM::framePointerKind::FramePointerKind
convertFramePointerKind(cir::FramePointerKind kind) {
  using CIR = cir::FramePointerKind;
  using LLVM = mlir::LLVM::framePointerKind::FramePointerKind;

  switch (kind) {
  case CIR::None:
    return LLVM::None;
  case CIR::NonLeaf:
    return LLVM::NonLeaf;
  case CIR::All:
    return LLVM::All;
  case CIR::Reserved:
    return LLVM::Reserved;
  case CIR::NonLeafNoReserve:
    return LLVM::NonLeafNoReserve;
  }
  llvm_unreachable("Unknown CIR frame pointer kind");
}

/// The "frame-pointer" module flag holds an llvm::FramePointerKind value, as
/// written by llvm::Module::setFramePointer.
static llvm::FramePointerKind
convertFramePointerKindToLLVMIR(cir::FramePointerKind kind) {
  using CIR = cir::FramePointerKind;
  using LLVM = llvm::FramePointerKind;

  switch (kind) {
  case CIR::None:
    return LLVM::None;
  case CIR::NonLeaf:
    return LLVM::NonLeaf;
  case CIR::All:
    return LLVM::All;
  case CIR::Reserved:
    return LLVM::Reserved;
  case CIR::NonLeafNoReserve:
    return LLVM::NonLeafNoReserve;
  }
  llvm_unreachable("Unknown CIR frame pointer kind");
}

template <typename CIROp, typename LLVMOp>
static mlir::LogicalResult
lowerMemTransferOp(CIROp op, typename CIROp::Adaptor adaptor,
                   mlir::ConversionPatternRewriter &rewriter) {
  mlir::ArrayAttr argAttrs;
  if (op.getDstAlignment() || op.getSrcAlignment()) {
    mlir::NamedAttribute dstAlignAttr = rewriter.getNamedAttr(
        mlir::LLVM::LLVMDialect::getAlignAttrName(),
        rewriter.getI64IntegerAttr(op.getDstAlignment().value_or(1)));
    mlir::NamedAttribute srcAlignAttr = rewriter.getNamedAttr(
        mlir::LLVM::LLVMDialect::getAlignAttrName(),
        rewriter.getI64IntegerAttr(op.getSrcAlignment().value_or(1)));
    argAttrs = rewriter.getArrayAttr({
        /*dst_attrs=*/rewriter.getDictionaryAttr({dstAlignAttr}),
        /*src_attrs=*/rewriter.getDictionaryAttr({srcAlignAttr}),
    });
  }
  rewriter.replaceOpWithNewOp<LLVMOp>(
      op, adaptor.getDst(), adaptor.getSrc(), adaptor.getLen(),
      /*isVolatile=*/false, /*tbaa_struct=*/nullptr,
      /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
      /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr, /*arg_attrs=*/argAttrs,
      /*res_attrs=*/nullptr);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMemCpyOpLowering::matchAndRewrite(
    cir::MemCpyOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerMemTransferOp<cir::MemCpyOp, mlir::LLVM::MemcpyOp>(op, adaptor,
                                                                 rewriter);
}

mlir::LogicalResult CIRToLLVMMemMoveOpLowering::matchAndRewrite(
    cir::MemMoveOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerMemTransferOp<cir::MemMoveOp, mlir::LLVM::MemmoveOp>(op, adaptor,
                                                                   rewriter);
}

mlir::LogicalResult CIRToLLVMMemSetOpLowering::matchAndRewrite(
    cir::MemSetOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  // Capture the alignment before the replace erases `op`.
  mlir::Attribute alignAttr = op.getAlignmentAttr();
  auto memset = rewriter.replaceOpWithNewOp<mlir::LLVM::MemsetOp>(
      op, adaptor.getDst(), adaptor.getVal(), adaptor.getLen(),
      /*isVolatile=*/false);

  if (alignAttr) {
    // Construct a list full of empty attributes.
    llvm::SmallVector<mlir::Attribute> attrs{memset.getNumOperands(),
                                             rewriter.getDictionaryAttr({})};
    llvm::SmallVector<mlir::NamedAttribute> destAttrs;
    destAttrs.push_back(
        {mlir::LLVM::LLVMDialect::getAlignAttrName(), alignAttr});
    attrs[memset.odsIndex_dst] = rewriter.getDictionaryAttr(destAttrs);

    auto arrayAttr = rewriter.getArrayAttr(attrs);
    memset.setArgAttrsAttr(arrayAttr);
  }

  return mlir::success();
}

static mlir::Value getLLVMIntCast(mlir::ConversionPatternRewriter &rewriter,
                                  mlir::Value llvmSrc, mlir::Type llvmDstIntTy,
                                  bool isUnsigned, uint64_t cirSrcWidth,
                                  uint64_t cirDstIntWidth) {
  if (cirSrcWidth == cirDstIntWidth)
    return llvmSrc;

  auto loc = llvmSrc.getLoc();
  if (cirSrcWidth < cirDstIntWidth) {
    if (isUnsigned)
      return mlir::LLVM::ZExtOp::create(rewriter, loc, llvmDstIntTy, llvmSrc);
    return mlir::LLVM::SExtOp::create(rewriter, loc, llvmDstIntTy, llvmSrc);
  }

  // Otherwise truncate
  return mlir::LLVM::TruncOp::create(rewriter, loc, llvmDstIntTy, llvmSrc);
}

class CIRAttrToValue {
public:
  CIRAttrToValue(mlir::Location parentLoc, mlir::ModuleOp parentModule,
                 mlir::Operation *symbolScope,
                 mlir::ConversionPatternRewriter &rewriter,
                 mlir::SymbolTableCollection &symbolTables,
                 const mlir::TypeConverter *converter,
                 const CIRPreConversionTypeMap &preConversionTypes,
                 LLVMBlockAddressInfo *blockInfoAddr = nullptr)
      : parentLoc(parentLoc), parentModule(parentModule),
        symbolScope(symbolScope), rewriter(rewriter),
        symbolTables(symbolTables), converter(converter),
        preConversionTypes(preConversionTypes), blockInfoAddr(blockInfoAddr) {}

#define GET_CIR_ATTR_TO_VALUE_VISITOR_DECLS
#include "clang/CIR/Dialect/IR/CIRLowering.inc"
#undef GET_CIR_ATTR_TO_VALUE_VISITOR_DECLS

private:
  struct LoweredGlobalSymbol {
    mlir::Value addr;
    mlir::Type sourceType;
    mlir::Type originalType;
    unsigned addrSpace;
  };

  LoweredGlobalSymbol getAddressOfSymbol(mlir::FlatSymbolRefAttr symbol,
                                         bool isVTable = false);
  mlir::Value castGlobalAddrToType(mlir::Value addr, mlir::Type attrType,
                                   mlir::Type sourceType, unsigned addrSpace);

  mlir::Location parentLoc;
  // TODO: data layout is currently queried on the parent module. This will need
  // to be updated to query the data layout out of the nested module if present.
  mlir::ModuleOp parentModule;
  mlir::Operation *symbolScope;
  mlir::ConversionPatternRewriter &rewriter;
  mlir::SymbolTableCollection &symbolTables;
  const mlir::TypeConverter *converter;
  const CIRPreConversionTypeMap &preConversionTypes;
  // Only available when lowering global initializers that may contain block
  // address attributes. Used to resolve a BlockAddrInfoAttr to its block tag.
  LLVMBlockAddressInfo *blockInfoAddr;
};

/// Switches on the type of attribute and calls the appropriate conversion.
mlir::Value
lowerCirAttrAsValue(mlir::Location parentLoc, mlir::ModuleOp parentModule,
                    mlir::Operation *symbolScope, const mlir::Attribute attr,
                    mlir::ConversionPatternRewriter &rewriter,
                    mlir::SymbolTableCollection &symbolTables,
                    const mlir::TypeConverter *converter,
                    const CIRPreConversionTypeMap &preConversionTypes,
                    LLVMBlockAddressInfo *blockInfoAddr) {
  CIRAttrToValue valueConverter(parentLoc, parentModule, symbolScope, rewriter,
                                symbolTables, converter, preConversionTypes,
                                blockInfoAddr);
  return valueConverter.visit(attr);
}

static mlir::LLVM::ModRefInfo convertModRefInfo(cir::ModRefInfo info) {
  switch (info) {
  case cir::ModRefInfo::NoModRef:
    return mlir::LLVM::ModRefInfo::NoModRef;
  case cir::ModRefInfo::Ref:
    return mlir::LLVM::ModRefInfo::Ref;
  case cir::ModRefInfo::Mod:
    return mlir::LLVM::ModRefInfo::Mod;
  case cir::ModRefInfo::ModRef:
    return mlir::LLVM::ModRefInfo::ModRef;
  }
  llvm_unreachable("unhandled cir::ModRefInfo");
}

/// A null input stays null, which is how both dialects spell unknown effects.
static mlir::LLVM::MemoryEffectsAttr
convertMemoryEffects(mlir::MLIRContext *ctx, cir::MemoryEffectsAttr effects) {
  if (!effects)
    return {};

  return mlir::LLVM::MemoryEffectsAttr::get(
      ctx, convertModRefInfo(effects.getOther()),
      convertModRefInfo(effects.getArgMem()),
      convertModRefInfo(effects.getInaccessibleMem()),
      convertModRefInfo(effects.getErrnoMem()),
      convertModRefInfo(effects.getTargetMem0()),
      convertModRefInfo(effects.getTargetMem1()));
}

static void convertCallEffects(mlir::Operation *callOp, bool isNothrow,
                               cir::MemoryEffectsAttr effects,
                               mlir::LLVM::MemoryEffectsAttr &memoryEffect,
                               bool &noUnwind, bool &willReturn,
                               bool &noReturn) {
  memoryEffect = convertMemoryEffects(callOp->getContext(), effects);
  // CIR spells two separate cannot-unwind facts, nothrow for a callee
  // declared not to throw and nounwind for one whose effects rule out
  // unwinding.  LLVM has only nounwind, so either one sets it.
  noUnwind = isNothrow || cir::hasUnitAttr(callOp, cir::UnitAttrKind::NoUnwind);
  willReturn = cir::hasUnitAttr(callOp, cir::UnitAttrKind::WillReturn);
  noReturn = cir::hasUnitAttr(callOp, cir::UnitAttrKind::NoReturn);
}

static mlir::LLVM::CallIntrinsicOp
createCallLLVMIntrinsicOp(mlir::ConversionPatternRewriter &rewriter,
                          mlir::Location loc, const llvm::Twine &intrinsicName,
                          mlir::Type resultTy, mlir::ValueRange operands,
                          mlir::LLVM::FastmathFlags fastmathFlags = {}) {
  auto intrinsicNameAttr =
      mlir::StringAttr::get(rewriter.getContext(), intrinsicName);
  auto fmfAttr =
      mlir::LLVM::FastmathFlagsAttr::get(rewriter.getContext(), fastmathFlags);
  // CallIntrinsicOp has distinct void / result create overloads. The FMF
  // builders take a TypeRange for results.
  if (resultTy)
    return mlir::LLVM::CallIntrinsicOp::create(
        rewriter, loc, mlir::TypeRange{resultTy}, intrinsicNameAttr, operands,
        fmfAttr);
  return mlir::LLVM::CallIntrinsicOp::create(rewriter, loc, intrinsicNameAttr,
                                             operands, fmfAttr);
}

static mlir::LLVM::CallIntrinsicOp replaceOpWithCallLLVMIntrinsicOp(
    mlir::ConversionPatternRewriter &rewriter, mlir::Operation *op,
    const llvm::Twine &intrinsicName, mlir::Type resultTy,
    mlir::ValueRange operands, mlir::LLVM::FastmathFlags fastmathFlags = {}) {
  mlir::LLVM::CallIntrinsicOp callIntrinOp = createCallLLVMIntrinsicOp(
      rewriter, op->getLoc(), intrinsicName, resultTy, operands, fastmathFlags);
  rewriter.replaceOp(op, callIntrinOp.getOperation());
  return callIntrinOp;
}

static llvm::StringRef getConstrainedRoundingMetadata(cir::FenvAttr fenv) {
  switch (fenv.getDynamicRoundingMode()) {
  case cir::FPDynamicRoundingMode::ToNearest:
    return "round.tonearest";
  case cir::FPDynamicRoundingMode::Downward:
    return "round.downward";
  case cir::FPDynamicRoundingMode::Upward:
    return "round.upward";
  case cir::FPDynamicRoundingMode::UpwardZero:
    return "round.towardzero";
  case cir::FPDynamicRoundingMode::ToNearestAway:
    return "round.tonearestaway";
  case cir::FPDynamicRoundingMode::Unknown:
    return "round.dynamic";
  }
  llvm_unreachable("unknown FP dynamic rounding mode");
}

static llvm::StringRef getConstrainedExceptMetadata(cir::FenvAttr fenv) {
  if (fenv.canIgnoreExceptions())
    return "fpexcept.ignore";
  return fenv.getStrictExcept() ? "fpexcept.strict" : "fpexcept.maytrap";
}

static mlir::Value
createFenvMetadataValue(mlir::ConversionPatternRewriter &rewriter,
                        mlir::Location loc, llvm::StringRef str) {
  auto mdString = mlir::LLVM::MDStringAttr::get(
      rewriter.getContext(), mlir::StringAttr::get(rewriter.getContext(), str));
  return mlir::LLVM::MetadataAsValueOp::create(rewriter, loc, mdString);
}

mlir::LogicalResult lowerToConstrainedFPIntrinsic(
    mlir::Operation *op, mlir::ValueRange operands, cir::FenvAttr fenv,
    mlir::Type llvmResTy, mlir::ConversionPatternRewriter &rewriter,
    llvm::StringRef constrainedMnemonic, bool hasRoundingMode,
    mlir::LLVM::FastmathFlags fastmathFlags) {
  mlir::Location loc = op->getLoc();
  llvm::SmallVector<mlir::Value> callOperands(operands.begin(), operands.end());
  if (hasRoundingMode)
    callOperands.push_back(createFenvMetadataValue(
        rewriter, loc, getConstrainedRoundingMetadata(fenv)));
  callOperands.push_back(createFenvMetadataValue(
      rewriter, loc, getConstrainedExceptMetadata(fenv)));

  replaceOpWithCallLLVMIntrinsicOp(
      rewriter, op, "llvm.experimental.constrained." + constrainedMnemonic,
      llvmResTy, callOperands, fastmathFlags);
  return mlir::success();
}

static mlir::LLVM::FastmathFlags
convertFastMathFlags(cir::FastMathFlags cirFlags);

static mlir::Value createConstrainedFPIntrinsicCall(
    mlir::ConversionPatternRewriter &rewriter, mlir::Location loc,
    mlir::ValueRange operands, mlir::Type llvmResTy, cir::FenvAttr fenv,
    llvm::StringRef constrainedMnemonic, bool hasRoundingMode,
    mlir::LLVM::FastmathFlags fastmathFlags = {}) {
  llvm::SmallVector<mlir::Value> callOperands(operands.begin(), operands.end());
  if (hasRoundingMode)
    callOperands.push_back(createFenvMetadataValue(
        rewriter, loc, getConstrainedRoundingMetadata(fenv)));

  callOperands.push_back(createFenvMetadataValue(
      rewriter, loc, getConstrainedExceptMetadata(fenv)));

  mlir::LLVM::CallIntrinsicOp intrinsic = createCallLLVMIntrinsicOp(
      rewriter, loc, "llvm.experimental.constrained." + constrainedMnemonic,
      llvmResTy, callOperands, fastmathFlags);
  return intrinsic->getResult(0);
}

template <typename LLVMOp>
mlir::LogicalResult lowerFPOp(mlir::Operation *op, mlir::ValueRange operands,
                              cir::FastMathFlagsAttr fastmath,
                              const mlir::TypeConverter &typeConverter,
                              mlir::ConversionPatternRewriter &rewriter) {
  mlir::Type llvmResTy = typeConverter.convertType(op->getResultTypes()[0]);
  if (!llvmResTy)
    return op->emitError("expected LLVM result type for floating-point op");

  auto newOp = rewriter.replaceOpWithNewOp<LLVMOp>(
      op, mlir::TypeRange{llvmResTy}, operands,
      cir::getDefaultProperties<LLVMOp>(op->getContext()));
  if (fastmath)
    mlir::cast<mlir::LLVM::FastmathFlagsInterface>(newOp.getOperation())
        .setFastmathAttr(mlir::LLVM::FastmathFlagsAttr::get(
            rewriter.getContext(), convertFastMathFlags(fastmath.getValue())));
  return mlir::success();
}

template <typename LLVMOp>
mlir::LogicalResult lowerConstrainableFPOp(
    mlir::Operation *op, mlir::ValueRange operands, cir::FenvAttr fenv,
    cir::FastMathFlagsAttr fastmath, const mlir::TypeConverter &typeConverter,
    mlir::ConversionPatternRewriter &rewriter,
    llvm::StringRef constrainedMnemonic, bool hasRoundingMode) {
  if (!fenv)
    return lowerFPOp<LLVMOp>(op, operands, fastmath, typeConverter, rewriter);

  mlir::Type llvmResTy = typeConverter.convertType(op->getResultTypes()[0]);
  if (!llvmResTy)
    return op->emitError("expected LLVM result type for floating-point op");

  mlir::LLVM::FastmathFlags fastmathFlags = {};
  if (fastmath)
    fastmathFlags = convertFastMathFlags(fastmath.getValue());

  return lowerToConstrainedFPIntrinsic(op, operands, fenv, llvmResTy, rewriter,
                                       constrainedMnemonic, hasRoundingMode,
                                       fastmathFlags);
}

mlir::LLVM::FastmathFlagsAttr
convertToLLVMProperty(mlir::MLIRContext *ctx,
                      std::optional<cir::FastMathFlags> flags) {
  return mlir::LLVM::FastmathFlagsAttr::get(
      ctx, flags ? convertFastMathFlags(*flags) : mlir::LLVM::FastmathFlags{});
}

mlir::IntegerAttr convertToLLVMProperty(mlir::MLIRContext *ctx,
                                        cir::FPClassTest flags) {
  return mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 32),
                                static_cast<uint32_t>(flags));
}

mlir::IntegerAttr convertToLLVMProperty(mlir::MLIRContext *ctx, bool flag) {
  return mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 1), flag);
}

static mlir::LLVM::FastmathFlags
convertFastMathFlags(cir::FastMathFlags cirFlags) {
  mlir::LLVM::FastmathFlags llvmFlags{};
  const std::pair<cir::FastMathFlags, mlir::LLVM::FastmathFlags> flags[] = {
      {cir::FastMathFlags::nnan, mlir::LLVM::FastmathFlags::nnan},
      {cir::FastMathFlags::ninf, mlir::LLVM::FastmathFlags::ninf},
      {cir::FastMathFlags::nsz, mlir::LLVM::FastmathFlags::nsz},
      {cir::FastMathFlags::arcp, mlir::LLVM::FastmathFlags::arcp},
      {cir::FastMathFlags::contract, mlir::LLVM::FastmathFlags::contract},
      {cir::FastMathFlags::afn, mlir::LLVM::FastmathFlags::afn},
      {cir::FastMathFlags::reassoc, mlir::LLVM::FastmathFlags::reassoc},
  };

  for (auto [cirFlag, llvmFlag] : flags) {
    if (bitEnumContainsAny(cirFlags, cirFlag))
      llvmFlags = llvmFlags | llvmFlag;
  }

  return llvmFlags;
}

mlir::LogicalResult CIRToLLVMLLVMIntrinsicCallOpLowering::matchAndRewrite(
    cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Result is Optional on the op, so void intrinsics have zero
  // results; leave llvmResTy null in that case.
  mlir::Type llvmResTy;
  if (op->getNumResults() != 0) {
    llvmResTy = getTypeConverter()->convertType(op->getResultTypes()[0]);
    if (!llvmResTy)
      return op.emitError("expected LLVM result type");
  }
  StringRef name = op.getIntrinsicName();
  mlir::LLVM::FastmathFlags fastmathFlags = {};
  if (std::optional<cir::FastMathFlags> fastmath = op.getFastmathFlags())
    fastmathFlags = convertFastMathFlags(*fastmath);

  // Some LLVM intrinsics require ElementType attribute to be attached to
  // the argument of pointer type. That prevents us from generating LLVM IR
  // because from LLVM dialect, we have LLVM IR like the below which fails
  // LLVM IR verification.
  // %3 = call i64 @llvm.aarch64.ldxr.p0(ptr %2)
  // The expected LLVM IR should be like
  // %3 = call i64 @llvm.aarch64.ldxr.p0(ptr elementtype(i32) %2)
  // TODO(cir): MLIR LLVM dialect should handle this part as CIR has no way
  // to set LLVM IR attribute.
  assert(!cir::MissingFeatures::intrinsicElementTypeSupport());
  replaceOpWithCallLLVMIntrinsicOp(rewriter, op, "llvm." + name, llvmResTy,
                                   adaptor.getOperands(), fastmathFlags);
  return mlir::success();
}

/// BoolAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::BoolAttr boolAttr) {
  mlir::DataLayout layout(parentModule);
  mlir::Value boolVal = mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc, converter->convertType(boolAttr.getType()),
      boolAttr.getValue());
  return emitToMemory(rewriter, layout, boolAttr.getType(), boolVal);
}

/// IntAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::IntAttr intAttr) {
  mlir::DataLayout layout(parentModule);

  mlir::Type type = intAttr.getType();
  if (cir::isBitIntType(type)) {
    mlir::Type biTy = convertTypeForMemory(*converter, layout, type);
    return mlir::LLVM::ConstantOp::create(
        rewriter, parentLoc, biTy,
        getBitIntStorageAttr(rewriter, intAttr, layout));
  }

  // Materialize the value at its literal width, then widen to the in-memory
  // storage type (a no-op except for _BitInt) so aggregate members built here
  // match the iM struct/array fields produced by convertTypeForMemory.
  mlir::Value val = mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc, converter->convertType(intAttr.getType()),
      intAttr.getValue());
  return emitToMemory(rewriter, layout, intAttr.getType(), val);
}

/// FPAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::FPAttr fltAttr) {
  return mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc, converter->convertType(fltAttr.getType()),
      fltAttr.getValue());
}

/// ConstComplexAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::ConstComplexAttr complexAttr) {
  mlir::Type complexElemLLVMTy =
      converter->convertType(complexAttr.getType().getElementType());
  mlir::Attribute components[2] = {
      lowerScalarConstAttr(complexAttr.getReal(), complexElemLLVMTy),
      lowerScalarConstAttr(complexAttr.getImag(), complexElemLLVMTy)};

  return mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc, converter->convertType(complexAttr.getType()),
      rewriter.getArrayAttr(components));
}

/// ConstPtrAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::ConstPtrAttr ptrAttr) {
  if (ptrAttr.isNullValue()) {
    return mlir::LLVM::ZeroOp::create(
        rewriter, parentLoc, converter->convertType(ptrAttr.getType()));
  }
  mlir::DataLayout layout(parentModule);
  mlir::Value ptrVal = mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc,
      rewriter.getIntegerType(layout.getTypeSizeInBits(ptrAttr.getType())),
      ptrAttr.getValue().getInt());
  return mlir::LLVM::IntToPtrOp::create(
      rewriter, parentLoc, converter->convertType(ptrAttr.getType()), ptrVal);
}

/// VTableOffsetAttr visitor. The initializer of a relative layout vtable is
/// built by lowerRelativeVTableInit, so the entry is a pointer here.
mlir::Value CIRAttrToValue::visitCirAttr(cir::VTableOffsetAttr offsetAttr) {
  assert(!usesRelativeVTables(parentModule) &&
         "relative layout vtable entry lowered as an attribute");
  mlir::Type llvmTy = converter->convertType(offsetAttr.getType());
  if (!offsetAttr.getValue())
    return mlir::LLVM::ZeroOp::create(rewriter, parentLoc, llvmTy);
  mlir::DataLayout layout(parentModule);
  mlir::Value ptrVal = mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc,
      rewriter.getIntegerType(layout.getTypeSizeInBits(offsetAttr.getType())),
      offsetAttr.getValue());
  return mlir::LLVM::IntToPtrOp::create(rewriter, parentLoc, llvmTy, ptrVal);
}

/// BlockAddrInfoAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::BlockAddrInfoAttr blockAddrInfo) {
  assert(blockInfoAddr &&
         "block address lowering requires LLVMBlockAddressInfo");
  // A block address is lowered to an llvm.blockaddress op that references a
  // block tag inside the target function. The matching block tag may not have
  // been emitted yet, in which case the address is recorded as unresolved and
  // patched up later in resolveBlockAddressOp.
  mlir::LLVM::BlockTagOp matchLabel =
      blockInfoAddr->lookupBlockTag(blockAddrInfo);
  mlir::LLVM::BlockTagAttr tagAttr =
      matchLabel ? matchLabel.getTag() : mlir::LLVM::BlockTagAttr{};
  auto blkAddr = mlir::LLVM::BlockAddressAttr::get(
      rewriter.getContext(), blockAddrInfo.getFunc(), tagAttr);
  auto blockAddressOp = mlir::LLVM::BlockAddressOp::create(
      rewriter, parentLoc,
      mlir::LLVM::LLVMPointerType::get(rewriter.getContext()), blkAddr);
  if (!matchLabel)
    blockInfoAddr->addUnresolvedBlockAddress(blockAddressOp, blockAddrInfo);
  return blockAddressOp;
}

/// BlockAddrDiffAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::BlockAddrDiffAttr blockAddrDiff) {
  assert(blockInfoAddr &&
         "block address lowering requires LLVMBlockAddressInfo");
  // A block-address difference initializer is lowered to the difference of the
  // two block addresses: trunc(ptrtoint(lhs) - ptrtoint(rhs)). Just like a
  // single block address, each referenced block tag may not have been emitted
  // yet, in which case it is recorded as unresolved and patched up later in
  // resolveBlockAddressOp.
  mlir::DataLayout layout(parentModule);
  mlir::MLIRContext *ctx = rewriter.getContext();
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);

  auto emitBlockAddr = [&](cir::LabelAttr label) {
    return visitCirAttr(cir::BlockAddrInfoAttr::get(
        ctx, blockAddrDiff.getFunc().getValue(), label));
  };

  mlir::Value lhsAddr = emitBlockAddr(blockAddrDiff.getLhsLabel());
  mlir::Value rhsAddr = emitBlockAddr(blockAddrDiff.getRhsLabel());

  // Compute the difference in a pointer-sized integer, then truncate to the
  // initializer's type. LLVM is sensitive about the exact format of the
  // address-of-label difference, so the truncation must happen after the
  // subtraction.
  mlir::Type intptrTy =
      rewriter.getIntegerType(layout.getTypeSizeInBits(ptrTy));
  mlir::Value lhsInt =
      mlir::LLVM::PtrToIntOp::create(rewriter, parentLoc, intptrTy, lhsAddr);
  mlir::Value rhsInt =
      mlir::LLVM::PtrToIntOp::create(rewriter, parentLoc, intptrTy, rhsAddr);
  mlir::Value diffVal =
      mlir::LLVM::SubOp::create(rewriter, parentLoc, lhsInt, rhsInt);

  mlir::Type resultTy = converter->convertType(blockAddrDiff.getType());
  mlir::Value result = diffVal;
  if (resultTy != intptrTy)
    result =
        mlir::LLVM::TruncOp::create(rewriter, parentLoc, resultTy, diffVal);
  return result;
}

// ConstArrayAttr visitor
mlir::Value CIRAttrToValue::visitCirAttr(cir::ConstArrayAttr attr) {
  mlir::Type convertedTy = converter->convertType(attr.getType());
  mlir::DataLayout dataLayout(parentModule);
  mlir::Type failedType = attr.getType();
  mlir::Type llvmTy = adjustGlobalTypeForInit(convertedTy, attr, *converter,
                                              dataLayout, &failedType);
  if (!llvmTy) {
    emitTypeConversionError(parentLoc, failedType);
    return {};
  }
  mlir::Value result;

  // When the array can be represented as a single constant attribute, emit one
  // llvm.mlir.constant instead of a chain of llvm.insertvalue ops. That works
  // for any array type, including an array of split rows, but not for a split
  // array itself: a struct-typed constant needs scalar fields.
  if (mlir::isa<mlir::LLVM::LLVMArrayType>(llvmTy))
    if (std::optional<mlir::Attribute> constAttr =
            lowerConstArrayAttr(attr, symbolTables, converter,
                                preConversionTypes, parentModule, symbolScope))
      return mlir::LLVM::ConstantOp::create(rewriter, parentLoc, llvmTy,
                                            *constAttr);

  if (attr.hasTrailingZeros())
    result = mlir::LLVM::ZeroOp::create(rewriter, parentLoc, llvmTy);
  else
    result = mlir::LLVM::UndefOp::create(rewriter, parentLoc, llvmTy);

  // Iteratively lower each constant element of the array.
  if (auto arrayAttr = mlir::dyn_cast<mlir::ArrayAttr>(attr.getElts())) {
    // Fewer struct members than elements: adjustGlobalTypeForInit grouped the
    // elements of an array ending in many zeros into one leading array. That
    // array has no trailing zeros, so it keeps its type and still lowers as
    // one dense constant.
    //
    // FIXME: A split array itself is a struct, which llvm.mlir.constant cannot
    // hold with aggregate fields, so on this path each split array costs
    // insertvalue ops. With many split arrays that cannot be folded into an
    // enclosing constant, that may be slower than lowering them unsplit as
    // dense arrays; consider a heuristic choosing between the two.
    auto structTy = mlir::dyn_cast<mlir::LLVM::LLVMStructType>(llvmTy);
    if (structTy && structTy.getBody().size() < arrayAttr.size()) {
      auto arrayTy = mlir::cast<cir::ArrayType>(attr.getType());
      auto prefix = cir::ConstArrayAttr::get(
          cir::ArrayType::get(arrayTy.getElementType(), arrayAttr.size()),
          arrayAttr);
      mlir::Value init = visit(prefix);
      if (!init)
        return {};
      return mlir::LLVM::InsertValueOp::create(
          rewriter, parentLoc, result, init, llvm::ArrayRef<int64_t>{0});
    }
    for (auto [idx, elt] : llvm::enumerate(arrayAttr)) {
      mlir::Value init = visit(elt);
      if (!init)
        return {};
      result = mlir::LLVM::InsertValueOp::create(rewriter, parentLoc, result,
                                                 init, idx);
    }
  } else if (auto strAttr = mlir::dyn_cast<mlir::StringAttr>(attr.getElts())) {
    // TODO(cir): this diverges from traditional lowering. Normally the string
    // would be a global constant that is memcopied.
    auto arrayTy = mlir::dyn_cast<cir::ArrayType>(strAttr.getType());
    assert(arrayTy && "String attribute must have an array type");
    mlir::Type eltTy = arrayTy.getElementType();
    for (auto [idx, elt] : llvm::enumerate(strAttr)) {
      auto init = mlir::LLVM::ConstantOp::create(
          rewriter, parentLoc, converter->convertType(eltTy), elt);
      result = mlir::LLVM::InsertValueOp::create(rewriter, parentLoc, result,
                                                 init, idx);
    }
  } else {
    llvm_unreachable("unexpected ConstArrayAttr elements");
  }

  return result;
}

/// ConstRecord visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::ConstRecordAttr constRecord) {
  mlir::Type llvmTy = converter->convertType(constRecord.getType());
  mlir::DataLayout dataLayout(parentModule);
  llvm::SmallVector<unsigned> paddingAddedIndexes;
  mlir::Type failedType = constRecord.getType();
  llvmTy = adjustGlobalTypeForInit(llvmTy, constRecord, *converter, dataLayout,
                                   paddingAddedIndexes, &failedType);
  if (!llvmTy) {
    emitTypeConversionError(parentLoc, failedType);
    return {};
  }
  mlir::Value result = mlir::LLVM::UndefOp::create(rewriter, parentLoc, llvmTy);

  uint64_t insertIdx = 0;
  auto paddingItr = paddingAddedIndexes.begin();

  // Iteratively lower each constant element of the record.  A record member
  // that owns no bytes has no LLVM field and takes no element, so the elements
  // run one per field.
  for (auto [idx, elt] : llvm::enumerate(constRecord.getMembers())) {
    if (paddingItr != paddingAddedIndexes.end() && *paddingItr == idx) {
      ++insertIdx;
      ++paddingItr;
    }

    mlir::Value init = visit(elt);
    if (!init)
      return {};
    result = mlir::LLVM::InsertValueOp::create(rewriter, parentLoc, result,
                                               init, insertIdx);
    ++insertIdx;
  }

  return result;
}

/// ConstVectorAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::ConstVectorAttr attr) {
  const auto llvmTy =
      mlir::cast<mlir::VectorType>(converter->convertType(attr.getType()));
  const mlir::Type llvmEltTy = llvmTy.getElementType();

  SmallVector<mlir::Attribute> mlirValues =
      llvm::map_to_vector(attr.getElts(), [&](mlir::Attribute elt) {
        mlir::Attribute literal = lowerScalarConstAttr(elt, llvmEltTy);
        assert(literal && "vector constant with an element that is neither an "
                          "int, a float, or a bool");
        return literal;
      });

  return mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc, llvmTy,
      mlir::DenseElementsAttr::get(llvmTy, mlirValues));
}

/// Whether \p op is a vtable in the relative layout.
static bool isRelativeVTable(cir::GlobalOp op) {
  std::optional<mlir::Attribute> init = op.getInitialValue();
  return init && mlir::isa<cir::VTableAttr>(*init) &&
         usesRelativeVTables(op->getParentOfType<mlir::ModuleOp>());
}

/// Whether the relative layout vtable \p op is defined under a local name, with
/// its own name an alias to it. The offsets in the vtable are computed by the
/// assembler, which cannot do so against a symbol that may be preempted, so a
/// vtable that is not dso_local needs a name that is.
static bool hasLocalVTableAlias(cir::GlobalOp op) {
  return isRelativeVTable(op) && !op.getDsoLocal() &&
         op.getLinkage() != cir::GlobalLinkageKind::AvailableExternallyLinkage;
}

/// The name that the rest of the module refers to the vtable \p symbol by. In
/// the relative layout, a vtable that is defined under a local name is referred
/// to by it, instead of through its alias, which can be preempted and so has to
/// be reached through a relocation. Otherwise it is \p name.
static std::string getVTableRefName(mlir::ModuleOp module,
                                    mlir::Operation *symbol,
                                    llvm::StringRef name) {
  if (!usesRelativeVTables(module))
    return name.str();
  if (auto global = mlir::dyn_cast<cir::GlobalOp>(symbol)) {
    if (hasLocalVTableAlias(global))
      return (name + ".local").str();
  } else if (auto alias = mlir::dyn_cast<mlir::LLVM::AliasOp>(symbol)) {
    // The global the alias was created for.
    if (auto aliasee = mlir::dyn_cast<mlir::LLVM::AddressOfOp>(
            alias.getInitializerBlock().front()))
      return aliasee.getGlobalName().str();
  }
  return name.str();
}

/// The address space of the pointer to \p symbol, which is the one of a global
/// or an alias, and the program address space for a function. Classic codegen
/// gets it from the type of the symbol.
static unsigned getSymbolAddrSpace(const cir::CIRDataLayout &cirDataLayout,
                                   mlir::Operation *symbol) {
  if (auto global = mlir::dyn_cast<cir::GlobalOp>(symbol)) {
    if (auto targetAS = mlir::dyn_cast_if_present<cir::TargetAddressSpaceAttr>(
            global.getAddrSpaceAttr()))
      return targetAS.getValue();
    return 0;
  }
  if (auto global = mlir::dyn_cast<mlir::LLVM::GlobalOp>(symbol))
    return global.getAddrSpace();
  if (auto alias = mlir::dyn_cast<mlir::LLVM::AliasOp>(symbol))
    return alias.getAddrSpace();
  assert((mlir::isa<cir::FuncOp, mlir::LLVM::LLVMFuncOp>(symbol)) &&
         "expected a function, a global, or an alias");
  return cirDataLayout.getProgramAddressSpace();
}

// GlobalViewAttr / GlobalOffsetAttr visitors.
CIRAttrToValue::LoweredGlobalSymbol
CIRAttrToValue::getAddressOfSymbol(mlir::FlatSymbolRefAttr symbol,
                                   bool isVTable) {
  cir::CIRDataLayout cirDataLayout(parentModule);
  const mlir::DataLayout &dataLayout = cirDataLayout.layout;
  mlir::Type sourceType;
  mlir::Type originalType;
  llvm::StringRef symName;
  mlir::Operation *sourceSymbol =
      symbolTables.lookupNearestSymbolFrom(symbolScope, symbol);
  if (auto llvmSymbol = dyn_cast<mlir::LLVM::GlobalOp>(sourceSymbol)) {
    if (mlir::Type preType = preConversionTypes[llvmSymbol]) {
      originalType = preType;
      sourceType = convertTypeForMemory(*converter, dataLayout, originalType);
    } else {
      sourceType = llvmSymbol.getType();
    }
    symName = llvmSymbol.getSymName();
  } else if (auto cirSymbol = dyn_cast<cir::GlobalOp>(sourceSymbol)) {
    originalType = cirSymbol.getSymType();
    sourceType = convertTypeForMemory(*converter, dataLayout, originalType);
    symName = cirSymbol.getSymName();
  } else if (auto llvmFun = dyn_cast<mlir::LLVM::LLVMFuncOp>(sourceSymbol)) {
    if (mlir::Type preType = preConversionTypes[llvmFun]) {
      originalType = preType;
      sourceType = converter->convertType(originalType);
    } else {
      sourceType = llvmFun.getFunctionType();
    }
    symName = llvmFun.getSymName();
  } else if (auto fun = dyn_cast<cir::FuncOp>(sourceSymbol)) {
    originalType = fun.getFunctionType();
    sourceType = converter->convertType(originalType);
    symName = fun.getSymName();
  } else if (auto alias = dyn_cast<mlir::LLVM::AliasOp>(sourceSymbol)) {
    if (mlir::Type preType = preConversionTypes[alias]) {
      originalType = preType;
      if (mlir::isa<cir::FuncType>(preType))
        sourceType = converter->convertType(originalType);
      else
        sourceType = convertTypeForMemory(*converter, dataLayout, originalType);
    } else {
      sourceType = alias.getType();
    }
    symName = alias.getSymName();
  } else {
    llvm_unreachable("Unexpected GlobalOp type");
  }
  unsigned addrSpace = getSymbolAddrSpace(cirDataLayout, sourceSymbol);

  std::string refName =
      isVTable ? getVTableRefName(parentModule, sourceSymbol, symName)
               : symName.str();
  mlir::Value addr = mlir::LLVM::AddressOfOp::create(
      rewriter, parentLoc,
      mlir::LLVM::LLVMPointerType::get(rewriter.getContext(), addrSpace),
      refName);
  return {addr, sourceType, originalType, addrSpace};
}

mlir::Value CIRAttrToValue::castGlobalAddrToType(mlir::Value addr,
                                                 mlir::Type attrType,
                                                 mlir::Type sourceType,
                                                 unsigned addrSpace) {

  // We can have a global view with an integer type in the case of method
  // pointers. With the Itanium ABI, the #cir.method attribute is lowered to a
  // #cir.global_view with a pointer-sized integer representing the address of
  // the method.
  if (mlir::isa<cir::IntType>(attrType)) {
    mlir::Type llvmDstTy = converter->convertType(attrType);
    return mlir::LLVM::PtrToIntOp::create(rewriter, parentLoc, llvmDstTy, addr);
  }

  if (auto ptrTy = mlir::dyn_cast<cir::PointerType>(attrType)) {
    auto llvmDstTy = converter->convertType<mlir::LLVM::LLVMPointerType>(ptrTy);

    if (llvmDstTy.getAddressSpace() != addrSpace)
      addr = mlir::LLVM::AddrSpaceCastOp::create(rewriter, parentLoc, llvmDstTy,
                                                 addr);

    mlir::DataLayout dataLayout(parentModule);
    mlir::Type llvmEltTy =
        convertTypeForMemory(*converter, dataLayout, ptrTy.getPointee());

    // No further cast needed if the pointee type already matches.
    if (llvmEltTy == sourceType)
      return addr;

    // With opaque pointers, the pointer type is already correct (either from
    // the original AddressOfOp or after an addrspacecast) — skip the
    // redundant bitcast.
    if (addr.getType() == llvmDstTy)
      return addr;

    return mlir::LLVM::BitcastOp::create(rewriter, parentLoc, llvmDstTy, addr);
  }

  if (mlir::isa<cir::VPtrType>(attrType))
    return addr;

  // An entry of a vtable is a pointer in the address space of globals,
  // whatever the address space of the function it stands for. (The entries of
  // a relative layout vtable are not built from an address.)
  if (auto entryTy = mlir::dyn_cast<cir::VTableEntryType>(attrType)) {
    assert(!usesRelativeVTables(parentModule) &&
           "relative layout vtable entry lowered as an address");
    auto llvmDstTy = mlir::cast<mlir::LLVM::LLVMPointerType>(
        converter->convertType(entryTy));
    if (llvmDstTy.getAddressSpace() != addrSpace)
      addr = mlir::LLVM::AddrSpaceCastOp::create(rewriter, parentLoc, llvmDstTy,
                                                 addr);
    return addr;
  }

  llvm_unreachable("Expecting pointer or integer type");
}

/// Computes the `inrange` of an (inbounds) GEP that points at slot \p slot of
/// the vtable \p vtableIdx of the group of vtables of type \p groupTy: it can
/// only access that one vtable of the group. Like classic codegen does.
static mlir::LLVM::ConstantRangeAttr
getVTableAddressPointRange(mlir::MLIRContext *ctx, mlir::Type groupTy,
                           uint64_t vtableIdx, int64_t slot,
                           const mlir::DataLayout &layout) {
  auto vtableTy = mlir::cast<mlir::LLVM::LLVMArrayType>(
      mlir::cast<mlir::LLVM::LLVMStructType>(groupTy).getBody()[vtableIdx]);
  int64_t slotSize = layout.getTypeSize(vtableTy.getElementType());
  int64_t offset = slot * slotSize;
  int64_t size = vtableTy.getNumElements() * slotSize;
  unsigned indexBits =
      *layout.getTypeIndexBitwidth(mlir::LLVM::LLVMPointerType::get(ctx));
  return mlir::LLVM::ConstantRangeAttr::get(
      ctx, llvm::APInt(indexBits, -offset, /*isSigned=*/true),
      llvm::APInt(indexBits, size - offset, /*isSigned=*/true));
}

mlir::Value CIRAttrToValue::visitCirAttr(cir::GlobalViewAttr globalAttr) {
  LoweredGlobalSymbol lowered =
      getAddressOfSymbol(globalAttr.getSymbol(), globalAttr.getAddressPoint());
  mlir::Value addrOp = lowered.addr;
  mlir::Type sourceType = lowered.sourceType;

  if (globalAttr.getIndices()) {
    if (!sourceType) {
      emitTypeConversionError(parentLoc, lowered.originalType)
          << " for symbol " << globalAttr.getSymbol();
      return {};
    }
    llvm::SmallVector<mlir::LLVM::GEPArg> indices;

    if (mlir::isa<mlir::LLVM::LLVMArrayType, mlir::LLVM::LLVMStructType>(
            sourceType))
      indices.push_back(0);

    for (mlir::Attribute idx : globalAttr.getIndices()) {
      auto intAttr = mlir::cast<mlir::IntegerAttr>(idx);
      indices.push_back(intAttr.getValue().getSExtValue());
    }
    mlir::Type resTy = addrOp.getType();
    mlir::Type eltTy = converter->convertType(sourceType);
    auto flags = mlir::LLVM::GEPNoWrapFlags::none;
    mlir::LLVM::ConstantRangeAttr inrange;
    if (globalAttr.getAddressPoint()) {
      auto indices =
          globalAttr.getIndices().getAsValueRange<mlir::IntegerAttr>();
      assert(llvm::range_size(indices) == 2 &&
             "address point takes a vtable index and a slot index");
      flags = mlir::LLVM::GEPNoWrapFlags::inbounds;
      inrange = getVTableAddressPointRange(
          parentModule.getContext(), eltTy, (*indices.begin()).getZExtValue(),
          (*std::next(indices.begin())).getSExtValue(),
          mlir::DataLayout(parentModule));
    }
    addrOp = mlir::LLVM::GEPOp::create(rewriter, parentLoc, resTy, eltTy,
                                       addrOp, indices, flags, inrange);
  }

  return castGlobalAddrToType(addrOp, globalAttr.getType(), sourceType,
                              lowered.addrSpace);
}

mlir::Value CIRAttrToValue::visitCirAttr(cir::GlobalOffsetAttr globalAttr) {
  LoweredGlobalSymbol lowered = getAddressOfSymbol(globalAttr.getSymbol());
  mlir::Value addrOp = lowered.addr;

  // A displacement in bytes is a GEP through i8, which is what classic
  // codegen emits for the offset of any constant lvalue.
  mlir::LLVM::GEPNoWrapFlags flags = globalAttr.getInbounds()
                                         ? mlir::LLVM::GEPNoWrapFlags::inbounds
                                         : mlir::LLVM::GEPNoWrapFlags::none;
  mlir::Value offset = mlir::LLVM::ConstantOp::create(
      rewriter, parentLoc, rewriter.getI64Type(),
      rewriter.getI64IntegerAttr(globalAttr.getOffset()));
  addrOp = mlir::LLVM::GEPOp::create(rewriter, parentLoc, addrOp.getType(),
                                     rewriter.getI8Type(), addrOp,
                                     mlir::ValueRange{offset}, flags);

  return castGlobalAddrToType(addrOp, globalAttr.getType(), lowered.sourceType,
                              lowered.addrSpace);
}

// TypeInfoAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::TypeInfoAttr typeInfoAttr) {
  mlir::Type llvmTy = converter->convertType(typeInfoAttr.getType());
  mlir::Value result = mlir::LLVM::UndefOp::create(rewriter, parentLoc, llvmTy);

  for (auto [idx, elt] : llvm::enumerate(typeInfoAttr.getData())) {
    mlir::Value init = visit(elt);
    if (!init)
      return {};
    result = mlir::LLVM::InsertValueOp::create(rewriter, parentLoc, result,
                                               init, idx);
  }

  return result;
}

/// UndefAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::UndefAttr undefAttr) {
  mlir::DataLayout layout(parentModule);
  return mlir::LLVM::UndefOp::create(
      rewriter, parentLoc,
      convertTypeForMemory(*converter, layout, undefAttr.getType()));
}

/// PoisonAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::PoisonAttr poisonAttr) {
  mlir::DataLayout layout(parentModule);
  return mlir::LLVM::PoisonOp::create(
      rewriter, parentLoc,
      convertTypeForMemory(*converter, layout, poisonAttr.getType()));
}

// VTableAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::VTableAttr vtableArr) {
  // The initializer of a relative layout vtable is built from the vtable's own
  // global, so the lowering of the global handles it (see
  // lowerRelativeVTableInit).
  assert(!usesRelativeVTables(parentModule) &&
         "relative layout vtable initializer lowered as an attribute");

  mlir::Type llvmTy = converter->convertType(vtableArr.getType());
  mlir::Value result = mlir::LLVM::UndefOp::create(rewriter, parentLoc, llvmTy);

  for (auto [idx, elt] : llvm::enumerate(vtableArr.getData())) {
    mlir::Value init = visit(elt);
    if (!init)
      return {};
    result = mlir::LLVM::InsertValueOp::create(rewriter, parentLoc, result,
                                               init, idx);
  }

  return result;
}

/// ZeroAttr visitor.
mlir::Value CIRAttrToValue::visitCirAttr(cir::ZeroAttr attr) {
  mlir::DataLayout layout(parentModule);
  return mlir::LLVM::ZeroOp::create(
      rewriter, parentLoc,
      convertTypeForMemory(*converter, layout, attr.getType()));
}

// This pass requires the CIR to be in a "flat" state. All blocks in each
// function must belong to the parent region. Once scopes and control flow
// are implemented in CIR, a pass will be run before this one to flatten
// the CIR and get it into the state that this pass requires.
struct ConvertCIRToLLVMPass
    : public mlir::PassWrapper<ConvertCIRToLLVMPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::BuiltinDialect, mlir::DLTIDialect,
                    mlir::LLVM::LLVMDialect, mlir::func::FuncDialect>();
  }
  void runOnOperation() final;

  void processCIRAttrs(mlir::ModuleOp module, LLVMTBAALowering &tbaaLowering);

  void resolveBlockAddressOp(LLVMBlockAddressInfo &blockInfoAddr);

  /// Collect (symbol_name, annotations, loc) from cir.func and cir.global ops
  /// before the conversion runs (the annotations attribute is dropped during
  /// FuncOp/GlobalOp lowering).
  void collectGlobalAnnotations(mlir::ModuleOp module);

  /// Emit @llvm.global.annotations and supporting string/args constants from
  /// the previously-collected annotations. Mirrors what OGCG produces.
  void buildGlobalAnnotationsVar(mlir::ModuleOp module,
                                 LLVMAnnotationGlobals &annotationGlobals);

  StringRef getDescription() const override {
    return "Convert the prepared CIR dialect module to LLVM dialect";
  }

  StringRef getArgument() const override { return "cir-flat-to-llvm"; }

private:
  /// One annotation entry collected pre-conversion.
  struct CollectedAnnotation {
    mlir::StringAttr symName;
    cir::AnnotationAttr annotation;
    mlir::Location loc;
    CollectedAnnotation(mlir::StringAttr symName,
                        cir::AnnotationAttr annotation, mlir::Location loc)
        : symName(symName), annotation(annotation), loc(loc) {}
  };
  llvm::SmallVector<CollectedAnnotation> collectedAnnotations;
};

mlir::LogicalResult CIRToLLVMSignBitOpLowering::matchAndRewrite(
    cir::SignBitOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  assert(!cir::MissingFeatures::isPPC_FP128Ty());

  mlir::DataLayout layout(op->getParentOfType<mlir::ModuleOp>());
  int width = layout.getTypeSizeInBits(op.getInput().getType());
  if (auto longDoubleType =
          mlir::dyn_cast<cir::LongDoubleType>(op.getInput().getType())) {
    if (mlir::isa<cir::FP80Type>(longDoubleType.getUnderlying())) {
      // If the underlying type of LongDouble is FP80Type,
      // DataLayout::getTypeSizeInBits returns 128.
      // See https://github.com/llvm/clangir/issues/1057.
      // Set the width to 80 manually.
      width = 80;
    }
  }
  mlir::Type intTy = mlir::IntegerType::get(rewriter.getContext(), width);
  auto bitcast = mlir::LLVM::BitcastOp::create(rewriter, op->getLoc(), intTy,
                                               adaptor.getInput());

  auto zero = mlir::LLVM::ConstantOp::create(rewriter, op->getLoc(), intTy, 0);
  auto cmpResult = mlir::LLVM::ICmpOp::create(rewriter, op.getLoc(),
                                              mlir::LLVM::ICmpPredicate::slt,
                                              bitcast.getResult(), zero);
  rewriter.replaceOp(op, cmpResult);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAssumeOpLowering::matchAndRewrite(
    cir::AssumeOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value cond = adaptor.getPredicate();
  if (op.getBundleKind() == cir::AssumeBundleKind::None) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::AssumeOp>(op, cond);
    return mlir::success();
  }

  llvm::StringRef tag = cir::stringifyAssumeBundleKind(op.getBundleKind());
  rewriter.replaceOpWithNewOp<mlir::LLVM::AssumeOp>(op, cond, tag,
                                                    adaptor.getBundleArgs());
  return mlir::success();
}

static mlir::LLVM::AtomicOrdering
getLLVMMemOrder(std::optional<cir::MemOrder> memorder) {
  if (!memorder)
    return mlir::LLVM::AtomicOrdering::not_atomic;
  switch (*memorder) {
  case cir::MemOrder::Relaxed:
    return mlir::LLVM::AtomicOrdering::monotonic;
  case cir::MemOrder::Consume:
  case cir::MemOrder::Acquire:
    return mlir::LLVM::AtomicOrdering::acquire;
  case cir::MemOrder::Release:
    return mlir::LLVM::AtomicOrdering::release;
  case cir::MemOrder::AcquireRelease:
    return mlir::LLVM::AtomicOrdering::acq_rel;
  case cir::MemOrder::SequentiallyConsistent:
    return mlir::LLVM::AtomicOrdering::seq_cst;
  }
  llvm_unreachable("unknown memory order");
}

static llvm::AtomicScope getAtomicScope(cir::SyncScopeKind syncScope) {
  switch (syncScope) {
  case cir::SyncScopeKind::SingleThread:
  case cir::SyncScopeKind::HIPSingleThread:
    return llvm::AtomicScope::Single;
  case cir::SyncScopeKind::Wavefront:
  case cir::SyncScopeKind::HIPWavefront:
  case cir::SyncScopeKind::OpenCLSubGroup:
    return llvm::AtomicScope::Wavefront;
  case cir::SyncScopeKind::Workgroup:
  case cir::SyncScopeKind::HIPWorkgroup:
  case cir::SyncScopeKind::OpenCLWorkGroup:
    return llvm::AtomicScope::Workgroup;
  case cir::SyncScopeKind::Cluster:
  case cir::SyncScopeKind::HIPCluster:
    return llvm::AtomicScope::Cluster;
  case cir::SyncScopeKind::Device:
  case cir::SyncScopeKind::HIPAgent:
  case cir::SyncScopeKind::OpenCLDevice:
    return llvm::AtomicScope::Device;
  case cir::SyncScopeKind::System:
  case cir::SyncScopeKind::HIPSystem:
  case cir::SyncScopeKind::OpenCLAllSVMDevices:
    return llvm::AtomicScope::System;
  }
  llvm_unreachable("unknown sync scope");
}

static llvm::StringRef getLLVMSyncScope(cir::SyncScopeKind syncScope,
                                        mlir::ModuleOp moduleOp) {
  llvm::AtomicScope scope = getAtomicScope(syncScope);
  if (auto triple = moduleOp->getAttrOfType<mlir::StringAttr>(
          cir::CIRDialect::getTripleAttrName()))
    if (std::optional<llvm::StringRef> name = llvm::getAtomicScopeIRString(
            llvm::Triple(triple.getValue()), scope))
      return *name;
  return scope == llvm::AtomicScope::Single ? "singlethread" : "";
}

static std::optional<llvm::StringRef>
getLLVMSyncScope(std::optional<cir::SyncScopeKind> syncScope,
                 mlir::ModuleOp moduleOp) {
  if (syncScope.has_value())
    return getLLVMSyncScope(*syncScope, moduleOp);
  return std::nullopt;
}

static void forwardAMDGPUNoPrivateAddrSpace(mlir::Operation *op,
                                            mlir::Operation *llvmOp,
                                            mlir::Value llvmPtr) {
  auto ptrTy = mlir::cast<mlir::LLVM::LLVMPointerType>(llvmPtr.getType());
  if (cir::hasUnitAttr(op, cir::UnitAttrKind::AMDGPUNoPrivateAddrSpace) &&
      ptrTy.getAddressSpace() == llvm::AMDGPUAS::FLAT_ADDRESS)
    cir::setUnitAttr(llvmOp, cir::UnitAttrKind::AMDGPUNoPrivateAddrSpace);
}

// CIRGen decides the metadata for a C++/HIP atomic from the atomic options
// in effect, so those markers are simply carried across.
static void forwardAMDGPUAtomicOptionMarkers(mlir::Operation *op,
                                             mlir::Operation *llvmOp) {
  for (cir::UnitAttrKind marker : {cir::UnitAttrKind::AMDGPUNoFineGrainedMemory,
                                   cir::UnitAttrKind::AMDGPUNoRemoteMemory,
                                   cir::UnitAttrKind::AMDGPUIgnoreDenormalMode})
    if (cir::hasUnitAttr(op, marker))
      cir::setUnitAttr(llvmOp, marker);
}

mlir::LogicalResult CIRToLLVMAtomicCmpXchgOpLowering::matchAndRewrite(
    cir::AtomicCmpXchgOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value expected = adaptor.getExpected();
  mlir::Value desired = adaptor.getDesired();

  auto cmpxchg = mlir::LLVM::AtomicCmpXchgOp::create(
      rewriter, op.getLoc(), adaptor.getPtr(), expected, desired,
      getLLVMMemOrder(adaptor.getSuccOrder()),
      getLLVMMemOrder(adaptor.getFailOrder()),
      getLLVMSyncScope(op.getSyncScope(),
                       op->getParentOfType<mlir::ModuleOp>()));

  cmpxchg.setAlignment(adaptor.getAlignment());
  cmpxchg.setWeak(adaptor.getWeak());
  cmpxchg.setVolatile_(adaptor.getIsVolatile());
  forwardAMDGPUNoPrivateAddrSpace(op, cmpxchg, adaptor.getPtr());

  // Check result and apply stores accordingly.
  auto old = mlir::LLVM::ExtractValueOp::create(rewriter, op.getLoc(),
                                                cmpxchg.getResult(), 0);
  auto cmp = mlir::LLVM::ExtractValueOp::create(rewriter, op.getLoc(),
                                                cmpxchg.getResult(), 1);

  rewriter.replaceOp(op, {old, cmp});
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAtomicXchgOpLowering::matchAndRewrite(
    cir::AtomicXchgOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  assert(!cir::MissingFeatures::atomicSyncScopeID());
  mlir::LLVM::AtomicOrdering llvmOrder = getLLVMMemOrder(adaptor.getMemOrder());
  llvm::StringRef llvmSyncScope = getLLVMSyncScope(
      op.getSyncScope(), op->getParentOfType<mlir::ModuleOp>());
  // Create the new op first: the forward helpers read `op`, which the
  // replace below erases immediately.
  auto xchg = mlir::LLVM::AtomicRMWOp::create(
      rewriter, op.getLoc(), mlir::LLVM::AtomicBinOp::xchg, adaptor.getPtr(),
      adaptor.getVal(), llvmOrder, llvmSyncScope,
      adaptor.getAlignment().value_or(0), op.getIsVolatile());
  forwardAMDGPUAtomicOptionMarkers(op, xchg);
  forwardAMDGPUNoPrivateAddrSpace(op, xchg, adaptor.getPtr());
  rewriter.replaceOp(op, xchg);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAtomicTestAndSetOpLowering::matchAndRewrite(
    cir::AtomicTestAndSetOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  assert(!cir::MissingFeatures::atomicSyncScopeID());

  mlir::LLVM::AtomicOrdering llvmOrder = getLLVMMemOrder(op.getMemOrder());

  auto one = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                            rewriter.getI8Type(), 1);
  auto rmw = mlir::LLVM::AtomicRMWOp::create(
      rewriter, op.getLoc(), mlir::LLVM::AtomicBinOp::xchg, adaptor.getPtr(),
      one, llvmOrder, /*syncscope=*/llvm::StringRef(),
      adaptor.getAlignment().value_or(0), op.getIsVolatile());

  auto zero = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                             rewriter.getI8Type(), 0);
  auto cmp = mlir::LLVM::ICmpOp::create(
      rewriter, op.getLoc(), mlir::LLVM::ICmpPredicate::ne, rmw, zero);

  rewriter.replaceOp(op, cmp);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAtomicClearOpLowering::matchAndRewrite(
    cir::AtomicClearOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  assert(!cir::MissingFeatures::atomicSyncScopeID());

  mlir::LLVM::AtomicOrdering llvmOrder = getLLVMMemOrder(op.getMemOrder());
  auto zero = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                             rewriter.getI8Type(), 0);
  auto store = mlir::LLVM::StoreOp::create(
      rewriter, op.getLoc(), zero, adaptor.getPtr(),
      adaptor.getAlignment().value_or(0), op.getIsVolatile(),
      /*isNonTemporal=*/false, /*isInvariantGroup=*/false, llvmOrder);

  rewriter.replaceOp(op, store);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAtomicFenceOpLowering::matchAndRewrite(
    cir::AtomicFenceOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::LLVM::AtomicOrdering llvmOrder = getLLVMMemOrder(adaptor.getOrdering());

  auto fence = mlir::LLVM::FenceOp::create(rewriter, op.getLoc(), llvmOrder);
  fence.setSyncscope(getLLVMSyncScope(op.getSyncscope(),
                                      op->getParentOfType<mlir::ModuleOp>()));
  if (mlir::Attribute mmra =
          op->getAttr(mlir::LLVM::LLVMDialect::getMmraAttrName()))
    fence->setAttr(mlir::LLVM::LLVMDialect::getMmraAttrName(), mmra);

  rewriter.replaceOp(op, fence);

  return mlir::success();
}

static mlir::LLVM::AtomicBinOp
getLLVMAtomicBinOp(cir::AtomicFetchKind k, bool isInt, bool isSignedInt) {
  switch (k) {
  case cir::AtomicFetchKind::Add:
    return isInt ? mlir::LLVM::AtomicBinOp::add : mlir::LLVM::AtomicBinOp::fadd;
  case cir::AtomicFetchKind::Sub:
    return isInt ? mlir::LLVM::AtomicBinOp::sub : mlir::LLVM::AtomicBinOp::fsub;
  case cir::AtomicFetchKind::And:
    return mlir::LLVM::AtomicBinOp::_and;
  case cir::AtomicFetchKind::Xor:
    return mlir::LLVM::AtomicBinOp::_xor;
  case cir::AtomicFetchKind::Or:
    return mlir::LLVM::AtomicBinOp::_or;
  case cir::AtomicFetchKind::Nand:
    return mlir::LLVM::AtomicBinOp::nand;
  case cir::AtomicFetchKind::Max: {
    if (!isInt)
      return mlir::LLVM::AtomicBinOp::fmax;
    return isSignedInt ? mlir::LLVM::AtomicBinOp::max
                       : mlir::LLVM::AtomicBinOp::umax;
  }
  case cir::AtomicFetchKind::Min: {
    if (!isInt)
      return mlir::LLVM::AtomicBinOp::fmin;
    return isSignedInt ? mlir::LLVM::AtomicBinOp::min
                       : mlir::LLVM::AtomicBinOp::umin;
  }
  case cir::AtomicFetchKind::UIncWrap:
    return mlir::LLVM::AtomicBinOp::uinc_wrap;
  case cir::AtomicFetchKind::UDecWrap:
    return mlir::LLVM::AtomicBinOp::udec_wrap;
  case cir::AtomicFetchKind::Maximum:
    return mlir::LLVM::AtomicBinOp::fmaximum;
  case cir::AtomicFetchKind::Minimum:
    return mlir::LLVM::AtomicBinOp::fminimum;
  case cir::AtomicFetchKind::MaximumNum:
    return mlir::LLVM::AtomicBinOp::fmaximumnum;
  case cir::AtomicFetchKind::MinimumNum:
    return mlir::LLVM::AtomicBinOp::fminimumnum;
  }
  llvm_unreachable("Unknown atomic fetch opcode");
}

static llvm::StringLiteral getLLVMBinopForPostAtomic(cir::AtomicFetchKind k,
                                                     bool isInt) {
  switch (k) {
  case cir::AtomicFetchKind::Add:
    return isInt ? mlir::LLVM::AddOp::getOperationName()
                 : mlir::LLVM::FAddOp::getOperationName();
  case cir::AtomicFetchKind::Sub:
    return isInt ? mlir::LLVM::SubOp::getOperationName()
                 : mlir::LLVM::FSubOp::getOperationName();
  case cir::AtomicFetchKind::And:
    return mlir::LLVM::AndOp::getOperationName();
  case cir::AtomicFetchKind::Xor:
    return mlir::LLVM::XOrOp::getOperationName();
  case cir::AtomicFetchKind::Or:
    return mlir::LLVM::OrOp::getOperationName();
  case cir::AtomicFetchKind::Nand:
    // There's no nand binop in LLVM, this is later fixed with a not.
    return mlir::LLVM::AndOp::getOperationName();
  case cir::AtomicFetchKind::Max:
  case cir::AtomicFetchKind::Min:
    llvm_unreachable("handled in buildMinMaxPostOp");
  case cir::AtomicFetchKind::UIncWrap:
  case cir::AtomicFetchKind::UDecWrap:
  case cir::AtomicFetchKind::Maximum:
  case cir::AtomicFetchKind::Minimum:
  case cir::AtomicFetchKind::MaximumNum:
  case cir::AtomicFetchKind::MinimumNum:
    llvm_unreachable("uinc_wrap, udec_wrap, maximum, minimum, maximum_num, and "
                     "minimum_num are always fetch_first");
  }
  llvm_unreachable("Unknown atomic fetch opcode");
}

mlir::Value CIRToLLVMAtomicFetchOpLowering::buildPostOp(
    cir::AtomicFetchOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter, mlir::Value rmwVal,
    bool isInt) const {
  SmallVector<mlir::Value> atomicOperands = {rmwVal, adaptor.getVal()};
  SmallVector<mlir::Type> atomicResTys = {rmwVal.getType()};
  return rewriter
      .create(op.getLoc(),
              rewriter.getStringAttr(
                  getLLVMBinopForPostAtomic(op.getBinop(), isInt)),
              atomicOperands, atomicResTys, {})
      ->getResult(0);
}

mlir::Value CIRToLLVMAtomicFetchOpLowering::buildMinMaxPostOp(
    cir::AtomicFetchOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter, mlir::Value rmwVal, bool isInt,
    bool isSigned) const {
  mlir::Location loc = op.getLoc();

  if (!isInt) {
    if (op.getBinop() == cir::AtomicFetchKind::Max)
      return mlir::LLVM::MaxNumOp::create(rewriter, loc, rmwVal,
                                          adaptor.getVal());
    return mlir::LLVM::MinNumOp::create(rewriter, loc, rmwVal,
                                        adaptor.getVal());
  }

  mlir::LLVM::ICmpPredicate pred;
  if (op.getBinop() == cir::AtomicFetchKind::Max) {
    pred = isSigned ? mlir::LLVM::ICmpPredicate::sgt
                    : mlir::LLVM::ICmpPredicate::ugt;
  } else { // Min
    pred = isSigned ? mlir::LLVM::ICmpPredicate::slt
                    : mlir::LLVM::ICmpPredicate::ult;
  }
  mlir::Value cmp = mlir::LLVM::ICmpOp::create(
      rewriter, loc,
      mlir::LLVM::ICmpPredicateAttr::get(rewriter.getContext(), pred), rmwVal,
      adaptor.getVal());
  return mlir::LLVM::SelectOp::create(rewriter, loc, cmp, rmwVal,
                                      adaptor.getVal());
}

mlir::LogicalResult CIRToLLVMAtomicFetchOpLowering::matchAndRewrite(
    cir::AtomicFetchOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  bool isInt = false;
  bool isSignedInt = false;
  if (auto intTy = mlir::dyn_cast<cir::IntType>(op.getVal().getType())) {
    isInt = true;
    isSignedInt = intTy.isSigned();
  } else if (cir::isFPOrVectorOfFPType(op.getVal().getType())) {
    isInt = false;
  } else {
    return op.emitError() << "Unsupported type: " << op.getVal().getType();
  }

  mlir::LLVM::AtomicOrdering llvmOrder = getLLVMMemOrder(op.getMemOrder());
  llvm::StringRef llvmSyncScope = getLLVMSyncScope(
      op.getSyncScope(), op->getParentOfType<mlir::ModuleOp>());
  mlir::LLVM::AtomicBinOp llvmBinOp =
      getLLVMAtomicBinOp(op.getBinop(), isInt, isSignedInt);
  auto rmwVal = mlir::LLVM::AtomicRMWOp::create(
      rewriter, op.getLoc(), llvmBinOp, adaptor.getPtr(), adaptor.getVal(),
      llvmOrder, llvmSyncScope, adaptor.getAlignment().value_or(0),
      op.getIsVolatile());

  forwardAMDGPUAtomicOptionMarkers(op, rmwVal);
  forwardAMDGPUNoPrivateAddrSpace(op, rmwVal, adaptor.getPtr());

  // The AMDGPU raw hardware atomic builtins need metadata for the backend to
  // select the native instruction. LDS atomics are always native, so the
  // metadata is only needed for the global and flat address spaces.
  if (cir::hasUnitAttr(op, cir::UnitAttrKind::AMDGPURawAtomic)) {
    auto ptrTy =
        mlir::cast<mlir::LLVM::LLVMPointerType>(adaptor.getPtr().getType());
    if (ptrTy.getAddressSpace() != llvm::AMDGPUAS::LOCAL_ADDRESS) {
      cir::setUnitAttr(rmwVal, cir::UnitAttrKind::AMDGPUNoFineGrainedMemory);
      // Denormal flushing only matters for a float add.
      if (llvmBinOp == mlir::LLVM::AtomicBinOp::fadd &&
          mlir::isa<cir::SingleType>(op.getVal().getType()))
        cir::setUnitAttr(rmwVal, cir::UnitAttrKind::AMDGPUIgnoreDenormalMode);
    }
  }

  mlir::Value result = rmwVal.getResult();
  if (!op.getFetchFirst()) {
    if (op.getBinop() == cir::AtomicFetchKind::Max ||
        op.getBinop() == cir::AtomicFetchKind::Min)
      result = buildMinMaxPostOp(op, adaptor, rewriter, rmwVal.getRes(), isInt,
                                 isSignedInt);
    else
      result = buildPostOp(op, adaptor, rewriter, rmwVal.getRes(), isInt);

    // Compensate lack of nand binop in LLVM IR.
    if (op.getBinop() == cir::AtomicFetchKind::Nand) {
      auto negOne = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                   result.getType(), -1);
      result = mlir::LLVM::XOrOp::create(rewriter, op.getLoc(), result, negOne);
    }
  }

  rewriter.replaceOp(op, result);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMBitClrsbOpLowering::matchAndRewrite(
    cir::BitClrsbOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  auto zero = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                             adaptor.getInput().getType(), 0);
  auto isNeg = mlir::LLVM::ICmpOp::create(
      rewriter, op.getLoc(),
      mlir::LLVM::ICmpPredicateAttr::get(rewriter.getContext(),
                                         mlir::LLVM::ICmpPredicate::slt),
      adaptor.getInput(), zero);

  auto negOne = mlir::LLVM::ConstantOp::create(
      rewriter, op.getLoc(), adaptor.getInput().getType(), -1);
  auto flipped = mlir::LLVM::XOrOp::create(rewriter, op.getLoc(),
                                           adaptor.getInput(), negOne);

  auto select = mlir::LLVM::SelectOp::create(rewriter, op.getLoc(), isNeg,
                                             flipped, adaptor.getInput());

  auto resTy = getTypeConverter()->convertType(op.getType());
  auto clz = mlir::LLVM::CountLeadingZerosOp::create(
      rewriter, op.getLoc(), resTy, select, /*is_zero_poison=*/false);

  auto one = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(), resTy, 1);
  auto res = mlir::LLVM::SubOp::create(rewriter, op.getLoc(), clz, one,
                                       mlir::LLVM::IntegerOverflowFlags::nuw);
  rewriter.replaceOp(op, res);

  return mlir::LogicalResult::success();
}

mlir::LogicalResult CIRToLLVMBitFfsOpLowering::matchAndRewrite(
    cir::BitFfsOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  auto resTy = getTypeConverter()->convertType(op.getType());
  auto ctz = mlir::LLVM::CountTrailingZerosOp::create(rewriter, op.getLoc(),
                                                      resTy, adaptor.getInput(),
                                                      /*is_zero_poison=*/true);

  auto one = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(), resTy, 1);
  auto ctzAddOne = mlir::LLVM::AddOp::create(rewriter, op.getLoc(), ctz, one);

  auto zeroInputTy = mlir::LLVM::ConstantOp::create(
      rewriter, op.getLoc(), adaptor.getInput().getType(), 0);
  auto isZero = mlir::LLVM::ICmpOp::create(
      rewriter, op.getLoc(),
      mlir::LLVM::ICmpPredicateAttr::get(rewriter.getContext(),
                                         mlir::LLVM::ICmpPredicate::eq),
      adaptor.getInput(), zeroInputTy);

  auto zero = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(), resTy, 0);
  auto res = mlir::LLVM::SelectOp::create(rewriter, op.getLoc(), isZero, zero,
                                          ctzAddOne);
  rewriter.replaceOp(op, res);

  return mlir::LogicalResult::success();
}

mlir::LogicalResult CIRToLLVMBitParityOpLowering::matchAndRewrite(
    cir::BitParityOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  auto resTy = getTypeConverter()->convertType(op.getType());
  auto popcnt = mlir::LLVM::CtPopOp::create(rewriter, op.getLoc(), resTy,
                                            adaptor.getInput());

  auto one = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(), resTy, 1);
  auto popcntMod2 =
      mlir::LLVM::AndOp::create(rewriter, op.getLoc(), popcnt, one);
  rewriter.replaceOp(op, popcntMod2);

  return mlir::LogicalResult::success();
}

mlir::Type CIRToLLVMCastOpLowering::convertTy(mlir::Type ty) const {
  return getTypeConverter()->convertType(ty);
}

mlir::LogicalResult CIRToLLVMCastOpLowering::matchAndRewrite(
    cir::CastOp castOp, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // For arithmetic conversions, LLVM IR uses the same instruction to convert
  // both individual scalars and entire vectors. This lowering pass handles
  // both situations.

  if (!getTypeConverter()->convertType(castOp.getType()))
    return emitTypeConversionError(castOp, castOp.getType());

  switch (castOp.getKind()) {
  case cir::CastKind::array_to_ptrdecay: {
    const auto ptrTy = mlir::cast<cir::PointerType>(castOp.getType());
    mlir::Value sourceValue = adaptor.getSrc();
    mlir::Type targetType = convertTy(ptrTy);
    mlir::Type elementTy = convertTypeForMemory(*getTypeConverter(), dataLayout,
                                                ptrTy.getPointee());
    if (!elementTy)
      return emitTypeConversionError(castOp, ptrTy.getPointee());
    llvm::SmallVector<mlir::LLVM::GEPArg> offset{0};
    rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
        castOp, targetType, elementTy, sourceValue, offset);
    break;
  }
  case cir::CastKind::int_to_bool: {
    mlir::Value llvmSrcVal = adaptor.getSrc();
    // getZeroAttr yields a splat for vector source types so this also
    // handles element-wise int-to-bool conversions (e.g. an ext_vector
    // __builtin_convertvector to bool).
    mlir::Value zeroInt = mlir::LLVM::ConstantOp::create(
        rewriter, castOp.getLoc(), llvmSrcVal.getType(),
        rewriter.getZeroAttr(llvmSrcVal.getType()));
    rewriter.replaceOpWithNewOp<mlir::LLVM::ICmpOp>(
        castOp, mlir::LLVM::ICmpPredicate::ne, llvmSrcVal, zeroInt);
    break;
  }
  case cir::CastKind::integral: {
    mlir::Type srcType = castOp.getSrc().getType();
    mlir::Type dstType = castOp.getType();
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstType = getTypeConverter()->convertType(dstType);
    cir::IntType srcIntType =
        mlir::cast<cir::IntType>(elementTypeIfVectorOrMatrix(srcType));
    cir::IntType dstIntType =
        mlir::cast<cir::IntType>(elementTypeIfVectorOrMatrix(dstType));
    rewriter.replaceOp(castOp, getLLVMIntCast(rewriter, llvmSrcVal, llvmDstType,
                                              srcIntType.isUnsigned(),
                                              srcIntType.getWidth(),
                                              dstIntType.getWidth()));
    break;
  }
  case cir::CastKind::floating: {
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(castOp.getType());

    mlir::Type srcTy = elementTypeIfVectorOrMatrix(castOp.getSrc().getType());
    mlir::Type dstTy = elementTypeIfVectorOrMatrix(castOp.getType());

    if (!mlir::isa<cir::FPTypeInterface>(dstTy) ||
        !mlir::isa<cir::FPTypeInterface>(srcTy))
      return castOp.emitError() << "NYI cast from " << srcTy << " to " << dstTy;

    auto getFloatWidth = [](mlir::Type ty) -> unsigned {
      return mlir::cast<cir::FPTypeInterface>(ty).getWidth();
    };

    bool isTrunc = getFloatWidth(srcTy) > getFloatWidth(dstTy);
    if (cir::FenvAttr fenv = castOp.getFenvAttr()) {
      // fptrunc takes rounding mode + exception behavior; fpext takes only
      // exception behavior.
      return lowerToConstrainedFPIntrinsic(
          castOp, llvmSrcVal, fenv, llvmDstTy, rewriter,
          isTrunc ? "fptrunc" : "fpext", /*hasRoundingMode=*/isTrunc);
    }
    if (isTrunc)
      rewriter.replaceOpWithNewOp<mlir::LLVM::FPTruncOp>(castOp, llvmDstTy,
                                                         llvmSrcVal);
    else
      rewriter.replaceOpWithNewOp<mlir::LLVM::FPExtOp>(castOp, llvmDstTy,
                                                       llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::int_to_ptr: {
    auto dstTy = mlir::cast<cir::PointerType>(castOp.getType());
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);
    rewriter.replaceOpWithNewOp<mlir::LLVM::IntToPtrOp>(castOp, llvmDstTy,
                                                        llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::ptr_to_int: {
    auto dstTy = mlir::cast<cir::IntType>(castOp.getType());
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);
    rewriter.replaceOpWithNewOp<mlir::LLVM::PtrToIntOp>(castOp, llvmDstTy,
                                                        llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::float_to_bool: {
    mlir::Value llvmSrcVal = adaptor.getSrc();
    auto kind = mlir::LLVM::FCmpPredicate::une;

    // Check if float is not equal to zero.  getZeroAttr yields a splat
    // for vector source types so this also handles element-wise
    // float-to-bool conversions.
    auto zeroFloat = mlir::LLVM::ConstantOp::create(
        rewriter, castOp.getLoc(), llvmSrcVal.getType(),
        rewriter.getZeroAttr(llvmSrcVal.getType()));

    // Extend comparison result to either bool (C++) or int (C).
    rewriter.replaceOpWithNewOp<mlir::LLVM::FCmpOp>(castOp, kind, llvmSrcVal,
                                                    zeroFloat);

    return mlir::success();
  }
  case cir::CastKind::bool_to_int: {
    mlir::Type dstTy = castOp.getType();
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);
    // Compare element widths so this also handles vector bool -> int casts.
    auto srcElemTy = mlir::cast<mlir::IntegerType>(
        elementTypeIfVectorOrMatrix(llvmSrcVal.getType()));
    auto dstElemTy =
        mlir::cast<cir::IntType>(elementTypeIfVectorOrMatrix(dstTy));

    if (srcElemTy.getWidth() == dstElemTy.getWidth())
      rewriter.replaceOpWithNewOp<mlir::LLVM::BitcastOp>(castOp, llvmDstTy,
                                                         llvmSrcVal);
    else
      rewriter.replaceOpWithNewOp<mlir::LLVM::ZExtOp>(castOp, llvmDstTy,
                                                      llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::bool_to_float: {
    mlir::Type dstTy = castOp.getType();
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);
    rewriter.replaceOpWithNewOp<mlir::LLVM::UIToFPOp>(castOp, llvmDstTy,
                                                      llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::int_to_float: {
    mlir::Type dstTy = castOp.getType();
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);
    bool isSigned = mlir::cast<cir::IntType>(
                        elementTypeIfVectorOrMatrix(castOp.getSrc().getType()))
                        .isSigned();
    if (cir::FenvAttr fenv = castOp.getFenvAttr()) {
      return lowerToConstrainedFPIntrinsic(
          castOp, llvmSrcVal, fenv, llvmDstTy, rewriter,
          isSigned ? "sitofp" : "uitofp", /*hasRoundingMode=*/true);
    }
    if (isSigned)
      rewriter.replaceOpWithNewOp<mlir::LLVM::SIToFPOp>(castOp, llvmDstTy,
                                                        llvmSrcVal);
    else
      rewriter.replaceOpWithNewOp<mlir::LLVM::UIToFPOp>(castOp, llvmDstTy,
                                                        llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::float_to_int: {
    mlir::Type dstTy = castOp.getType();
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);
    bool isSigned =
        mlir::cast<cir::IntType>(elementTypeIfVectorOrMatrix(castOp.getType()))
            .isSigned();
    if (cir::FenvAttr fenv = castOp.getFenvAttr()) {
      return lowerToConstrainedFPIntrinsic(
          castOp, llvmSrcVal, fenv, llvmDstTy, rewriter,
          isSigned ? "fptosi" : "fptoui", /*hasRoundingMode=*/false);
    }
    if (isSigned)
      rewriter.replaceOpWithNewOp<mlir::LLVM::FPToSIOp>(castOp, llvmDstTy,
                                                        llvmSrcVal);
    else
      rewriter.replaceOpWithNewOp<mlir::LLVM::FPToUIOp>(castOp, llvmDstTy,
                                                        llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::bitcast: {
    mlir::Type dstTy = castOp.getType();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);

    assert(!MissingFeatures::cxxABI());
    assert(!MissingFeatures::dataMemberType());

    mlir::Value llvmSrcVal = adaptor.getSrc();
    auto srcVecTy = mlir::dyn_cast<cir::VectorType>(castOp.getSrc().getType());
    auto dstVecTy = mlir::dyn_cast<cir::VectorType>(dstTy);
    if (srcVecTy && dstVecTy &&
        srcVecTy.isScalable() != dstVecTy.isScalable()) {
      rewriter.replaceOp(castOp, emitFixedScalableVectorCast(
                                     rewriter, castOp.getLoc(), llvmSrcVal,
                                     mlir::cast<mlir::VectorType>(llvmDstTy)));
      return mlir::success();
    }

    rewriter.replaceOpWithNewOp<mlir::LLVM::BitcastOp>(castOp, llvmDstTy,
                                                       llvmSrcVal);
    return mlir::success();
  }
  case cir::CastKind::ptr_to_bool: {
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Value zeroPtr = mlir::LLVM::ZeroOp::create(rewriter, castOp.getLoc(),
                                                     llvmSrcVal.getType());
    rewriter.replaceOpWithNewOp<mlir::LLVM::ICmpOp>(
        castOp, mlir::LLVM::ICmpPredicate::ne, llvmSrcVal, zeroPtr);
    break;
  }
  case cir::CastKind::address_space: {
    mlir::Type dstTy = castOp.getType();
    mlir::Value llvmSrcVal = adaptor.getSrc();
    mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);
    rewriter.replaceOpWithNewOp<mlir::LLVM::AddrSpaceCastOp>(castOp, llvmDstTy,
                                                             llvmSrcVal);
    break;
  }
  case cir::CastKind::member_ptr_to_bool:
    assert(!MissingFeatures::cxxABI());
    assert(!MissingFeatures::methodType());
    break;
  default: {
    return castOp.emitError("Unhandled cast kind: ")
           << castOp.getKindAttrName();
  }
  }

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMBuiltinIntCastOpLowering::matchAndRewrite(
    cir::BuiltinIntCastOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Both the CIR integer and the builtin integer/index lower to LLVM integer
  // types, so this cast becomes an integer resize. Signedness is taken from
  // the CIR integer side (the builtin/index side is treated as signless).
  bool isUnsigned = true;
  if (auto cirSrc = mlir::dyn_cast<cir::IntType>(op.getSrc().getType()))
    isUnsigned = cirSrc.isUnsigned();
  else if (auto cirDst = mlir::dyn_cast<cir::IntType>(op.getType()))
    isUnsigned = cirDst.isUnsigned();

  mlir::Value llvmSrc = adaptor.getSrc();
  mlir::Type llvmDstTy = getTypeConverter()->convertType(op.getType());
  auto srcIntTy = mlir::cast<mlir::IntegerType>(llvmSrc.getType());
  auto dstIntTy = mlir::cast<mlir::IntegerType>(llvmDstTy);
  unsigned srcWidth = srcIntTy.getWidth();
  unsigned dstWidth = dstIntTy.getWidth();

  // Fixed-width builtin integers must match the CIR integer width.
  // If the converted LLVM widths differ, the non-CIR side must have been
  // 'index' type (target dependent width).
  assert((srcWidth == dstWidth ||
          mlir::isa<mlir::IndexType>(op.getSrc().getType()) ||
          mlir::isa<mlir::IndexType>(op.getType())) &&
         "only index casts may change width during lowering");

  // For equal widths getLLVMIntCast returns the source unchanged, so casts
  // between CIR integers and fixed-width builtin integers lower to a no-op.
  rewriter.replaceOp(op, getLLVMIntCast(rewriter, llvmSrc, dstIntTy, isUnsigned,
                                        srcWidth, dstWidth));
  return mlir::success();
}

static mlir::Value convertToIndexTy(mlir::ConversionPatternRewriter &rewriter,
                                    mlir::ModuleOp mod, mlir::Value index,
                                    mlir::Type baseTy, cir::IntType strideTy) {
  auto indexType = mlir::cast<mlir::IntegerType>(index.getType());
  mlir::DataLayout llvmLayout(mod);
  std::optional<uint64_t> layoutWidth = llvmLayout.getTypeIndexBitwidth(baseTy);

  // If there is no change in width, don't do anything.
  if (!layoutWidth || *layoutWidth == indexType.getWidth())
    return index;

  auto llvmDstType = rewriter.getIntegerType(*layoutWidth);
  bool isUnsigned = strideTy && strideTy.isUnsigned();
  return getLLVMIntCast(rewriter, index, llvmDstType, isUnsigned,
                        indexType.getWidth(), *layoutWidth);
}

mlir::LogicalResult CIRToLLVMPtrStrideOpLowering::matchAndRewrite(
    cir::PtrStrideOp ptrStrideOp, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  const mlir::TypeConverter *tc = getTypeConverter();
  const mlir::Type resultTy = tc->convertType(ptrStrideOp.getType());

  mlir::Type elementTy =
      convertTypeForMemory(*tc, dataLayout, ptrStrideOp.getElementType());
  if (!elementTy)
    return emitTypeConversionError(ptrStrideOp, ptrStrideOp.getElementType());

  // void and function types doesn't really have a layout to use in GEPs,
  // make it i8 instead.
  if (mlir::isa<mlir::LLVM::LLVMVoidType>(elementTy) ||
      mlir::isa<mlir::LLVM::LLVMFunctionType>(elementTy))
    elementTy = mlir::IntegerType::get(elementTy.getContext(), 8,
                                       mlir::IntegerType::Signless);
  // Zero-extend, sign-extend or trunc the pointer value.
  mlir::Value index = adaptor.getStride();
  index = convertToIndexTy(
      rewriter, ptrStrideOp->getParentOfType<mlir::ModuleOp>(), index,
      adaptor.getBase().getType(),
      dyn_cast<cir::IntType>(ptrStrideOp.getOperand(1).getType()));

  mlir::LLVM::GEPNoWrapFlags flags = mlir::LLVM::GEPNoWrapFlags::none;
  if (ptrStrideOp.getInBounds())
    flags |= mlir::LLVM::GEPNoWrapFlags::inbounds;
  if (ptrStrideOp.getNoUnsignedWrap())
    flags |= mlir::LLVM::GEPNoWrapFlags::nuw;
  rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      ptrStrideOp, resultTy, elementTy, adaptor.getBase(), index, flags);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMGetElementOpLowering::matchAndRewrite(
    cir::GetElementOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  if (auto arrayTy =
          mlir::dyn_cast<cir::ArrayType>(op.getBaseType().getPointee())) {
    const mlir::TypeConverter *converter = getTypeConverter();
    const mlir::Type llArrayTy = converter->convertType(arrayTy);
    if (!llArrayTy)
      return emitTypeConversionError(op, arrayTy);
    const mlir::Type llResultTy = converter->convertType(op.getType());
    mlir::Type elementTy =
        convertTypeForMemory(*converter, dataLayout, op.getElementType());

    // void and function types don't really have a layout to use in GEPs,
    // make it i8 instead.
    if (mlir::isa<mlir::LLVM::LLVMVoidType>(elementTy) ||
        mlir::isa<mlir::LLVM::LLVMFunctionType>(elementTy))
      elementTy = rewriter.getIntegerType(8);

    mlir::Value index = adaptor.getIndex();
    index =
        convertToIndexTy(rewriter, op->getParentOfType<mlir::ModuleOp>(), index,
                         adaptor.getBase().getType(),
                         dyn_cast<cir::IntType>(op.getOperand(1).getType()));

    // Since the base address is a pointer to an array, the first index is
    // always zero, and the second one selects the element.  The zero takes the
    // element index's type, because a raw constant GEP index is always
    // translated as i32.
    mlir::Value zero = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                      index.getType(), 0);
    std::array<mlir::LLVM::GEPArg, 2> offset = {zero, index};
    mlir::LLVM::GEPNoWrapFlags flags = mlir::LLVM::GEPNoWrapFlags::none;
    if (op.getInBounds())
      flags |= mlir::LLVM::GEPNoWrapFlags::inbounds;
    if (op.getNoUnsignedWrap())
      flags |= mlir::LLVM::GEPNoWrapFlags::nuw;
    rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
        op, llResultTy, llArrayTy, adaptor.getBase(), offset, flags);
    return mlir::success();
  }

  op.emitError() << "NYI: GetElementOp lowering to LLVM for non-array";
  return mlir::failure();
}

// Build a byte-offset constant for a base/derived class adjustment, using the
// index width of the result pointer's address space.
static mlir::Value createClassOffsetConstant(
    mlir::ConversionPatternRewriter &rewriter, mlir::Location loc,
    const mlir::DataLayout &dataLayout, mlir::Type ptrTy, int64_t value) {
  mlir::Type indexTy = rewriter.getIntegerType(
      dataLayout.getTypeIndexBitwidth(ptrTy).value_or(64));
  return mlir::LLVM::ConstantOp::create(
      rewriter, loc, indexTy, rewriter.getIntegerAttr(indexTy, value));
}

mlir::LogicalResult CIRToLLVMBaseClassAddrOpLowering::matchAndRewrite(
    cir::BaseClassAddrOp baseClassOp, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type resultType =
      getTypeConverter()->convertType(baseClassOp.getType());
  if (!resultType)
    return emitTypeConversionError(baseClassOp, baseClassOp.getType());
  mlir::Value derivedAddr = adaptor.getSrcAddr();
  if (adaptor.getOffset().getZExtValue() == 0) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::BitcastOp>(baseClassOp, resultType,
                                                       adaptor.getSrcAddr());
    return mlir::success();
  }

  mlir::Location loc = baseClassOp.getLoc();
  mlir::Value offset = createClassOffsetConstant(
      rewriter, loc, dataLayout, resultType,
      static_cast<int64_t>(adaptor.getOffset().getZExtValue()));
  mlir::Type byteType = rewriter.getI8Type();
  if (baseClassOp.getAssumeNotNull()) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
        baseClassOp, resultType, byteType, derivedAddr, offset,
        mlir::LLVM::GEPNoWrapFlags::inbounds);
  } else {
    mlir::Value isNull = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::eq, derivedAddr,
        mlir::LLVM::ZeroOp::create(rewriter, loc, derivedAddr.getType()));
    mlir::Value adjusted = mlir::LLVM::GEPOp::create(
        rewriter, loc, resultType, byteType, derivedAddr, offset,
        mlir::LLVM::GEPNoWrapFlags::inbounds);
    rewriter.replaceOpWithNewOp<mlir::LLVM::SelectOp>(baseClassOp, isNull,
                                                      derivedAddr, adjusted);
  }
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMDerivedClassAddrOpLowering::matchAndRewrite(
    cir::DerivedClassAddrOp derivedClassOp, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type resultType =
      getTypeConverter()->convertType(derivedClassOp.getType());
  if (!resultType)
    return emitTypeConversionError(derivedClassOp, derivedClassOp.getType());
  mlir::Value baseAddr = adaptor.getSrcAddr();
  // The offset is set in the operation as an unsigned value, but it must be
  // applied as a negative offset.
  int64_t offsetVal = -(adaptor.getOffset().getZExtValue());
  if (offsetVal == 0) {
    // If the offset is zero, we can just return the source address.
    rewriter.replaceOp(derivedClassOp, baseAddr);
    return mlir::success();
  }
  mlir::Location loc = derivedClassOp.getLoc();
  mlir::Value offset = createClassOffsetConstant(rewriter, loc, dataLayout,
                                                 resultType, offsetVal);
  mlir::Type byteType = rewriter.getI8Type();
  if (derivedClassOp.getAssumeNotNull()) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
        derivedClassOp, resultType, byteType, baseAddr, offset,
        mlir::LLVM::GEPNoWrapFlags::inbounds);
  } else {
    mlir::Value isNull = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::eq, baseAddr,
        mlir::LLVM::ZeroOp::create(rewriter, loc, baseAddr.getType()));
    mlir::Value adjusted =
        mlir::LLVM::GEPOp::create(rewriter, loc, resultType, byteType, baseAddr,
                                  offset, mlir::LLVM::GEPNoWrapFlags::inbounds);
    rewriter.replaceOpWithNewOp<mlir::LLVM::SelectOp>(derivedClassOp, isNull,
                                                      baseAddr, adjusted);
  }
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMFMaxNumOpLowering::matchAndRewrite(
    cir::FMaxNumOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resTy = typeConverter->convertType(op.getType());
  if (cir::FenvAttr fenv = op.getFenvAttr())
    return lowerToConstrainedFPIntrinsic(
        op, adaptor.getOperands(), fenv, resTy, rewriter, "maxnum",
        /*hasRoundingMode=*/false, mlir::LLVM::FastmathFlags::nsz);
  rewriter.replaceOpWithNewOp<mlir::LLVM::MaxNumOp>(
      op, resTy, adaptor.getLhs(), adaptor.getRhs(),
      mlir::LLVM::FastmathFlags::nsz);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMFMinNumOpLowering::matchAndRewrite(
    cir::FMinNumOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resTy = typeConverter->convertType(op.getType());
  if (cir::FenvAttr fenv = op.getFenvAttr())
    return lowerToConstrainedFPIntrinsic(
        op, adaptor.getOperands(), fenv, resTy, rewriter, "minnum",
        /*hasRoundingMode=*/false, mlir::LLVM::FastmathFlags::nsz);
  rewriter.replaceOpWithNewOp<mlir::LLVM::MinNumOp>(
      op, resTy, adaptor.getLhs(), adaptor.getRhs(),
      mlir::LLVM::FastmathFlags::nsz);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAllocaOpLowering::matchAndRewrite(
    cir::AllocaOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::ModuleOp module = op->getParentOfType<mlir::ModuleOp>();
  mlir::Attribute langOpts =
      module->getAttr(cir::CIRDialect::getLoweringOptionsAttrName());
  auto loweringLangOps =
      dyn_cast_if_present<cir::LoweringOptionsAttr>(langOpts);

  bool isForHLSL = loweringLangOps ? loweringLangOps.getHlsl() : false;
  if (isForHLSL && mlir::isa<cir::MatrixType>(op.getAllocaType()) &&
      mlir::isa<cir::BoolType>(
          cast<cir::MatrixType>(op.getAllocaType()).getElementType())) {
    return op.emitError()
           << "NYI: Builtin matrix type with bool element type for HLSL";
  }

  mlir::Value size =
      op.isDynamic()
          ? adaptor.getDynAllocSize()
          : mlir::LLVM::ConstantOp::create(
                rewriter, op.getLoc(),
                typeConverter->convertType(rewriter.getI32Type()), 1);
  mlir::Type elementTy = convertTypeForMemory(*getTypeConverter(), dataLayout,
                                              op.getAllocaType(), isForHLSL);
  if (!elementTy)
    return op.emitError()
           << "NYI: lowering alloca of a type with no memory representation";
  mlir::Type resultTy = convertTypeForMemory(*getTypeConverter(), dataLayout,
                                             op.getType(), isForHLSL);
  if (!resultTy)
    return emitTypeConversionError(op, op.getType());

  assert(!cir::MissingFeatures::addressSpace());

  rewriter.replaceOpWithNewOp<mlir::LLVM::AllocaOp>(op, resultTy, elementTy,
                                                    size, op.getAlignment());

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMRotateOpLowering::matchAndRewrite(
    cir::RotateOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Note that LLVM intrinsic calls to @llvm.fsh{r,l}.i* have the same type as
  // the operand.
  mlir::Value input = adaptor.getInput();
  if (op.isRotateLeft())
    rewriter.replaceOpWithNewOp<mlir::LLVM::FshlOp>(op, input, input,
                                                    adaptor.getAmount());
  else
    rewriter.replaceOpWithNewOp<mlir::LLVM::FshrOp>(op, input, input,
                                                    adaptor.getAmount());
  return mlir::LogicalResult::success();
}

/// The `llvm.byval`, `llvm.sret`, and `llvm.byref` argument attributes carry
/// the pointee type as a TypeAttr.  After the CallConvLowering pass that type
/// is still a CIR type; remap it to the lowered LLVM type so translation to
/// LLVM IR does not encounter a CIR type in an attribute.  The pointee must
/// name the in-memory storage type, not the value type, since it sizes the
/// byval copy and the sret slot: a _BitInt narrower than its padded storage
/// integer would otherwise understate both.  Returns std::nullopt when a
/// pointee has no memory representation, leaving the caller to emit the NYI
/// error, and the input unchanged when there is nothing to convert.
static std::optional<mlir::ArrayAttr> convertTypedArgAttrs(
    mlir::ArrayAttr argAttrs, const mlir::TypeConverter &converter,
    const mlir::DataLayout &dataLayout, mlir::MLIRContext *ctx) {
  if (!argAttrs)
    return argAttrs;
  bool changed = false;
  SmallVector<mlir::Attribute> loweredArgAttrs;
  loweredArgAttrs.reserve(argAttrs.size());
  for (mlir::Attribute a : argAttrs) {
    auto dict = cast<mlir::DictionaryAttr>(a);
    SmallVector<mlir::NamedAttribute> entries(dict.begin(), dict.end());
    for (mlir::NamedAttribute &entry : entries) {
      StringRef name = entry.getName().strref();
      if (name != mlir::LLVM::LLVMDialect::getByValAttrName() &&
          name != mlir::LLVM::LLVMDialect::getStructRetAttrName() &&
          name != mlir::LLVM::LLVMDialect::getByRefAttrName())
        continue;
      auto typeAttr = dyn_cast<mlir::TypeAttr>(entry.getValue());
      if (!typeAttr)
        continue;
      mlir::Type lowered =
          convertTypeForMemory(converter, dataLayout, typeAttr.getValue());
      if (!lowered)
        return std::nullopt;
      if (lowered != typeAttr.getValue()) {
        entry.setValue(mlir::TypeAttr::get(lowered));
        changed = true;
      }
    }
    loweredArgAttrs.push_back(mlir::DictionaryAttr::get(ctx, entries));
  }
  return changed ? mlir::ArrayAttr::get(ctx, loweredArgAttrs) : argAttrs;
}

/// The AArch64 SME function and call attributes. Each is a unit attribute
/// named after the LLVM IR string attribute it lowers to.
static std::array<cir::UnitAttrKind, 14> getAArch64SMEAttrKinds() {
  return {cir::UnitAttrKind::AArch64PStateSMEnabled,
          cir::UnitAttrKind::AArch64PStateSMBody,
          cir::UnitAttrKind::AArch64PStateSMCompatible,
          cir::UnitAttrKind::AArch64ZAStateAgnostic,
          cir::UnitAttrKind::AArch64NewZA,
          cir::UnitAttrKind::AArch64NewZT0,
          cir::UnitAttrKind::AArch64InZA,
          cir::UnitAttrKind::AArch64OutZA,
          cir::UnitAttrKind::AArch64InOutZA,
          cir::UnitAttrKind::AArch64PreservesZA,
          cir::UnitAttrKind::AArch64InZT0,
          cir::UnitAttrKind::AArch64OutZT0,
          cir::UnitAttrKind::AArch64InOutZT0,
          cir::UnitAttrKind::AArch64PreservesZT0};
}

static bool isAArch64SMEAttr(mlir::NamedAttribute attr) {
  std::optional<cir::UnitAttrKind> kind =
      cir::symbolizeUnitAttrKind(attr.getName().getValue());
  return kind && llvm::is_contained(getAArch64SMEAttrKinds(), *kind);
}

struct LoweredCallAttributes {
  mlir::ArrayAttr argAttrs;
  mlir::ArrayAttr resAttrs;
  SmallVector<mlir::NamedAttribute> discardableAttrs;
};

static mlir::LogicalResult lowerCallAttributes(
    cir::CIRCallOpInterface op, const mlir::TypeConverter &converter,
    const mlir::DataLayout &dataLayout, LoweredCallAttributes &result) {
  if (auto argAttrs = mlir::dyn_cast_if_present<mlir::ArrayAttr>(
          op->getInherentAttr(CIRDialect::getArgAttrsAttrName())
              .value_or(mlir::Attribute{}))) {
    std::optional<mlir::ArrayAttr> lowered =
        convertTypedArgAttrs(argAttrs, converter, dataLayout, op->getContext());
    if (!lowered)
      return op->emitError() << "NYI: lowering a byval/sret/byref call "
                                "argument whose pointee type has no "
                                "memory representation";
    result.argAttrs = *lowered;
  }
  result.resAttrs = mlir::dyn_cast_if_present<mlir::ArrayAttr>(
      op->getInherentAttr(CIRDialect::getResAttrsAttrName())
          .value_or(mlir::Attribute{}));

  // The call ops of the LLVM dialect have no fields for the AArch64 SME
  // attributes, so they are added to `default_func_attrs`, which the MLIR
  // LLVM IR translator forwards to LLVM IR as call site attributes.
  SmallVector<mlir::NamedAttribute> defaultFuncAttrs;
  for (mlir::NamedAttribute attr : op->getDiscardableAttrs()) {
    if (attr.getName() == CIRDialect::getNoUnwindAttrName() ||
        attr.getName() == CIRDialect::getNoReturnAttrName())
      continue;
    if (attr.getName() == CIRDialect::getDefaultFuncAttrsAttrName()) {
      llvm::append_range(defaultFuncAttrs,
                         mlir::cast<mlir::DictionaryAttr>(attr.getValue()));
      continue;
    }
    if (isAArch64SMEAttr(attr)) {
      defaultFuncAttrs.push_back(attr);
      continue;
    }
    assert(!cir::MissingFeatures::opFuncExtraAttrs());
    result.discardableAttrs.push_back(attr);
  }
  if (!defaultFuncAttrs.empty())
    result.discardableAttrs.emplace_back(
        CIRDialect::getDefaultFuncAttrsAttrName(),
        mlir::DictionaryAttr::get(op->getContext(), defaultFuncAttrs));
  return mlir::success();
}

template <typename CallLikeOp>
static void setLoweredCallAttributes(CallLikeOp op,
                                     const LoweredCallAttributes &attributes) {
  if (attributes.argAttrs)
    op.setArgAttrsAttr(attributes.argAttrs);
  if (attributes.resAttrs)
    op.setResAttrsAttr(attributes.resAttrs);
  for (mlir::NamedAttribute attr : attributes.discardableAttrs) {
    if (op->getInherentAttr(attr.getName()).has_value())
      op->setInherentAttr(attr.getName(), attr.getValue());
    else
      op->setDiscardableAttr(attr.getName(), attr.getValue());
  }
}

static mlir::LogicalResult rewriteCallOrInvoke(
    mlir::Operation *op, mlir::ValueRange callOperands,
    mlir::ConversionPatternRewriter &rewriter,
    const mlir::TypeConverter *converter, const mlir::DataLayout &dataLayout,
    mlir::SymbolTableCollection &symbolTables,
    mlir::FlatSymbolRefAttr calleeAttr, mlir::Block *continueBlock = nullptr,
    mlir::Block *landingPadBlock = nullptr) {
  llvm::SmallVector<mlir::Type, 8> llvmResults;
  mlir::ValueTypeRange<mlir::ResultRange> cirResults = op->getResultTypes();
  auto call = cast<cir::CIRCallOpInterface>(op);

  if (converter->convertTypes(cirResults, llvmResults).failed())
    return mlir::failure();

  mlir::LLVM::MemoryEffectsAttr memoryEffects;
  bool noUnwind = false;
  bool willReturn = false;
  bool noReturn = false;
  convertCallEffects(op, call.getNothrow(), call.getMemoryEffectsAttr(),
                     memoryEffects, noUnwind, willReturn, noReturn);

  LoweredCallAttributes attributes;
  if (mlir::failed(
          lowerCallAttributes(call, *converter, dataLayout, attributes)))
    return mlir::failure();

  mlir::LLVM::LLVMFunctionType llvmFnTy;

  // Temporary to handle the case where we need to prepend an operand if the
  // callee is an alias.
  SmallVector<mlir::Value> adjustedCallOperands;

  if (calleeAttr) { // direct call
    mlir::Operation *callee =
        symbolTables.lookupNearestSymbolFrom(op, calleeAttr);
    if (auto fn = mlir::dyn_cast<mlir::FunctionOpInterface>(callee)) {
      llvmFnTy = converter->convertType<mlir::LLVM::LLVMFunctionType>(
          fn.getFunctionType());
      assert(llvmFnTy && "Failed to convert function type");
    } else if (auto alias = mlir::cast<mlir::LLVM::AliasOp>(callee)) {
      // If the callee was an alias. In that case,
      // we need to prepend the address of the alias to the operands. The
      // way aliases work in the LLVM dialect is a little counter-intuitive.
      // The AliasOp itself is a pseudo-function that returns the address of
      // the global value being aliased, but when we generate the call we
      // need to insert an operation that gets the address of the AliasOp.
      // This all gets sorted out when the LLVM dialect is lowered to LLVM IR.
      auto symAttr = mlir::cast<mlir::FlatSymbolRefAttr>(calleeAttr);
      auto addrOfAlias =
          mlir::LLVM::AddressOfOp::create(
              rewriter, op->getLoc(),
              mlir::LLVM::LLVMPointerType::get(rewriter.getContext()), symAttr)
              .getResult();
      adjustedCallOperands.push_back(addrOfAlias);

      // Now add the regular operands and assign this to the range value.
      llvm::append_range(adjustedCallOperands, callOperands);
      callOperands = adjustedCallOperands;

      // Clear the callee attribute because we're calling an alias.
      calleeAttr = {};
      llvmFnTy = mlir::cast<mlir::LLVM::LLVMFunctionType>(alias.getType());
    } else {
      // Was this an ifunc?
      return op->emitError("Unexpected callee type!");
    }
  } else { // indirect call
    assert(!op->getOperands().empty() &&
           "operands list must no be empty for the indirect call");
    auto calleeTy = op->getOperands().front().getType();
    auto calleePtrTy = cast<cir::PointerType>(calleeTy);
    auto calleeFuncTy = cast<cir::FuncType>(calleePtrTy.getPointee());
    llvm::append_range(adjustedCallOperands, callOperands);
    llvmFnTy = cast<mlir::LLVM::LLVMFunctionType>(
        converter->convertType(calleeFuncTy));
  }

  mlir::LLVM::CConv cconv = convertCallingConv(call.getCallingConv());

  // The replace below erases the root op, so read what the CallOp branch
  // needs first.
  cir::TailCallKind tailCallKind = cir::TailCallKind::None;
  if (auto tailCallKindAttr = op->getAttrOfType<cir::TailCallKindAttr>(
          CIRDialect::getTailCallKindAttrName()))
    tailCallKind = tailCallKindAttr.getValue();
  const std::optional<cir::InlineKind> inlineKind = call.getInlineKind();
  if (landingPadBlock) {
    assert(!cir::MissingFeatures::opCallInvokeAttrs());
    auto newOp = rewriter.replaceOpWithNewOp<mlir::LLVM::InvokeOp>(
        op, llvmFnTy, calleeAttr, callOperands, continueBlock,
        mlir::ValueRange{}, landingPadBlock, mlir::ValueRange{});
    newOp.setCConv(cconv);
    setLoweredCallAttributes(newOp, attributes);
  } else {
    auto newOp = rewriter.replaceOpWithNewOp<mlir::LLVM::CallOp>(
        op, llvmFnTy, calleeAttr, callOperands);
    newOp.setCConv(cconv);
    setLoweredCallAttributes(newOp, attributes);
    if (memoryEffects)
      newOp.setMemoryEffectsAttr(memoryEffects);
    newOp.setNoUnwind(noUnwind);
    newOp.setWillReturn(willReturn);
    newOp.setNoreturn(noReturn);
    newOp.setTailCallKind(convertTailCallKind(tailCallKind));

    if (inlineKind) {
      newOp.setNoInline(*inlineKind == cir::InlineKind::NoInline);
      newOp.setInlineHint(*inlineKind == cir::InlineKind::InlineHint);
      newOp.setAlwaysInline(*inlineKind == cir::InlineKind::AlwaysInline);
    }
  }

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMCallOpLowering::matchAndRewrite(
    cir::CallOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return rewriteCallOrInvoke(op.getOperation(), adaptor.getOperands(), rewriter,
                             getTypeConverter(), dataLayout, symbolTables,
                             op.getCalleeAttr());
}

mlir::LogicalResult CIRToLLVMTryCallOpLowering::matchAndRewrite(
    cir::TryCallOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return rewriteCallOrInvoke(op.getOperation(), adaptor.getOperands(), rewriter,
                             getTypeConverter(), dataLayout, symbolTables,
                             op.getCalleeAttr(), op.getNormalDest(),
                             op.getUnwindDest());
}

mlir::LogicalResult CIRToLLVMReturnAddrOpLowering::matchAndRewrite(
    cir::ReturnAddrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type llvmPtrTy = getTypeConverter()->convertType(op.getType());
  replaceOpWithCallLLVMIntrinsicOp(rewriter, op, "llvm.returnaddress",
                                   llvmPtrTy, adaptor.getOperands());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMFrameAddrOpLowering::matchAndRewrite(
    cir::FrameAddrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type llvmPtrTy = getTypeConverter()->convertType(op.getType());
  if (!llvmPtrTy)
    return emitTypeConversionError(op, op.getType());
  replaceOpWithCallLLVMIntrinsicOp(rewriter, op, "llvm.frameaddress", llvmPtrTy,
                                   adaptor.getOperands());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMClearCacheOpLowering::matchAndRewrite(
    cir::ClearCacheOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value begin = adaptor.getBegin();
  mlir::Value end = adaptor.getEnd();
  auto intrinNameAttr =
      mlir::StringAttr::get(op.getContext(), "llvm.clear_cache");
  rewriter.replaceOpWithNewOp<mlir::LLVM::CallIntrinsicOp>(
      op, mlir::Type{}, intrinNameAttr, mlir::ValueRange{begin, end});

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAddrOfReturnAddrOpLowering::matchAndRewrite(
    cir::AddrOfReturnAddrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type llvmPtrTy = getTypeConverter()->convertType(op.getType());
  if (!llvmPtrTy)
    return emitTypeConversionError(op, op.getType());
  replaceOpWithCallLLVMIntrinsicOp(rewriter, op, "llvm.addressofreturnaddress",
                                   llvmPtrTy, adaptor.getOperands());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAMDGPUFeaturePredicateOpLowering::matchAndRewrite(
    cir::AMDGPUFeaturePredicateOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Location loc = op.getLoc();
  mlir::MLIRContext *ctx = rewriter.getContext();
  mlir::Value specId =
      mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(), -1);
  mlir::Value defaultValue =
      mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI1Type(), 0);
  auto predicate = mlir::LLVM::MDNodeAttr::get(
      ctx, mlir::LLVM::MDStringAttr::get(ctx, op.getPredicateAttr()));
  mlir::Value md =
      mlir::LLVM::MetadataAsValueOp::create(rewriter, loc, predicate);
  replaceOpWithCallLLVMIntrinsicOp(
      rewriter, op, "llvm.spv.named.boolean.spec.constant",
      getTypeConverter()->convertType(op.getType()),
      mlir::ValueRange{specId, defaultValue, md});
  return mlir::success();
}

/// Lowers CIR TBAA attributes to the LLVM dialect, caching the lowered type
/// descriptors for the whole module.
struct LLVMTBAALowering {
  explicit LLVMTBAALowering(mlir::ModuleOp module) {
    mlir::MLIRContext *ctx = module.getContext();
    auto lang = module->getAttrOfType<cir::SourceLanguageAttr>(
        cir::CIRDialect::getSourceLanguageAttrName());
    bool isCXX = lang && (lang.isCXX() || lang.isOpenCLCXX());
    auto root = mlir::LLVM::TBAARootAttr::get(
        ctx, mlir::StringAttr::get(ctx, isCXX ? "Simple C++ TBAA"
                                              : "Simple C/C++ TBAA"));
    cache[cir::TBAAOmnipotentCharAttr::get(ctx)] =
        createScalarTypeNode("omnipotent char", root);
    cache[cir::TBAAVTablePointerAttr::get(ctx)] =
        createScalarTypeNode("vtable pointer", root);
  }

  /// Returns the LLVM access tags for \p tag, or null if there is no tag.
  mlir::ArrayAttr lowerTag(cir::TBAATagAttr tag) {
    if (!tag)
      return {};
    return mlir::ArrayAttr::get(tag.getContext(), lowerTagAttr(tag));
  }

  /// Returns the LLVM tbaa.struct fields for \p fields, or null if there are
  /// none.
  mlir::ArrayAttr lowerStructFields(mlir::ArrayAttr fields) {
    if (!fields)
      return {};
    llvm::SmallVector<mlir::Attribute> lowered;
    for (auto field : fields.getAsRange<cir::TBAAStructFieldAttr>())
      lowered.push_back(mlir::LLVM::TBAAStructFieldAttr::get(
          field.getContext(), field.getOffset(), field.getSize(),
          lowerTagAttr(field.getTag())));
    return mlir::ArrayAttr::get(fields.getContext(), lowered);
  }

  /// Returns the LLVM access tag for \p tag.
  mlir::LLVM::TBAATagAttr lowerTagAttr(cir::TBAATagAttr tag) {
    return mlir::LLVM::TBAATagAttr::get(lowerTypeDescriptor(tag.getBase()),
                                        lowerTypeDescriptor(tag.getAccess()),
                                        tag.getOffset());
  }

private:
  mlir::LLVM::TBAATypeDescriptorAttr
  createScalarTypeNode(llvm::StringRef name, mlir::LLVM::TBAANodeAttr parent) {
    return mlir::LLVM::TBAATypeDescriptorAttr::get(
        parent.getContext(), name,
        mlir::LLVM::TBAAMemberAttr::get(parent, /*offset=*/0));
  }

  mlir::LLVM::TBAATypeDescriptorAttr
  lowerTypeDescriptor(cir::TBAATypeDescriptorAttr typeDesc) {
    if (mlir::LLVM::TBAATypeDescriptorAttr cached = cache.lookup(typeDesc))
      return cached;

    mlir::LLVM::TBAATypeDescriptorAttr lowered =
        llvm::TypeSwitch<cir::TBAATypeDescriptorAttr,
                         mlir::LLVM::TBAATypeDescriptorAttr>(typeDesc)
            .Case([&](cir::TBAAScalarAttr scalar) {
              cir::TBAATypeDescriptorAttr parent = scalar.getParent();
              if (!parent)
                parent = cir::TBAAOmnipotentCharAttr::get(scalar.getContext());
              return createScalarTypeNode(scalar.getId(),
                                          lowerTypeDescriptor(parent));
            })
            .Case([&](cir::TBAAStructAttr record) {
              llvm::SmallVector<mlir::LLVM::TBAAMemberAttr> members;
              for (cir::TBAAMemberAttr member : record.getMembers())
                members.push_back(mlir::LLVM::TBAAMemberAttr::get(
                    lowerTypeDescriptor(member.getTypeDesc()),
                    member.getOffset()));
              return mlir::LLVM::TBAATypeDescriptorAttr::get(
                  record.getContext(), record.getId(), members);
            });
    return cache[typeDesc] = lowered;
  }

  llvm::DenseMap<cir::TBAATypeDescriptorAttr,
                 mlir::LLVM::TBAATypeDescriptorAttr>
      cache;
};

mlir::LogicalResult CIRToLLVMCopyOpLowering::matchAndRewrite(
    cir::CopyOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Opaque pointer conversion does not validate the pointee's memory layout.
  mlir::Type pointeeType = op.getType().getPointee();
  if (!convertTypeForMemory(*getTypeConverter(), dataLayout, pointeeType))
    return emitTypeConversionError(op, pointeeType);

  cir::CIRDataLayout cirDataLayout(op->getParentOfType<mlir::ModuleOp>());
  const mlir::Value length = mlir::LLVM::ConstantOp::create(
      rewriter, op.getLoc(), rewriter.getI64Type(),
      op.getCopySizeInBytes(cirDataLayout.layout));
  assert(!cir::MissingFeatures::aggValueSlotVolatile());

  uint64_t dstTypeAlign = cirDataLayout.getTypeLanguageAlignment(
      op.getDst().getType().getPointee());
  uint64_t srcTypeAlign = cirDataLayout.getTypeLanguageAlignment(
      op.getSrc().getType().getPointee());

  mlir::NamedAttribute dstAlignAttr = rewriter.getNamedAttr(
      mlir::LLVM::LLVMDialect::getAlignAttrName(),
      rewriter.getI64IntegerAttr(op.getDstAlignment().value_or(dstTypeAlign)));
  mlir::NamedAttribute srcAlignAttr = rewriter.getNamedAttr(
      mlir::LLVM::LLVMDialect::getAlignAttrName(),
      rewriter.getI64IntegerAttr(op.getSrcAlignment().value_or(srcTypeAlign)));
  mlir::ArrayAttr argAttrs = rewriter.getArrayAttr({
      /*dst_attrs=*/rewriter.getDictionaryAttr({dstAlignAttr}),
      /*src_attrs=*/rewriter.getDictionaryAttr({srcAlignAttr}),
  });

  rewriter.replaceOpWithNewOp<mlir::LLVM::MemcpyOp>(
      op, adaptor.getDst(), adaptor.getSrc(), length, op.getIsVolatile(),
      tbaaLowering.lowerStructFields(op.getTbaaStructAttr()),
      /*access_groups=*/nullptr,
      /*alias_scopes=*/nullptr, /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr,
      /*arg_attrs=*/argAttrs, /*res_attrs=*/nullptr);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMLoadOpLowering::matchAndRewrite(
    cir::LoadOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type llvmTy =
      convertTypeForLoadStore(*getTypeConverter(), dataLayout, op.getType());
  if (!llvmTy)
    return emitTypeConversionError(op, op.getType());
  mlir::LLVM::AtomicOrdering ordering = getLLVMMemOrder(op.getMemOrder());
  std::optional<size_t> opAlign = op.getAlignment();
  unsigned alignment = (unsigned)opAlign.value_or(
      getMemoryFallbackAlignment(op, op.getType(), llvmTy, dataLayout));

  assert(!cir::MissingFeatures::lowerModeOptLevel());

  std::optional<llvm::StringRef> llvmSyncScope = getLLVMSyncScope(
      op.getSyncScope(), op->getParentOfType<mlir::ModuleOp>());

  mlir::LLVM::LoadOp newLoad = mlir::LLVM::LoadOp::create(
      rewriter, op->getLoc(), llvmTy, adaptor.getAddr(), alignment,
      op.getIsVolatile(), /*isNonTemporal=*/op.getIsNontemporal(),
      /*isInvariant=*/op.getInvariant(), /*isInvariantGroup=*/false,
      /*isNoundef=*/false, ordering, llvmSyncScope.value_or(std::string()));
  if (mlir::Attribute domain = op->getAttr("cir.riscv_nontemporal_domain"))
    newLoad->setAttr("cir.riscv_nontemporal_domain", domain);
  if (mlir::ArrayAttr tbaa = tbaaLowering.lowerTag(op.getTbaaAttr()))
    newLoad.setTBAATags(tbaa);

  // Convert adapted result to its original type if needed.
  mlir::Value result = emitFromMemory(rewriter, *getTypeConverter(), dataLayout,
                                      op, newLoad.getResult());
  rewriter.replaceOp(op, result);
  return mlir::LogicalResult::success();
}

mlir::LogicalResult
cir::direct::CIRToLLVMVecMaskedLoadOpLowering::matchAndRewrite(
    cir::VecMaskedLoadOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type llvmResTy =
      convertTypeForLoadStore(*getTypeConverter(), dataLayout, op.getType());
  if (!llvmResTy)
    return op.emitError()
           << "NYI: lowering masked load of a type with no memory "
              "representation";

  std::optional<size_t> opAlign = op.getAlignment();
  unsigned alignment =
      (unsigned)opAlign.value_or(dataLayout.getTypeABIAlignment(llvmResTy));

  auto newLoad = mlir::LLVM::MaskedLoadOp::create(
      rewriter, op.getLoc(), llvmResTy, adaptor.getAddr(), adaptor.getMask(),
      adaptor.getPassThru(), alignment);

  rewriter.replaceOp(op, newLoad.getResult());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMStoreOpLowering::matchAndRewrite(
    cir::StoreOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::LLVM::AtomicOrdering memorder = getLLVMMemOrder(op.getMemOrder());
  mlir::Type valueType = op.getValue().getType();
  const mlir::Type llvmTy =
      convertTypeForLoadStore(*getTypeConverter(), dataLayout, valueType);
  if (!llvmTy)
    return op.emitError()
           << "NYI: lowering store of a type with no memory representation";
  std::optional<size_t> opAlign = op.getAlignment();
  unsigned alignment = (unsigned)opAlign.value_or(
      getMemoryFallbackAlignment(op, valueType, llvmTy, dataLayout));

  assert(!cir::MissingFeatures::lowerModeOptLevel());

  // Convert adapted value to its memory type if needed.
  mlir::Value value = emitToMemory(rewriter, dataLayout,
                                   op.getValue().getType(), adaptor.getValue());

  std::optional<llvm::StringRef> llvmSyncScope = getLLVMSyncScope(
      op.getSyncScope(), op->getParentOfType<mlir::ModuleOp>());

  mlir::LLVM::StoreOp storeOp = mlir::LLVM::StoreOp::create(
      rewriter, op->getLoc(), value, adaptor.getAddr(), alignment,
      op.getIsVolatile(),
      /*isNonTemporal=*/op.getIsNontemporal(), /*isInvariantGroup=*/false,
      memorder, llvmSyncScope.value_or(std::string()));
  if (mlir::Attribute domain = op->getAttr("cir.riscv_nontemporal_domain"))
    storeOp->setAttr("cir.riscv_nontemporal_domain", domain);
  if (mlir::ArrayAttr tbaa = tbaaLowering.lowerTag(op.getTbaaAttr()))
    storeOp.setTBAATags(tbaa);
  rewriter.replaceOp(op, storeOp);
  return mlir::LogicalResult::success();
}

static mlir::Type getConstArrayBaseElementType(mlir::Type ty) {
  while (auto arrTy = mlir::dyn_cast<cir::ArrayType>(ty))
    ty = arrTy.getElementType();
  return ty;
}

static bool isBulkLowerableConstArrayBaseElement(mlir::Type baseElemTy) {
  return mlir::isa<cir::PointerType, cir::IntType, cir::BoolType,
                   cir::FPTypeInterface, cir::RecordType>(baseElemTy);
}

mlir::LogicalResult CIRToLLVMConstantOpLowering::matchAndRewrite(
    cir::ConstantOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Attribute attr = op.getValue();
  mlir::Type llvmType = getTypeConverter()->convertType(op.getType());
  if (!llvmType)
    return emitTypeConversionError(op, op.getType());
  mlir::ModuleOp moduleOp = op->getParentOfType<mlir::ModuleOp>();

  if (mlir::isa<cir::PoisonAttr>(attr)) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::PoisonOp>(
        op, getTypeConverter()->convertType(op.getType()));
    return mlir::success();
  }

  if (mlir::isa<cir::UndefAttr>(attr)) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::UndefOp>(
        op, getTypeConverter()->convertType(op.getType()));
    return mlir::success();
  }

  if (mlir::isa<mlir::IntegerType>(op.getType())) {
    // Verified cir.const operations cannot actually be of these types, but the
    // lowering pass may generate temporary cir.const operations with these
    // types. This is OK since MLIR allows unverified operations to be alive
    // during a pass as long as they don't live past the end of the pass.
    attr = op.getValue();
  } else if (mlir::isa<cir::IntType>(op.getType()) &&
             mlir::isa<cir::GlobalViewAttr, cir::BlockAddrDiffAttr>(attr)) {
    // Lower GlobalViewAttr to llvm.mlir.addressof + llvm.mlir.ptrtoint and
    // BlockAddrDiffAttr to the difference of two llvm.blockaddress.
    auto newOp = lowerCirAttrAsValue(op->getLoc(), moduleOp, op, attr, rewriter,
                                     symbolTables, getTypeConverter(),
                                     preConversionTypes, &blockInfoAddr);
    rewriter.replaceOp(op, newOp);
    return mlir::success();
  } else if (mlir::TypedAttr scalar = lowerScalarConstAttr(attr, llvmType)) {
    attr = scalar;
  } else if (cir::isAnyOpaqueFloatingPointType(op.getType())) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(
        op, typeConverter->convertType(op.getType()));
    return mlir::success();
  } else if (mlir::isa<cir::SveTupleType>(op.getType())) {
    if (!mlir::isa<cir::ZeroAttr>(attr))
      return op.emitError()
             << "unsupported constant for SVE tuple type " << op.getType();
    rewriter.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(op, llvmType);
    return mlir::success();
  } else if (mlir::isa<cir::PointerType>(op.getType())) {
    // Optimize with dedicated LLVM op for null pointers.
    if (mlir::isa<cir::ConstPtrAttr>(op.getValue())) {
      if (mlir::cast<cir::ConstPtrAttr>(op.getValue()).isNullValue()) {
        rewriter.replaceOpWithNewOp<mlir::LLVM::ZeroOp>(
            op, typeConverter->convertType(op.getType()));
        return mlir::success();
      }
    }
    // Lower GlobalViewAttr and GlobalOffsetAttr to llvm.mlir.addressof,
    // non-null ConstPtrAttr to llvm.inttoptr and BlockAddrInfoAttr to
    // llvm.blockaddress.
    if (mlir::isa<cir::GlobalViewAttr, cir::GlobalOffsetAttr, cir::ConstPtrAttr,
                  cir::BlockAddrInfoAttr>(op.getValue())) {
      auto newOp = lowerCirAttrAsValue(
          op->getLoc(), moduleOp, op, op.getValue(), rewriter, symbolTables,
          getTypeConverter(), preConversionTypes, &blockInfoAddr);
      if (!newOp)
        return mlir::failure();
      rewriter.replaceOp(op, newOp);
      return mlir::success();
    }
    attr = op.getValue();
  } else if (const auto arrTy = mlir::dyn_cast<cir::ArrayType>(op.getType())) {
    // Unlike a global initializer, the constant must keep its type.
    mlir::Attribute value = spellOutSplitTrailingZeros(op.getValue());
    const auto constArr = mlir::dyn_cast<cir::ConstArrayAttr>(value);
    if (!constArr && !isa<cir::ZeroAttr>(value))
      return op.emitError() << "array does not have a constant initializer";

    std::optional<mlir::Attribute> denseAttr;
    if (constArr &&
        (denseAttr = lowerConstArrayAttr(constArr, symbolTables, typeConverter,
                                         preConversionTypes, moduleOp, op))) {
      attr = denseAttr.value();
    } else {
      const mlir::Value initVal =
          lowerCirAttrAsValue(op->getLoc(), moduleOp, op, value, rewriter,
                              symbolTables, typeConverter, preConversionTypes);
      if (!initVal)
        return mlir::failure();
      rewriter.replaceOp(op, initVal);
      return mlir::success();
    }
  } else if (const auto recordAttr =
                 mlir::dyn_cast<cir::ConstRecordAttr>(op.getValue())) {
    auto initVal = lowerCirAttrAsValue(
        op->getLoc(), moduleOp, op, spellOutSplitTrailingZeros(recordAttr),
        rewriter, symbolTables, typeConverter, preConversionTypes);
    if (!initVal)
      return mlir::failure();
    rewriter.replaceOp(op, initVal);
    return mlir::success();
  } else if (const auto vecTy = mlir::dyn_cast<cir::VectorType>(op.getType())) {
    mlir::Value initVal = lowerCirAttrAsValue(
        op->getLoc(), moduleOp, op, op.getValue(), rewriter, symbolTables,
        getTypeConverter(), preConversionTypes);
    if (!initVal)
      return mlir::failure();
    rewriter.replaceOp(op, initVal);
    return mlir::success();
  } else if (mlir::isa<cir::RecordType>(op.getType())) {
    if (mlir::isa<cir::ZeroAttr>(attr)) {
      mlir::Value initVal =
          lowerCirAttrAsValue(op->getLoc(), moduleOp, op, attr, rewriter,
                              symbolTables, typeConverter, preConversionTypes);
      if (!initVal)
        return mlir::failure();
      rewriter.replaceOp(op, initVal);
      return mlir::success();
    }
    return op.emitError() << "unsupported lowering for record constant type "
                          << op.getType();
  } else if (auto complexTy = mlir::dyn_cast<cir::ComplexType>(op.getType())) {
    if (mlir::isa<cir::ZeroAttr>(op.getValue())) {
      mlir::TypedAttr zeroAttr = rewriter.getZeroAttr(
          typeConverter->convertType(complexTy.getElementType()));
      attr = rewriter.getArrayAttr({zeroAttr, zeroAttr});
    } else {
      mlir::Value initVal = lowerCirAttrAsValue(
          op->getLoc(), moduleOp, op, op.getValue(), rewriter, symbolTables,
          typeConverter, preConversionTypes);
      if (!initVal)
        return mlir::failure();
      rewriter.replaceOp(op, initVal);
      return mlir::success();
    }
  } else {
    return op.emitError() << "unsupported constant type " << op.getType();
  }

  rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(
      op, getTypeConverter()->convertType(op.getType()), attr);

  return mlir::success();
}

static uint64_t getTypeAllocSize(mlir::Type type, mlir::Operation &op) {
  mlir::DataLayout layout(op.getParentOfType<mlir::ModuleOp>());
  // For LLVM purposes we treat void as u8.
  if (isa<cir::VoidType>(type))
    type = cir::IntType::get(type.getContext(), 8, /*isSigned=*/false);
  return layout.getTypeAllocSize(type);
}

mlir::LogicalResult CIRToLLVMPrefetchOpLowering::matchAndRewrite(
    cir::PrefetchOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<mlir::LLVM::Prefetch>(
      op, adaptor.getAddr(), adaptor.getIsWrite(), adaptor.getLocality(),
      /*DataCache=*/1);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMPtrDiffOpLowering::matchAndRewrite(
    cir::PtrDiffOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type pointeeType = op.getLhs().getType().getPointee();
  if (!convertTypeForMemory(*getTypeConverter(), dataLayout, pointeeType))
    return emitTypeConversionError(op, pointeeType);

  auto dstTy = mlir::cast<cir::IntType>(op.getType());
  mlir::Type llvmDstTy = getTypeConverter()->convertType(dstTy);

  auto lhs = mlir::LLVM::PtrToIntOp::create(rewriter, op.getLoc(), llvmDstTy,
                                            adaptor.getLhs());
  auto rhs = mlir::LLVM::PtrToIntOp::create(rewriter, op.getLoc(), llvmDstTy,
                                            adaptor.getRhs());

  auto diff =
      mlir::LLVM::SubOp::create(rewriter, op.getLoc(), llvmDstTy, lhs, rhs);

  assert(!cir::MissingFeatures::llvmLoweringPtrDiffConsidersPointee());
  uint64_t typeSize = getTypeAllocSize(pointeeType, *op);

  // Avoid silly division by 1.
  mlir::Value resultVal = diff.getResult();
  if (typeSize != 1) {
    auto typeSizeVal = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                      llvmDstTy, typeSize);

    if (dstTy.isUnsigned()) {
      auto uDiv =
          mlir::LLVM::UDivOp::create(rewriter, op.getLoc(), diff, typeSizeVal);
      uDiv.setIsExact(true);
      resultVal = uDiv.getResult();
    } else {
      auto sDiv =
          mlir::LLVM::SDivOp::create(rewriter, op.getLoc(), diff, typeSizeVal);
      sDiv.setIsExact(true);
      resultVal = sDiv.getResult();
    }
  }
  rewriter.replaceOp(op, resultVal);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMExpectOpLowering::matchAndRewrite(
    cir::ExpectOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // TODO(cir): do not generate LLVM intrinsics under -O0
  assert(!cir::MissingFeatures::optInfoAttr());

  std::optional<llvm::APFloat> prob = op.getProb();
  if (prob)
    rewriter.replaceOpWithNewOp<mlir::LLVM::ExpectWithProbabilityOp>(
        op, adaptor.getVal(), adaptor.getExpected(), prob.value());
  else
    rewriter.replaceOpWithNewOp<mlir::LLVM::ExpectOp>(op, adaptor.getVal(),
                                                      adaptor.getExpected());
  return mlir::success();
}

/// Return true for discardable CIR markers handled explicitly below.
static bool isHandledDiscardableFuncAttr(mlir::NamedAttribute attr) {
  return attr.getName() == CIRDialect::getNoReturnAttrName() ||
         attr.getName() == CIRDialect::getNoUnwindAttrName() ||
         attr.getName() == CIRDialect::getWillReturnAttrName() ||
         attr.getName() == CIRDialect::getStrictFPAttrName() ||
         attr.getName() == CIRDialect::getNoRecurseAttrName() ||
         attr.getName() == CIRDialect::getMustProgressAttrName() ||
         attr.getName() == CIRDialect::getLikelyModuleLocalAttrName() ||
         attr.getName() == CIRDialect::getNoBuiltinAttrName() ||
         attr.getName() == CIRDialect::getOptNoneAttrName() ||
         attr.getName() == CIRDialect::getNakedAttrName() ||
         isAArch64SMEAttr(attr) ||
         attr.getName() == CIRDialect::getSYCLModuleIdAttrName() ||
         attr.getName() == CIRDialect::getDontCallErrorAttrName() ||
         attr.getName() == CIRDialect::getDontCallWarnAttrName() ||
         attr.getName() == CIRDialect::getRuntimeFuncAttrName();
}

/// Lower `cir.func` attributes for an `LLVMFuncOp` or `LLVM::AliasOp`.
/// Drop attributes populated by the destination op builder. If
/// `includeFunctionOnlyAttrs` is false, also omit attributes that are only
/// valid on functions.  Fails when an argument attribute's pointee type has
/// no memory representation.
mlir::LogicalResult CIRToLLVMFuncOpLowering::lowerFuncAttributes(
    cir::FuncOp func, bool includeFunctionOnlyAttrs,
    SmallVectorImpl<mlir::NamedAttribute> &result) const {
  FunctionMetadataLowering metadataLowering(func.getContext());
  for (mlir::NamedAttribute attr : func->getDiscardableAttrs()) {
    if (isHandledDiscardableFuncAttr(attr))
      continue;
    if (metadataLowering.lower(attr, includeFunctionOnlyAttrs))
      continue;
    assert(!cir::MissingFeatures::opFuncExtraAttrs());
    result.push_back(attr);
  }

  if (mlir::StringAttr visibility = func.getSymVisibilityAttr())
    result.emplace_back(func.getSymVisibilityAttrName(), visibility);

  if (includeFunctionOnlyAttrs) {
    if (mlir::ArrayAttr argAttrs = func.getArgAttrsAttr()) {
      std::optional<mlir::ArrayAttr> lowered = convertTypedArgAttrs(
          argAttrs, *getTypeConverter(), dataLayout, getContext());
      if (!lowered)
        return func.emitError() << "NYI: lowering a byval/sret/byref "
                                   "argument whose pointee type has no "
                                   "memory representation";
      result.emplace_back(func.getArgAttrsAttrName(), *lowered);
    }
    if (mlir::ArrayAttr resAttrs = func.getResAttrsAttr())
      result.emplace_back(func.getResAttrsAttrName(), resAttrs);
  }

  if (includeFunctionOnlyAttrs)
    metadataLowering.appendAttrs(result);

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMFuncOpLowering::matchAndRewriteAlias(
    cir::FuncOp op, llvm::StringRef aliasee, mlir::Type ty, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  SmallVector<mlir::NamedAttribute, 4> attributes;
  if (mlir::failed(lowerFuncAttributes(op, /*includeFunctionOnlyAttrs=*/false,
                                       attributes)))
    return mlir::failure();

  mlir::Location loc = op.getLoc();
  // Create the alias before replacing: without pattern rollback the
  // replace erases the root op immediately. The driver does not
  // invalidate the cached symbol table either, so build it before the
  // replacement exists and maintain it explicitly below.
  mlir::Operation *symTabOp = mlir::SymbolTable::getNearestSymbolTable(op);
  symbolTables.getSymbolTable(symTabOp);
  auto aliasOp = mlir::LLVM::AliasOp::create(
      rewriter, loc, ty, convertLinkage(op.getLinkage()), op.getName(),
      op.getDsoLocal(), mlir::LLVM::ThreadLocalMode::NotThreadLocal,
      attributes);
  aliasOp.setVisibility_(
      lowerCIRVisibilityToLLVMVisibility(op.getGlobalVisibility()));
  if (op.getUnnamedAddr())
    aliasOp.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
  {
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.createBlock(&aliasOp.getInitializerRegion());
    cir::CIRDataLayout cirDataLayout(
        aliasOp->getParentOfType<mlir::ModuleOp>());
    mlir::Type ptrTy = mlir::LLVM::LLVMPointerType::get(
        ty.getContext(), cirDataLayout.getProgramAddressSpace());
    auto addrOp =
        mlir::LLVM::AddressOfOp::create(rewriter, loc, ptrTy, aliasee);
    mlir::LLVM::ReturnOp::create(rewriter, loc, addrOp);
  }
  symbolTables.getSymbolTable(symTabOp).remove(op);
  rewriter.replaceOp(op, aliasOp);
  symbolTables.getSymbolTable(symTabOp).insert(aliasOp);

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMFuncOpLowering::matchAndRewrite(
    cir::FuncOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  cir::FuncType fnType = op.getFunctionType();
  bool isDsoLocal = op.getDsoLocal();
  mlir::TypeConverter::SignatureConversion signatureConversion(
      fnType.getNumInputs());

  for (const auto &argType : llvm::enumerate(fnType.getInputs())) {
    mlir::Type convertedType = typeConverter->convertType(argType.value());
    if (!convertedType)
      return emitTypeConversionError(op, argType.value());
    signatureConversion.addInputs(argType.index(), convertedType);
  }

  mlir::Type resultType =
      getTypeConverter()->convertType(fnType.getReturnType());
  if (!resultType)
    return emitTypeConversionError(op, fnType.getReturnType());

  // Create the LLVM function operation.
  mlir::Type llvmFnTy = mlir::LLVM::LLVMFunctionType::get(
      resultType, signatureConversion.getConvertedTypes(),
      /*isVarArg=*/fnType.isVarArg());

  // If this is an alias, it needs to be lowered to llvm::AliasOp.
  if (std::optional<llvm::StringRef> aliasee = op.getAliasee())
    return matchAndRewriteAlias(op, *aliasee, llvmFnTy, adaptor, rewriter);

  // LLVMFuncOp expects a single FileLine Location instead of a fused
  // location.
  mlir::Location loc = op.getLoc();
  if (mlir::FusedLoc fusedLoc = mlir::dyn_cast<mlir::FusedLoc>(loc))
    loc = fusedLoc.getLocations()[0];
  assert((mlir::isa<mlir::FileLineColLoc>(loc) ||
          mlir::isa<mlir::UnknownLoc>(loc)) &&
         "expected single location or unknown location here");

  mlir::LLVM::Linkage linkage = convertLinkage(op.getLinkage());
  mlir::LLVM::CConv cconv = convertCallingConv(op.getCallingConv());
  SmallVector<mlir::NamedAttribute, 4> attributes;
  if (mlir::failed(lowerFuncAttributes(op, /*includeFunctionOnlyAttrs=*/true,
                                       attributes)))
    return mlir::failure();

  // Convert the body types here: this mutates the op, so it runs after the
  // last fallible read above and before any op creation below. A failure
  // leaves the body unmoved for the driver to report.
  if (failed(rewriter.convertRegionTypes(&op.getBody(), *typeConverter,
                                         &signatureConversion)))
    return mlir::failure();

  mlir::SymbolRefAttr comdatAttr = getComdatAttr(op, rewriter);

  // The driver does not invalidate the cached symbol table, so build it
  // before the replacement exists and maintain it explicitly below.
  mlir::Operation *symTabOp = mlir::SymbolTable::getNearestSymbolTable(op);
  symbolTables.getSymbolTable(symTabOp);
  mlir::LLVM::LLVMFuncOp fn = mlir::LLVM::LLVMFuncOp::create(
      rewriter, loc, op.getName(), llvmFnTy, linkage, isDsoLocal, cconv,
      comdatAttr, attributes);

  assert(!cir::MissingFeatures::opFuncMultipleReturnVals());

  if (op.getUnnamedAddr())
    fn.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);

  if (mlir::StringAttr partition = op.getPartitionAttr())
    fn.setPartitionAttr(partition);

  if (cir::MemoryEffectsAttr effects = op.getMemoryEffectsAttr())
    fn.setMemoryEffectsAttr(convertMemoryEffects(fn.getContext(), effects));

  // As for calls, either cannot-unwind fact maps to LLVM's nounwind.
  if (cir::hasUnitAttr(op, cir::UnitAttrKind::NoUnwind) ||
      cir::hasUnitAttr(op, cir::UnitAttrKind::NoThrow))
    fn.setNoUnwind(true);
  if (cir::hasUnitAttr(op, cir::UnitAttrKind::WillReturn))
    fn.setWillReturn(true);

  if (cir::hasUnitAttr(op, cir::UnitAttrKind::NoReturn))
    fn.setNoreturn(true);

  if (cir::hasUnitAttr(op, cir::UnitAttrKind::OptNone))
    fn.setOptimizeNone(true);

  if (std::optional<cir::UnwindTableKind> uwtableKind = op.getUwtable())
    fn.setUwtableKindAttr(mlir::LLVM::UWTableKindAttr::get(
        fn.getContext(), convertUWTableKind(*uwtableKind)));

  if (std::optional<cir::FramePointerKind> framePointerKind =
          op.getFramePointer())
    fn.setFramePointerAttr(mlir::LLVM::FramePointerKindAttr::get(
        fn.getContext(), convertFramePointerKind(*framePointerKind)));

  if (cir::VScaleRangeAttr vscaleRange = op.getVscaleRangeAttr())
    fn.setVscaleRangeAttr(mlir::LLVM::VScaleRangeAttr::get(
        fn.getContext(), rewriter.getI32IntegerAttr(vscaleRange.getMin()),
        rewriter.getI32IntegerAttr(vscaleRange.getMax())));

  // Function attributes with no dedicated field on the LLVM dialect's
  // LLVMFuncOp are routed through the `passthrough` array. The MLIR LLVM IR
  // translator forwards `passthrough` entries to LLVM IR as function
  // attributes.
  SmallVector<mlir::Attribute> passthrough;
  auto addPassthroughFlag = [&](cir::UnitAttrKind kind) {
    if (cir::hasUnitAttr(op, kind))
      passthrough.push_back(
          rewriter.getStringAttr(CIRDialect::getAttrName(kind)));
  };
  for (cir::UnitAttrKind kind :
       {cir::UnitAttrKind::StrictFP, cir::UnitAttrKind::NoRecurse,
        cir::UnitAttrKind::MustProgress, cir::UnitAttrKind::LikelyModuleLocal,
        cir::UnitAttrKind::NoBuiltin, cir::UnitAttrKind::Naked})
    addPassthroughFlag(kind);
  for (cir::UnitAttrKind kind : getAArch64SMEAttrKinds())
    addPassthroughFlag(kind);

  if (auto moduleId = op->getAttrOfType<mlir::StringAttr>(
          CIRDialect::getSYCLModuleIdAttrName()))
    passthrough.push_back(rewriter.getArrayAttr(
        {rewriter.getStringAttr(CIRDialect::getSYCLModuleIdAttrName()),
         moduleId}));

  for (llvm::StringRef dontCallAttr : {CIRDialect::getDontCallErrorAttrName(),
                                       CIRDialect::getDontCallWarnAttrName()})
    if (auto diagnostic = op->getAttrOfType<mlir::StringAttr>(dontCallAttr))
      passthrough.push_back(rewriter.getArrayAttr(
          {rewriter.getStringAttr(dontCallAttr), diagnostic}));

  // Every function but a runtime function gets the TU-wide default function
  // attributes.
  if (!cir::hasUnitAttr(op, cir::UnitAttrKind::RuntimeFunc)) {
    if (auto langOpts = op->getParentOfType<mlir::ModuleOp>()
                            ->getAttrOfType<cir::LoweringOptionsAttr>(
                                CIRDialect::getLoweringOptionsAttrName())) {
      // A strictfp function may use a pragma to observe FP exceptions locally,
      // so the TU-wide default does not apply to it.
      if (langOpts.getNoTrappingMath() &&
          !cir::hasUnitAttr(op, cir::UnitAttrKind::StrictFP))
        passthrough.push_back(
            rewriter.getStrArrayAttr({"no-trapping-math", "true"}));
      passthrough.push_back(rewriter.getStrArrayAttr(
          {"stack-protector-buffer-size",
           llvm::utostr(langOpts.getSspBufferSize())}));
      if (uint32_t loopAlignment = langOpts.getLoopAlignment()) {
        passthrough.push_back(rewriter.getStrArrayAttr(
            {"align-loops", llvm::utostr(loopAlignment)}));
      }
    }
  }

  if (op.getCoroutineKind())
    passthrough.push_back(rewriter.getStringAttr("presplitcoroutine"));
  if (!passthrough.empty())
    fn.setPassthroughAttr(rewriter.getArrayAttr(passthrough));

  if (std::optional<cir::InlineKind> inlineKind = op.getInlineKind()) {
    fn.setNoInline(*inlineKind == cir::InlineKind::NoInline);
    fn.setInlineHint(*inlineKind == cir::InlineKind::InlineHint);
    fn.setAlwaysInline(*inlineKind == cir::InlineKind::AlwaysInline);
  }

  if (std::optional<llvm::StringRef> personality = op.getPersonality())
    fn.setPersonality(*personality);

  fn.setVisibility_(
      lowerCIRVisibilityToLLVMVisibility(op.getGlobalVisibility()));

  fn.setAlignment(op.getAlignment());
  assert(!MissingFeatures::opFuncPreferredAlignment());

  symbolTables.getSymbolTable(symTabOp).remove(op);
  rewriter.inlineRegionBefore(op.getBody(), fn.getBody(), fn.end());

  rewriter.eraseOp(op);
  symbolTables.getSymbolTable(symTabOp).insert(fn);

  return mlir::LogicalResult::success();
}

mlir::LogicalResult CIRToLLVMGetGlobalOpLowering::matchAndRewrite(
    cir::GetGlobalOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // FIXME(cir): Premature DCE to avoid lowering stuff we're not using.
  // CIRGen should mitigate this and not emit the get_global.
  if (op->getUses().empty()) {
    rewriter.eraseOp(op);
    return mlir::success();
  }

  mlir::Type type = getTypeConverter()->convertType(op.getType());
  if (!type)
    return emitTypeConversionError(op, op.getType());
  mlir::Operation *newop = mlir::LLVM::AddressOfOp::create(
      rewriter, op.getLoc(), type, op.getName());

  if (op.getTls()) {
    // Handle access to TLS via intrinsic.
    newop = mlir::LLVM::ThreadlocalAddressOp::create(rewriter, op.getLoc(),
                                                     type, newop->getResult(0));
  }

  rewriter.replaceOp(op, newop);
  return mlir::success();
}

llvm::SmallVector<mlir::NamedAttribute>
CIRToLLVMGlobalOpLowering::lowerGlobalAttributes(
    cir::GlobalOp op, mlir::ConversionPatternRewriter &rewriter) const {
  SmallVector<mlir::NamedAttribute> attributes;

  if (mlir::StringAttr sectionAttr = op.getSectionAttr())
    attributes.push_back(rewriter.getNamedAttr("section", sectionAttr));

  if (mlir::StringAttr partitionAttr = op.getPartitionAttr())
    attributes.push_back(rewriter.getNamedAttr("partition", partitionAttr));

  mlir::LLVM::VisibilityAttr visibility = mlir::LLVM::VisibilityAttr::get(
      getContext(),
      lowerCIRVisibilityToLLVMVisibility(op.getGlobalVisibility()));
  attributes.push_back(rewriter.getNamedAttr("visibility_", visibility));

  if (op.getUnnamedAddr())
    attributes.push_back(rewriter.getNamedAttr(
        "unnamed_addr", mlir::LLVM::UnnamedAddrAttr::get(
                            getContext(), mlir::LLVM::UnnamedAddr::Global)));

  if (op->getAttr(CUDAExternallyInitializedAttr::getMnemonic()))
    attributes.push_back(rewriter.getNamedAttr("externally_initialized",
                                               rewriter.getUnitAttr()));

  // Becomes !type metadata during LLVM IR translation.
  if (mlir::ArrayAttr typeMD = op.getTypeMetadataAttr())
    attributes.push_back(rewriter.getNamedAttr(
        cir::CIRDialect::getTypeMetadataAttrName(), typeMD));
  if (cir::VCallVisibilityAttr vcallVis = op.getVcallVisibilityAttr())
    attributes.push_back(rewriter.getNamedAttr(
        cir::CIRDialect::getVCallVisibilityAttrName(), vcallVis));

  if (cir::SanitizerMetadataAttr sanitizerMetadata =
          op.getSanitizerMetadataAttr())
    attributes.push_back(rewriter.getNamedAttr(
        CIRDialect::getSanitizerMetadataAttrName(), sanitizerMetadata));

  return attributes;
}

static mlir::LLVM::ThreadLocalMode
convertTlsModelAttrToLLVM(TLSModelAttr attr) {
  // assert that we can just static-cast these.
#define CHECK_ENUM(CIR, LLVM_VAL)                                              \
  static_assert(static_cast<unsigned>(TLSModel::CIR) ==                        \
                static_cast<unsigned>(mlir::LLVM::ThreadLocalMode::LLVM_VAL))
  CHECK_ENUM(GeneralDynamic, GeneralDynamic);
  CHECK_ENUM(LocalDynamic, LocalDynamic);
  CHECK_ENUM(InitialExec, InitialExec);
  CHECK_ENUM(LocalExec, LocalExec);
#undef CHECK_ENUM

  if (!attr)
    return mlir::LLVM::ThreadLocalMode::NotThreadLocal;

  return static_cast<mlir::LLVM::ThreadLocalMode>(attr.getValue());
}

/// Create the region-initialized LLVM global beside the CIR op and update
/// insertion point to the end of the initializer block. Returns the new op,
/// or null on failure. The caller owns the replacement: it runs the
/// initializer visit with the old op still in the table, then swaps the
/// table and erases the old op on success.
mlir::LLVM::GlobalOp
CIRToLLVMGlobalOpLowering::setupRegionInitializedLLVMGlobalOp(
    cir::GlobalOp op, mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type llvmType =
      convertTypeForMemory(*getTypeConverter(), dataLayout, op.getSymType());

  // Keep the global's type in sync with the value built by CIRAttrToValue: a
  // flexible array member initializer requires an oversized anonymous struct.
  mlir::Type failedType = op.getSymType();
  if (std::optional<mlir::Attribute> init = op.getInitialValue()) {
    if (!isRelativeVTable(op))
      llvmType = adjustGlobalTypeForInit(llvmType, *init, *getTypeConverter(),
                                         dataLayout, &failedType);
  }
  if (!llvmType) {
    emitTypeConversionError(op, failedType);
    return {};
  }

  // FIXME: These default values are placeholders until the the equivalent
  //        attributes are available on cir.global ops. This duplicates code
  //        in CIRToLLVMGlobalOpLowering::matchAndRewrite() but that will go
  //        away when the placeholders are no longer needed.
  const bool isConst = op.getConstant();
  unsigned addrSpace = 0;
  if (auto targetAS = mlir::dyn_cast_if_present<cir::TargetAddressSpaceAttr>(
          op.getAddrSpaceAttr()))
    addrSpace = targetAS.getValue();
  bool isDsoLocal = op.getDsoLocal();
  mlir::LLVM::ThreadLocalMode threadLocalMode =
      convertTlsModelAttrToLLVM(op.getTlsModelAttr());
  uint64_t alignment = op.getAlignment().value_or(0);
  mlir::LLVM::Linkage linkage = convertLinkage(op.getLinkage());
  std::string symbol = op.getSymName().str();

  SmallVector<mlir::NamedAttribute> attributes =
      lowerGlobalAttributes(op, rewriter);

  bool isHiddenVisibility = false;
  if (isRelativeVTable(op) && hasLocalVTableAlias(op)) {
    // The alias gets the name and linkage the vtable would have had. Unless
    // the comdat has to keep it visible, the vtable itself is local to the
    // linkage unit, and otherwise it is hidden.
    symbol += ".local";
    isDsoLocal = true;
    if (!op.getComdat())
      linkage = mlir::LLVM::Linkage::Internal;
    else
      isHiddenVisibility = true;
  }

  mlir::LLVM::GlobalOp newGlobalOp = mlir::LLVM::GlobalOp::create(
      rewriter, op.getLoc(), llvmType, isConst, linkage, symbol, nullptr,
      alignment, addrSpace, isDsoLocal, threadLocalMode, mlir::SymbolRefAttr{},
      attributes);
  if (isHiddenVisibility)
    newGlobalOp.setVisibility_(mlir::LLVM::Visibility::Hidden);
  rewriter.createBlock(&newGlobalOp.getRegion());
  rewriter.setInsertionPointToEnd(newGlobalOp.getInitializerBlock());
  return newGlobalOp;
}

static mlir::SymbolRefAttr
getComdatAttrHelper(mlir::ModuleOp modOp, mlir::OpBuilder &builder,
                    StringRef symName, mlir::LLVM::ComdatOp &comdatOp,
                    mlir::SymbolTableCollection &symbolTables);

/// The symbol that \p symbol is, once the aliases that it is are followed.
/// Classic codegen does the same to the entries of a vtable, so that the entry
/// of an alias is of what it is an alias of: a function, or the RTTI, and not
/// something else because the alias has been lowered by now. An alias is a
/// `cir.func` or `cir.global` that has not been lowered, or an
/// `llvm.mlir.alias` that has been.
static mlir::Operation *
resolveAliases(mlir::SymbolTableCollection &symbolTables, mlir::ModuleOp mod,
               mlir::Operation *symbol) {
  while (true) {
    std::optional<llvm::StringRef> aliasee;
    if (auto func = mlir::dyn_cast<cir::FuncOp>(symbol))
      aliasee = func.getAliasee();
    else if (auto global = mlir::dyn_cast<cir::GlobalOp>(symbol))
      aliasee = global.getAliasee();
    else if (auto alias = mlir::dyn_cast<mlir::LLVM::AliasOp>(symbol))
      if (auto addr = mlir::dyn_cast<mlir::LLVM::AddressOfOp>(
              alias.getInitializerBlock().front()))
        aliasee = addr.getGlobalName();

    if (!aliasee)
      return symbol;
    symbol = symbolTables.lookupSymbolIn(
        mod, mlir::StringAttr::get(mod.getContext(), *aliasee));
    assert(symbol && "alias of a missing symbol");
  }
}

/// Build the initializer of the relative layout vtable that is the LLVM global
/// \p vtableGlobal.
///
/// Every entry is 32 bits wide. An offset is stored as is. A function or RTTI
/// entry is stored as the distance from the address point of the vtable it is
/// in to the entry's target, which is the function itself, or the proxy of the
/// RTTI. The RTTI symbols whose proxy is needed, and the address space of each,
/// are appended to \p rttiRefs.
static mlir::Value lowerRelativeVTableInit(
    mlir::ConversionPatternRewriter &rewriter,
    mlir::SymbolTableCollection &symbolTables, mlir::ModuleOp mod,
    mlir::Location loc, mlir::LLVM::GlobalOp vtableGlobal,
    cir::VTableAttr vtable, mlir::Type llvmTy,
    llvm::SmallVectorImpl<std::pair<llvm::StringRef, unsigned>> &rttiRefs) {
  cir::CIRDataLayout cirDataLayout(mod);
  mlir::MLIRContext *ctx = rewriter.getContext();
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx);
  mlir::Type i32Ty = rewriter.getI32Type();
  mlir::Type intPtrTy =
      rewriter.getIntegerType(mlir::DataLayout(mod).getTypeSizeInBits(ptrTy));
  auto vtablesTy = mlir::cast<mlir::LLVM::LLVMStructType>(llvmTy);

  auto vtablePtrTy =
      mlir::LLVM::LLVMPointerType::get(ctx, vtableGlobal.getAddrSpace());
  mlir::Value vtableAddr = mlir::LLVM::AddressOfOp::create(
      rewriter, loc, vtablePtrTy, vtableGlobal.getSymName());
  mlir::Value result = mlir::LLVM::UndefOp::create(rewriter, loc, llvmTy);

  for (auto [vtableIdx, vtableAttr] : llvm::enumerate(vtable.getData())) {
    auto entries = mlir::cast<cir::ConstArrayAttr>(vtableAttr);
    auto addrPoint =
        mlir::cast<cir::AddressPointAttr>(vtable.getAddressPoints()[vtableIdx]);
    assert(addrPoint.getIndex() == static_cast<int32_t>(vtableIdx) &&
           "unordered address points");

    mlir::Value addrPointInt = mlir::LLVM::PtrToIntOp::create(
        rewriter, loc, intPtrTy,
        mlir::LLVM::GEPOp::create(
            rewriter, loc, vtablePtrTy, llvmTy, vtableAddr,
            llvm::ArrayRef<mlir::LLVM::GEPArg>{
                0, static_cast<int32_t>(vtableIdx),
                static_cast<int32_t>(addrPoint.getOffset())},
            mlir::LLVM::GEPNoWrapFlags::inbounds));

    mlir::Type vtableTy = vtablesTy.getBody()[vtableIdx];
    mlir::Value vtableVal =
        entries.hasTrailingZeros()
            ? mlir::LLVM::ZeroOp::create(rewriter, loc, vtableTy).getResult()
            : mlir::LLVM::UndefOp::create(rewriter, loc, vtableTy).getResult();

    for (auto [idx, entry] :
         llvm::enumerate(mlir::cast<mlir::ArrayAttr>(entries.getElts()))) {
      mlir::Value entryVal;
      if (auto entryOffset = mlir::dyn_cast<cir::VTableOffsetAttr>(entry)) {
        // An offset, or nothing at all.
        entryVal = mlir::LLVM::ConstantOp::create(
            rewriter, loc, i32Ty,
            rewriter.getI32IntegerAttr(entryOffset.getValue()));
      } else {
        auto view = mlir::cast<cir::GlobalViewAttr>(entry);
        assert(!view.getIndices() && "vtable entry refers into a symbol");
        mlir::Operation *viewed =
            symbolTables.lookupSymbolIn(mod, view.getSymbol());
        assert(viewed && "vtable entry refers to a missing symbol");
        mlir::Operation *symbol = resolveAliases(symbolTables, mod, viewed);
        llvm::StringRef symbolName = mlir::SymbolTable::getSymbolName(symbol);
        unsigned symbolAddrSpace = getSymbolAddrSpace(cirDataLayout, symbol);

        mlir::Value target;
        if (mlir::isa<cir::FuncOp, mlir::LLVM::LLVMFuncOp>(symbol)) {
          target = mlir::LLVM::DSOLocalEquivalentOp::create(
              rewriter, loc,
              mlir::LLVM::LLVMPointerType::get(ctx, symbolAddrSpace),
              mlir::FlatSymbolRefAttr::get(ctx, symbolName));
        } else {
          // The proxy itself is in the default address space, and is a pointer
          // to the RTTI, which can be in another.
          rttiRefs.push_back({symbolName, symbolAddrSpace});
          target = mlir::LLVM::AddressOfOp::create(
              rewriter, loc, ptrTy, (symbolName + ".rtti_proxy").str());
        }
        mlir::Value targetInt =
            mlir::LLVM::PtrToIntOp::create(rewriter, loc, intPtrTy, target);
        mlir::Value offset =
            mlir::LLVM::SubOp::create(rewriter, loc, targetInt, addrPointInt);
        entryVal = mlir::LLVM::TruncOp::create(rewriter, loc, i32Ty, offset);
      }
      vtableVal = mlir::LLVM::InsertValueOp::create(rewriter, loc, vtableVal,
                                                    entryVal, idx);
    }
    result = mlir::LLVM::InsertValueOp::create(rewriter, loc, result, vtableVal,
                                               vtableIdx);
  }
  return result;
}

/// Create the proxy of the RTTI symbol \p rtti, which the entries of a relative
/// layout vtable refer to instead of the RTTI itself. The RTTI is not always
/// emitted in the same linkage unit as the vtable, and the offset to a symbol
/// outside of it cannot be computed. The proxy is a pointer to the RTTI that is
/// always local, so the pointer, not the RTTI, is what the offset is to. The
/// type of the pointer is the one of the RTTI, so it is in the address space of
/// the RTTI.
static void createRTTIProxy(mlir::ConversionPatternRewriter &rewriter,
                            mlir::SymbolTableCollection &symbolTables,
                            mlir::LLVM::ComdatOp &comdatOp, mlir::ModuleOp mod,
                            mlir::Location loc, llvm::StringRef rtti,
                            unsigned rttiAddrSpace, bool vtableIsLocal) {
  std::string name = (rtti + ".rtti_proxy").str();
  mlir::SymbolTable &symbolTable = symbolTables.getSymbolTable(mod);
  if (symbolTable.lookup(name))
    return;

  mlir::MLIRContext *ctx = rewriter.getContext();
  auto rttiPtrTy = mlir::LLVM::LLVMPointerType::get(ctx, rttiAddrSpace);

  // The proxy has to be emitted even where the vtable's own symbol would not
  // be, so it is never discarded with the vtable. When it can be shared with
  // other linkage units, it is hidden, and placed in a comdat so that the
  // copies are merged.
  mlir::SymbolRefAttr comdat;
  if (!vtableIsLocal)
    comdat = getComdatAttrHelper(mod, rewriter, name, comdatOp, symbolTables);

  auto globalAS = mlir::dyn_cast_if_present<mlir::IntegerAttr>(
      mlir::DataLayout(mod).getGlobalMemorySpace());
  auto proxy = mlir::LLVM::GlobalOp::create(
      rewriter, loc, rttiPtrTy, /*isConstant=*/true,
      vtableIsLocal ? mlir::LLVM::Linkage::Internal
                    : mlir::LLVM::Linkage::LinkonceODR,
      name, /*value=*/nullptr, /*alignment=*/0,
      globalAS ? globalAS.getUInt() : 0,
      /*dsoLocal=*/true, mlir::LLVM::ThreadLocalMode::NotThreadLocal, comdat);
  proxy.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
  if (!vtableIsLocal)
    proxy.setVisibility_(mlir::LLVM::Visibility::Hidden);

  // Do not instrument the proxies with hwasan: the aliases it generates for
  // them keep the name, but can have different tags in each linkage unit,
  // which is a duplicate symbol error. This is the same as classic codegen's
  // addRelativeComponent.
  auto loweringOpts = mod->getAttrOfType<cir::LoweringOptionsAttr>(
      cir::CIRDialect::getLoweringOptionsAttrName());
  if (loweringOpts && loweringOpts.getSanitizeHwaddress())
    proxy->setAttr(cir::CIRDialect::getSanitizerMetadataAttrName(),
                   cir::SanitizerMetadataAttr::get(ctx, /*no_address=*/false,
                                                   /*no_hw_address=*/true));

  {
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.createBlock(&proxy.getRegion());
    mlir::Value addr =
        mlir::LLVM::AddressOfOp::create(rewriter, loc, rttiPtrTy, rtti);
    mlir::LLVM::ReturnOp::create(rewriter, loc, addr);
  }
  symbolTable.insert(proxy);
}

mlir::LogicalResult
CIRToLLVMGlobalOpLowering::matchAndRewriteRegionInitializedGlobal(
    cir::GlobalOp op, mlir::Attribute init,
    mlir::ConversionPatternRewriter &rewriter) const {
  // TODO: Generalize this handling when more types are needed here.
  assert((isa<cir::BlockAddrDiffAttr, cir::BlockAddrInfoAttr,
              cir::ConstArrayAttr, cir::ConstRecordAttr, cir::ConstVectorAttr,
              cir::ConstPtrAttr, cir::ConstComplexAttr, cir::GlobalOffsetAttr,
              cir::GlobalViewAttr, cir::TypeInfoAttr, cir::UndefAttr,
              cir::PoisonAttr, cir::VTableAttr, cir::ZeroAttr>(init)));

  // TODO(cir): once LLVM's dialect has proper equivalent attributes this
  // should be updated. For now, we use a custom op to initialize globals
  // to the appropriate value.
  const mlir::Location loc = op.getLoc();
  mlir::ModuleOp moduleOp = op->getParentOfType<mlir::ModuleOp>();
  // The global may be inside a nested symbol table, such as a gpu.module.
  mlir::Operation *symbolTableOp = mlir::SymbolTable::getNearestSymbolTable(op);
  // Build the cached table before the replacement exists, so the swap below
  // drops a real entry instead of depending on duplicate tolerance.
  auto &symbolTable = symbolTables.getSymbolTable(symbolTableOp);
  // Create the replacement beside the root op, not via replaceOp: the table
  // swap below and the visit both need the old op alive.
  rewriter.setInsertionPoint(op);
  mlir::LLVM::GlobalOp newGlobalOp =
      setupRegionInitializedLLVMGlobalOp(op, rewriter);
  if (!newGlobalOp)
    return mlir::failure();
  // Keep the old op in the table during the visit so self-references
  // resolve to the CIR type, not the possibly adjusted LLVM type.
  // Pass blockInfoAddr so that block address initializers (either as the whole
  // initializer or nested inside an aggregate) can be resolved by the
  // BlockAddrInfoAttr visitor.
  CIRAttrToValue valueConverter(loc, moduleOp, op, rewriter, symbolTables,
                                typeConverter, preConversionTypes,
                                &blockInfoAddr);
  llvm::SmallVector<std::pair<llvm::StringRef, unsigned>> rttiRefs;
  mlir::Value value;
  if (isRelativeVTable(op))
    value = lowerRelativeVTableInit(
        rewriter, symbolTables, moduleOp, loc, newGlobalOp,
        mlir::cast<cir::VTableAttr>(init), newGlobalOp.getType(), rttiRefs);
  else
    value = valueConverter.visit(init);

  if (!value) {
    // Drop the speculative replacement; the table still holds the live
    // root op for the driver to report on. Everything created so far
    // lives inside the new global's region, so erasing it restores the
    // module exactly: module-level ops must wait for a successful visit
    // (see the comdat below).
    rewriter.eraseOp(newGlobalOp);
    return mlir::failure();
  }
  mlir::LLVM::ReturnOp::create(rewriter, loc, value);
  // Attach comdat only after the visit succeeds, so the failure path
  // above only has the new global itself to drop.
  if (mlir::SymbolRefAttr comdatAttr = getComdatAttr(op, rewriter))
    newGlobalOp.setComdatAttr(comdatAttr);

  // The proxies of a relative layout vtable are module-level ops too, so they
  // also wait for the visit.
  if (!rttiRefs.empty()) {
    rewriter.setInsertionPoint(newGlobalOp);
    for (auto [rtti, rttiAddrSpace] : rttiRefs)
      createRTTIProxy(rewriter, symbolTables, comdatOp, moduleOp, loc, rtti,
                      rttiAddrSpace, cir::isLocalLinkage(op.getLinkage()));
  }

  symbolTable.remove(op);
  symbolTable.insert(newGlobalOp);

  if (hasLocalVTableAlias(op)) {
    // The vtable is defined under a local name; its own is an alias to it.
    SmallVector<mlir::NamedAttribute> aliasAttrs = llvm::filter_to_vector(
        lowerGlobalAttributes(op, rewriter), [](mlir::NamedAttribute attr) {
          return attr.getName() != cir::CIRDialect::getTypeMetadataAttrName() &&
                 attr.getName() !=
                     cir::CIRDialect::getVCallVisibilityAttrName();
        });
    rewriter.setInsertionPointAfter(newGlobalOp);
    auto aliasOp = mlir::LLVM::AliasOp::create(
        rewriter, loc, newGlobalOp.getType(), convertLinkage(op.getLinkage()),
        op.getSymName(), op.getDsoLocal(),
        mlir::LLVM::ThreadLocalMode::NotThreadLocal, aliasAttrs);
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.createBlock(&aliasOp.getInitializerRegion());
      mlir::Value addr = mlir::LLVM::AddressOfOp::create(
          rewriter, loc,
          mlir::LLVM::LLVMPointerType::get(getContext(),
                                           newGlobalOp.getAddrSpace()),
          newGlobalOp.getSymName());
      mlir::LLVM::ReturnOp::create(rewriter, loc, addr);
    }
    symbolTable.insert(aliasOp);
  }
  rewriter.eraseOp(op);
  return mlir::success();
}

// Replace a CIR global with an LLVM global, maintaining the cached symbol
// table. The table entry is dropped before creation so the replacement
// reuses the name.
static mlir::LLVM::GlobalOp
replaceCirGlobal(mlir::SymbolTableCollection &symbolTables, cir::GlobalOp op,
                 mlir::Type llvmType, bool isConst, mlir::LLVM::Linkage linkage,
                 llvm::StringRef symbol, mlir::Attribute init,
                 uint64_t alignment, unsigned addrSpace, bool isDsoLocal,
                 mlir::LLVM::ThreadLocalMode threadLocalMode,
                 mlir::SymbolRefAttr comdatAttr,
                 llvm::ArrayRef<mlir::NamedAttribute> attributes,
                 mlir::ConversionPatternRewriter &rewriter) {
  mlir::Operation *symTabOp = mlir::SymbolTable::getNearestSymbolTable(op);
  symbolTables.getSymbolTable(symTabOp).remove(op);
  auto newGlobalOp = rewriter.replaceOpWithNewOp<mlir::LLVM::GlobalOp>(
      op, llvmType, isConst, linkage, symbol, init, alignment, addrSpace,
      isDsoLocal, threadLocalMode, comdatAttr, attributes);
  symbolTables.getSymbolTable(symTabOp).insert(newGlobalOp);
  return newGlobalOp;
}

mlir::LogicalResult CIRToLLVMGlobalOpLowering::matchAndRewrite(
    cir::GlobalOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  if (mlir::isa_and_present<cir::LangAddressSpaceAttr>(op.getAddrSpaceAttr()))
    return op.emitError()
           << "cannot lower a global with a language address space";

  // If this global requires non-trivial initialization or destruction,
  // that needs to be moved to runtime handlers during LoweringPrepare.
  if (!op.getCtorRegion().empty() || !op.getDtorRegion().empty())
    return op.emitError() << "GlobalOp ctor and dtor regions should be removed "
                             "in LoweringPrepare";

  std::optional<mlir::Attribute> init = op.getInitialValue();

  // Fetch required values to create LLVM op.
  const mlir::Type cirSymType = op.getSymType();

  // This is the LLVM dialect type.
  mlir::Type llvmType =
      convertTypeForMemory(*getTypeConverter(), dataLayout, cirSymType);
  if (!llvmType)
    return op.emitError()
           << "NYI: lowering global of a type with no memory representation";

  // A flexible array member initializer makes the constant larger than the
  // record's declared type, so the global must use an oversized anonymous
  // struct instead.
  mlir::Type failedType = cirSymType;
  if (init.has_value())
    llvmType = adjustGlobalTypeForInit(llvmType, *init, *getTypeConverter(),
                                       dataLayout, &failedType);
  if (!llvmType)
    return emitTypeConversionError(op, failedType);

  // FIXME: These default values are placeholders until the the equivalent
  //        attributes are available on cir.global ops.
  const bool isConst = op.getConstant();
  unsigned addrSpace = 0;
  if (auto targetAS = mlir::dyn_cast_if_present<cir::TargetAddressSpaceAttr>(
          op.getAddrSpaceAttr()))
    addrSpace = targetAS.getValue();
  const bool isDsoLocal = op.getDsoLocal();
  mlir::LLVM::ThreadLocalMode threadLocalMode =
      convertTlsModelAttrToLLVM(op.getTlsModelAttr());
  const uint64_t alignment = op.getAlignment().value_or(0);
  const mlir::LLVM::Linkage linkage = convertLinkage(op.getLinkage());
  const StringRef symbol = op.getSymName();
  SmallVector<mlir::NamedAttribute> attributes =
      lowerGlobalAttributes(op, rewriter);

  // If this is a variable alias, lower it to llvm.mlir.alias.
  if (std::optional<llvm::StringRef> aliasee = op.getAliasee()) {
    mlir::Location loc = op.getLoc();
    // Create the alias before replacing: without pattern rollback the
    // replace erases the root op immediately. The driver does not
    // invalidate the cached symbol table either, so build it before the
    // replacement exists and maintain it explicitly below.
    // The alias is in the symbol table of the global, which can be a nested
    // table such as a gpu.module.
    mlir::Operation *symTabOp = mlir::SymbolTable::getNearestSymbolTable(op);
    symbolTables.getSymbolTable(symTabOp);
    auto aliasOp =
        mlir::LLVM::AliasOp::create(rewriter, loc, llvmType, linkage, symbol,
                                    isDsoLocal, threadLocalMode, attributes);
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.createBlock(&aliasOp.getInitializerRegion());
      mlir::Type ptrTy =
          mlir::LLVM::LLVMPointerType::get(getContext(), addrSpace);
      auto addrOp =
          mlir::LLVM::AddressOfOp::create(rewriter, loc, ptrTy, *aliasee);
      mlir::LLVM::ReturnOp::create(rewriter, loc, addrOp);
    }
    symbolTables.getSymbolTable(symTabOp).remove(op);
    rewriter.replaceOp(op, aliasOp);
    symbolTables.getSymbolTable(symTabOp).insert(aliasOp);
    return mlir::success();
  }

  if (init.has_value()) {
    auto intAttr = mlir::dyn_cast<cir::IntAttr>(init.value());
    if (intAttr && cir::isBitIntType(intAttr.getType())) {
      // A split-storage _BitInt's memory representation is a byte array (see
      // convertTypeForMemory), not a scalar, so its constant must be built as
      // raw bytes rather than a single sign/zero-extended IntegerAttr.
      init = getBitIntStorageAttr(rewriter, intAttr, dataLayout);
    } else if (mlir::TypedAttr scalar =
                   lowerScalarConstAttr(init.value(), llvmType)) {
      init = scalar;
    } else if (auto constArr =
                   mlir::dyn_cast<cir::ConstArrayAttr>(init.value())) {
      // Bulk-emit llvm.mlir.global when lowerConstArrayAttr can build the
      // whole initializer as one aggregate attribute (no insertvalue
      // region). Leaf type must match what lowerConstArrayAttr handles
      // (pointers, integers, bools, floats, and string literals with
      // trailing_zeros).
      if (isBulkLowerableConstArrayBaseElement(
              getConstArrayBaseElementType(constArr.getType()))) {
        mlir::ModuleOp modOp = op->getParentOfType<mlir::ModuleOp>();
        if (std::optional<mlir::Attribute> bulkInit =
                lowerConstArrayAttr(constArr, symbolTables, typeConverter,
                                    preConversionTypes, modOp, op)) {
          mlir::SymbolRefAttr comdatAttr = getComdatAttr(op, rewriter);
          replaceCirGlobal(symbolTables, op, llvmType, isConst, linkage, symbol,
                           bulkInit.value(), alignment, addrSpace, isDsoLocal,
                           threadLocalMode, comdatAttr, attributes, rewriter);
          return mlir::success();
        }
      }
      return matchAndRewriteRegionInitializedGlobal(op, init.value(), rewriter);
    } else if (auto constRecord =
                   mlir::dyn_cast<cir::ConstRecordAttr>(init.value())) {
      // Bulk-emit llvm.mlir.global when every member of the record can be
      // lowered to a constant attribute. The LLVM dialect global translation
      // turns an ArrayAttr (one element per struct field) into an
      // llvm::ConstantStruct, so the whole initializer becomes a single
      // attribute on the global instead of an insertvalue region.
      mlir::ModuleOp modOp = op->getParentOfType<mlir::ModuleOp>();
      if (std::optional<mlir::Attribute> bulkInit =
              lowerConstRecordAttr(constRecord, symbolTables, typeConverter,
                                   preConversionTypes, modOp, op)) {
        mlir::SymbolRefAttr comdatAttr = getComdatAttr(op, rewriter);
        replaceCirGlobal(symbolTables, op, llvmType, isConst, linkage, symbol,
                         bulkInit.value(), alignment, addrSpace, isDsoLocal,
                         threadLocalMode, comdatAttr, attributes, rewriter);
        return mlir::success();
      }
      return matchAndRewriteRegionInitializedGlobal(op, init.value(), rewriter);
    } else if (mlir::isa<cir::BlockAddrDiffAttr, cir::BlockAddrInfoAttr,
                         cir::ConstVectorAttr, cir::ConstRecordAttr,
                         cir::ConstPtrAttr, cir::ConstComplexAttr,
                         cir::GlobalOffsetAttr, cir::GlobalViewAttr,
                         cir::TypeInfoAttr, cir::UndefAttr, cir::PoisonAttr,
                         cir::VTableAttr, cir::ZeroAttr>(init.value())) {
      // TODO(cir): once LLVM's dialect has proper equivalent attributes this
      // should be updated. For now, we use a custom op to initialize globals
      // to the appropriate value.
      return matchAndRewriteRegionInitializedGlobal(op, init.value(), rewriter);
    } else {
      // We will only get here if new initializer types are added and this
      // code is not updated to handle them.
      op.emitError() << "unsupported initializer '" << init.value() << "'";
      return mlir::failure();
    }
  }

  mlir::SymbolRefAttr comdatAttr = getComdatAttr(op, rewriter);
  replaceCirGlobal(symbolTables, op, llvmType, isConst, linkage, symbol,
                   init.value_or(mlir::Attribute()), alignment, addrSpace,
                   isDsoLocal, threadLocalMode, comdatAttr, attributes,
                   rewriter);

  return mlir::success();
}

static mlir::SymbolRefAttr
getComdatAttrHelper(mlir::ModuleOp modOp, mlir::OpBuilder &builder,
                    StringRef symName, mlir::LLVM::ComdatOp &comdatOp,
                    mlir::SymbolTableCollection &symbolTables) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  StringRef comdatName = "__llvm_comdat";
  if (!comdatOp) {
    // The GlobalOp and FuncOp lowering patterns each cache their own
    // 'comdatOp', but both now share a single module-level comdat region, so
    // whichever pattern gets here second has to find the existing one rather
    // than create a duplicate symbol.
    comdatOp = modOp.lookupSymbol<mlir::LLVM::ComdatOp>(comdatName);
  }

  if (!comdatOp) {
    builder.setInsertionPointToStart(modOp.getBody());
    comdatOp =
        mlir::LLVM::ComdatOp::create(builder, modOp.getLoc(), comdatName);
  }

  // Cached, and shared by both patterns: a linear scan of the comdat region
  // per symbol is quadratic in the number of comdats.
  mlir::SymbolTable &selectors = symbolTables.getSymbolTable(comdatOp);
  if (auto comdatSelector =
          selectors.lookup<mlir::LLVM::ComdatSelectorOp>(symName)) {
    return mlir::SymbolRefAttr::get(
        builder.getContext(), comdatName,
        mlir::FlatSymbolRefAttr::get(comdatSelector.getSymNameAttr()));
  }

  builder.setInsertionPointToStart(&comdatOp.getBody().back());
  auto selectorOp = mlir::LLVM::ComdatSelectorOp::create(
      builder, comdatOp.getLoc(), symName, mlir::LLVM::comdat::Comdat::Any,
      /*sym_visibility=*/nullptr);
  selectors.insert(selectorOp);
  return mlir::SymbolRefAttr::get(
      builder.getContext(), comdatName,
      mlir::FlatSymbolRefAttr::get(selectorOp.getSymNameAttr()));
}

mlir::SymbolRefAttr
CIRToLLVMGlobalOpLowering::getComdatAttr(cir::GlobalOp &op,
                                         mlir::OpBuilder &builder) const {
  std::optional<llvm::StringRef> comdat = op.getComdat();
  if (!comdat)
    return mlir::SymbolRefAttr{};
  llvm::StringRef comdatKey = comdat->empty() ? op.getSymName() : *comdat;
  return getComdatAttrHelper(op->getParentOfType<mlir::ModuleOp>(), builder,
                             comdatKey, comdatOp, symbolTables);
}

mlir::SymbolRefAttr
CIRToLLVMFuncOpLowering::getComdatAttr(cir::FuncOp &op,
                                       mlir::OpBuilder &builder) const {
  std::optional<llvm::StringRef> comdat = op.getComdat();
  if (!comdat)
    return mlir::SymbolRefAttr{};
  llvm::StringRef comdatKey = comdat->empty() ? op.getSymName() : *comdat;
  return getComdatAttrHelper(op->getParentOfType<mlir::ModuleOp>(), builder,
                             comdatKey, comdatOp, symbolTables);
}

mlir::LogicalResult CIRToLLVMSwitchFlatOpLowering::matchAndRewrite(
    cir::SwitchFlatOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  llvm::SmallVector<mlir::APInt, 8> caseValues;
  for (mlir::Attribute val : op.getCaseValues()) {
    auto intAttr = cast<cir::IntAttr>(val);
    caseValues.push_back(intAttr.getValue());
  }

  llvm::SmallVector<mlir::Block *, 8> caseDestinations;

  for (mlir::Block *x : op.getCaseDestinations())
    caseDestinations.push_back(x);

  // Use the converted operands so they match the type-converted successor
  // block arguments.
  llvm::SmallVector<mlir::ValueRange> caseOperands = adaptor.getCaseOperands();

  // Set switch op to branch to the newly created blocks.
  rewriter.setInsertionPoint(op);
  rewriter.replaceOpWithNewOp<mlir::LLVM::SwitchOp>(
      op, adaptor.getCondition(), op.getDefaultDestination(),
      adaptor.getDefaultOperands(), caseValues, caseDestinations, caseOperands);
  return mlir::success();
}

static mlir::LLVM::IntegerOverflowFlags nswFlag(bool nsw) {
  return nsw ? mlir::LLVM::IntegerOverflowFlags::nsw
             : mlir::LLVM::IntegerOverflowFlags::none;
}

template <typename CIROp, typename LLVMIntOp>
static mlir::LogicalResult
lowerIncDecOp(CIROp op, typename CIROp::Adaptor adaptor,
              mlir::ConversionPatternRewriter &rewriter) {
  mlir::Type llvmType = adaptor.getInput().getType();
  mlir::Location loc = op.getLoc();

  auto maybeNSW = nswFlag(op.getNoSignedWrap());
  mlir::LLVM::ConstantOp one;
  if (mlir::isa<cir::VectorType>(op.getType())) {
    mlir::ShapedType shapedTy = mlir::cast<mlir::ShapedType>(llvmType);
    mlir::APInt oneAP(shapedTy.getElementTypeBitWidth(), 1);
    auto oneVec = mlir::DenseElementsAttr::get(shapedTy, {oneAP});
    one = mlir::LLVM::ConstantOp::create(rewriter, loc, llvmType, oneVec);
  } else {
    one = mlir::LLVM::ConstantOp::create(rewriter, loc, llvmType, 1);
  }
  rewriter.replaceOpWithNewOp<LLVMIntOp>(op, adaptor.getInput(), one, maybeNSW);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMIncOpLowering::matchAndRewrite(
    cir::IncOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerIncDecOp<cir::IncOp, mlir::LLVM::AddOp>(op, adaptor, rewriter);
}

mlir::LogicalResult CIRToLLVMDecOpLowering::matchAndRewrite(
    cir::DecOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerIncDecOp<cir::DecOp, mlir::LLVM::SubOp>(op, adaptor, rewriter);
}

mlir::LogicalResult CIRToLLVMMinusOpLowering::matchAndRewrite(
    cir::MinusOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  bool isVector = mlir::isa<cir::VectorType>(op.getType());
  mlir::Type llvmType = adaptor.getInput().getType();
  mlir::Location loc = op.getLoc();

  auto maybeNSW = nswFlag(op.getNoSignedWrap());
  mlir::Value zero;
  if (isVector)
    zero = mlir::LLVM::ZeroOp::create(rewriter, loc, llvmType);
  else
    zero = mlir::LLVM::ConstantOp::create(rewriter, loc, llvmType, 0);
  rewriter.replaceOpWithNewOp<mlir::LLVM::SubOp>(op, zero, adaptor.getInput(),
                                                 maybeNSW);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMNotOpLowering::matchAndRewrite(
    cir::NotOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type elementType = elementTypeIfVectorOrMatrix(op.getType());
  bool isVector = mlir::isa<cir::VectorType>(op.getType());
  mlir::Type llvmType = adaptor.getInput().getType();
  mlir::Location loc = op.getLoc();

  if (mlir::isa<cir::IntType>(elementType)) {
    mlir::Value minusOne;
    if (isVector) {
      const unsigned eltWidth =
          mlir::cast<cir::IntType>(elementType).getWidth();
      mlir::DenseElementsAttr denseVec =
          mlir::DenseElementsAttr::get(mlir::cast<mlir::ShapedType>(llvmType),
                                       {APInt::getAllOnes(eltWidth)});
      minusOne =
          mlir::LLVM::ConstantOp::create(rewriter, loc, llvmType, denseVec);
    } else {
      minusOne = mlir::LLVM::ConstantOp::create(
          rewriter, loc, llvmType,
          APInt::getAllOnes(cast<mlir::IntegerType>(llvmType).getWidth()));
    }
    rewriter.replaceOpWithNewOp<mlir::LLVM::XOrOp>(op, adaptor.getInput(),
                                                   minusOne);
    return mlir::success();
  }

  if (mlir::isa<cir::BoolType>(elementType)) {
    mlir::Value one;
    if (isVector) {
      mlir::DenseElementsAttr denseVec = mlir::DenseElementsAttr::get(
          mlir::cast<mlir::ShapedType>(llvmType), {APInt(1, 1)});
      one = mlir::LLVM::ConstantOp::create(rewriter, loc, llvmType, denseVec);
    } else {
      one = mlir::LLVM::ConstantOp::create(rewriter, loc, llvmType, 1);
    }
    rewriter.replaceOpWithNewOp<mlir::LLVM::XOrOp>(op, adaptor.getInput(), one);
    return mlir::success();
  }

  return op.emitError() << "Unsupported type for bitwise NOT";
}

static bool isIntTypeUnsigned(mlir::Type type) {
  // TODO: Ideally, we should only need to check cir::IntType here.
  return mlir::isa<cir::IntType>(type)
             ? mlir::cast<cir::IntType>(type).isUnsigned()
             : mlir::cast<mlir::IntegerType>(type).isUnsigned();
}

//===----------------------------------------------------------------------===//
// Binary Op Lowering
//===----------------------------------------------------------------------===//

mlir::LLVM::IntegerOverflowFlags
convertToLLVMProperty(mlir::MLIRContext *, cir::OverflowFlags flags) {
  mlir::LLVM::IntegerOverflowFlags result =
      mlir::LLVM::IntegerOverflowFlags::none;
  if (bitEnumContainsAny(flags, cir::OverflowFlags::NoSignedWrap))
    result = result | mlir::LLVM::IntegerOverflowFlags::nsw;
  if (bitEnumContainsAny(flags, cir::OverflowFlags::NoUnsignedWrap))
    result = result | mlir::LLVM::IntegerOverflowFlags::nuw;
  return result;
}

/// Lower an integer op to its signed or unsigned LLVM counterpart.
template <typename UIntOp, typename SIntOp, typename CIROp>
static mlir::LogicalResult
lowerIntBinaryOp(CIROp op, mlir::Value lhs, mlir::Value rhs,
                 mlir::ConversionPatternRewriter &rewriter) {
  const mlir::Type eltType = elementTypeIfVectorOrMatrix(op.getRhs().getType());
  assert(cir::isIntOrBoolType(eltType) &&
         "integer binary op expects integer operand types");
  if (isIntTypeUnsigned(eltType))
    rewriter.replaceOpWithNewOp<UIntOp>(op, lhs, rhs);
  else
    rewriter.replaceOpWithNewOp<SIntOp>(op, lhs, rhs);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAddSatOpLowering::matchAndRewrite(
    cir::AddSatOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerIntBinaryOp<mlir::LLVM::UAddSat, mlir::LLVM::SAddSat>(
      op, adaptor.getLhs(), adaptor.getRhs(), rewriter);
}

mlir::LogicalResult CIRToLLVMSubSatOpLowering::matchAndRewrite(
    cir::SubSatOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerIntBinaryOp<mlir::LLVM::USubSat, mlir::LLVM::SSubSat>(
      op, adaptor.getLhs(), adaptor.getRhs(), rewriter);
}

mlir::LogicalResult CIRToLLVMDivOpLowering::matchAndRewrite(
    cir::DivOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerIntBinaryOp<mlir::LLVM::UDivOp, mlir::LLVM::SDivOp>(
      op, adaptor.getLhs(), adaptor.getRhs(), rewriter);
}

mlir::LogicalResult CIRToLLVMRemOpLowering::matchAndRewrite(
    cir::RemOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerIntBinaryOp<mlir::LLVM::URemOp, mlir::LLVM::SRemOp>(
      op, adaptor.getLhs(), adaptor.getRhs(), rewriter);
}

template <typename CIROp, typename UIntOp, typename SIntOp>
static mlir::LogicalResult
lowerMinMaxOp(CIROp op, typename CIROp::Adaptor adaptor,
              mlir::ConversionPatternRewriter &rewriter) {
  const mlir::Value lhs = adaptor.getLhs();
  const mlir::Value rhs = adaptor.getRhs();
  if (isIntTypeUnsigned(elementTypeIfVectorOrMatrix(op.getRhs().getType())))
    rewriter.replaceOpWithNewOp<UIntOp>(op, lhs, rhs);
  else
    rewriter.replaceOpWithNewOp<SIntOp>(op, lhs, rhs);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMaxOpLowering::matchAndRewrite(
    cir::MaxOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerMinMaxOp<cir::MaxOp, mlir::LLVM::UMaxOp, mlir::LLVM::SMaxOp>(
      op, adaptor, rewriter);
}

mlir::LogicalResult CIRToLLVMMinOpLowering::matchAndRewrite(
    cir::MinOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerMinMaxOp<cir::MinOp, mlir::LLVM::UMinOp, mlir::LLVM::SMinOp>(
      op, adaptor, rewriter);
}

/// Convert from a CIR comparison kind to an LLVM IR integral comparison kind.
static mlir::LLVM::ICmpPredicate
convertCmpKindToICmpPredicate(cir::CmpOpKind kind, bool isSigned) {
  using CIR = cir::CmpOpKind;
  using LLVMICmp = mlir::LLVM::ICmpPredicate;
  switch (kind) {
  case CIR::eq:
    return LLVMICmp::eq;
  case CIR::ne:
    return LLVMICmp::ne;
  case CIR::lt:
    return (isSigned ? LLVMICmp::slt : LLVMICmp::ult);
  case CIR::le:
    return (isSigned ? LLVMICmp::sle : LLVMICmp::ule);
  case CIR::gt:
    return (isSigned ? LLVMICmp::sgt : LLVMICmp::ugt);
  case CIR::ge:
    return (isSigned ? LLVMICmp::sge : LLVMICmp::uge);
  case CIR::one:
  case CIR::uno:
    llvm_unreachable("FP-only comparison used with integer type");
  }
  llvm_unreachable("Unknown CmpOpKind");
}

/// Convert from a CIR comparison kind to an LLVM IR floating-point comparison
/// kind.
static mlir::LLVM::FCmpPredicate
convertCmpKindToFCmpPredicate(cir::CmpOpKind kind) {
  using CIR = cir::CmpOpKind;
  using LLVMFCmp = mlir::LLVM::FCmpPredicate;
  switch (kind) {
  case CIR::eq:
    return LLVMFCmp::oeq;
  case CIR::ne:
    return LLVMFCmp::une;
  case CIR::lt:
    return LLVMFCmp::olt;
  case CIR::le:
    return LLVMFCmp::ole;
  case CIR::gt:
    return LLVMFCmp::ogt;
  case CIR::ge:
    return LLVMFCmp::oge;
  case CIR::one:
    return LLVMFCmp::one;
  case CIR::uno:
    return LLVMFCmp::uno;
  }
  llvm_unreachable("Unknown CmpOpKind");
}

/// Convert from a CIR fp comparison kind to an LLVM IR floating-point
/// comparison kind.
static mlir::LLVM::FCmpPredicate
convertCmpKindToFCmpPredicate(cir::FCmpOpKind kind) {
  using CIR = cir::FCmpOpKind;
  using LLVMFCmp = mlir::LLVM::FCmpPredicate;
  switch (kind) {
  case CIR::_false:
    return LLVMFCmp::_false;
  case CIR::oeq:
    return LLVMFCmp::oeq;
  case CIR::ogt:
    return LLVMFCmp::ogt;
  case CIR::oge:
    return LLVMFCmp::oge;
  case CIR::olt:
    return LLVMFCmp::olt;
  case CIR::ole:
    return LLVMFCmp::ole;
  case CIR::one:
    return LLVMFCmp::one;
  case CIR::ord:
    return LLVMFCmp::ord;
  case CIR::ueq:
    return LLVMFCmp::ueq;
  case CIR::ugt:
    return LLVMFCmp::ugt;
  case CIR::uge:
    return LLVMFCmp::uge;
  case CIR::ult:
    return LLVMFCmp::ult;
  case CIR::ule:
    return LLVMFCmp::ule;
  case CIR::une:
    return LLVMFCmp::une;
  case CIR::uno:
    return LLVMFCmp::uno;
  case CIR::_true:
    return LLVMFCmp::_true;
  }
  llvm_unreachable("Unknown FCmpOpKind");
}

static llvm::StringRef
convertCmpKindToConstrainedFCmpPredicate(cir::CmpOpKind kind) {
  using CIR = cir::CmpOpKind;
  switch (kind) {
  case CIR::eq:
    return "oeq";
  case CIR::ne:
    return "une";
  case CIR::lt:
    return "olt";
  case CIR::le:
    return "ole";
  case CIR::gt:
    return "ogt";
  case CIR::ge:
    return "oge";
  case CIR::one:
    return "one";
  case CIR::uno:
    return "uno";
  }
  llvm_unreachable("Unknown CmpOpKind");
}

static bool isSignalingConstrainedFCmp(cir::CmpOpKind kind) {
  using CIR = cir::CmpOpKind;
  switch (kind) {
  case CIR::lt:
  case CIR::le:
  case CIR::gt:
  case CIR::ge:
    return true;
  case CIR::eq:
  case CIR::ne:
  case CIR::one:
  case CIR::uno:
    return false;
  }
  llvm_unreachable("Unknown CmpOpKind");
}

static llvm::StringRef
convertCmpKindToConstrainedFCmpPredicate(cir::FCmpOpKind kind) {
  using CIR = cir::FCmpOpKind;
  switch (kind) {
  case CIR::_false:
    return "false";
  case CIR::oeq:
    return "oeq";
  case CIR::ogt:
    return "ogt";
  case CIR::oge:
    return "oge";
  case CIR::olt:
    return "olt";
  case CIR::ole:
    return "ole";
  case CIR::one:
    return "one";
  case CIR::ord:
    return "ord";
  case CIR::ueq:
    return "ueq";
  case CIR::ugt:
    return "ugt";
  case CIR::uge:
    return "uge";
  case CIR::ult:
    return "ult";
  case CIR::ule:
    return "ule";
  case CIR::une:
    return "une";
  case CIR::uno:
    return "uno";
  case CIR::_true:
    return "true";
  }
  llvm_unreachable("Unknown FCmpOpKind");
}

template <typename OpKindTy>
static mlir::LLVM::CallIntrinsicOp
createConstrainedFCmpCall(mlir::ConversionPatternRewriter &rewriter,
                          mlir::Location loc, mlir::Value lhs, mlir::Value rhs,
                          OpKindTy kind, bool isSignaling, cir::FenvAttr fenv,
                          mlir::Type llvmResTy) {
  llvm::SmallVector<mlir::Value, 4> callOperands = {
      lhs, rhs,
      createFenvMetadataValue(rewriter, loc,
                              convertCmpKindToConstrainedFCmpPredicate(kind)),
      createFenvMetadataValue(rewriter, loc,
                              getConstrainedExceptMetadata(fenv))};
  llvm::StringRef intrinsicName = isSignaling
                                      ? "llvm.experimental.constrained.fcmps"
                                      : "llvm.experimental.constrained.fcmp";
  return createCallLLVMIntrinsicOp(rewriter, loc, intrinsicName, llvmResTy,
                                   callOperands);
}

mlir::LogicalResult CIRToLLVMCmpOpLowering::matchAndRewrite(
    cir::CmpOp cmpOp, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type type = cmpOp.getLhs().getType();

  if (mlir::isa<cir::IntType, mlir::IntegerType>(type)) {
    bool isSigned = mlir::isa<cir::IntType>(type)
                        ? mlir::cast<cir::IntType>(type).isSigned()
                        : mlir::cast<mlir::IntegerType>(type).isSigned();
    mlir::LLVM::ICmpPredicate kind =
        convertCmpKindToICmpPredicate(cmpOp.getKind(), isSigned);
    rewriter.replaceOpWithNewOp<mlir::LLVM::ICmpOp>(
        cmpOp, kind, adaptor.getLhs(), adaptor.getRhs());
    return mlir::success();
  }

  if (mlir::isa<cir::BoolType, cir::PointerType, cir::VPtrType>(type)) {
    // Booleans, including enums with a boolean underlying type, compare as
    // unsigned integers, as do pointers and !cir.vptr, which lowers to a
    // pointer.
    mlir::LLVM::ICmpPredicate kind =
        convertCmpKindToICmpPredicate(cmpOp.getKind(), /*isSigned=*/false);
    rewriter.replaceOpWithNewOp<mlir::LLVM::ICmpOp>(
        cmpOp, kind, adaptor.getLhs(), adaptor.getRhs());
    return mlir::success();
  }

  if (mlir::isa<cir::FPTypeInterface>(type)) {
    mlir::Type llvmResTy = getTypeConverter()->convertType(cmpOp.getType());
    if (cir::FenvAttr fenv = cmpOp.getFenvAttr()) {
      mlir::LLVM::CallIntrinsicOp call = createConstrainedFCmpCall(
          rewriter, cmpOp.getLoc(), adaptor.getLhs(), adaptor.getRhs(),
          cmpOp.getKind(), isSignalingConstrainedFCmp(cmpOp.getKind()), fenv,
          llvmResTy);
      rewriter.replaceOp(cmpOp, call.getResult(0));
      return mlir::success();
    }
    mlir::LLVM::FCmpPredicate kind =
        convertCmpKindToFCmpPredicate(cmpOp.getKind());
    rewriter.replaceOpWithNewOp<mlir::LLVM::FCmpOp>(
        cmpOp, kind, adaptor.getLhs(), adaptor.getRhs());
    return mlir::success();
  }

  if (mlir::isa<cir::ComplexType>(type)) {
    mlir::Value lhs = adaptor.getLhs();
    mlir::Value rhs = adaptor.getRhs();
    mlir::Location loc = cmpOp.getLoc();

    auto complexType = mlir::cast<cir::ComplexType>(cmpOp.getLhs().getType());
    mlir::Type complexElemTy =
        getTypeConverter()->convertType(complexType.getElementType());

    auto lhsReal = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{0}));
    auto lhsImag = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{1}));
    auto rhsReal = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{0}));
    auto rhsImag = mlir::LLVM::ExtractValueOp::create(
        rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{1}));

    if (cmpOp.getKind() == cir::CmpOpKind::eq) {
      if (complexElemTy.isInteger()) {
        auto realCmp = mlir::LLVM::ICmpOp::create(
            rewriter, loc, mlir::LLVM::ICmpPredicate::eq, lhsReal, rhsReal);
        auto imagCmp = mlir::LLVM::ICmpOp::create(
            rewriter, loc, mlir::LLVM::ICmpPredicate::eq, lhsImag, rhsImag);
        rewriter.replaceOpWithNewOp<mlir::LLVM::AndOp>(cmpOp, realCmp, imagCmp);
        return mlir::success();
      }

      auto realCmp = mlir::LLVM::FCmpOp::create(
          rewriter, loc, mlir::LLVM::FCmpPredicate::oeq, lhsReal, rhsReal);
      auto imagCmp = mlir::LLVM::FCmpOp::create(
          rewriter, loc, mlir::LLVM::FCmpPredicate::oeq, lhsImag, rhsImag);
      rewriter.replaceOpWithNewOp<mlir::LLVM::AndOp>(cmpOp, realCmp, imagCmp);
      return mlir::success();
    }

    if (cmpOp.getKind() == cir::CmpOpKind::ne) {
      if (complexElemTy.isInteger()) {
        auto realCmp = mlir::LLVM::ICmpOp::create(
            rewriter, loc, mlir::LLVM::ICmpPredicate::ne, lhsReal, rhsReal);
        auto imagCmp = mlir::LLVM::ICmpOp::create(
            rewriter, loc, mlir::LLVM::ICmpPredicate::ne, lhsImag, rhsImag);
        rewriter.replaceOpWithNewOp<mlir::LLVM::OrOp>(cmpOp, realCmp, imagCmp);
        return mlir::success();
      }

      auto realCmp = mlir::LLVM::FCmpOp::create(
          rewriter, loc, mlir::LLVM::FCmpPredicate::une, lhsReal, rhsReal);
      auto imagCmp = mlir::LLVM::FCmpOp::create(
          rewriter, loc, mlir::LLVM::FCmpPredicate::une, lhsImag, rhsImag);
      rewriter.replaceOpWithNewOp<mlir::LLVM::OrOp>(cmpOp, realCmp, imagCmp);
      return mlir::success();
    }
  }

  return cmpOp.emitError() << "unsupported type for CmpOp: " << type;
}

mlir::LogicalResult CIRToLLVMFCmpOpLowering::matchAndRewrite(
    cir::FCmpOp fCmpOp, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  assert(mlir::isa<cir::FPTypeInterface>(fCmpOp.getLhs().getType()) &&
         "unexpected fcmp type");

  mlir::Type llvmResTy = getTypeConverter()->convertType(fCmpOp.getType());
  if (cir::FenvAttr fenv = fCmpOp.getFenvAttr()) {
    mlir::LLVM::CallIntrinsicOp call = createConstrainedFCmpCall(
        rewriter, fCmpOp.getLoc(), adaptor.getLhs(), adaptor.getRhs(),
        fCmpOp.getKind(), fCmpOp.getSignaling(), fenv, llvmResTy);
    rewriter.replaceOp(fCmpOp, call.getResult(0));
    return mlir::success();
  }
  mlir::LLVM::FCmpPredicate kind =
      convertCmpKindToFCmpPredicate(fCmpOp.getKind());
  rewriter.replaceOpWithNewOp<mlir::LLVM::FCmpOp>(
      fCmpOp, kind, adaptor.getLhs(), adaptor.getRhs());
  return mlir::success();
}

/// Shared lowering logic for checked binary arithmetic overflow operations.
/// The \p opStr parameter specifies the arithmetic operation name used in the
/// LLVM intrinsic (e.g., "add", "sub", "mul").
template <typename OpTy>
static mlir::LogicalResult
lowerBinOpOverflow(OpTy op, typename OpTy::Adaptor adaptor,
                   mlir::ConversionPatternRewriter &rewriter,
                   const mlir::TypeConverter *typeConverter,
                   llvm::StringRef opStr) {
  mlir::Location loc = op.getLoc();
  cir::IntType operandTy = op.getLhs().getType();
  // The result type may be a `cir.bool`, which behaves as a 1-bit unsigned
  // integer for the purposes of the checked arithmetic.
  mlir::Type resultTy = op.getResult().getType();
  auto resultIntTy = mlir::dyn_cast<cir::IntType>(resultTy);
  unsigned resultWidth = resultIntTy ? resultIntTy.getWidth() : 1;
  bool resultSigned = resultIntTy && resultIntTy.getIsSigned();

  bool sign = operandTy.getIsSigned() || resultSigned;
  unsigned width =
      std::max(operandTy.getWidth() + (sign && operandTy.isUnsigned()),
               resultWidth + (sign && !resultSigned));

  mlir::IntegerType encompassedLLVMTy = rewriter.getIntegerType(width);

  mlir::Value lhs = adaptor.getLhs();
  mlir::Value rhs = adaptor.getRhs();
  if (operandTy.getWidth() < width) {
    if (operandTy.isSigned()) {
      lhs = mlir::LLVM::SExtOp::create(rewriter, loc, encompassedLLVMTy, lhs);
      rhs = mlir::LLVM::SExtOp::create(rewriter, loc, encompassedLLVMTy, rhs);
    } else {
      lhs = mlir::LLVM::ZExtOp::create(rewriter, loc, encompassedLLVMTy, lhs);
      rhs = mlir::LLVM::ZExtOp::create(rewriter, loc, encompassedLLVMTy, rhs);
    }
  }

  // The intrinsic name is `@llvm.{s|u}{op}.with.overflow.i{width}`
  std::string intrinName = ("llvm." + llvm::Twine(sign ? 's' : 'u') + opStr +
                            ".with.overflow.i" + llvm::Twine(width))
                               .str();
  auto intrinNameAttr = mlir::StringAttr::get(op.getContext(), intrinName);

  mlir::IntegerType overflowLLVMTy = rewriter.getI1Type();
  auto intrinRetTy = mlir::LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(), {encompassedLLVMTy, overflowLLVMTy});

  auto callLLVMIntrinOp = mlir::LLVM::CallIntrinsicOp::create(
      rewriter, loc, intrinRetTy, intrinNameAttr, mlir::ValueRange{lhs, rhs});
  mlir::Value intrinRet = callLLVMIntrinOp.getResult(0);

  mlir::Value result = mlir::LLVM::ExtractValueOp::create(
                           rewriter, loc, intrinRet, ArrayRef<int64_t>{0})
                           .getResult();
  mlir::Value overflow = mlir::LLVM::ExtractValueOp::create(
                             rewriter, loc, intrinRet, ArrayRef<int64_t>{1})
                             .getResult();

  if (resultWidth < width) {
    mlir::Type resultLLVMTy = typeConverter->convertType(resultTy);
    auto truncResult =
        mlir::LLVM::TruncOp::create(rewriter, loc, resultLLVMTy, result);

    // Extend the truncated result back to the encompassing type to check for
    // any overflows during the truncation.
    mlir::Value truncResultExt;
    if (resultSigned)
      truncResultExt = mlir::LLVM::SExtOp::create(
          rewriter, loc, encompassedLLVMTy, truncResult);
    else
      truncResultExt = mlir::LLVM::ZExtOp::create(
          rewriter, loc, encompassedLLVMTy, truncResult);
    auto truncOverflow = mlir::LLVM::ICmpOp::create(
        rewriter, loc, mlir::LLVM::ICmpPredicate::ne, truncResultExt, result);

    result = truncResult;
    overflow = mlir::LLVM::OrOp::create(rewriter, loc, overflow, truncOverflow);
  }

  mlir::Type boolLLVMTy =
      typeConverter->convertType(op.getOverflow().getType());
  if (boolLLVMTy != rewriter.getI1Type())
    overflow = mlir::LLVM::ZExtOp::create(rewriter, loc, boolLLVMTy, overflow);

  rewriter.replaceOp(op, mlir::ValueRange{result, overflow});

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAddOverflowOpLowering::matchAndRewrite(
    cir::AddOverflowOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerBinOpOverflow(op, adaptor, rewriter, getTypeConverter(), "add");
}

mlir::LogicalResult CIRToLLVMSubOverflowOpLowering::matchAndRewrite(
    cir::SubOverflowOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerBinOpOverflow(op, adaptor, rewriter, getTypeConverter(), "sub");
}

mlir::LogicalResult CIRToLLVMMulOverflowOpLowering::matchAndRewrite(
    cir::MulOverflowOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  return lowerBinOpOverflow(op, adaptor, rewriter, getTypeConverter(), "mul");
}

mlir::LogicalResult CIRToLLVMFrexpOpLowering::matchAndRewrite(
    cir::FrexpOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Location loc = op.getLoc();
  mlir::Type fpLLVMTy =
      getTypeConverter()->convertType(op.getResult().getType());
  mlir::Type intLLVMTy = getTypeConverter()->convertType(op.getExp().getType());

  auto structTy = mlir::LLVM::LLVMStructType::getLiteral(rewriter.getContext(),
                                                         {fpLLVMTy, intLLVMTy});

  auto callOp = createCallLLVMIntrinsicOp(rewriter, loc, "llvm.frexp", structTy,
                                          adaptor.getSrc());
  mlir::Value result = callOp.getResult(0);

  mlir::Value mantissa =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, result, 0);
  mlir::Value exponent =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, result, 1);
  rewriter.replaceOp(op, mlir::ValueRange{mantissa, exponent});
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMModfOpLowering::matchAndRewrite(
    cir::ModfOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Location loc = op.getLoc();
  mlir::Type fpLLVMTy =
      getTypeConverter()->convertType(op.getFractional().getType());

  auto structTy = mlir::LLVM::LLVMStructType::getLiteral(rewriter.getContext(),
                                                         {fpLLVMTy, fpLLVMTy});

  auto callOp = createCallLLVMIntrinsicOp(rewriter, loc, "llvm.modf", structTy,
                                          adaptor.getSrc());
  mlir::Value result = callOp.getResult(0);

  mlir::Value fractional =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, result, 0);
  mlir::Value integral =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, result, 1);
  rewriter.replaceOp(op, mlir::ValueRange{fractional, integral});
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMShiftOpLowering::matchAndRewrite(
    cir::ShiftOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  assert((op.getValue().getType() == op.getType()) &&
         "inconsistent operands' types NYI");

  const mlir::Type llvmTy = getTypeConverter()->convertType(op.getType());
  mlir::Value amt = adaptor.getAmount();
  mlir::Value val = adaptor.getValue();

  auto cirAmtTy = mlir::dyn_cast<cir::IntType>(op.getAmount().getType());
  bool isUnsigned;
  if (cirAmtTy) {
    auto cirValTy = mlir::cast<cir::IntType>(op.getValue().getType());
    isUnsigned = cirValTy.isUnsigned();

    // Ensure shift amount is the same type as the value. Some undefined
    // behavior might occur in the casts below as per [C99 6.5.7.3].
    // Vector type shift amount needs no cast as type consistency is expected to
    // be already be enforced at CIRGen.
    if (cirAmtTy)
      amt = getLLVMIntCast(rewriter, amt, llvmTy, true, cirAmtTy.getWidth(),
                           cirValTy.getWidth());
  } else {
    auto cirValVTy = mlir::cast<cir::VectorType>(op.getValue().getType());
    isUnsigned =
        mlir::cast<cir::IntType>(cirValVTy.getElementType()).isUnsigned();
  }

  // Lower to the proper LLVM shift operation.
  if (op.getIsShiftleft()) {
    rewriter.replaceOpWithNewOp<mlir::LLVM::ShlOp>(op, llvmTy, val, amt);
    return mlir::success();
  }

  if (isUnsigned)
    rewriter.replaceOpWithNewOp<mlir::LLVM::LShrOp>(op, llvmTy, val, amt);
  else
    rewriter.replaceOpWithNewOp<mlir::LLVM::AShrOp>(op, llvmTy, val, amt);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMSelectOpLowering::matchAndRewrite(
    cir::SelectOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Two special cases in the LLVMIR codegen of select op:
  // - select %0, %1, false => and %0, %1
  // - select %0, true, %1 => or %0, %1
  // Match the (possibly already converted) adaptor operands: without pattern
  // rollback the producer may be an LLVM constant by the time this runs.
  if (mlir::isa<cir::BoolType>(op.getType())) {
    if (mlir::matchPattern(adaptor.getFalseValue(), mlir::m_Zero())) {
      // select %0, %1, false => and %0, %1
      rewriter.replaceOpWithNewOp<mlir::LLVM::AndOp>(op, adaptor.getCondition(),
                                                     adaptor.getTrueValue());
      return mlir::success();
    }
    if (mlir::matchPattern(adaptor.getTrueValue(), mlir::m_One())) {
      // select %0, true, %1 => or %0, %1
      rewriter.replaceOpWithNewOp<mlir::LLVM::OrOp>(op, adaptor.getCondition(),
                                                    adaptor.getFalseValue());
      return mlir::success();
    }
  }

  mlir::Value llvmCondition = adaptor.getCondition();
  rewriter.replaceOpWithNewOp<mlir::LLVM::SelectOp>(
      op, llvmCondition, adaptor.getTrueValue(), adaptor.getFalseValue());

  return mlir::success();
}

static void prepareTypeConverter(mlir::LLVMTypeConverter &converter,
                                 mlir::DataLayout &dataLayout,
                                 bool relativeVTables) {
  converter.addConversion([&](cir::PointerType type) -> mlir::Type {
    mlir::ptr::MemorySpaceAttrInterface addrSpaceAttr = type.getAddrSpace();
    unsigned numericAS = 0;

    if (mlir::isa_and_present<cir::LangAddressSpaceAttr>(addrSpaceAttr))
      return {};

    if (auto targetAsAttr =
            mlir::dyn_cast_if_present<cir::TargetAddressSpaceAttr>(
                addrSpaceAttr))
      numericAS = targetAsAttr.getValue();
    return mlir::LLVM::LLVMPointerType::get(type.getContext(), numericAS);
  });
  converter.addConversion([&](cir::VPtrType type) -> mlir::Type {
    assert(!cir::MissingFeatures::addressSpace());
    return mlir::LLVM::LLVMPointerType::get(type.getContext());
  });
  // An entry of a vtable is a 32-bit offset in the relative layout, and a
  // pointer otherwise.
  unsigned globalsAS = 0;
  if (auto globalsASAttr = mlir::dyn_cast_if_present<mlir::IntegerAttr>(
          dataLayout.getGlobalMemorySpace()))
    globalsAS = globalsASAttr.getUInt();
  converter.addConversion(
      [relativeVTables, globalsAS](cir::VTableEntryType type) -> mlir::Type {
        if (relativeVTables)
          return mlir::IntegerType::get(type.getContext(), 32);
        return mlir::LLVM::LLVMPointerType::get(type.getContext(), globalsAS);
      });
  // On the device side, surface reference is represented as an object handle
  // in 64-bit integer.
  converter.addConversion([&](cir::CUDADeviceSurfaceType type) -> mlir::Type {
    return mlir::IntegerType::get(type.getContext(), 64);
  });
  converter.addConversion([&](cir::CUDADeviceTextureType type) -> mlir::Type {
    return mlir::IntegerType::get(type.getContext(), 64);
  });
  converter.addConversion([&](cir::ArrayType type) -> mlir::Type {
    mlir::Type ty =
        convertTypeForMemory(converter, dataLayout, type.getElementType());
    // A null element type means an unsupported member (e.g. a _BitInt with
    // byte-array storage); propagate the conversion failure.
    if (!ty)
      return {};
    return mlir::LLVM::LLVMArrayType::get(ty, type.getSize());
  });
  converter.addConversion([&](cir::SveCountType type) -> mlir::Type {
    return mlir::LLVM::LLVMTargetExtType::get(type.getContext(),
                                              "aarch64.svcount", {}, {});
  });
  converter.addConversion([&](cir::SveTupleType type) -> mlir::Type {
    mlir::Type vecTy = converter.convertType(type.getVectorType());
    if (!vecTy)
      return {};
    llvm::SmallVector<mlir::Type, 4> members(type.getNumVectors(), vecTy);
    return mlir::LLVM::LLVMStructType::getLiteral(type.getContext(), members);
  });
  converter.addConversion([&](cir::VectorType type) -> mlir::Type {
    // Sema and the CIR type verifier allow vectors of _BitInt where
    // the width of the _BitInt is any power of two, but there is an
    // ongoing problem with the handling of sub-byte _BitInts
    // (see https://github.com/llvm/llvm-project/issues/244489).
    // While that is being resolved, we skip the conversion here.
    // This will result in an NYI diagnostic.
    if (auto intTy = mlir::dyn_cast<cir::IntType>(type.getElementType());
        intTy && intTy.isBitInt() && (intTy.getWidth() < 8))
      return {};
    mlir::Type ty = converter.convertType(type.getElementType());
    if (!ty)
      return {};
    // A scalar opaque float is lowered to a one-element vector of an integer
    // of the same width. A vector of opaque floats has that integer as its
    // element type.
    if (cir::isAnyOpaqueFloatingPointType(type.getElementType()))
      ty = mlir::cast<mlir::VectorType>(ty).getElementType();
    return mlir::VectorType::get(type.getSize().getKnownMinValue(), ty,
                                 {type.isScalable()});
  });
  converter.addConversion([&](cir::MatrixType type) -> mlir::Type {
    const uint64_t size = type.getNumRows() * type.getNumColumns();
    const mlir::Type elemTy = converter.convertType(type.getElementType());
    return mlir::VectorType::get(size, elemTy);
  });
  converter.addConversion([&](cir::BoolType type) -> mlir::Type {
    return mlir::IntegerType::get(type.getContext(), 1,
                                  mlir::IntegerType::Signless);
  });
  converter.addConversion([&](cir::IntType type) -> mlir::Type {
    // LLVM doesn't work with signed types, so we drop the CIR signs here.
    return mlir::IntegerType::get(type.getContext(), type.getWidth());
  });
  converter.addConversion([&](cir::SingleType type) -> mlir::Type {
    return mlir::Float32Type::get(type.getContext());
  });
  converter.addConversion([&](cir::DoubleType type) -> mlir::Type {
    return mlir::Float64Type::get(type.getContext());
  });
  converter.addConversion([&](cir::FP80Type type) -> mlir::Type {
    return mlir::Float80Type::get(type.getContext());
  });
  converter.addConversion([&](cir::FP128Type type) -> mlir::Type {
    return mlir::Float128Type::get(type.getContext());
  });
  converter.addConversion([&](cir::LongDoubleType type) -> mlir::Type {
    return converter.convertType(type.getUnderlying());
  });
  converter.addConversion([&](cir::FP16Type type) -> mlir::Type {
    return mlir::Float16Type::get(type.getContext());
  });
  converter.addConversion([&](cir::BF16Type type) -> mlir::Type {
    return mlir::BFloat16Type::get(type.getContext());
  });
  // LLVM IR has no type for a floating-point value whose format is not fixed.
  // A scalar opaque float is lowered to a one-element vector of an integer of
  // the same width.
  converter.addConversion([&](cir::MFloat8Type type) -> mlir::Type {
    return mlir::VectorType::get(
        1, mlir::IntegerType::get(type.getContext(), type.getWidth()));
  });
  converter.addConversion([&](cir::ComplexType type) -> mlir::Type {
    // A complex type is lowered to an LLVM struct that contains the real and
    // imaginary part as data fields.
    mlir::Type elementTy = converter.convertType(type.getElementType());
    mlir::Type structFields[2] = {elementTy, elementTy};
    return mlir::LLVM::LLVMStructType::getLiteral(type.getContext(),
                                                  structFields);
  });
  converter.addConversion([&](cir::FuncType type) -> std::optional<mlir::Type> {
    auto result = converter.convertType(type.getReturnType());
    if (!result)
      return std::nullopt;
    llvm::SmallVector<mlir::Type> arguments;
    arguments.reserve(type.getNumInputs());
    if (converter.convertTypes(type.getInputs(), arguments).failed())
      return std::nullopt;
    auto varArg = type.isVarArg();
    return mlir::LLVM::LLVMFunctionType::get(result, arguments, varArg);
  });
  converter.addConversion([&](cir::StructType type) -> mlir::Type {
    llvm::SmallVector<mlir::Type> llvmMembers;
    for (mlir::Type ty : type.getMembers()) {
      // A bit-field that shares an earlier field's access unit, and a
      // zero-width bit-field, own no bytes, so they get no field of their own.
      // StructType::getLLVMFieldIndex maps the two numberings.
      if (!cir::memberOwnsBytes(ty))
        continue;
      mlir::Type memberTy = convertTypeForMemory(converter, dataLayout,
                                                 cir::memberStorageType(ty));
      // A null member means an unsupported type (e.g. a _BitInt with byte-array
      // storage); propagate the conversion failure instead of building an
      // invalid struct body.
      if (!memberTy)
        return {};
      llvmMembers.push_back(memberTy);
    }

    mlir::LLVM::LLVMStructType llvmStruct;
    if (type.getName()) {
      llvmStruct = mlir::LLVM::LLVMStructType::getIdentified(
          type.getContext(), type.getPrefixedName());
      if (llvmStruct.setBody(llvmMembers, type.getPacked()).failed())
        llvm_unreachable("Failed to set body of record");
    } else {
      llvmStruct = mlir::LLVM::LLVMStructType::getLiteral(
          type.getContext(), llvmMembers, type.getPacked());
    }
    return llvmStruct;
  });
  // Unions are lowered as only the largest member.
  converter.addConversion([&](cir::UnionType type) -> mlir::Type {
    llvm::SmallVector<mlir::Type> llvmMembers;
    if (!type.getMembers().empty())
      if (auto storage = type.getUnionStorageType(dataLayout)) {
        mlir::Type storageTy =
            convertTypeForMemory(converter, dataLayout, storage);
        if (!storageTy)
          return {};
        llvmMembers.push_back(storageTy);
      }
    if (mlir::Type pad = type.getPadding()) {
      mlir::Type padTy = convertTypeForMemory(converter, dataLayout, pad);
      if (!padTy)
        return {};
      llvmMembers.push_back(padTy);
    }

    mlir::LLVM::LLVMStructType llvmStruct;
    if (type.getName()) {
      llvmStruct = mlir::LLVM::LLVMStructType::getIdentified(
          type.getContext(), type.getPrefixedName());
      if (llvmStruct.setBody(llvmMembers, type.getPacked()).failed())
        llvm_unreachable("Failed to set body of record");
    } else {
      llvmStruct = mlir::LLVM::LLVMStructType::getLiteral(
          type.getContext(), llvmMembers, type.getPacked());
    }
    return llvmStruct;
  });
  converter.addConversion([&](cir::VoidType type) -> mlir::Type {
    return mlir::LLVM::LLVMVoidType::get(type.getContext());
  });
}
static void buildCtorDtorList(
    mlir::ModuleOp module, StringRef globalXtorName, StringRef llvmXtorName,
    llvm::function_ref<cir::GlobalCtorDtorEntry(mlir::Attribute)> createXtor) {
  llvm::SmallVector<cir::GlobalCtorDtorEntry> globalXtors;
  if (auto attr =
          module->getDiscardableAttrOfType<mlir::ArrayAttr>(globalXtorName))
    for (mlir::Attribute element : attr)
      globalXtors.emplace_back(createXtor(element));

  if (globalXtors.empty())
    return;

  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToEnd(&module.getBodyRegion().back());

  // Create a global array llvm.global_ctors with element type of
  // struct { i32, ptr, ptr }
  cir::CIRDataLayout cirDataLayout(module);
  auto ctorPFTy = mlir::LLVM::LLVMPointerType::get(
      builder.getContext(), cirDataLayout.getProgramAddressSpace());
  llvm::SmallVector<mlir::Type> ctorStructFields;
  ctorStructFields.push_back(builder.getI32Type());
  ctorStructFields.push_back(ctorPFTy);
  ctorStructFields.push_back(ctorPFTy);

  auto ctorStructTy = mlir::LLVM::LLVMStructType::getLiteral(
      builder.getContext(), ctorStructFields);
  auto ctorStructArrayTy =
      mlir::LLVM::LLVMArrayType::get(ctorStructTy, globalXtors.size());

  mlir::Location loc = module.getLoc();
  auto newGlobalOp = mlir::LLVM::GlobalOp::create(
      builder, loc, ctorStructArrayTy, /*constant=*/false,
      mlir::LLVM::Linkage::Appending, llvmXtorName, mlir::Attribute());

  builder.createBlock(&newGlobalOp.getRegion());
  builder.setInsertionPointToEnd(newGlobalOp.getInitializerBlock());

  mlir::Value result =
      mlir::LLVM::UndefOp::create(builder, loc, ctorStructArrayTy);

  for (auto [index, xtorInfo] : llvm::enumerate(globalXtors)) {
    mlir::Value structInit =
        mlir::LLVM::UndefOp::create(builder, loc, ctorStructTy);
    mlir::Value initPriority = mlir::LLVM::ConstantOp::create(
        builder, loc, ctorStructFields[0], xtorInfo.priority);
    mlir::Value initFuncAddr = mlir::LLVM::AddressOfOp::create(
        builder, loc, ctorStructFields[1], xtorInfo.name);
    mlir::Value initAssociate =
        xtorInfo.associated.empty()
            ? mlir::LLVM::ZeroOp::create(builder, loc, ctorStructFields[2])
                  .getResult()
            : mlir::LLVM::AddressOfOp::create(builder, loc, ctorStructFields[2],
                                              xtorInfo.associated)
                  .getResult();
    // Literal zero makes the InsertValueOp::create ambiguous.
    llvm::SmallVector<int64_t> zero{0};
    structInit = mlir::LLVM::InsertValueOp::create(builder, loc, structInit,
                                                   initPriority, zero);
    structInit = mlir::LLVM::InsertValueOp::create(builder, loc, structInit,
                                                   initFuncAddr, 1);
    structInit = mlir::LLVM::InsertValueOp::create(builder, loc, structInit,
                                                   initAssociate, 2);
    result = mlir::LLVM::InsertValueOp::create(builder, loc, result, structInit,
                                               index);
  }

  mlir::LLVM::ReturnOp::create(builder, loc, result);
}

mlir::LogicalResult CIRToLLVMObjSizeOpLowering::matchAndRewrite(
    cir::ObjSizeOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type llvmResTy = getTypeConverter()->convertType(op.getType());
  mlir::Location loc = op->getLoc();

  mlir::IntegerType i1Ty = rewriter.getI1Type();

  auto i1Val = [&rewriter, &loc, &i1Ty](bool val) {
    return mlir::LLVM::ConstantOp::create(rewriter, loc, i1Ty, val);
  };

  replaceOpWithCallLLVMIntrinsicOp(rewriter, op, "llvm.objectsize", llvmResTy,
                                   {
                                       adaptor.getPtr(),
                                       i1Val(op.getMin()),
                                       i1Val(op.getNullunknown()),
                                       i1Val(op.getDynamic()),
                                   });

  return mlir::LogicalResult::success();
}

//===----------------------------------------------------------------------===//
// @llvm.global.annotations emission
//===----------------------------------------------------------------------===//

/// Annotation strings and arguments, shared by all annotations in a module.
struct LLVMAnnotationGlobals {
  explicit LLVMAnnotationGlobals(mlir::ModuleOp module) {
    assert(!cir::MissingFeatures::annotationConstantAddrSpace());
    auto asAttr = mlir::dyn_cast_if_present<mlir::IntegerAttr>(
        mlir::DataLayout(module).getGlobalMemorySpace());
    addrSpace = asAttr ? asAttr.getUInt() : 0;
  }

  unsigned addrSpace;
  llvm::StringMap<mlir::LLVM::GlobalOp> stringCache;
  llvm::StringMap<mlir::LLVM::GlobalOp> argStringCache;
  llvm::MapVector<mlir::ArrayAttr, mlir::LLVM::GlobalOp> argsCache;
};

namespace {
constexpr StringRef llvmMetadataSectionName = "llvm.metadata";

/// Get-or-create a private constant string global in the llvm.metadata
/// section, deduplicated by string content.
mlir::LLVM::GlobalOp
getOrCreateAnnotationStringGlobal(mlir::OpBuilder &builder, mlir::Location loc,
                                  mlir::ModuleOp module, llvm::StringRef str,
                                  llvm::StringMap<mlir::LLVM::GlobalOp> &cache,
                                  bool isArg, unsigned addrSpace) {
  auto it = cache.find(str);
  if (it != cache.end())
    return it->second;

  auto i8Ty = mlir::IntegerType::get(module.getContext(), 8);
  auto arrayTy = mlir::LLVM::LLVMArrayType::get(i8Ty, str.size() + 1);
  std::string name = ".str";
  if (!cache.empty())
    name += "." + std::to_string(cache.size());
  name += ".annotation";
  if (isArg)
    name += ".arg";

  mlir::LLVM::GlobalOp strGlobal = mlir::LLVM::GlobalOp::create(
      builder, loc, arrayTy, /*isConstant=*/true, mlir::LLVM::Linkage::Private,
      name, mlir::StringAttr::get(module.getContext(), std::string(str) + '\0'),
      /*alignment=*/isArg ? 1 : 0, addrSpace);
  if (!isArg)
    strGlobal.setSection(llvmMetadataSectionName);
  strGlobal.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
  strGlobal.setDsoLocal(true);
  cache[str] = strGlobal;
  return strGlobal;
}

/// Get-or-create a private constant struct holding the annotation arguments,
/// deduplicated by ArrayAttr identity.
mlir::LLVM::GlobalOp getOrCreateAnnotationArgsVar(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::ModuleOp module,
    mlir::ArrayAttr argsAttr,
    llvm::StringMap<mlir::LLVM::GlobalOp> &argStringCache,
    llvm::MapVector<mlir::ArrayAttr, mlir::LLVM::GlobalOp> &argsCache,
    unsigned addrSpace) {
  auto it = argsCache.find(argsAttr);
  if (it != argsCache.end())
    return it->second;

  auto ptrTy =
      mlir::LLVM::LLVMPointerType::get(builder.getContext(), addrSpace);

  llvm::SmallVector<mlir::Type> fieldTypes;
  for (mlir::Attribute arg : argsAttr) {
    if (mlir::isa<mlir::StringAttr>(arg))
      fieldTypes.push_back(ptrTy);
    else if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(arg))
      fieldTypes.push_back(intAttr.getType());
    else
      llvm_unreachable("Unsupported annotation arg type");
  }

  auto structTy =
      mlir::LLVM::LLVMStructType::getLiteral(builder.getContext(), fieldTypes);
  std::string name = ".args";
  if (!argsCache.empty())
    name += "." + std::to_string(argsCache.size());
  name += ".annotation";

  mlir::LLVM::GlobalOp argsGlobal = mlir::LLVM::GlobalOp::create(
      builder, loc, structTy, /*isConstant=*/true, mlir::LLVM::Linkage::Private,
      name, mlir::Attribute(), /*alignment=*/0, addrSpace);
  argsGlobal.setSection(llvmMetadataSectionName);
  argsGlobal.setUnnamedAddr(mlir::LLVM::UnnamedAddr::Global);
  argsGlobal.setDsoLocal(true);

  // Build the initializer block.
  argsGlobal.getRegion().push_back(new mlir::Block());
  mlir::OpBuilder initBuilder(module.getContext());
  initBuilder.setInsertionPointToEnd(argsGlobal.getInitializerBlock());

  mlir::Value structInit =
      mlir::LLVM::UndefOp::create(initBuilder, loc, structTy);
  for (auto [idx, arg] : llvm::enumerate(argsAttr)) {
    if (auto strArg = mlir::dyn_cast<mlir::StringAttr>(arg)) {
      mlir::LLVM::GlobalOp strGlobal = getOrCreateAnnotationStringGlobal(
          builder, loc, module, strArg.getValue(), argStringCache,
          /*isArg=*/true, addrSpace);
      mlir::LLVM::AddressOfOp strAddr = mlir::LLVM::AddressOfOp::create(
          initBuilder, loc, ptrTy, strGlobal.getSymName());
      structInit = mlir::LLVM::InsertValueOp::create(initBuilder, loc,
                                                     structInit, strAddr, idx);
    } else if (auto intArg = mlir::dyn_cast<mlir::IntegerAttr>(arg)) {
      mlir::LLVM::ConstantOp intConst = mlir::LLVM::ConstantOp::create(
          initBuilder, loc, intArg.getType(), intArg.getValue());
      structInit = mlir::LLVM::InsertValueOp::create(initBuilder, loc,
                                                     structInit, intConst, idx);
    } else {
      llvm_unreachable("Unsupported annotation arg type");
    }
  }
  mlir::LLVM::ReturnOp::create(initBuilder, loc, structInit);

  argsCache[argsAttr] = argsGlobal;
  return argsGlobal;
}

/// Resolve a possibly-fused MLIR Location to a FileLineColLoc, returning
/// {filename, line}. Returns {empty, 0} if no usable file location is found.
std::pair<llvm::StringRef, unsigned> extractFileLine(mlir::Location loc) {
  mlir::Location resolved = loc;
  if (auto fused = mlir::dyn_cast<mlir::FusedLoc>(resolved)) {
    if (!fused.getLocations().empty())
      resolved = fused.getLocations()[0];
  }
  if (auto fl = mlir::dyn_cast<mlir::FileLineColLoc>(resolved))
    return {fl.getFilename().getValue(), fl.getLine()};
  return {"", 0};
}

/// The name, file, line, and args operands of the llvm.*annotation intrinsics.
struct AnnotationOperands {
  mlir::Value name, file, line, args;
};
AnnotationOperands getAnnotationOperands(mlir::OpBuilder &builder,
                                         mlir::Location loc,
                                         cir::AnnotationAttr annotation,
                                         LLVMAnnotationGlobals &globals) {
  auto module = builder.getInsertionBlock()
                    ->getParentOp()
                    ->getParentOfType<mlir::ModuleOp>();
  auto [filename, line] = extractFileLine(loc);
  mlir::ArrayAttr args = annotation.getArgs();
  mlir::LLVM::GlobalOp nameGlobal, fileGlobal, argsGlobal;
  {
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(module.getBody());
    nameGlobal = getOrCreateAnnotationStringGlobal(
        builder, loc, module, annotation.getName().getValue(),
        globals.stringCache, /*isArg=*/false, globals.addrSpace);
    fileGlobal = getOrCreateAnnotationStringGlobal(
        builder, loc, module, filename, globals.stringCache, /*isArg=*/false,
        globals.addrSpace);
    if (args && !args.empty())
      argsGlobal = getOrCreateAnnotationArgsVar(
          builder, loc, module, args, globals.argStringCache, globals.argsCache,
          globals.addrSpace);
  }

  auto ptrTy =
      mlir::LLVM::LLVMPointerType::get(builder.getContext(), globals.addrSpace);
  AnnotationOperands ops;
  ops.name = mlir::LLVM::AddressOfOp::create(builder, loc, ptrTy,
                                             nameGlobal.getSymName());
  ops.file = mlir::LLVM::AddressOfOp::create(builder, loc, ptrTy,
                                             fileGlobal.getSymName());
  ops.line =
      mlir::LLVM::ConstantOp::create(builder, loc, builder.getI32Type(), line);
  if (argsGlobal)
    ops.args = mlir::LLVM::AddressOfOp::create(builder, loc, ptrTy,
                                               argsGlobal.getSymName());
  else
    ops.args = mlir::LLVM::ZeroOp::create(builder, loc, ptrTy);
  return ops;
}
} // namespace

mlir::LogicalResult CIRToLLVMVarAnnotationOpLowering::matchAndRewrite(
    cir::VarAnnotationOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  AnnotationOperands ops = getAnnotationOperands(
      rewriter, op.getLoc(), op.getAnnotation(), annotationGlobals);
  rewriter.replaceOpWithNewOp<mlir::LLVM::VarAnnotation>(
      op, adaptor.getAddr(), ops.name, ops.file, ops.line, ops.args);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMPtrAnnotationOpLowering::matchAndRewrite(
    cir::PtrAnnotationOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  AnnotationOperands ops = getAnnotationOperands(
      rewriter, op.getLoc(), op.getAnnotation(), annotationGlobals);
  rewriter.replaceOpWithNewOp<mlir::LLVM::PtrAnnotation>(
      op, adaptor.getAddr().getType(), adaptor.getAddr(), ops.name, ops.file,
      ops.line, ops.args);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAnnotationOpLowering::matchAndRewrite(
    cir::AnnotationOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  AnnotationOperands ops = getAnnotationOperands(
      rewriter, op.getLoc(), op.getAnnotation(), annotationGlobals);
  rewriter.replaceOpWithNewOp<mlir::LLVM::Annotation>(
      op, adaptor.getValue().getType(), adaptor.getValue(), ops.name, ops.file,
      ops.line);
  return mlir::success();
}

void ConvertCIRToLLVMPass::collectGlobalAnnotations(mlir::ModuleOp module) {
  auto handleArray = [&](mlir::StringAttr symName, mlir::ArrayAttr arr,
                         mlir::Location loc) {
    if (!arr)
      return;
    for (mlir::Attribute a : arr)
      if (auto annot = mlir::dyn_cast<cir::AnnotationAttr>(a))
        collectedAnnotations.emplace_back(symName, annot, loc);
  };

  // Walk in IR order: GlobalOps first (they appear before functions in the
  // module body), then FuncOps. This matches OGCG's emission order.
  module.walk([&](cir::GlobalOp op) {
    handleArray(op.getSymNameAttr(), op.getAnnotationsAttr(), op.getLoc());
  });
  module.walk([&](cir::FuncOp op) {
    handleArray(op.getSymNameAttr(), op.getAnnotationsAttr(), op.getLoc());
  });
}

void ConvertCIRToLLVMPass::buildGlobalAnnotationsVar(
    mlir::ModuleOp module, LLVMAnnotationGlobals &annotationGlobals) {
  if (collectedAnnotations.empty())
    return;

  mlir::MLIRContext *ctx = module.getContext();
  mlir::OpBuilder builder(ctx);
  builder.setInsertionPointToEnd(&module.getBodyRegion().back());

  unsigned addrSpace = annotationGlobals.addrSpace;
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(ctx, addrSpace);
  auto i32Ty = builder.getI32Type();

  // Each entry: { ptr, ptr, ptr, i32, ptr }.
  auto entryTy = mlir::LLVM::LLVMStructType::getLiteral(
      ctx, {ptrTy, ptrTy, ptrTy, i32Ty, ptrTy});
  auto arrayTy =
      mlir::LLVM::LLVMArrayType::get(entryTy, collectedAnnotations.size());

  mlir::Location moduleLoc = module.getLoc();
  auto annotationsGlobal = mlir::LLVM::GlobalOp::create(
      builder, moduleLoc, arrayTy, /*isConstant=*/false,
      mlir::LLVM::Linkage::Appending, "llvm.global.annotations",
      mlir::Attribute(), /*alignment=*/0, addrSpace);
  annotationsGlobal.setSection(llvmMetadataSectionName);

  // Strings/args constants must come *before* @llvm.global.annotations to
  // match OGCG output order. Insert them just before the annotations global.
  mlir::OpBuilder constsBuilder(ctx);
  constsBuilder.setInsertionPoint(annotationsGlobal);

  llvm::StringMap<mlir::LLVM::GlobalOp> &stringCache =
      annotationGlobals.stringCache;
  llvm::StringMap<mlir::LLVM::GlobalOp> &argStringCache =
      annotationGlobals.argStringCache;
  llvm::MapVector<mlir::ArrayAttr, mlir::LLVM::GlobalOp> &argsCache =
      annotationGlobals.argsCache;

  // Build the initializer block of @llvm.global.annotations.
  annotationsGlobal.getRegion().push_back(new mlir::Block());
  mlir::OpBuilder initBuilder(ctx);
  initBuilder.setInsertionPointToEnd(annotationsGlobal.getInitializerBlock());

  mlir::Value arrayVal =
      mlir::LLVM::UndefOp::create(initBuilder, moduleLoc, arrayTy);

  for (auto [idx, entry] : llvm::enumerate(collectedAnnotations)) {
    mlir::Value entryVal =
        mlir::LLVM::UndefOp::create(initBuilder, moduleLoc, entryTy);

    // Field 0: ptr to the annotated symbol. (Literal zero is ambiguous on
    // InsertValueOp::create, wrap in a SmallVector.)
    llvm::SmallVector<int64_t> zero{0};
    unsigned symAddrSpace = 0;
    if (auto global = mlir::dyn_cast_if_present<mlir::LLVM::GlobalOp>(
            mlir::SymbolTable::lookupSymbolIn(module, entry.symName)))
      symAddrSpace = global.getAddrSpace();
    mlir::Value symAddr = mlir::LLVM::AddressOfOp::create(
        initBuilder, moduleLoc,
        mlir::LLVM::LLVMPointerType::get(ctx, symAddrSpace),
        entry.symName.getValue());
    if (symAddrSpace != addrSpace)
      symAddr = mlir::LLVM::AddrSpaceCastOp::create(initBuilder, moduleLoc,
                                                    ptrTy, symAddr);
    entryVal = mlir::LLVM::InsertValueOp::create(initBuilder, moduleLoc,
                                                 entryVal, symAddr, zero);

    // Field 1: ptr to the annotation name string.
    mlir::LLVM::GlobalOp nameGlobal = getOrCreateAnnotationStringGlobal(
        constsBuilder, moduleLoc, module, entry.annotation.getName().getValue(),
        stringCache, /*isArg=*/false, addrSpace);
    mlir::LLVM::AddressOfOp nameAddr = mlir::LLVM::AddressOfOp::create(
        initBuilder, moduleLoc, ptrTy, nameGlobal.getSymName());
    entryVal = mlir::LLVM::InsertValueOp::create(initBuilder, moduleLoc,
                                                 entryVal, nameAddr, 1);

    // Fields 2 and 3: ptr to filename string and line number.
    auto [filename, line] = extractFileLine(entry.loc);
    mlir::LLVM::GlobalOp fileGlobal = getOrCreateAnnotationStringGlobal(
        constsBuilder, moduleLoc, module, filename, stringCache,
        /*isArg=*/false, addrSpace);
    mlir::LLVM::AddressOfOp fileAddr = mlir::LLVM::AddressOfOp::create(
        initBuilder, moduleLoc, ptrTy, fileGlobal.getSymName());
    entryVal = mlir::LLVM::InsertValueOp::create(initBuilder, moduleLoc,
                                                 entryVal, fileAddr, 2);
    mlir::LLVM::ConstantOp lineConst =
        mlir::LLVM::ConstantOp::create(initBuilder, moduleLoc, i32Ty, line);
    entryVal = mlir::LLVM::InsertValueOp::create(initBuilder, moduleLoc,
                                                 entryVal, lineConst, 3);

    // Field 4: ptr to args, or null if none.
    mlir::ArrayAttr args = entry.annotation.getArgs();
    mlir::Value argsField;
    if (!args || args.empty()) {
      argsField = mlir::LLVM::ZeroOp::create(initBuilder, moduleLoc, ptrTy);
    } else {
      mlir::LLVM::GlobalOp argsGlobal =
          getOrCreateAnnotationArgsVar(constsBuilder, moduleLoc, module, args,
                                       argStringCache, argsCache, addrSpace);
      argsField = mlir::LLVM::AddressOfOp::create(initBuilder, moduleLoc, ptrTy,
                                                  argsGlobal.getSymName());
    }
    entryVal = mlir::LLVM::InsertValueOp::create(initBuilder, moduleLoc,
                                                 entryVal, argsField, 4);

    arrayVal = mlir::LLVM::InsertValueOp::create(initBuilder, moduleLoc,
                                                 arrayVal, entryVal, idx);
  }

  mlir::LLVM::ReturnOp::create(initBuilder, moduleLoc, arrayVal);
}

void ConvertCIRToLLVMPass::resolveBlockAddressOp(
    LLVMBlockAddressInfo &blockInfoAddr) {

  mlir::ModuleOp module = getOperation();
  mlir::OpBuilder opBuilder(module.getContext());
  for (auto &[blockAddOp, blockInfo] :
       blockInfoAddr.getUnresolvedBlockAddress()) {
    mlir::LLVM::BlockTagOp resolvedLabel =
        blockInfoAddr.lookupBlockTag(blockInfo);
    assert(resolvedLabel && "expected BlockTagOp to already be emitted");
    mlir::FlatSymbolRefAttr fnSym = blockInfo.getFunc();
    auto blkAddTag = mlir::LLVM::BlockAddressAttr::get(
        opBuilder.getContext(), fnSym, resolvedLabel.getTagAttr());
    blockAddOp.setBlockAddrAttr(blkAddTag);
  }
  blockInfoAddr.clearUnresolvedMap();
}

namespace {
/// Converts a `#cir.loop_hint` to the `llvm.loop_annotation` that lowers to the
/// same `!llvm.loop` metadata as classic codegen's `LoopInfo::createMetadata`.
/// Each `create*` function below corresponds to the function of the same name
/// in CGLoopInfo.cpp, and the transformations are chained in the same order:
/// full unroll, distribute, vectorize, unroll-and-jam, partial unroll, and
/// pipelining. A hint that has to be applied after an earlier transformation
/// goes into that transformation's follow-up.
class LoopHintConverter {
public:
  LoopHintConverter(mlir::Builder builder, cir::LoopHintAttr hints)
      : builder(builder), hints(hints) {}

  /// Returns the annotation of the loop. Like classic codegen, a loop that has
  /// hints always gets a node of its own, even when it has no properties, as
  /// is the case for a loop that is jammed into its parent. \p loopID makes the
  /// annotation unique to one loop.
  mlir::LLVM::LoopAnnotationAttr convert(mlir::DistinctAttr loopID) {
    Fields props;
    props.mustProgress = hints.getMustProgress() != nullptr;
    props.licmDisabled = hints.getLicmDisabled() != nullptr;
    props.codeAlign = hints.getCodeAlign();

    // TODO(cir): `parallel` needs an access group on the memory operations of
    // the loop, which the LLVM dialect's loop annotation refers to.
    assert(!cir::MissingFeatures::loopParallelAccesses());

    bool hasTransforms = false;
    return createFullUnroll(props, hasTransforms)
        .toAttr(builder.getContext(), loopID);
  }

private:
  /// The properties of one `!llvm.loop` node (or one of its follow-ups). Each
  /// member maps to the member of the LLVM dialect's loop annotation that is
  /// named in the comment.
  struct Fields {
    bool mustProgress = false;   // mustProgress
    bool licmDisabled = false;   // licm.disable
    uint32_t codeAlign = 0;      // align
    mlir::BoolAttr isVectorized; // isVectorized

    mlir::BoolAttr vectorizeDisable;   // vectorize.disable (negated)
    mlir::BoolAttr vectorizePredicate; // vectorize.predicateEnable
    mlir::BoolAttr vectorizeScalable;  // vectorize.scalableEnable
    mlir::IntegerAttr vectorizeWidth;  // vectorize.width
    mlir::LLVM::LoopAnnotationAttr vectorizeFollowup;
    mlir::IntegerAttr interleaveCount; // interleave.count

    mlir::BoolAttr unrollDisable; // unroll.disable (enable if false)
    mlir::IntegerAttr unrollCount;
    mlir::BoolAttr unrollFull;
    mlir::LLVM::LoopAnnotationAttr unrollFollowup;

    mlir::BoolAttr unrollAndJamDisable;
    mlir::IntegerAttr unrollAndJamCount;
    mlir::LLVM::LoopAnnotationAttr unrollAndJamFollowup;
    mlir::LLVM::LoopAnnotationAttr unrollAndJamFollowupInner;

    mlir::BoolAttr distributeDisable;
    mlir::LLVM::LoopAnnotationAttr distributeFollowup;

    mlir::BoolAttr pipelineDisable;
    mlir::IntegerAttr pipelineInterval;

    /// Add the properties of \p other that are not already set.
    void merge(const Fields &other) {
      mustProgress |= other.mustProgress;
      licmDisabled |= other.licmDisabled;
      if (!codeAlign)
        codeAlign = other.codeAlign;
      auto take = [](auto &mine, auto theirs) {
        if (!mine)
          mine = theirs;
      };
      take(isVectorized, other.isVectorized);
      take(vectorizeDisable, other.vectorizeDisable);
      take(vectorizePredicate, other.vectorizePredicate);
      take(vectorizeScalable, other.vectorizeScalable);
      take(vectorizeWidth, other.vectorizeWidth);
      take(vectorizeFollowup, other.vectorizeFollowup);
      take(interleaveCount, other.interleaveCount);
      take(unrollDisable, other.unrollDisable);
      take(unrollCount, other.unrollCount);
      take(unrollFull, other.unrollFull);
      take(unrollFollowup, other.unrollFollowup);
      take(unrollAndJamDisable, other.unrollAndJamDisable);
      take(unrollAndJamCount, other.unrollAndJamCount);
      take(unrollAndJamFollowup, other.unrollAndJamFollowup);
      take(unrollAndJamFollowupInner, other.unrollAndJamFollowupInner);
      take(distributeDisable, other.distributeDisable);
      take(distributeFollowup, other.distributeFollowup);
      take(pipelineDisable, other.pipelineDisable);
      take(pipelineInterval, other.pipelineInterval);
    }

    mlir::LLVM::LoopAnnotationAttr
    toAttr(mlir::MLIRContext *ctx, mlir::DistinctAttr loopID = {}) const {
      using namespace mlir::LLVM;
      LoopVectorizeAttr vectorize;
      if (vectorizeDisable || vectorizePredicate || vectorizeScalable ||
          vectorizeWidth || vectorizeFollowup)
        vectorize = LoopVectorizeAttr::get(
            ctx, vectorizeDisable, vectorizePredicate, vectorizeScalable,
            vectorizeWidth, /*fpUnsafeEnable=*/{}, /*followupVectorized=*/{},
            /*followupEpilogue=*/{}, vectorizeFollowup);

      LoopInterleaveAttr interleave;
      if (interleaveCount)
        interleave = LoopInterleaveAttr::get(ctx, interleaveCount);

      LoopUnrollAttr unroll;
      if (unrollDisable || unrollCount || unrollFull || unrollFollowup)
        unroll = LoopUnrollAttr::get(ctx, unrollDisable, unrollCount,
                                     /*runtimeDisable=*/{}, unrollFull,
                                     /*followupUnrolled=*/{},
                                     /*followupRemainder=*/{}, unrollFollowup);

      LoopUnrollAndJamAttr unrollAndJam;
      if (unrollAndJamDisable || unrollAndJamCount || unrollAndJamFollowup ||
          unrollAndJamFollowupInner)
        unrollAndJam = LoopUnrollAndJamAttr::get(
            ctx, unrollAndJamDisable, unrollAndJamCount,
            /*followupOuter=*/unrollAndJamFollowup,
            /*followupInner=*/unrollAndJamFollowupInner,
            /*followupRemainderOuter=*/{}, /*followupRemainderInner=*/{},
            /*followupAll=*/{});

      LoopLICMAttr licm;
      if (licmDisabled)
        licm = LoopLICMAttr::get(ctx, mlir::BoolAttr::get(ctx, true),
                                 /*versioningDisable=*/{});

      LoopDistributeAttr distribute;
      if (distributeDisable || distributeFollowup)
        distribute = LoopDistributeAttr::get(
            ctx, distributeDisable, /*followupCoincident=*/{},
            /*followupSequential=*/{}, /*followupFallback=*/{},
            distributeFollowup);

      LoopPipelineAttr pipeline;
      if (pipelineDisable || pipelineInterval)
        pipeline =
            LoopPipelineAttr::get(ctx, pipelineDisable, pipelineInterval);

      // Missing startLoc/endLoc.
      assert(!cir::MissingFeatures::generateDebugInfo());
      return LoopAnnotationAttr::get(
          ctx, loopID, /*disableNonforced=*/{}, vectorize, interleave, unroll,
          unrollAndJam, licm, distribute, pipeline, /*peeled=*/{},
          /*unswitch=*/{},
          mustProgress ? mlir::BoolAttr::get(ctx, true) : mlir::BoolAttr(),
          isVectorized, codeAlign, /*startLoc=*/{}, /*endLoc=*/{},
          /*parallelAccesses=*/{});
    }
  };

  /// Builds a follow-up from the result of the next transformation.
  mlir::LLVM::LoopAnnotationAttr followup(const Fields &fields) const {
    return fields.toAttr(builder.getContext());
  }

  Fields createPipelining(const Fields &props, bool &hasTransforms) {
    std::optional<bool> enabled;
    if (hints.getPipelineDisabled())
      enabled = false;
    else if (hints.getPipelineInitiationInterval() != 0)
      enabled = true;

    Fields args = props;
    if (enabled != true) {
      if (enabled == false)
        args.pipelineDisable = builder.getBoolAttr(true);
      return args;
    }

    args.pipelineInterval =
        builder.getI32IntegerAttr(hints.getPipelineInitiationInterval());
    // No follow-up: this is the last transformation.
    hasTransforms = true;
    return args;
  }

  Fields createPartialUnroll(const Fields &props, bool &hasTransforms) {
    std::optional<cir::LoopUnrollMode> mode = hints.getUnroll();
    std::optional<bool> enabled;
    if (mode == cir::LoopUnrollMode::Disable)
      enabled = false;
    else if (mode == cir::LoopUnrollMode::Full)
      enabled = std::nullopt;
    else if (mode || hints.getUnrollCount() != 0)
      enabled = true;

    // createFullUnroll already disabled unrolling if that was requested.
    if (enabled != true)
      return createPipelining(props, hasTransforms);

    // Don't unroll an already unrolled loop.
    Fields followupProps = props;
    followupProps.unrollDisable = builder.getBoolAttr(true);
    bool followupHasTransforms = false;
    Fields next = createPipelining(followupProps, followupHasTransforms);

    Fields args = props;
    if (hints.getUnrollCount() > 0)
      args.unrollCount = builder.getI32IntegerAttr(hints.getUnrollCount());
    if (mode == cir::LoopUnrollMode::Enable)
      args.unrollDisable = builder.getBoolAttr(false);
    if (followupHasTransforms)
      args.unrollFollowup = followup(next);

    hasTransforms = true;
    return args;
  }

  Fields createUnrollAndJam(const Fields &props, bool &hasTransforms) {
    std::optional<cir::LoopUnrollMode> mode = hints.getUnrollAndJam();
    std::optional<bool> enabled;
    if (mode == cir::LoopUnrollMode::Disable)
      enabled = false;
    else if (mode == cir::LoopUnrollMode::Enable ||
             hints.getUnrollAndJamCount() != 0)
      enabled = true;

    if (enabled != true) {
      Fields newProps = props;
      if (enabled == false)
        newProps.unrollAndJamDisable = builder.getBoolAttr(true);
      return createPartialUnroll(newProps, hasTransforms);
    }

    Fields followupProps = props;
    followupProps.unrollAndJamDisable = builder.getBoolAttr(true);
    bool followupHasTransforms = false;
    Fields next = createPartialUnroll(followupProps, followupHasTransforms);

    Fields args = props;
    if (hints.getUnrollAndJamCount() > 0)
      args.unrollAndJamCount =
          builder.getI32IntegerAttr(hints.getUnrollAndJamCount());
    if (mode == cir::LoopUnrollMode::Enable)
      args.unrollAndJamDisable = builder.getBoolAttr(false);
    if (followupHasTransforms)
      args.unrollAndJamFollowup = followup(next);

    // CIR codegen has already split the hints of the first loop inside of this
    // one into the ones before and after the jam, like classic codegen does,
    // so the latter are what is left to do to that loop after the jam. When it
    // was vectorized before, which the hints say, it must not be again.
    if (cir::LoopHintAttr inner = hints.getUnrollAndJamInnerHints()) {
      Fields innerProps;
      if (inner.getVectorized())
        innerProps.isVectorized = builder.getBoolAttr(true);
      bool innerHasTransforms = false;
      Fields innerFields =
          LoopHintConverter(builder, inner)
              .createFullUnroll(innerProps, innerHasTransforms);
      if (innerHasTransforms)
        args.unrollAndJamFollowupInner = followup(innerFields);
    }

    hasTransforms = true;
    return args;
  }

  Fields createVectorize(const Fields &props, bool &hasTransforms) {
    mlir::BoolAttr vectorize = hints.getVectorizeEnable();
    bool vectorizeOn = vectorize && vectorize.getValue();
    bool vectorizeOff = vectorize && !vectorize.getValue();

    mlir::BoolAttr predicate = hints.getVectorizePredicate();
    mlir::BoolAttr scalable = hints.getVectorizeScalable();
    uint32_t width = hints.getVectorizeWidth();

    // Vectorization that is explicitly disabled has no other vectorization
    // hints that apply, and it is kept in the properties of what follows.
    if (vectorizeOff) {
      Fields newProps = props;
      newProps.vectorizeDisable = builder.getBoolAttr(true);
      return createUnrollAndJam(newProps, hasTransforms);
    }

    bool enabled = vectorizeOn || predicate || scalable ||
                   hints.getInterleaveCount() != 0 || width != 0;
    if (!enabled)
      return createUnrollAndJam(props, hasTransforms);

    Fields args = props;
    bool predicateEnabled = predicate && predicate.getValue();
    if (predicate)
      args.vectorizePredicate = predicate;
    if (width > 0)
      args.vectorizeWidth = builder.getI32IntegerAttr(width);
    if (scalable)
      args.vectorizeScalable = scalable;
    if (hints.getInterleaveCount() > 0)
      args.interleaveCount =
          builder.getI32IntegerAttr(hints.getInterleaveCount());

    // vectorize.enable is set if:
    // 1) loop hint vectorize.enable is set, or
    // 2) it is implied when vectorize.predicate is set, or
    // 3) it is implied when vectorize.width is set to a value > 1
    // 4) it is implied when vectorize.scalable.enable is true
    // 5) it is implied when vectorize.width is unset (0) and the user
    //    explicitly requested fixed-width vectorization, i.e.
    //    vectorize.scalable.enable is false.
    bool vectorizeEnabled = false;
    if (vectorizeOn || (predicateEnabled && width != 1) || width > 1 ||
        (scalable && scalable.getValue()) ||
        (scalable && !scalable.getValue() && width != 1)) {
      vectorizeEnabled = true;
      args.vectorizeDisable = builder.getBoolAttr(false);
    }

    // Apply all loop properties to the vectorized loop. If vectorization is
    // not explicitly enabled, the follow-up is merged into this node instead,
    // which would duplicate the properties.
    Fields followupProps;
    if (vectorizeEnabled)
      followupProps = props;
    // Don't vectorize an already vectorized loop.
    followupProps.isVectorized = builder.getBoolAttr(true);

    bool followupHasTransforms = false;
    Fields next = createUnrollAndJam(followupProps, followupHasTransforms);
    if (followupHasTransforms) {
      if (vectorizeEnabled)
        args.vectorizeFollowup = followup(next);
      else
        args.merge(next);
    }

    hasTransforms = true;
    return args;
  }

  Fields createDistribute(const Fields &props, bool &hasTransforms) {
    mlir::BoolAttr mode = hints.getDistribute();
    if (!mode || !mode.getValue()) {
      Fields newProps = props;
      if (mode)
        newProps.distributeDisable = builder.getBoolAttr(true);
      return createVectorize(newProps, hasTransforms);
    }

    bool followupHasTransforms = false;
    Fields next = createVectorize(props, followupHasTransforms);

    Fields args = props;
    args.distributeDisable = builder.getBoolAttr(false);
    if (followupHasTransforms)
      args.distributeFollowup = followup(next);

    hasTransforms = true;
    return args;
  }

  Fields createFullUnroll(const Fields &props, bool &hasTransforms) {
    std::optional<cir::LoopUnrollMode> mode = hints.getUnroll();
    if (mode != cir::LoopUnrollMode::Full) {
      Fields newProps = props;
      if (mode == cir::LoopUnrollMode::Disable)
        newProps.unrollDisable = builder.getBoolAttr(true);
      return createDistribute(newProps, hasTransforms);
    }

    Fields args = props;
    args.unrollFull = builder.getBoolAttr(true);
    // No follow-up: there is no loop after full unrolling.
    hasTransforms = true;
    return args;
  }

  mlir::Builder builder;
  cir::LoopHintAttr hints;
};
} // namespace

/// Returns the annotation for a loop back edge, or null if it has no hints. The
/// back edges of a loop share \p loopId, so they share the annotation as well.
static mlir::LLVM::LoopAnnotationAttr
lowerLoopHints(mlir::ConversionPatternRewriter &rewriter,
               cir::LoopHintAttr hints, mlir::DistinctAttr loopId) {
  if (!hints)
    return {};
  return LoopHintConverter(rewriter, hints).convert(loopId);
}

void ConvertCIRToLLVMPass::processCIRAttrs(mlir::ModuleOp module,
                                           LLVMTBAALowering &tbaaLowering) {
  // Lower the module attributes to LLVM equivalents.
  if (mlir::Attribute tripleAttr =
          module->getAttr(cir::CIRDialect::getTripleAttrName()))
    module->setAttr(mlir::LLVM::LLVMDialect::getTargetTripleAttrName(),
                    tripleAttr);

  if (mlir::Attribute asmAttr =
          module->getAttr(cir::CIRDialect::getModuleLevelAsmAttrName()))
    module->setAttr(mlir::LLVM::LLVMDialect::getModuleLevelAsmAttrName(),
                    asmAttr);

  if (auto framePointerAttr = module->getAttrOfType<cir::FramePointerKindAttr>(
          cir::CIRDialect::getModuleFramePointerAttrName())) {
    mlir::OpBuilder builder(module.getContext());
    builder.setInsertionPointToEnd(module.getBody());
    auto flag = mlir::LLVM::ModuleFlagAttr::get(
        module.getContext(), mlir::LLVM::ModFlagBehavior::Max,
        builder.getStringAttr("frame-pointer"),
        builder.getI32IntegerAttr(static_cast<int32_t>(
            convertFramePointerKindToLLVMIR(framePointerAttr.getValue()))));
    mlir::LLVM::ModuleFlagsOp::create(builder, module.getLoc(),
                                      builder.getArrayAttr({flag}));
  }

  if (auto errnoTag = module->getAttrOfType<cir::TBAATagAttr>(
          cir::CIRDialect::getErrnoTBAAAttrName()))
    module->setAttr(cir::CIRDialect::getErrnoTBAAAttrName(),
                    tbaaLowering.lowerTagAttr(errnoTag));

  lowerOpenCLModuleMetadataAttrs(module);
}

static bool isDirectScalarForUnloweredCC(mlir::Type ty) {
  if (auto intTy = mlir::dyn_cast<cir::IntType>(ty)) {
    if (intTy.isBitInt())
      return false;
    unsigned width = intTy.getWidth();
    return width == 32 || width == 64;
  }
  return mlir::isa<cir::SingleType, cir::DoubleType, cir::PointerType>(ty);
}

static bool requiresABIClassificationWithoutPass(cir::CallingConv cc) {
  switch (cc) {
  case cir::CallingConv::Win64:
  case cir::CallingConv::X86_64_SysV:
  case cir::CallingConv::X86_VectorCall:
  case cir::CallingConv::AArch64VectorCall:
  case cir::CallingConv::PreserveMost:
  case cir::CallingConv::PreserveAll:
  case cir::CallingConv::PreserveNone:
    return true;
  default:
    return false;
  }
}

static bool isTrivialDirectSignature(mlir::Type retTy, mlir::TypeRange argTys,
                                     bool isVarArg) {
  if (isVarArg)
    return false;
  if (!mlir::isa<cir::VoidType>(retTy) && !isDirectScalarForUnloweredCC(retTy))
    return false;
  return llvm::all_of(argTys, isDirectScalarForUnloweredCC);
}

static mlir::LogicalResult verifyUnloweredCallingConvs(mlir::ModuleOp module) {
  mlir::SymbolTableCollection symbolTables;

  bool failed = false;
  module.walk(
      [&](cir::FuncOp func) {
        if (!func.isDeclaration() && func.getRequiresCallConvLowering() &&
            requiresABIClassificationWithoutPass(func.getCallingConv())) {
          cir::FuncType fnTy = func.getFunctionType();
          if (!isTrivialDirectSignature(fnTy.getReturnType(), fnTy.getInputs(),
                                        fnTy.isVarArg())) {
            func.emitOpError()
                << "calling convention not yet implemented for this signature "
                   "without CallConvLowering";
            failed = true;
          }
        }
        func.walk([&](cir::CIRCallOpInterface call) {
          if (!requiresABIClassificationWithoutPass(call.getCallingConv()))
            return;
          mlir::Type retTy;
          bool isVarArg = false;
          if (call.isIndirect()) {
            if (!func.getRequiresCallConvLowering())
              return;
            auto fnTy = mlir::cast<cir::FuncType>(
                mlir::cast<cir::PointerType>(call.getIndirectCall().getType())
                    .getPointee());
            retTy = fnTy.getReturnType();
            isVarArg = fnTy.isVarArg();
          } else {
            auto symAttr = call->getAttrOfType<mlir::FlatSymbolRefAttr>(
                cir::CIRDialect::getCalleeAttrName());
            cir::FuncOp callee =
                symAttr ? symbolTables.lookupNearestSymbolFrom<cir::FuncOp>(
                              call, symAttr)
                        : cir::FuncOp();
            if (!callee || !callee.getRequiresCallConvLowering())
              return;
            retTy = call->getNumResults()
                        ? call->getResult(0).getType()
                        : cir::VoidType::get(module.getContext());
            isVarArg = callee.getFunctionType().isVarArg();
          }
          if (!isTrivialDirectSignature(retTy, call.getArgOperands().getTypes(),
                                        isVarArg)) {
            call->emitOpError()
                << "calling convention not yet implemented for this signature "
                   "without CallConvLowering";
            failed = true;
          }
        });
      });
  return mlir::failure(failed);
}

namespace {
/// Convert the kernel operands of gpu.launch_func to the types expected by the
/// converted kernel signature.
struct GPULaunchFuncOperandLowering : public mlir::ConversionPattern {
  GPULaunchFuncOperandLowering(const mlir::TypeConverter &converter,
                               mlir::MLIRContext *ctx)
      : ConversionPattern(converter, "gpu.launch_func", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op, llvm::ArrayRef<mlir::Value> operands,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    rewriter.modifyOpInPlace(op,
                             [operands, &op] { op->setOperands(operands); });
    return mlir::success();
  }
};
} // namespace

void ConvertCIRToLLVMPass::runOnOperation() {
  llvm::TimeTraceScope scope("Convert CIR to LLVM Pass");

  mlir::ModuleOp module = getOperation();
  // CIR type of each symbol before lowering, for lookups that find the
  // already-lowered LLVM symbol after replacement. This must cover every
  // symbol kind that can be replaced: a kind missing from this loop
  // quietly falls back to the adjusted LLVM type in readers (here and in
  // LoweringHelpers).
  // Aliases are covered: they are GlobalOp and FuncOp ops with an
  // aliasee, not separate symbol kinds.
  CIRPreConversionTypeMap preConversionTypes;
  module.walk<mlir::WalkOrder::PreOrder>(
      [&](mlir::Operation *op) -> mlir::WalkResult {
        if (auto globalOp = mlir::dyn_cast<cir::GlobalOp>(op))
          preConversionTypes[globalOp] = globalOp.getSymType();
        else if (auto funcOp = mlir::dyn_cast<cir::FuncOp>(op))
          preConversionTypes[funcOp] = funcOp.getFunctionType();
        else if (op->hasTrait<mlir::OpTrait::SymbolTable>())
          return mlir::WalkResult::advance();
        return mlir::WalkResult::skip();
      });
  if (mlir::failed(verifyUnloweredCallingConvs(module))) {
    signalPassFailure();
    return;
  }
  mlir::DataLayout dl(module);
  mlir::LLVMTypeConverter converter(&getContext());
  prepareTypeConverter(converter, dl, usesRelativeVTables(module));

  /// Tracks the state required to lower CIR `LabelOp` and `BlockAddressOp`.
  /// Maps labels to their corresponding `BlockTagOp` and keeps bookkeeping
  /// of unresolved `BlockAddressOp`s until they are matched with the
  /// corresponding `BlockTagOp` in `resolveBlockAddressOp`.
  LLVMBlockAddressInfo blockInfoAddr;
  /// Cached symbol table collection used by call lowering patterns to avoid
  /// repeated O(M) module-wide symbol scans for every call site.
  mlir::SymbolTableCollection symbolTables;
  LLVMAnnotationGlobals annotationGlobals(module);
  LLVMTBAALowering tbaaLowering(module);
  mlir::RewritePatternSet patterns(&getContext());
  patterns.add<CIRToLLVMVarAnnotationOpLowering,
               CIRToLLVMPtrAnnotationOpLowering, CIRToLLVMAnnotationOpLowering>(
      converter, patterns.getContext(), dl, symbolTables, annotationGlobals);
  patterns.add<CIRToLLVMLoadOpLowering, CIRToLLVMStoreOpLowering,
               CIRToLLVMCopyOpLowering>(converter, patterns.getContext(), dl,
                                        symbolTables, tbaaLowering);
  patterns.add<CIRToLLVMBlockAddressOpLowering, CIRToLLVMLabelOpLowering>(
      converter, patterns.getContext(), dl, symbolTables, blockInfoAddr);
  patterns.add<CIRToLLVMGlobalOpLowering, CIRToLLVMConstantOpLowering>(
      converter, patterns.getContext(), dl, symbolTables, blockInfoAddr,
      preConversionTypes);

  patterns.add<
#define GET_LLVM_LOWERING_PATTERNS_LIST
#include "clang/CIR/Dialect/IR/CIRLowering.inc"
#undef GET_LLVM_LOWERING_PATTERNS_LIST
      >(converter, patterns.getContext(), dl, symbolTables);
  // Patterns reading replaced symbols take the pre-conversion type map.
  patterns
      .add<CIRToLLVMVTableAddrPointOpLowering, CIRToLLVMVTTAddrPointOpLowering>(
          converter, patterns.getContext(), dl, symbolTables,
          preConversionTypes);

  processCIRAttrs(module, tbaaLowering);

  // Collect annotation info from cir.func / cir.global before conversion;
  // the annotations attribute is filtered out during FuncOp/GlobalOp lowering.
  collectGlobalAnnotations(module);

  // Resolve constant printf strings while their producers are still CIR.
  annotateAMDGPUPrintfStrings(module, symbolTables);

  mlir::ConversionTarget target(getContext());
  target.addLegalOp<mlir::ModuleOp>();
  target.addLegalDialect<mlir::LLVM::LLVMDialect>();
  mlir::configureOpenMPToLLVMConversionLegality(target, converter);
  target.addLegalDialect<mlir::omp::OpenMPDialect>();
  mlir::populateOpenMPToLLVMConversionPatterns(converter, patterns);
  target.addIllegalDialect<mlir::BuiltinDialect, cir::CIRDialect,
                           mlir::func::FuncDialect>();
  // Kernels outlined from CIR keep CIR types in their signature and launch
  // operands; convert them so later GPU-to-LLVM lowerings see LLVM types.
  mlir::populateFunctionOpInterfaceTypeConversionPattern("gpu.func", patterns,
                                                         converter);
  patterns.add<GPULaunchFuncOperandLowering>(converter, &getContext());
  mlir::MLIRContext *ctx = &getContext();
  target.addDynamicallyLegalOp(
      mlir::OperationName("gpu.func", ctx), [&](mlir::Operation *op) {
        return converter.isSignatureLegal(mlir::cast<mlir::FunctionType>(
            mlir::cast<mlir::FunctionOpInterface>(op).getFunctionType()));
      });
  target.addDynamicallyLegalOp(
      mlir::OperationName("gpu.launch_func", ctx), [&](mlir::Operation *op) {
        return converter.isLegal(op->getOperandTypes());
      });

  llvm::SmallVector<mlir::Operation *> ops;
  ops.push_back(module);
  cir::collectUnreachable(module, ops);

  // One-shot conversion (no pattern rollback): rewrites materialize
  // immediately, skipping the IRRewrite/value-mapping bookkeeping. The
  // CIR patterns here are compatible: nothing dereferences the root op
  // after replacement, and the cached symbol table is maintained
  // explicitly at every module-symbol replacement.
  mlir::ConversionConfig config;
  config.allowPatternRollback = false;
  if (failed(
          applyPartialConversion(ops, target, std::move(patterns), config))) {
    signalPassFailure();
    return;
  }

  // Drop CIR-native data-layout entries.
  if (auto dlSpec = mlir::dyn_cast_or_null<mlir::DataLayoutSpecAttr>(
          module->getAttr(mlir::DLTIDialect::kDataLayoutAttrName))) {
    llvm::SmallVector<mlir::DataLayoutEntryInterface> kept;
    for (mlir::DataLayoutEntryInterface entry : dlSpec.getEntries()) {
      if (entry.isTypeEntry()) {
        mlir::Type key = mlir::cast<mlir::Type>(entry.getKey());
        if (mlir::isa<cir::PointerType, cir::IntType, cir::VectorType,
                      cir::VTableEntryType>(key))
          continue;
      }
      kept.push_back(entry);
    }
    module->setAttr(mlir::DLTIDialect::kDataLayoutAttrName,
                    mlir::DataLayoutSpecAttr::get(module.getContext(), kept));
  }

  // Emit the llvm.global_ctors array.
  buildCtorDtorList(
      module, cir::CIRDialect::getGlobalCtorsAttrName(), "llvm.global_ctors",
      [](mlir::Attribute attr) {
        auto ctorAttr = mlir::cast<cir::GlobalCtorAttr>(attr);
        StringRef associated;
        if (mlir::FlatSymbolRefAttr assoc = ctorAttr.getAssociated())
          associated = assoc.getValue();
        return cir::GlobalCtorDtorEntry(ctorAttr.getName(),
                                        ctorAttr.getPriority(), associated);
      });
  // Emit the llvm.global_dtors array.
  buildCtorDtorList(
      module, cir::CIRDialect::getGlobalDtorsAttrName(), "llvm.global_dtors",
      [](mlir::Attribute attr) {
        auto dtorAttr = mlir::cast<cir::GlobalDtorAttr>(attr);
        StringRef associated;
        if (mlir::FlatSymbolRefAttr assoc = dtorAttr.getAssociated())
          associated = assoc.getValue();
        return cir::GlobalCtorDtorEntry(dtorAttr.getName(),
                                        dtorAttr.getPriority(), associated);
      });
  // Emit @llvm.global.annotations from the previously-collected entries.
  buildGlobalAnnotationsVar(module, annotationGlobals);

  resolveBlockAddressOp(blockInfoAddr);
}

mlir::LogicalResult CIRToLLVMBrOpLowering::matchAndRewrite(
    cir::BrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<mlir::LLVM::BrOp>(
      op, adaptor.getOperands(),
      lowerLoopHints(rewriter, op.getLoopHintsAttr(), op.getLoopIdAttr()),
      op.getDest());
  return mlir::LogicalResult::success();
}

mlir::LogicalResult CIRToLLVMBrCondOpLowering::matchAndRewrite(
    cir::BrCondOp brOp, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // When ZExtOp is implemented, we'll need to check if the condition is a
  // ZExtOp and if so, delete it if it has a single use.
  assert(!cir::MissingFeatures::zextOp());

  mlir::Value i1Condition = adaptor.getCond();

  rewriter.replaceOpWithNewOp<mlir::LLVM::CondBrOp>(
      brOp, i1Condition, adaptor.getDestOperandsTrue(),
      adaptor.getDestOperandsFalse(), /*branchWeights=*/nullptr,
      lowerLoopHints(rewriter, brOp.getLoopHintsAttr(), brOp.getLoopIdAttr()),
      brOp.getDestTrue(), brOp.getDestFalse());

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMGetMemberOpLowering::matchAndRewrite(
    cir::GetMemberOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type llResTy = getTypeConverter()->convertType(op.getType());
  if (!llResTy)
    return emitTypeConversionError(op, op.getType());
  mlir::Type pointee = op.getAddrTy().getPointee();

  if (mlir::isa<cir::UnionType>(pointee)) {
    // Union members share the address space, so we just need a bitcast to
    // conform to type-checking.
    rewriter.replaceOpWithNewOp<mlir::LLVM::BitcastOp>(op, llResTy,
                                                       adaptor.getAddr());
    return mlir::success();
  }

  auto structTy = mlir::cast<cir::StructType>(pointee);
  // Since the base address is a pointer to an aggregate, the first offset
  // is always zero. The second offset tells us which member it will access.
  // Members that own no bytes are left out of the LLVM body, so the CIR member
  // index has to be mapped rather than used directly.
  llvm::SmallVector<mlir::LLVM::GEPArg, 2> offset{
      0, static_cast<int32_t>(structTy.getLLVMFieldIndex(op.getIndex()))};
  const mlir::Type elementTy = getTypeConverter()->convertType(structTy);
  if (!elementTy)
    return emitTypeConversionError(op, structTy);
  // Struct member accesses are always inbounds and nuw: the base pointer
  // is valid and the member offset is a positive, constant offset within
  // the struct layout, so it cannot wrap. This matches LLVM's
  // IRBuilder::CreateStructGEP.
  mlir::LLVM::GEPNoWrapFlags flags =
      mlir::LLVM::GEPNoWrapFlags::inbounds | mlir::LLVM::GEPNoWrapFlags::nuw;
  rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      op, llResTy, elementTy, adaptor.getAddr(), offset, flags);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMExtractMemberOpLowering::matchAndRewrite(
    cir::ExtractMemberOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  if (mlir::isa<cir::UnionType>(op.getRecord().getType())) {
    op.emitError("cir.extract_member cannot extract member from a union");
    return mlir::failure();
  }

  auto structTy = mlir::cast<cir::StructType>(op.getRecord().getType());
  std::int64_t indices[1] = {
      static_cast<std::int64_t>(structTy.getLLVMFieldIndex(op.getIndex()))};
  rewriter.replaceOpWithNewOp<mlir::LLVM::ExtractValueOp>(
      op, adaptor.getRecord(), indices);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMInsertMemberOpLowering::matchAndRewrite(
    cir::InsertMemberOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  if (mlir::isa<cir::UnionType>(op.getRecord().getType())) {
    op.emitError("cir.update_member cannot update member of a union");
    return mlir::failure();
  }

  auto structTy = mlir::cast<cir::StructType>(op.getRecord().getType());
  std::int64_t indices[1] = {
      static_cast<std::int64_t>(structTy.getLLVMFieldIndex(op.getIndex()))};
  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertValueOp>(
      op, adaptor.getRecord(), adaptor.getValue(), indices);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMTupleExtractOpLowering::matchAndRewrite(
    cir::TupleExtractOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  std::int64_t indices[1] = {static_cast<std::int64_t>(op.getIndex())};
  rewriter.replaceOpWithNewOp<mlir::LLVM::ExtractValueOp>(
      op, adaptor.getTuple(), indices);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMTupleInsertOpLowering::matchAndRewrite(
    cir::TupleInsertOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  std::int64_t indices[1] = {static_cast<std::int64_t>(op.getIndex())};
  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertValueOp>(
      op, adaptor.getTuple(), adaptor.getValue(), indices);
  return mlir::success();
}

void createLLVMFuncOpIfNotExist(mlir::ConversionPatternRewriter &rewriter,
                                mlir::SymbolTableCollection &symbolTables,
                                mlir::Operation *srcOp, llvm::StringRef fnName,
                                mlir::Type fnTy, mlir::ArrayAttr argAttrs,
                                mlir::ArrayAttr resAttrs) {
  mlir::Operation *symTabOp = mlir::SymbolTable::getNearestSymbolTable(srcOp);
  mlir::Operation *sourceSymbol = symbolTables.lookupSymbolIn(
      symTabOp, mlir::StringAttr::get(fnTy.getContext(), fnName));
  if (!sourceSymbol) {
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    auto enclosingFnOp = srcOp->getParentOfType<mlir::FunctionOpInterface>();
    rewriter.setInsertionPoint(enclosingFnOp);
    auto fn =
        mlir::LLVM::LLVMFuncOp::create(rewriter, srcOp->getLoc(), fnName, fnTy);
    if (argAttrs)
      fn.setArgAttrsAttr(argAttrs);
    if (resAttrs)
      fn.setResAttrsAttr(resAttrs);
    // Update the symbol table.
    symbolTables.getSymbolTable(symTabOp).insert(fn);
  }
}

mlir::LogicalResult CIRToLLVMThrowOpLowering::matchAndRewrite(
    cir::ThrowOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Location loc = op.getLoc();
  auto voidTy = mlir::LLVM::LLVMVoidType::get(getContext());

  // TODO(cir): set the runtime calling convention on the runtime calls below.
  assert(!cir::MissingFeatures::opFuncCallingConv());

  if (op.rethrows()) {
    auto funcTy = mlir::LLVM::LLVMFunctionType::get(voidTy, {});

    // Get or create `declare void @__cxa_rethrow()`
    const llvm::StringRef functionName = "__cxa_rethrow";
    createLLVMFuncOpIfNotExist(rewriter, symbolTables, op, functionName,
                               funcTy);

    auto cxaRethrow = mlir::LLVM::CallOp::create(
        rewriter, loc, mlir::TypeRange{}, functionName);

    rewriter.replaceOp(op, cxaRethrow);
    return mlir::success();
  }

  auto llvmPtrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  cir::CIRDataLayout cirDataLayout(op->getParentOfType<mlir::ModuleOp>());
  auto dtorPtrTy = mlir::LLVM::LLVMPointerType::get(
      rewriter.getContext(), cirDataLayout.getProgramAddressSpace());
  auto fnTy = mlir::LLVM::LLVMFunctionType::get(
      voidTy, {llvmPtrTy, llvmPtrTy, dtorPtrTy});

  // Get or create `declare void @__cxa_throw(ptr, ptr, ptr)`
  const llvm::StringRef fnName = "__cxa_throw";
  createLLVMFuncOpIfNotExist(rewriter, symbolTables, op, fnName, fnTy);

  mlir::Value typeInfo = mlir::LLVM::AddressOfOp::create(
      rewriter, loc, mlir::LLVM::LLVMPointerType::get(rewriter.getContext()),
      adaptor.getTypeInfoAttr());

  mlir::Value dtor;
  if (op.getDtor()) {
    dtor = mlir::LLVM::AddressOfOp::create(rewriter, loc, dtorPtrTy,
                                           adaptor.getDtorAttr());
  } else {
    dtor = mlir::LLVM::ZeroOp::create(rewriter, loc, dtorPtrTy);
  }

  auto cxaThrowCall = mlir::LLVM::CallOp::create(
      rewriter, loc, mlir::TypeRange{}, fnName,
      mlir::ValueRange{adaptor.getExceptionPtr(), typeInfo, dtor});

  rewriter.replaceOp(op, cxaThrowCall);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMAllocExceptionOpLowering::matchAndRewrite(
    cir::AllocExceptionOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Get or create `declare ptr @__cxa_allocate_exception(i64)`
  StringRef fnName = "__cxa_allocate_exception";
  auto llvmPtrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  auto int64Ty = mlir::IntegerType::get(rewriter.getContext(), 64);
  auto fnTy = mlir::LLVM::LLVMFunctionType::get(llvmPtrTy, {int64Ty});

  createLLVMFuncOpIfNotExist(rewriter, symbolTables, op, fnName, fnTy);
  auto exceptionSize = mlir::LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                                      adaptor.getSizeAttr());

  auto allocaExceptionCall = mlir::LLVM::CallOp::create(
      rewriter, op.getLoc(), mlir::TypeRange{llvmPtrTy}, fnName,
      mlir::ValueRange{exceptionSize});

  rewriter.replaceOp(op, allocaExceptionCall);
  return mlir::success();
}

static mlir::LLVM::LLVMStructType
getLLVMLandingPadStructTy(mlir::ConversionPatternRewriter &rewriter) {
  // Create the landing pad type: struct { ptr, i32 }
  mlir::MLIRContext *ctx = rewriter.getContext();
  auto llvmPtr = mlir::LLVM::LLVMPointerType::get(ctx);
  llvm::SmallVector<mlir::Type> structFields = {llvmPtr, rewriter.getI32Type()};
  return mlir::LLVM::LLVMStructType::getLiteral(ctx, structFields);
}

mlir::LogicalResult CIRToLLVMEhInflightOpLowering::matchAndRewrite(
    cir::EhInflightOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  auto llvmFn = op->getParentOfType<mlir::LLVM::LLVMFuncOp>();
  assert(llvmFn && "expected LLVM function parent");
  mlir::Block *entryBlock = &llvmFn.getRegion().front();
  assert(entryBlock->isEntryBlock());

  mlir::ArrayAttr catchListAttr = op.getCatchTypeListAttr();
  mlir::ArrayAttr filterListAttr = op.getFilterTypeListAttr();
  mlir::SmallVector<mlir::Value> landingPadClauses;

  auto llvmPtrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  mlir::Location loc = op.getLoc();

  // %landingpad = landingpad { ptr, i32 }
  // Note that since llvm.landingpad has to be the first operation on the
  // block, any needed value for its operands has to be added somewhere else.
  if (catchListAttr) {
    //   catch ptr @_ZTIi
    //   catch ptr @_ZTIPKc
    for (mlir::Attribute catchAttr : catchListAttr) {
      auto symAttr = cast<mlir::FlatSymbolRefAttr>(catchAttr);
      // Generate `llvm.mlir.addressof` for each symbol, and place those
      // operations in the LLVM function entry basic block.
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(entryBlock);
      mlir::Value addrOp = mlir::LLVM::AddressOfOp::create(
          rewriter, loc, llvmPtrTy, symAttr.getValue());
      landingPadClauses.push_back(addrOp);
    }
  }

  // Emit a catch-all clause (catch ptr null) when:
  //   - The catch_all attribute is set (typed catches + catch-all), or
  //   - No typed catches, no cleanup, and no filter (legacy pure catch-all)
  if (op.getCatchAll() ||
      (!catchListAttr && !op.getCleanup() && !filterListAttr)) {
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(entryBlock);
    mlir::Value nullOp = mlir::LLVM::ZeroOp::create(rewriter, loc, llvmPtrTy);
    landingPadClauses.push_back(nullOp);
  }

  if (filterListAttr) {
    // Filter clauses are array-typed landingpad operands:
    //   filter [N x ptr] [ptr @_ZTIi, ...]
    // An empty list is throw() and lowers to [0 x ptr] zeroinitializer.
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(entryBlock);
    auto filterArrayTy =
        mlir::LLVM::LLVMArrayType::get(llvmPtrTy, filterListAttr.size());
    mlir::Value filterVal;
    if (filterListAttr.empty()) {
      filterVal = mlir::LLVM::ZeroOp::create(rewriter, loc, filterArrayTy);
    } else {
      filterVal = mlir::LLVM::UndefOp::create(rewriter, loc, filterArrayTy);
      for (auto [i, filterAttr] : llvm::enumerate(filterListAttr)) {
        auto symAttr = mlir::cast<mlir::FlatSymbolRefAttr>(filterAttr);
        mlir::Value addrOp = mlir::LLVM::AddressOfOp::create(
            rewriter, loc, llvmPtrTy, symAttr.getValue());
        filterVal = mlir::LLVM::InsertValueOp::create(
            rewriter, loc, filterVal, addrOp,
            llvm::ArrayRef<int64_t>{static_cast<int64_t>(i)});
      }
    }
    landingPadClauses.push_back(filterVal);
  }

  // %slot = extractvalue { ptr, i32 } %x, 0
  // %selector = extractvalue { ptr, i32 } %x, 1
  mlir::LLVM::LLVMStructType llvmLandingPadStructTy =
      getLLVMLandingPadStructTy(rewriter);
  auto landingPadOp = mlir::LLVM::LandingpadOp::create(
      rewriter, loc, llvmLandingPadStructTy, landingPadClauses);

  // The LLVM cleanup flag is only needed when there is no catch-all handler,
  // since catch-all (catch ptr null) already ensures the personality function
  // enters the landing pad for all exception types.
  if (op.getCleanup() && !op.getCatchAll())
    landingPadOp.setCleanup(true);

  mlir::Value slot =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, landingPadOp, 0);
  mlir::Value selector =
      mlir::LLVM::ExtractValueOp::create(rewriter, loc, landingPadOp, 1);
  rewriter.replaceOp(op, mlir::ValueRange{slot, selector});

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMResumeFlatOpLowering::matchAndRewrite(
    cir::ResumeFlatOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // %lpad.val = insertvalue { ptr, i32 } poison, ptr %exception_ptr, 0
  // %lpad.val2 = insertvalue { ptr, i32 } %lpad.val, i32 %selector, 1
  // resume { ptr, i32 } %lpad.val2
  mlir::Type llvmLandingPadStructTy = getLLVMLandingPadStructTy(rewriter);
  mlir::Value poison = mlir::LLVM::PoisonOp::create(rewriter, op.getLoc(),
                                                    llvmLandingPadStructTy);

  SmallVector<int64_t> slotIdx = {0};
  mlir::Value slot = mlir::LLVM::InsertValueOp::create(
      rewriter, op.getLoc(), poison, adaptor.getExceptionPtr(), slotIdx);

  SmallVector<int64_t> selectorIdx = {1};
  mlir::Value selector = mlir::LLVM::InsertValueOp::create(
      rewriter, op.getLoc(), slot, adaptor.getTypeId(), selectorIdx);

  rewriter.replaceOpWithNewOp<mlir::LLVM::ResumeOp>(op, selector);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMEhTypeIdOpLowering::matchAndRewrite(
    cir::EhTypeIdOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value addrOp = mlir::LLVM::AddressOfOp::create(
      rewriter, op.getLoc(),
      mlir::LLVM::LLVMPointerType::get(rewriter.getContext()),
      op.getTypeSymAttr());
  rewriter.replaceOpWithNewOp<mlir::LLVM::EhTypeidForOp>(
      op, rewriter.getI32Type(), addrOp);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMEhSetjmpOpLowering::matchAndRewrite(
    cir::EhSetjmpOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type returnType = typeConverter->convertType(op.getType());
  mlir::LLVM::CallIntrinsicOp newOp =
      createCallLLVMIntrinsicOp(rewriter, op.getLoc(), "llvm.eh.sjlj.setjmp",
                                returnType, adaptor.getEnv());
  rewriter.replaceOp(op, newOp);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMEhLongjmpOpLowering::matchAndRewrite(
    cir::EhLongjmpOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  replaceOpWithCallLLVMIntrinsicOp(rewriter, op, "llvm.eh.sjlj.longjmp",
                                   /*resultTy=*/{}, adaptor.getOperands());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMTrapOpLowering::matchAndRewrite(
    cir::TrapOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Location loc = op->getLoc();
  rewriter.eraseOp(op);

  mlir::LLVM::Trap::create(rewriter, loc);

  // Note that the call to llvm.trap is not a terminator in LLVM dialect.
  // So we must emit an additional llvm.unreachable to terminate the current
  // block.
  mlir::LLVM::UnreachableOp::create(rewriter, loc);

  return mlir::success();
}

static mlir::Value
getValueForVTableSymbol(mlir::Operation *op,
                        mlir::ConversionPatternRewriter &rewriter,
                        mlir::SymbolTableCollection &symbolTables,
                        const mlir::TypeConverter *converter,
                        const CIRPreConversionTypeMap &preConversionTypes,
                        mlir::FlatSymbolRefAttr nameAttr, mlir::Type &eltType) {
  auto module = op->getParentOfType<mlir::ModuleOp>();
  mlir::Operation *symbol = symbolTables.lookupSymbolIn(module, nameAttr);
  if (auto llvmSymbol = mlir::dyn_cast<mlir::LLVM::GlobalOp>(symbol)) {
    if (mlir::Type preType = preConversionTypes[symbol]) {
      eltType = converter->convertType(preType);
      if (!eltType) {
        emitTypeConversionError(op, preType)
            << " for vtable symbol " << nameAttr;
        return {};
      }
    } else {
      eltType = llvmSymbol.getType();
    }
  } else if (auto cirSymbol = mlir::dyn_cast<cir::GlobalOp>(symbol)) {
    eltType = converter->convertType(cirSymbol.getSymType());
    if (!eltType) {
      emitTypeConversionError(op, cirSymbol.getSymType())
          << " for vtable symbol " << nameAttr;
      return {};
    }
  } else {
    op->emitError() << "unexpected symbol type for " << symbol;
    return {};
  }

  return mlir::LLVM::AddressOfOp::create(
      rewriter, op->getLoc(),
      mlir::LLVM::LLVMPointerType::get(op->getContext()), nameAttr.getValue());
}

mlir::LogicalResult CIRToLLVMVTableAddrPointOpLowering::matchAndRewrite(
    cir::VTableAddrPointOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::TypeConverter *converter = getTypeConverter();
  mlir::Type targetType = converter->convertType(op.getType());
  llvm::SmallVector<mlir::LLVM::GEPArg> offsets;
  auto mod = op->getParentOfType<mlir::ModuleOp>();

  mlir::Operation *vtableSymbol =
      symbolTables.lookupSymbolIn(mod, op.getNameAttr());
  mlir::Type cirType = preConversionTypes[vtableSymbol];
  assert(cirType && "vtable symbol without a CIR type");
  mlir::Type eltType = converter->convertType(cirType);
  if (!eltType) {
    emitTypeConversionError(op, cirType)
        << " for vtable symbol " << op.getNameAttr();
    return mlir::failure();
  }

  llvm::StringRef name = op.getName();
  std::string refName = getVTableRefName(mod, vtableSymbol, name);

  mlir::Value symAddr = mlir::LLVM::AddressOfOp::create(
      rewriter, op.getLoc(), mlir::LLVM::LLVMPointerType::get(op.getContext()),
      refName);

  offsets = llvm::SmallVector<mlir::LLVM::GEPArg>{
      0, op.getAddressPointAttr().getIndex(),
      op.getAddressPointAttr().getOffset()};

  assert(eltType && "Shouldn't ever be missing an eltType here");
  rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      op, targetType, eltType, symAddr, offsets,
      mlir::LLVM::GEPNoWrapFlags::inbounds,
      getVTableAddressPointRange(
          op.getContext(), eltType, op.getAddressPointAttr().getIndex(),
          op.getAddressPointAttr().getOffset(), dataLayout));
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVTableGetVPtrOpLowering::matchAndRewrite(
    cir::VTableGetVPtrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // cir.vtable.get_vptr is equivalent to a bitcast from the source object
  // pointer to the vptr type. Since the LLVM dialect uses opaque pointers
  // we can just replace uses of this operation with the original pointer.
  mlir::Value srcVal = adaptor.getSrc();
  rewriter.replaceOp(op, srcVal);
  return mlir::success();
}

/// Read the pointer that is stored in the vtable \p vptr as the 32-bit offset
/// of the entry at \p byteOffset, relative to the address of that entry. The
/// width of the integer \p byteOffset selects the form of the intrinsic.
static mlir::Value
createVTableLoadRelative(mlir::ConversionPatternRewriter &rewriter,
                         mlir::Location loc, mlir::Value vptr,
                         mlir::Value byteOffset) {
  unsigned offsetWidth =
      mlir::cast<mlir::IntegerType>(byteOffset.getType()).getWidth();
  return createCallLLVMIntrinsicOp(
             rewriter, loc, "llvm.load.relative.i" + llvm::Twine(offsetWidth),
             mlir::LLVM::LLVMPointerType::get(rewriter.getContext()),
             mlir::ValueRange{vptr, byteOffset})
      .getResult(0);
}

mlir::LogicalResult CIRToLLVMVTableGetVirtualFnOpLowering::matchAndRewrite(
    cir::VTableGetVirtualFnOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resultType = getTypeConverter()->convertType(op.getType());
  if (!resultType)
    return emitTypeConversionError(op, op.getType());

  mlir::ModuleOp mod = op->getParentOfType<mlir::ModuleOp>();
  if (usesRelativeVTables(mod)) {
    // The entry is a function pointer relative to the address point.
    int64_t byteOffset =
        op.getIndex() * cir::getVTableEntrySize(op.getContext(), dataLayout);
    rewriter.replaceOp(op, createVTableLoadRelative(
                               rewriter, op.getLoc(), adaptor.getVptr(),
                               mlir::LLVM::ConstantOp::create(
                                   rewriter, op.getLoc(), rewriter.getI32Type(),
                                   rewriter.getI32IntegerAttr(byteOffset))));
    return mlir::success();
  }

  // The entry is the function pointer itself: load it from its slot.
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  mlir::Value index = mlir::LLVM::ConstantOp::create(
      rewriter, op.getLoc(), rewriter.getI64Type(),
      rewriter.getI64IntegerAttr(op.getIndex()));
  mlir::Value slot = mlir::LLVM::GEPOp::create(
      rewriter, op.getLoc(), ptrTy, ptrTy, adaptor.getVptr(),
      llvm::ArrayRef<mlir::LLVM::GEPArg>{index},
      mlir::LLVM::GEPNoWrapFlags::inbounds);
  rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
      op, resultType, slot, dataLayout.getTypeABIAlignment(ptrTy),
      /*isVolatile=*/false, /*isNonTemporal=*/false,
      /*isInvariant=*/op.getInvariant(), /*isInvariantGroup=*/false);
  return mlir::success();
}

mlir::LogicalResult
CIRToLLVMVTableGetVirtualFnByOffsetOpLowering::matchAndRewrite(
    cir::VTableGetVirtualFnByOffsetOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resultType = getTypeConverter()->convertType(op.getType());
  if (!resultType)
    return emitTypeConversionError(op, op.getType());

  // Like classic codegen, the sanitizers are not to instrument the access to
  // the vtable.
  if (usesRelativeVTables(op->getParentOfType<mlir::ModuleOp>())) {
    // The entry is a function pointer relative to the address point.
    mlir::Value fn = createVTableLoadRelative(
        rewriter, op.getLoc(), adaptor.getVptr(), adaptor.getOffset());
    cir::setUnitAttr(fn.getDefiningOp(), cir::UnitAttrKind::NoSanitize);
    rewriter.replaceOp(op, fn);
    return mlir::success();
  }

  // The entry is the function pointer itself: load it from its slot, addressed
  // by its byte offset.
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  mlir::Value slot = mlir::LLVM::GEPOp::create(
      rewriter, op.getLoc(), ptrTy, rewriter.getI8Type(), adaptor.getVptr(),
      llvm::ArrayRef<mlir::LLVM::GEPArg>{adaptor.getOffset()});
  cir::setUnitAttr(slot.getDefiningOp(), cir::UnitAttrKind::NoSanitize);
  auto fn = mlir::LLVM::LoadOp::create(rewriter, op.getLoc(), resultType, slot,
                                       dataLayout.getTypeABIAlignment(ptrTy));
  cir::setUnitAttr(fn, cir::UnitAttrKind::NoSanitize);
  rewriter.replaceOp(op, fn.getResult());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVTableTypeTestOpLowering::matchAndRewrite(
    cir::VTableTypeTestOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resultType = getTypeConverter()->convertType(op.getType());
  if (!resultType)
    return emitTypeConversionError(op, op.getType());

  mlir::StringAttr typeIdName = op.getTypeIdAttr();
  auto typeId = mlir::LLVM::MetadataAsValueOp::create(
      rewriter, op.getLoc(),
      mlir::LLVM::MDStringAttr::get(rewriter.getContext(), typeIdName));
  mlir::LLVM::CallIntrinsicOp call = createCallLLVMIntrinsicOp(
      rewriter, op.getLoc(),
      op.getPublicVisibility() ? "llvm.public.type.test" : "llvm.type.test",
      resultType, {adaptor.getVptr(), typeId});
  // The distinct type id node is created when translating to LLVM IR.
  if (op.getInternal())
    call->setAttr(cir::CIRDialect::getInternalTypeIdAttrName(), typeIdName);
  rewriter.replaceOp(op, call);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVTableGetOffsetOpLowering::matchAndRewrite(
    cir::VTableGetOffsetOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resultType = getTypeConverter()->convertType(op.getType());
  if (!resultType)
    return emitTypeConversionError(op, op.getType());

  // The entry is the offset itself: load it from its slot, addressed by its
  // byte offset.
  mlir::ModuleOp mod = op->getParentOfType<mlir::ModuleOp>();
  int64_t byteOffset =
      op.getIndex() * cir::getVTableEntrySize(op.getContext(), dataLayout);
  mlir::LLVM::GEPNoWrapFlags flags = op.getInBounds()
                                         ? mlir::LLVM::GEPNoWrapFlags::inbounds
                                         : mlir::LLVM::GEPNoWrapFlags::none;

  if (usesRelativeVTables(mod)) {
    // The offset is stored as a plain 32-bit integer, unlike the entries that
    // refer to other symbols.
    mlir::Type entryTy = rewriter.getIntegerType(
        cir::getVTableEntrySize(op.getContext(), dataLayout) * 8);
    mlir::Value byteOffsetVal = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64Type(),
        rewriter.getI64IntegerAttr(byteOffset));
    mlir::Value slot = mlir::LLVM::GEPOp::create(
        rewriter, op.getLoc(),
        mlir::LLVM::LLVMPointerType::get(rewriter.getContext()),
        rewriter.getI8Type(), adaptor.getVptr(),
        llvm::ArrayRef<mlir::LLVM::GEPArg>{byteOffsetVal}, flags);
    mlir::Value offset =
        mlir::LLVM::LoadOp::create(rewriter, op.getLoc(), entryTy, slot,
                                   dataLayout.getTypeABIAlignment(entryTy));
    rewriter.replaceOpWithNewOp<mlir::LLVM::SExtOp>(op, resultType, offset);
    return mlir::success();
  }

  auto ptrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  mlir::Value byteOffsetVal = mlir::LLVM::ConstantOp::create(
      rewriter, op.getLoc(), rewriter.getI64Type(),
      rewriter.getI64IntegerAttr(byteOffset));
  mlir::Value slot = mlir::LLVM::GEPOp::create(
      rewriter, op.getLoc(), ptrTy, rewriter.getI8Type(), adaptor.getVptr(),
      llvm::ArrayRef<mlir::LLVM::GEPArg>{byteOffsetVal}, flags);
  rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
      op, resultType, slot, dataLayout.getTypeABIAlignment(ptrTy));
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVTableGetEntryOpLowering::matchAndRewrite(
    cir::VTableGetEntryOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resultType = getTypeConverter()->convertType(op.getType());
  if (!resultType)
    return emitTypeConversionError(op, op.getType());

  mlir::ModuleOp mod = op->getParentOfType<mlir::ModuleOp>();
  if (usesRelativeVTables(mod)) {
    // The entry is a pointer relative to the address point.
    int64_t byteOffset =
        op.getIndex() * cir::getVTableEntrySize(op.getContext(), dataLayout);
    rewriter.replaceOp(op, createVTableLoadRelative(
                               rewriter, op.getLoc(), adaptor.getVptr(),
                               mlir::LLVM::ConstantOp::create(
                                   rewriter, op.getLoc(), rewriter.getI32Type(),
                                   rewriter.getI32IntegerAttr(byteOffset))));
    return mlir::success();
  }

  // The entry is the pointer itself: load it from its slot.
  auto ptrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  mlir::Value index = mlir::LLVM::ConstantOp::create(
      rewriter, op.getLoc(), rewriter.getI64Type(),
      rewriter.getI64IntegerAttr(op.getIndex()));
  mlir::Value slot = mlir::LLVM::GEPOp::create(
      rewriter, op.getLoc(), ptrTy, ptrTy, adaptor.getVptr(),
      llvm::ArrayRef<mlir::LLVM::GEPArg>{index},
      mlir::LLVM::GEPNoWrapFlags::inbounds);
  rewriter.replaceOpWithNewOp<mlir::LLVM::LoadOp>(
      op, resultType, slot, dataLayout.getTypeABIAlignment(ptrTy));
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVTTAddrPointOpLowering::matchAndRewrite(
    cir::VTTAddrPointOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Type resultType = getTypeConverter()->convertType(op.getType());
  if (!resultType)
    return emitTypeConversionError(op, op.getType());
  llvm::SmallVector<mlir::LLVM::GEPArg> offsets;
  mlir::Type eltType;
  mlir::Value llvmAddr = adaptor.getSymAddr();

  if (op.getSymAddr()) {
    if (op.getOffset() == 0) {
      rewriter.replaceOp(op, {llvmAddr});
      return mlir::success();
    }

    mlir::Value offset = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64Type(),
        rewriter.getI64IntegerAttr(op.getOffset()));
    offsets.push_back(offset);
    eltType = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  } else {
    llvmAddr =
        getValueForVTableSymbol(op, rewriter, symbolTables, getTypeConverter(),
                                preConversionTypes, op.getNameAttr(), eltType);
    if (!llvmAddr)
      return mlir::failure();
    assert(eltType && "Shouldn't ever be missing an eltType here");
    offsets.push_back(0);
    offsets.push_back(adaptor.getOffset());
  }
  rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      op, resultType, eltType, llvmAddr, offsets,
      mlir::LLVM::GEPNoWrapFlags::inbounds);
  return mlir::success();
}

/// Converts \p value, the lowered form of a scalar of CIR type \p cirTy, to
/// the LLVM vector element type for \p cirTy. A scalar opaque float is lowered
/// to a one-element vector, which is bitcast to its element type.
static mlir::Value toVectorElement(mlir::OpBuilder &builder, mlir::Location loc,
                                   mlir::Type cirTy, mlir::Value value) {
  if (!cir::isAnyOpaqueFloatingPointType(cirTy))
    return value;
  auto vecTy = mlir::cast<mlir::VectorType>(value.getType());
  return mlir::LLVM::BitcastOp::create(builder, loc, vecTy.getElementType(),
                                       value);
}

/// Converts \p element, an LLVM vector element of CIR type \p cirTy, to the
/// lowered form of a scalar of that type. An opaque float element is inserted
/// into a one-element vector.
static mlir::Value fromVectorElement(mlir::OpBuilder &builder,
                                     mlir::Location loc,
                                     const mlir::TypeConverter &converter,
                                     mlir::Type cirTy, mlir::Value element) {
  if (!cir::isAnyOpaqueFloatingPointType(cirTy))
    return element;
  mlir::Value poison =
      mlir::LLVM::PoisonOp::create(builder, loc, converter.convertType(cirTy));
  mlir::Value zero =
      mlir::LLVM::ConstantOp::create(builder, loc, builder.getI64Type(), 0);
  return mlir::LLVM::InsertElementOp::create(builder, loc, poison, element,
                                             zero);
}

mlir::LogicalResult CIRToLLVMVecExtractOpLowering::matchAndRewrite(
    cir::VecExtractOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  const mlir::Location loc = op.getLoc();
  mlir::Value vec = adaptor.getVec();
  mlir::Type eltTy =
      mlir::cast<mlir::VectorType>(vec.getType()).getElementType();
  mlir::Value element = mlir::LLVM::ExtractElementOp::create(
      rewriter, loc, eltTy, vec, adaptor.getIndex());
  rewriter.replaceOp(op, fromVectorElement(rewriter, loc, *typeConverter,
                                           op.getType(), element));
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecInsertOpLowering::matchAndRewrite(
    cir::VecInsertOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value element = toVectorElement(
      rewriter, op.getLoc(), op.getValue().getType(), adaptor.getValue());
  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertElementOp>(
      op, adaptor.getVec(), element, adaptor.getIndex());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecCreateOpLowering::matchAndRewrite(
    cir::VecCreateOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Start with an 'undef' value for the vector.  Then 'insertelement' for
  // each of the vector elements.
  const cir::VectorType vecTy = op.getType();
  const mlir::Type llvmTy = typeConverter->convertType(vecTy);
  const mlir::Location loc = op.getLoc();
  mlir::Value result = mlir::LLVM::PoisonOp::create(rewriter, loc, llvmTy);
  const uint64_t vectorSize = vecTy.getFixedSize();
  assert(vectorSize == op.getElements().size() &&
         "cir.vec.create op count doesn't match vector type elements count");

  for (uint64_t i = 0; i < vectorSize; ++i) {
    const mlir::Value indexValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), i);
    mlir::Value element = toVectorElement(rewriter, loc, vecTy.getElementType(),
                                          adaptor.getElements()[i]);
    result = mlir::LLVM::InsertElementOp::create(rewriter, loc, result, element,
                                                 indexValue);
  }

  rewriter.replaceOp(op, result);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecCmpOpLowering::matchAndRewrite(
    cir::VecCmpOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type elementType = op.getLhs().getType().getElementType();
  mlir::Value bitResult;
  if (auto intType = mlir::dyn_cast<cir::IntType>(elementType)) {
    bitResult = mlir::LLVM::ICmpOp::create(
        rewriter, op.getLoc(),
        convertCmpKindToICmpPredicate(op.getKind(), intType.isSigned()),
        adaptor.getLhs(), adaptor.getRhs());
  } else if (auto boolType = mlir::dyn_cast<cir::BoolType>(elementType)) {
    bitResult = mlir::LLVM::ICmpOp::create(
        rewriter, op.getLoc(),
        convertCmpKindToICmpPredicate(op.getKind(), /*isSigned=*/false),
        adaptor.getLhs(), adaptor.getRhs());
  } else {
    return op.emitError() << "unsupported type for VecCmpOp: " << elementType;
  }

  // LLVM IR vector comparison returns a vector of i1. This one-bit vector
  // must be sign-extended to the correct result type, unless a vector of i1 is
  // the type we need.
  mlir::Type vecElemTy = op.getType().getElementType();
  if (isa<cir::IntType>(vecElemTy) &&
      cast<cir::IntType>(vecElemTy).getWidth() > 1)
    rewriter.replaceOpWithNewOp<mlir::LLVM::SExtOp>(
        op, typeConverter->convertType(op.getType()), bitResult);
  else
    rewriter.replaceOp(op, bitResult);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecFCmpOpLowering::matchAndRewrite(
    cir::VecFCmpOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type elementType = op.getLhs().getType().getElementType();
  if (!mlir::isa<cir::FPTypeInterface>(elementType))
    return op.emitError() << "unsupported type for VecFCmpOp: " << elementType;

  mlir::Value bitResult;
  if (cir::FenvAttr fenv = op.getFenvAttr()) {
    llvm::ElementCount size = op.getLhs().getType().getSize();
    auto i1VecTy = mlir::VectorType::get(
        size.getKnownMinValue(), rewriter.getI1Type(), {size.isScalable()});
    mlir::LLVM::CallIntrinsicOp CFCmpCall = createConstrainedFCmpCall(
        rewriter, op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), op.getKind(),
        op.getSignaling(), fenv, i1VecTy);
    bitResult = CFCmpCall.getResult(0);
  } else {
    bitResult = mlir::LLVM::FCmpOp::create(
        rewriter, op.getLoc(), convertCmpKindToFCmpPredicate(op.getKind()),
        adaptor.getLhs(), adaptor.getRhs());
  }

  // LLVM IR vector comparison returns a vector of i1. This one-bit vector
  // must be sign-extended to the correct result type, unless a vector of i1 is
  // the type we need.
  mlir::Type vecElemTy = op.getType().getElementType();
  if (isa<cir::IntType>(vecElemTy) &&
      cast<cir::IntType>(vecElemTy).getWidth() > 1)
    rewriter.replaceOpWithNewOp<mlir::LLVM::SExtOp>(
        op, typeConverter->convertType(op.getType()), bitResult);
  else
    rewriter.replaceOp(op, bitResult);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecSplatOpLowering::matchAndRewrite(
    cir::VecSplatOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // Vector splat can be implemented with an `insertelement` and a
  // `shufflevector`, which is better than an `insertelement` for each
  // element in the vector. Start with an undef vector. Insert the value into
  // the first element. Then use a `shufflevector` with a mask of all 0 to
  // fill out the entire vector with that value.
  mlir::Type llvmTy = typeConverter->convertType(op.getType());
  mlir::Location loc = op.getLoc();
  mlir::Value poison = mlir::LLVM::PoisonOp::create(rewriter, loc, llvmTy);

  mlir::Value elementValue = toVectorElement(
      rewriter, loc, op.getValue().getType(), adaptor.getValue());
  if (elementValue.getDefiningOp<mlir::LLVM::PoisonOp>()) {
    // If the splat value is poison, then we can just use poison value
    // for the entire vector.
    rewriter.replaceOp(op, poison);
    return mlir::success();
  }

  if (auto constValue = elementValue.getDefiningOp<mlir::LLVM::ConstantOp>()) {
    if (auto intAttr = dyn_cast<mlir::IntegerAttr>(constValue.getValue())) {
      mlir::DenseIntElementsAttr denseVec = mlir::DenseIntElementsAttr::get(
          mlir::cast<mlir::ShapedType>(llvmTy), intAttr.getValue());
      rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(
          op, denseVec.getType(), denseVec);
      return mlir::success();
    }

    if (auto fpAttr = dyn_cast<mlir::FloatAttr>(constValue.getValue())) {
      mlir::DenseFPElementsAttr denseVec = mlir::DenseFPElementsAttr::get(
          mlir::cast<mlir::ShapedType>(llvmTy), fpAttr.getValue());
      rewriter.replaceOpWithNewOp<mlir::LLVM::ConstantOp>(
          op, denseVec.getType(), denseVec);
      return mlir::success();
    }
  }

  mlir::Value indexValue =
      mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), 0);
  mlir::Value oneElement = mlir::LLVM::InsertElementOp::create(
      rewriter, loc, poison, elementValue, indexValue);
  SmallVector<int32_t> zeroValues(
      mlir::cast<mlir::VectorType>(llvmTy).getNumElements(), 0);
  rewriter.replaceOpWithNewOp<mlir::LLVM::ShuffleVectorOp>(op, oneElement,
                                                           poison, zeroValues);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecShuffleOpLowering::matchAndRewrite(
    cir::VecShuffleOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // LLVM::ShuffleVectorOp takes an ArrayRef of int for the list of indices.
  // Convert the ClangIR ArrayAttr of IntAttr constants into a
  // SmallVector<int>.
  SmallVector<int, 8> indices;
  std::transform(
      op.getIndices().begin(), op.getIndices().end(),
      std::back_inserter(indices), [](mlir::Attribute intAttr) {
        return mlir::cast<cir::IntAttr>(intAttr).getValue().getSExtValue();
      });
  rewriter.replaceOpWithNewOp<mlir::LLVM::ShuffleVectorOp>(
      op, adaptor.getVec1(), adaptor.getVec2(), indices);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecShuffleDynamicOpLowering::matchAndRewrite(
    cir::VecShuffleDynamicOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  // LLVM IR does not have an operation that corresponds to this form of
  // the built-in.
  //     __builtin_shufflevector(V, I)
  // is implemented as this pseudocode, where the for loop is unrolled
  // and N is the number of elements:
  //
  // result = undef
  // maskbits = NextPowerOf2(N - 1)
  // masked = I & maskbits
  // for (i in 0 <= i < N)
  //    result[i] = V[masked[i]]
  mlir::Location loc = op.getLoc();
  mlir::Value input = adaptor.getVec();
  mlir::Type llvmIndexVecType =
      getTypeConverter()->convertType(op.getIndices().getType());
  mlir::Type llvmIndexType = getTypeConverter()->convertType(
      op.getIndices().getType().getElementType());
  uint64_t numElements = op.getVec().getType().getFixedSize();

  uint64_t maskBits = llvm::NextPowerOf2(numElements - 1) - 1;
  mlir::Value maskValue = mlir::LLVM::ConstantOp::create(
      rewriter, loc, llvmIndexType,
      rewriter.getIntegerAttr(llvmIndexType, maskBits));
  mlir::Value maskVector =
      mlir::LLVM::UndefOp::create(rewriter, loc, llvmIndexVecType);

  for (uint64_t i = 0; i < numElements; ++i) {
    mlir::Value idxValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), i);
    maskVector = mlir::LLVM::InsertElementOp::create(rewriter, loc, maskVector,
                                                     maskValue, idxValue);
  }

  mlir::Value maskedIndices = mlir::LLVM::AndOp::create(
      rewriter, loc, llvmIndexVecType, adaptor.getIndices(), maskVector);
  mlir::Value result = mlir::LLVM::UndefOp::create(
      rewriter, loc, getTypeConverter()->convertType(op.getVec().getType()));
  for (uint64_t i = 0; i < numElements; ++i) {
    mlir::Value iValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), i);
    mlir::Value indexValue = mlir::LLVM::ExtractElementOp::create(
        rewriter, loc, maskedIndices, iValue);
    mlir::Value valueAtIndex =
        mlir::LLVM::ExtractElementOp::create(rewriter, loc, input, indexValue);
    result = mlir::LLVM::InsertElementOp::create(rewriter, loc, result,
                                                 valueAtIndex, iValue);
  }
  rewriter.replaceOp(op, result);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVecTernaryOpLowering::matchAndRewrite(
    cir::VecTernaryOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value bitVec = adaptor.getCond();

  if (!isa<cir::BoolType>(op.getCond().getType().getElementType())) {
    // Convert `cond` into a vector of i1, then use that in a `select` op.
    bitVec = mlir::LLVM::ICmpOp::create(
        rewriter, op.getLoc(), mlir::LLVM::ICmpPredicate::ne, adaptor.getCond(),
        mlir::LLVM::ZeroOp::create(
            rewriter, op.getCond().getLoc(),
            typeConverter->convertType(op.getCond().getType())));
  }

  rewriter.replaceOpWithNewOp<mlir::LLVM::SelectOp>(
      op, bitVec, adaptor.getLhs(), adaptor.getRhs());
  return mlir::success();
}

/// Computes the column-major flat index (columnIdx * numRows) + rowIdx.
static mlir::Value
computeMatrixFlatIndex(mlir::ConversionPatternRewriter &rewriter,
                       mlir::Location loc, cir::MatrixType matrixTy,
                       mlir::Value rowIdx, mlir::Value columnIdx) {
  mlir::Type indexTy = rowIdx.getType();
  mlir::Value numRows = mlir::LLVM::ConstantOp::create(
      rewriter, loc, indexTy,
      rewriter.getIntegerAttr(indexTy, matrixTy.getNumRows()));
  mlir::Value flatIndex = mlir::LLVM::MulOp::create(
      rewriter, loc, {columnIdx, numRows}, /*properties=*/{},
      /*discardableAttributes=*/{});
  return mlir::LLVM::AddOp::create(rewriter, loc, flatIndex, rowIdx,
                                   /*overflowFlags=*/{});
}

mlir::LogicalResult CIRToLLVMMatrixExtractOpLowering::matchAndRewrite(
    cir::MatrixExtractOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value flatIndex =
      computeMatrixFlatIndex(rewriter, op.getLoc(), op.getMatrix().getType(),
                             adaptor.getRowIdx(), adaptor.getColumnIdx());
  rewriter.replaceOpWithNewOp<mlir::LLVM::ExtractElementOp>(
      op, adaptor.getMatrix(), flatIndex);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMatrixExtractRowOpLowering::matchAndRewrite(
    cir::MatrixExtractRowOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::MatrixType matrixTy = op.getMatrix().getType();
  mlir::Type elementType =
      typeConverter->convertType(matrixTy.getElementType());
  mlir::Type resultTy =
      mlir::VectorType::get(matrixTy.getNumColumns(), elementType);
  mlir::Value rowVec =
      mlir::LLVM::PoisonOp::create(rewriter, op->getLoc(), resultTy);

  mlir::Type idxType = adaptor.getRowIdx().getType();
  for (unsigned col = 0; col != matrixTy.getNumColumns(); ++col) {
    mlir::Value columnIdx = getConst(rewriter, op.getLoc(), idxType, col);
    mlir::Value flatIndex = computeMatrixFlatIndex(
        rewriter, op.getLoc(), matrixTy, adaptor.getRowIdx(), columnIdx);
    auto element = mlir::LLVM::ExtractElementOp::create(
        rewriter, op->getLoc(), elementType, adaptor.getMatrix(), flatIndex);

    mlir::Value lane =
        getConst(rewriter, op.getLoc(), rewriter.getI32Type(), col);
    rowVec = mlir::LLVM::InsertElementOp::create(rewriter, op->getLoc(), rowVec,
                                                 element, lane);
  }
  rewriter.replaceOp(op, rowVec);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMatrixInsertOpLowering::matchAndRewrite(
    cir::MatrixInsertOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value flatIndex =
      computeMatrixFlatIndex(rewriter, op.getLoc(), op.getMatrix().getType(),
                             adaptor.getRowIdx(), adaptor.getColumnIdx());
  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertElementOp>(
      op, adaptor.getMatrix(), adaptor.getValue(), flatIndex);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMatrixColumnMajorLoadOpLowering::matchAndRewrite(
    cir::MatrixColumnMajorLoadOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::MatrixType resultMatrixTy = op.getResult().getType();
  mlir::Type resultTy = typeConverter->convertType(resultMatrixTy);
  rewriter.replaceOpWithNewOp<mlir::LLVM::MatrixColumnMajorLoadOp>(
      op, resultTy, adaptor.getValue(), adaptor.getStride(),
      rewriter.getBoolAttr(op.getIsVolatile()),
      rewriter.getI32IntegerAttr(resultMatrixTy.getNumRows()),
      rewriter.getI32IntegerAttr(resultMatrixTy.getNumColumns()));
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMatrixColumnMajorStoreOpLowering::matchAndRewrite(
    cir::MatrixColumnMajorStoreOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::MatrixType matrixTy = op.getMatrix().getType();
  rewriter.replaceOpWithNewOp<mlir::LLVM::MatrixColumnMajorStoreOp>(
      op, adaptor.getMatrix(), adaptor.getValue(), adaptor.getStride(),
      rewriter.getBoolAttr(op.getIsVolatile()),
      rewriter.getI32IntegerAttr(matrixTy.getNumRows()),
      rewriter.getI32IntegerAttr(matrixTy.getNumColumns()));
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMatrixMultiplyOpLowering::matchAndRewrite(
    cir::MatrixMultiplyOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::MatrixType lhsTy = op.getLhs().getType();
  cir::MatrixType rhsTy = op.getRhs().getType();
  mlir::Type resultTy = typeConverter->convertType(op.getResult().getType());
  rewriter.replaceOpWithNewOp<mlir::LLVM::MatrixMultiplyOp>(
      op, resultTy, adaptor.getLhs(), adaptor.getRhs(), lhsTy.getNumRows(),
      lhsTy.getNumColumns(), rhsTy.getNumColumns());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMatrixTransposeOpLowering::matchAndRewrite(
    cir::MatrixTransposeOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::MatrixType resultMatrixTy = op.getValue().getType();
  mlir::Type resultTy = typeConverter->convertType(resultMatrixTy);
  rewriter.replaceOpWithNewOp<mlir::LLVM::MatrixTransposeOp>(
      op, resultTy, adaptor.getValue(), resultMatrixTy.getNumRows(),
      resultMatrixTy.getNumColumns());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexCreateOpLowering::matchAndRewrite(
    cir::ComplexCreateOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type complexLLVMTy =
      getTypeConverter()->convertType(op.getResult().getType());
  auto initialComplex =
      mlir::LLVM::UndefOp::create(rewriter, op->getLoc(), complexLLVMTy);

  auto realComplex = mlir::LLVM::InsertValueOp::create(
      rewriter, op->getLoc(), initialComplex, adaptor.getReal(),
      ArrayRef(int64_t{0}));

  auto complex = mlir::LLVM::InsertValueOp::create(
      rewriter, op->getLoc(), realComplex, adaptor.getImag(),
      ArrayRef(int64_t{1}));

  rewriter.replaceOp(op, complex);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexRealOpLowering::matchAndRewrite(
    cir::ComplexRealOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value operand = adaptor.getOperand();
  if (mlir::isa<cir::ComplexType>(op.getOperand().getType())) {
    operand = rewriter.createOrFold<mlir::LLVM::ExtractValueOp>(
        op.getLoc(), operand, llvm::ArrayRef<std::int64_t>{0});
  }
  rewriter.replaceOp(op, operand);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexImagOpLowering::matchAndRewrite(
    cir::ComplexImagOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resultLLVMTy = getTypeConverter()->convertType(op.getType());
  mlir::Value operand = adaptor.getOperand();
  mlir::Location loc = op.getLoc();

  if (mlir::isa<cir::ComplexType>(op.getOperand().getType())) {
    operand = rewriter.createOrFold<mlir::LLVM::ExtractValueOp>(
        loc, operand, llvm::ArrayRef<std::int64_t>{1});
  } else {
    mlir::TypedAttr zeroAttr = rewriter.getZeroAttr(resultLLVMTy);
    operand =
        mlir::LLVM::ConstantOp::create(rewriter, loc, resultLLVMTy, zeroAttr);
  }

  rewriter.replaceOp(op, operand);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexAddOpLowering::matchAndRewrite(
    cir::ComplexAddOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value lhs = adaptor.getLhs();
  mlir::Value rhs = adaptor.getRhs();
  mlir::Location loc = op.getLoc();

  cir::ComplexType complexType = op.getLhs().getType();
  mlir::Type complexElemTy =
      getTypeConverter()->convertType(complexType.getElementType());
  auto lhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{0}));
  auto lhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{1}));
  auto rhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{0}));
  auto rhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{1}));

  mlir::Value newReal =
      mlir::LLVM::AddOp::create(rewriter, loc, complexElemTy, lhsReal, rhsReal);
  mlir::Value newImag =
      mlir::LLVM::AddOp::create(rewriter, loc, complexElemTy, lhsImag, rhsImag);

  mlir::Type complexLLVMTy =
      getTypeConverter()->convertType(op.getResult().getType());
  auto initialComplex =
      mlir::LLVM::PoisonOp::create(rewriter, op->getLoc(), complexLLVMTy);

  auto realComplex = mlir::LLVM::InsertValueOp::create(
      rewriter, op->getLoc(), initialComplex, newReal, ArrayRef(int64_t{0}));

  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertValueOp>(
      op, realComplex, newImag, ArrayRef(int64_t{1}));

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexSubOpLowering::matchAndRewrite(
    cir::ComplexSubOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value lhs = adaptor.getLhs();
  mlir::Value rhs = adaptor.getRhs();
  mlir::Location loc = op.getLoc();

  cir::ComplexType complexType = op.getLhs().getType();
  mlir::Type complexElemTy =
      getTypeConverter()->convertType(complexType.getElementType());
  auto lhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{0}));
  auto lhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{1}));
  auto rhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{0}));
  auto rhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{1}));

  mlir::Value newReal =
      mlir::LLVM::SubOp::create(rewriter, loc, complexElemTy, lhsReal, rhsReal);
  mlir::Value newImag =
      mlir::LLVM::SubOp::create(rewriter, loc, complexElemTy, lhsImag, rhsImag);

  mlir::Type complexLLVMTy =
      getTypeConverter()->convertType(op.getResult().getType());
  auto initialComplex =
      mlir::LLVM::PoisonOp::create(rewriter, op->getLoc(), complexLLVMTy);

  auto realComplex = mlir::LLVM::InsertValueOp::create(
      rewriter, op->getLoc(), initialComplex, newReal, ArrayRef(int64_t{0}));

  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertValueOp>(
      op, realComplex, newImag, ArrayRef(int64_t{1}));

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexFAddOpLowering::matchAndRewrite(
    cir::ComplexFAddOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value lhs = adaptor.getLhs();
  mlir::Value rhs = adaptor.getRhs();
  mlir::Location loc = op.getLoc();

  cir::ComplexType complexType = op.getLhs().getType();
  mlir::Type complexElemTy =
      getTypeConverter()->convertType(complexType.getElementType());
  auto lhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{0}));
  auto lhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{1}));
  auto rhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{0}));
  auto rhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{1}));

  assert(!cir::MissingFeatures::fastMathFlags());
  mlir::Value newReal;
  mlir::Value newImag;
  if (cir::FenvAttr fenv = op.getFenvAttr()) {
    newReal = createConstrainedFPIntrinsicCall(
        rewriter, loc, {lhsReal, rhsReal}, complexElemTy, fenv,
        /*constrainedMnemonic=*/"fadd",
        /*hasRoundingMode=*/true);

    newImag = createConstrainedFPIntrinsicCall(
        rewriter, loc, {lhsImag, rhsImag}, complexElemTy, fenv,
        /*constrainedMnemonic=*/"fadd",
        /*hasRoundingMode=*/true);
  } else {
    newReal = mlir::LLVM::FAddOp::create(rewriter, loc, complexElemTy, lhsReal,
                                         rhsReal);
    newImag = mlir::LLVM::FAddOp::create(rewriter, loc, complexElemTy, lhsImag,
                                         rhsImag);
  }

  mlir::Type complexLLVMTy =
      getTypeConverter()->convertType(op.getResult().getType());
  auto initialComplex =
      mlir::LLVM::PoisonOp::create(rewriter, op->getLoc(), complexLLVMTy);

  auto realComplex = mlir::LLVM::InsertValueOp::create(
      rewriter, op->getLoc(), initialComplex, newReal, ArrayRef(int64_t{0}));

  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertValueOp>(
      op, realComplex, newImag, ArrayRef(int64_t{1}));

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexFSubOpLowering::matchAndRewrite(
    cir::ComplexFSubOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value lhs = adaptor.getLhs();
  mlir::Value rhs = adaptor.getRhs();
  mlir::Location loc = op.getLoc();

  cir::ComplexType complexType = op.getLhs().getType();
  mlir::Type complexElemTy =
      getTypeConverter()->convertType(complexType.getElementType());
  auto lhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{0}));
  auto lhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, lhs, ArrayRef(int64_t{1}));
  auto rhsReal = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{0}));
  auto rhsImag = mlir::LLVM::ExtractValueOp::create(
      rewriter, loc, complexElemTy, rhs, ArrayRef(int64_t{1}));

  assert(!cir::MissingFeatures::fastMathFlags());
  mlir::Value newReal;
  mlir::Value newImag;
  if (cir::FenvAttr fenv = op.getFenvAttr()) {
    newReal = createConstrainedFPIntrinsicCall(
        rewriter, loc, {lhsReal, rhsReal}, complexElemTy, fenv,
        /*constrainedMnemonic=*/"fsub",
        /*hasRoundingMode=*/true);

    newImag = createConstrainedFPIntrinsicCall(
        rewriter, loc, {lhsImag, rhsImag}, complexElemTy, fenv,
        /*constrainedMnemonic=*/"fsub",
        /*hasRoundingMode=*/true);
  } else {
    newReal = mlir::LLVM::FSubOp::create(rewriter, loc, complexElemTy, lhsReal,
                                         rhsReal);
    newImag = mlir::LLVM::FSubOp::create(rewriter, loc, complexElemTy, lhsImag,
                                         rhsImag);
  }

  mlir::Type complexLLVMTy =
      getTypeConverter()->convertType(op.getResult().getType());
  auto initialComplex =
      mlir::LLVM::PoisonOp::create(rewriter, op->getLoc(), complexLLVMTy);

  auto realComplex = mlir::LLVM::InsertValueOp::create(
      rewriter, op->getLoc(), initialComplex, newReal, ArrayRef(int64_t{0}));

  rewriter.replaceOpWithNewOp<mlir::LLVM::InsertValueOp>(
      op, realComplex, newImag, ArrayRef(int64_t{1}));

  return mlir::success();
}

mlir::IntegerType computeBitfieldIntType(mlir::Type storageType,
                                         mlir::MLIRContext *context,
                                         unsigned &storageSize) {
  return TypeSwitch<mlir::Type, mlir::IntegerType>(storageType)
      .Case<cir::ArrayType>([&](cir::ArrayType atTy) {
        storageSize = atTy.getSize() * 8;
        return mlir::IntegerType::get(context, storageSize);
      })
      .Case<cir::IntType>([&](cir::IntType intTy) {
        storageSize = intTy.getWidth();
        return mlir::IntegerType::get(context, storageSize);
      })
      .Default([](mlir::Type) -> mlir::IntegerType {
        llvm_unreachable(
            "Either ArrayType or IntType expected for bitfields storage");
      });
}

mlir::LogicalResult CIRToLLVMSetBitfieldOpLowering::matchAndRewrite(
    cir::SetBitfieldOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);

  cir::BitfieldInfoAttr info = op.getBitfieldInfo();
  uint64_t size = info.getSize();
  uint64_t offset = info.getOffset();
  mlir::Type storageType = info.getStorageType();
  mlir::MLIRContext *context = storageType.getContext();

  unsigned storageSize = 0;

  mlir::IntegerType intType =
      computeBitfieldIntType(storageType, context, storageSize);

  mlir::Value srcVal = createIntCast(rewriter, adaptor.getSrc(), intType);
  unsigned srcWidth = storageSize;
  mlir::Value resultVal = srcVal;

  if (storageSize != size) {
    assert(storageSize > size && "Invalid bitfield size.");

    mlir::Value val = mlir::LLVM::LoadOp::create(
        rewriter, op.getLoc(), intType, adaptor.getAddr(),
        op.getAlignment().value_or(0), op.getIsVolatile());

    srcVal =
        createAnd(rewriter, srcVal, llvm::APInt::getLowBitsSet(srcWidth, size));
    resultVal = srcVal;
    srcVal = createShL(rewriter, srcVal, offset);

    // Mask out the original value.
    val = createAnd(rewriter, val,
                    ~llvm::APInt::getBitsSet(srcWidth, offset, offset + size));

    // Or together the unchanged values and the source value.
    srcVal = mlir::LLVM::OrOp::create(rewriter, op.getLoc(), val, srcVal);
  }

  mlir::LLVM::StoreOp::create(rewriter, op.getLoc(), srcVal, adaptor.getAddr(),
                              op.getAlignment().value_or(0),
                              op.getIsVolatile());

  mlir::Type resultTy = getTypeConverter()->convertType(op.getType());

  if (info.getIsSigned()) {
    assert(size <= storageSize);
    unsigned highBits = storageSize - size;

    if (highBits) {
      resultVal = createShL(rewriter, resultVal, highBits);
      resultVal = createAShR(rewriter, resultVal, highBits);
    }
  }

  resultVal = createIntCast(rewriter, resultVal,
                            mlir::cast<mlir::IntegerType>(resultTy),
                            info.getIsSigned());

  rewriter.replaceOp(op, resultVal);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexImagPtrOpLowering::matchAndRewrite(
    cir::ComplexImagPtrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::PointerType operandTy = op.getOperand().getType();
  mlir::Type resultLLVMTy = getTypeConverter()->convertType(op.getType());
  if (!resultLLVMTy)
    return emitTypeConversionError(op, op.getType());
  mlir::Type elementLLVMTy =
      getTypeConverter()->convertType(operandTy.getPointee());

  mlir::LLVM::GEPArg gepIndices[2] = {{0}, {1}};
  mlir::LLVM::GEPNoWrapFlags inboundsNuw =
      mlir::LLVM::GEPNoWrapFlags::inbounds | mlir::LLVM::GEPNoWrapFlags::nuw;
  rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      op, resultLLVMTy, elementLLVMTy, adaptor.getOperand(), gepIndices,
      inboundsNuw);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMComplexRealPtrOpLowering::matchAndRewrite(
    cir::ComplexRealPtrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::PointerType operandTy = op.getOperand().getType();
  mlir::Type resultLLVMTy = getTypeConverter()->convertType(op.getType());
  if (!resultLLVMTy)
    return emitTypeConversionError(op, op.getType());
  mlir::Type elementLLVMTy =
      getTypeConverter()->convertType(operandTy.getPointee());

  mlir::LLVM::GEPArg gepIndices[2] = {0, 0};
  mlir::LLVM::GEPNoWrapFlags inboundsNuw =
      mlir::LLVM::GEPNoWrapFlags::inbounds | mlir::LLVM::GEPNoWrapFlags::nuw;
  rewriter.replaceOpWithNewOp<mlir::LLVM::GEPOp>(
      op, resultLLVMTy, elementLLVMTy, adaptor.getOperand(), gepIndices,
      inboundsNuw);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMGetBitfieldOpLowering::matchAndRewrite(
    cir::GetBitfieldOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  mlir::OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);

  cir::BitfieldInfoAttr info = op.getBitfieldInfo();
  uint64_t size = info.getSize();
  uint64_t offset = info.getOffset();
  mlir::Type storageType = info.getStorageType();
  mlir::MLIRContext *context = storageType.getContext();
  unsigned storageSize = 0;

  mlir::IntegerType intType =
      computeBitfieldIntType(storageType, context, storageSize);

  mlir::Value val = mlir::LLVM::LoadOp::create(
      rewriter, op.getLoc(), intType, adaptor.getAddr(),
      op.getAlignment().value_or(0), op.getIsVolatile());
  val = mlir::LLVM::BitcastOp::create(rewriter, op.getLoc(), intType, val);

  if (info.getIsSigned()) {
    assert(static_cast<unsigned>(offset + size) <= storageSize);
    unsigned highBits = storageSize - offset - size;
    val = createShL(rewriter, val, highBits);
    val = createAShR(rewriter, val, offset + highBits);
  } else {
    val = createLShR(rewriter, val, offset);

    if (static_cast<unsigned>(offset) + size < storageSize)
      val = createAnd(rewriter, val,
                      llvm::APInt::getLowBitsSet(storageSize, size));
  }

  mlir::Type resTy = getTypeConverter()->convertType(op.getType());
  mlir::Value newOp = createIntCast(
      rewriter, val, mlir::cast<mlir::IntegerType>(resTy), info.getIsSigned());
  rewriter.replaceOp(op, newOp);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMInlineAsmOpLowering::matchAndRewrite(
    cir::InlineAsmOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type llResTy;
  if (op.getNumResults()) {
    llResTy = getTypeConverter()->convertType(op.getType(0));
    if (!llResTy)
      return emitTypeConversionError(op, op.getType(0));
  }

  cir::AsmFlavor dialect = op.getAsmFlavor();
  mlir::LLVM::AsmDialect llDialect = dialect == cir::AsmFlavor::x86_att
                                         ? mlir::LLVM::AsmDialect::AD_ATT
                                         : mlir::LLVM::AsmDialect::AD_Intel;

  SmallVector<mlir::Attribute> opAttrs;
  StringRef llvmAttrName = mlir::LLVM::InlineAsmOp::getElementTypeAttrName();

  // this is for the lowering to LLVM from LLVM dialect. Otherwise, if we
  // don't have the result (i.e. void type as a result of operation), the
  // element type attribute will be attached to the whole instruction, but not
  // to the operand
  if (!op.getNumResults())
    opAttrs.push_back(mlir::Attribute());

  // so far we infer the llvm dialect element type attr from
  // CIR operand type.
  for (auto [index, cirOp] : llvm::enumerate(op->getOperands())) {
    if (!op.isMemoryOperand(index)) {
      opAttrs.push_back(mlir::Attribute());
      continue;
    }

    llvm::SmallVector<mlir::NamedAttribute, 1> attrs;
    cir::PointerType typ = mlir::cast<cir::PointerType>(cirOp.getType());
    mlir::Type elementTy =
        convertTypeForMemory(*getTypeConverter(), dataLayout, typ.getPointee());
    if (!elementTy)
      return emitTypeConversionError(op, typ.getPointee());
    mlir::TypeAttr typAttr = mlir::TypeAttr::get(elementTy);

    attrs.push_back(rewriter.getNamedAttr(llvmAttrName, typAttr));
    mlir::DictionaryAttr newDict = rewriter.getDictionaryAttr(attrs);
    opAttrs.push_back(newDict);
  }

  rewriter.replaceOpWithNewOp<mlir::LLVM::InlineAsmOp>(
      op, llResTy, adaptor.getOperands(), op.getAsmStringAttr(),
      op.getConstraintsAttr(), op.getSideEffectsAttr(),
      /*is_align_stack*/ mlir::UnitAttr(),
      /*tail_call_kind*/
      mlir::LLVM::TailCallKindAttr::get(
          getContext(), mlir::LLVM::tailcallkind::TailCallKind::None),
      op.getConvergentAttr(),
      mlir::LLVM::AsmDialectAttr::get(getContext(), llDialect),
      rewriter.getArrayAttr(opAttrs));

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVAStartOpLowering::matchAndRewrite(
    cir::VAStartOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<mlir::LLVM::VaStartOp>(op, adaptor.getArgList());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVAEndOpLowering::matchAndRewrite(
    cir::VAEndOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<mlir::LLVM::VaEndOp>(op, adaptor.getArgList());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVACopyOpLowering::matchAndRewrite(
    cir::VACopyOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<mlir::LLVM::VaCopyOp>(op, adaptor.getDstList(),
                                                    adaptor.getSrcList());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMVAArgOpLowering::matchAndRewrite(
    cir::VAArgOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  assert(!cir::MissingFeatures::vaArgABILowering());
  mlir::Type llvmType =
      getTypeConverter()->convertType(op->getResultTypes().front());
  if (!llvmType)
    return mlir::failure();

  rewriter.replaceOpWithNewOp<mlir::LLVM::VaArgOp>(op, llvmType,
                                                   adaptor.getArgList());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMLabelOpLowering::matchAndRewrite(
    cir::LabelOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::MLIRContext *ctx = rewriter.getContext();
  mlir::Block *block = op->getBlock();
  // A BlockTagOp cannot reside in the entry block. The address of the entry
  // block cannot be taken
  if (block->isEntryBlock()) {
    mlir::Block *newBlock =
        rewriter.splitBlock(op->getBlock(), mlir::Block::iterator(op));
    rewriter.setInsertionPointToEnd(block);
    mlir::LLVM::BrOp::create(rewriter, op.getLoc(), newBlock);
  }
  auto tagAttr =
      mlir::LLVM::BlockTagAttr::get(ctx, blockInfoAddr.getTagIndex());
  rewriter.setInsertionPoint(op);

  auto blockTagOp =
      mlir::LLVM::BlockTagOp::create(rewriter, op->getLoc(), tagAttr);
  mlir::LLVM::LLVMFuncOp func = op->getParentOfType<mlir::LLVM::LLVMFuncOp>();
  auto blockInfoAttr =
      cir::BlockAddrInfoAttr::get(ctx, func.getSymName(), op.getLabel());
  blockInfoAddr.mapBlockTag(blockInfoAttr, blockTagOp);
  rewriter.eraseOp(op);

  return mlir::success();
}

mlir::LogicalResult CIRToLLVMBlockAddressOpLowering::matchAndRewrite(
    cir::BlockAddressOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::MLIRContext *ctx = rewriter.getContext();

  mlir::LLVM::BlockTagOp matchLabel =
      blockInfoAddr.lookupBlockTag(op.getBlockAddrInfoAttr());
  mlir::LLVM::BlockTagAttr tagAttr;
  if (!matchLabel)
    // If the BlockTagOp has not been emitted yet, use  a placeholder.
    // This will later be replaced with the correct tag index during
    // `resolveBlockAddressOp`.
    tagAttr = {};
  else
    tagAttr = matchLabel.getTag();

  auto blkAddr = mlir::LLVM::BlockAddressAttr::get(
      rewriter.getContext(), op.getBlockAddrInfoAttr().getFunc(), tagAttr);
  rewriter.setInsertionPoint(op);
  auto newOp = mlir::LLVM::BlockAddressOp::create(
      rewriter, op.getLoc(), mlir::LLVM::LLVMPointerType::get(ctx), blkAddr);
  if (!matchLabel)
    blockInfoAddr.addUnresolvedBlockAddress(newOp, op.getBlockAddrInfoAttr());
  rewriter.replaceOp(op, newOp);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMIndirectBrOpLowering::matchAndRewrite(
    cir::IndirectBrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  mlir::Value targetAddr = adaptor.getAddr();

  // If the poison attribute is set, use llvm.mlir.poison as the address.
  // This happens when the block has no predecessors and is essentially
  // unreachable. Do NOT erase the block argument directly, as that violates
  // the MLIR dialect conversion framework contract (the framework tracks block
  // arguments and will clean them up). A block with no predecessors simply
  // produces no PHI node.
  if (op.getPoison()) {
    auto llvmPtrType = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
    targetAddr =
        mlir::LLVM::PoisonOp::create(rewriter, op->getLoc(), llvmPtrType);
  }

  rewriter.replaceOpWithNewOp<mlir::LLVM::IndirectBrOp>(
      op, targetAddr, adaptor.getSuccOperands(), op.getSuccessors());
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMTokenNoneOpLowering::matchAndRewrite(
    cir::TokenNoneOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  rewriter.replaceOpWithNewOp<mlir::LLVM::NoneTokenOp>(
      op, mlir::TokenType::get(rewriter.getContext()));
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMCpuIdOpLowering::matchAndRewrite(
    cir::CpuIdOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::ModuleOp moduleOp = op->getParentOfType<mlir::ModuleOp>();
  std::optional<llvm::Triple> triple = cir::getTripleFromModule(moduleOp);
  if (!triple)
    return op.emitOpError()
           << "requires a '" << cir::CIRDialect::getTripleAttrName()
           << "' module attribute";

  mlir::Type i32Ty = rewriter.getI32Type();
  mlir::Type i32PtrTy = mlir::LLVM::LLVMPointerType::get(i32Ty.getContext(), 0);

  mlir::Type cpuidRetTy = mlir::LLVM::LLVMStructType::getLiteral(
      rewriter.getContext(), {i32Ty, i32Ty, i32Ty, i32Ty});

  mlir::Value functionId = adaptor.getFunctionId();
  mlir::Value subFunctionId = adaptor.getSubFunctionId();

  StringRef asmString, constraints;
  if (triple->getArch() == llvm::Triple::x86) {
    asmString = "cpuid";
    constraints = "={ax},={bx},={cx},={dx},{ax},{cx}";
  } else {
    // x86-64 uses %rbx as the base register, so preserve it.
    asmString = "xchgq %rbx, ${1:q}\n"
                "cpuid\n"
                "xchgq %rbx, ${1:q}";
    constraints = "={ax},=r,={cx},={dx},0,2";
  }

  mlir::Value inlineAsm =
      mlir::LLVM::InlineAsmOp::create(
          rewriter, op.getLoc(), cpuidRetTy, {functionId, subFunctionId},
          rewriter.getStringAttr(asmString),
          rewriter.getStringAttr(constraints),
          /*has_side_effects=*/mlir::UnitAttr{},
          /*is_align_stack=*/mlir::UnitAttr{},
          /*tail_call_kind=*/mlir::LLVM::TailCallKindAttr{},
          /*convergent=*/{},
          /*asm_dialect=*/mlir::LLVM::AsmDialectAttr{},
          /*operand_attrs=*/mlir::ArrayAttr{})
          .getResult(0);

  mlir::Value basePtr = adaptor.getCpuInfo();

  unsigned alignment = dataLayout.getTypeABIAlignment(i32Ty);
  for (unsigned i = 0; i < 4; i++) {
    mlir::Value extracted =
        mlir::LLVM::ExtractValueOp::create(rewriter, op.getLoc(), inlineAsm, i)
            .getResult();
    mlir::Value index = mlir::LLVM::ConstantOp::create(
        rewriter, op.getLoc(), i32Ty, rewriter.getI32IntegerAttr(i));
    llvm::SmallVector<mlir::Value, 1> gepIndices = {index};
    mlir::Value storePtr = mlir::LLVM::GEPOp::create(
                               rewriter, op.getLoc(), i32PtrTy, i32Ty, basePtr,
                               gepIndices, mlir::LLVM::GEPNoWrapFlags::inbounds)
                               .getResult();
    mlir::LLVM::StoreOp::create(rewriter, op.getLoc(), extracted, storePtr,
                                alignment);
  }

  rewriter.eraseOp(op);
  return mlir::success();
}

mlir::LogicalResult CIRToLLVMMemChrOpLowering::matchAndRewrite(
    cir::MemChrOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  auto llvmPtrTy = mlir::LLVM::LLVMPointerType::get(rewriter.getContext());
  mlir::Type srcTy = getTypeConverter()->convertType(op.getSrc().getType());
  mlir::Type patternTy =
      getTypeConverter()->convertType(op.getPattern().getType());
  mlir::Type lenTy = getTypeConverter()->convertType(op.getLen().getType());
  auto fnTy =
      mlir::LLVM::LLVMFunctionType::get(llvmPtrTy, {srcTy, patternTy, lenTy},
                                        /*isVarArg=*/false);
  llvm::StringRef fnName = "memchr";

  mlir::Builder b(rewriter.getContext());
  mlir::NamedAttribute noundefAttr =
      b.getNamedAttr("llvm.noundef", b.getUnitAttr());
  mlir::DictionaryAttr noundefDict = mlir::DictionaryAttr::get(
      rewriter.getContext(), llvm::ArrayRef(noundefAttr));
  SmallVector<mlir::Attribute> argAttrVec(3, noundefDict);
  mlir::ArrayAttr argAttrs =
      mlir::ArrayAttr::get(rewriter.getContext(), argAttrVec);

  createLLVMFuncOpIfNotExist(rewriter, symbolTables, op, fnName, fnTy,
                             argAttrs);

  mlir::LLVM::CallOp newCall = rewriter.replaceOpWithNewOp<mlir::LLVM::CallOp>(
      op, mlir::TypeRange{llvmPtrTy}, fnName,
      mlir::ValueRange{adaptor.getSrc(), adaptor.getPattern(),
                       adaptor.getLen()});
  newCall.setArgAttrsAttr(argAttrs);
  return mlir::success();
}

// Function to do the clear-padding operation. This is a faithful translation of
// CGBuiltin.cpp's ClearPadding function.
static void clearPadding(mlir::ConversionPatternRewriter &rewriter,
                         mlir::Location loc, mlir::Value inputPtr,
                         uint64_t baseAlignment,
                         cir::OffsetPairAttr paddingAttr) {
  // FIXME(cir): Classic-codegen pulls this from the data layout, but MLIR
  // DataLayout just assumes it is 8 everywhere (as does all our lowering).
  // Clang doesn't support any non-8-bit-CHAR_BIT architectures, but keeping
  // this separate so we can use it next time.
  uint64_t charWidth = 8;
  mlir::Type i8Ty = rewriter.getI8Type();
  mlir::Type ptrTy = mlir::LLVM::LLVMPointerType::get(i8Ty.getContext());

  auto startByte = paddingAttr.getStart() / charWidth;
  auto startBit = paddingAttr.getStart() % charWidth;
  auto endByte = paddingAttr.getEnd() / charWidth;
  auto endBit = paddingAttr.getEnd() % charWidth;

  if (startByte == endByte) {
    // Interval is within a single byte
    auto index = mlir::LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getI32Type(), startByte);
    auto element = mlir::LLVM::GEPOp::create(rewriter, loc, ptrTy, i8Ty,
                                             inputPtr, {index});

    uint64_t adjustedAlignment = llvm::MinAlign(baseAlignment, startByte);

    auto value = mlir::LLVM::LoadOp::create(rewriter, loc, i8Ty, element,
                                            adjustedAlignment);

    // Create mask to clear bits within the byte
    // We want to clear bits from StartBit to EndBit-1
    uint8_t bitsToClear = ((1 << endBit) - 1) & ~((1 << startBit) - 1);
    uint8_t bitsToKeep = ~bitsToClear;
    auto maskValue =
        mlir::LLVM::ConstantOp::create(rewriter, loc, i8Ty, bitsToKeep);
    auto newValue = mlir::LLVM::AndOp::create(rewriter, loc, value, maskValue);

    mlir::LLVM::StoreOp::create(rewriter, loc, newValue, element,
                                adjustedAlignment);
  } else {
    // Handle the start byte
    if (startBit != 0) {
      auto index = mlir::LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI32Type(), startByte);
      auto element = mlir::LLVM::GEPOp::create(rewriter, loc, ptrTy, i8Ty,
                                               inputPtr, {index});
      uint64_t adjustedAlignment = llvm::MinAlign(baseAlignment, startByte);

      auto value = mlir::LLVM::LoadOp::create(rewriter, loc, i8Ty, element,
                                              adjustedAlignment);

      uint8_t bitsToClear = ((1 << (charWidth - startBit)) - 1) << startBit;
      uint8_t bitsToKeep = ~bitsToClear;
      auto maskValue =
          mlir::LLVM::ConstantOp::create(rewriter, loc, i8Ty, bitsToKeep);
      auto newValue =
          mlir::LLVM::AndOp::create(rewriter, loc, value, maskValue);

      mlir::LLVM::StoreOp::create(rewriter, loc, newValue, element,
                                  adjustedAlignment);
      ++startByte;
    }

    // Handle full bytes in the middle
    for (auto offset = startByte; offset < endByte; ++offset) {
      auto index = mlir::LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI32Type(), offset);
      auto element = mlir::LLVM::GEPOp::create(rewriter, loc, ptrTy, i8Ty,
                                               inputPtr, {index});
      uint64_t adjustedAlignment = llvm::MinAlign(baseAlignment, offset);

      auto zero = mlir::LLVM::ConstantOp::create(rewriter, loc, i8Ty, 0);
      mlir::LLVM::StoreOp::create(rewriter, loc, zero, element,
                                  adjustedAlignment);
    }

    // Handle the end byte
    if (endBit != 0) {
      auto index = mlir::LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getI32Type(), endByte);
      auto element = mlir::LLVM::GEPOp::create(rewriter, loc, ptrTy, i8Ty,
                                               inputPtr, {index});
      uint64_t adjustedAlignment = llvm::MinAlign(baseAlignment, endByte);

      auto value = mlir::LLVM::LoadOp::create(rewriter, loc, i8Ty, element,
                                              adjustedAlignment);

      uint8_t bitsToClear = (1 << endBit) - 1;
      uint8_t bitsToKeep = ~bitsToClear;
      auto maskValue =
          mlir::LLVM::ConstantOp::create(rewriter, loc, i8Ty, bitsToKeep);
      auto newValue =
          mlir::LLVM::AndOp::create(rewriter, loc, value, maskValue);

      mlir::LLVM::StoreOp::create(rewriter, loc, newValue, element,
                                  adjustedAlignment);
    }
  }
}

mlir::LogicalResult CIRToLLVMClearPaddingOpLowering::matchAndRewrite(
    cir::ClearPaddingOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  mlir::Value inputPtr = adaptor.getArg();
  for (mlir::Attribute attr : op.getPadding())
    clearPadding(rewriter, op.getLoc(), inputPtr, op.getAlignment(),
                 cast<cir::OffsetPairAttr>(attr));

  rewriter.eraseOp(op);
  return mlir::success();
}

std::unique_ptr<mlir::Pass> createConvertCIRToLLVMPass() {
  return std::make_unique<ConvertCIRToLLVMPass>();
}

void registerCIRToLLVMPasses() {
  mlir::registerPass(createConvertCIRToLLVMPass);
  mlir::LLVM::registerLLVMSimplifyCFGPass();
  mlir::omp::registerOpenMPPasses();
}

void populateCIRToLLVMPasses(mlir::OpPassManager &pm, bool enableOpenMP,
                             bool enableOptimizations) {
  mlir::populateCIRPreLoweringPasses(pm);
  if (enableOpenMP)
    pm.addPass(mlir::omp::createMarkDeclareTargetPass());
  pm.addPass(createConvertCIRToLLVMPass());
  if (enableOpenMP) {
    pm.addPass(mlir::omp::createHostOpFilteringPass());
    pm.nest<mlir::LLVM::LLVMFuncOp>().addPass(
        mlir::omp::createStackToSharedPass());
  }
  if (enableOptimizations)
    pm.nest<mlir::LLVM::LLVMFuncOp>().addPass(
        mlir::LLVM::createLLVMSimplifyCFGPass());
}

std::unique_ptr<llvm::Module> lowerDirectlyFromCIRToLLVMIR(
    mlir::ModuleOp mlirModule, LLVMContext &llvmCtx, bool enableOpenMP,
    StringRef mlirSaveTempsOutFile, llvm::vfs::FileSystem *fs,
    bool enableOptimizations, bool disableVerification) {
  llvm::TimeTraceScope scope("lower from CIR to LLVM directly");

  mlir::MLIRContext *mlirCtx = mlirModule.getContext();

  mlir::PassManager pm(mlirCtx);
  populateCIRToLLVMPasses(pm, enableOpenMP, enableOptimizations);

  (void)mlir::applyPassManagerCLOptions(pm);

  // The failing pass has already reported its error through the MLIR
  // diagnostic engine.
  if (mlir::failed(pm.run(mlirModule)))
    return nullptr;

  if (!mlirSaveTempsOutFile.empty()) {
    std::error_code ec;
    llvm::raw_fd_ostream out(mlirSaveTempsOutFile, ec);
    if (!ec)
      mlirModule->print(out);
  }

  mlir::registerBuiltinDialectTranslation(*mlirCtx);
  mlir::registerLLVMDialectTranslation(*mlirCtx);
  mlir::registerOpenMPDialectTranslation(*mlirCtx);
  mlir::registerCIRDialectTranslation(*mlirCtx);

  llvm::TimeTraceScope translateScope("translateModuleToLLVMIR");

  StringRef moduleName = mlirModule.getName().value_or("CIRToLLVMModule");
  std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(
      mlirModule, llvmCtx, moduleName, disableVerification, fs);

  return llvmModule;
}
} // namespace direct
} // namespace cir
