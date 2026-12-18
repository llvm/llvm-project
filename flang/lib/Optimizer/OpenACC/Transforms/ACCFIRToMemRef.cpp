//===- ACCFIRToMemRef.cpp - Convert OpenACC FIR reduction ops to MemRef ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass converts OpenACC reduction operations (`acc.reduction_init`,
// `acc.reduction_combine`, and `acc.reduction_combine_region`) with FIR-typed
// operands to operate on MemRef-typed operands, reusing
// `fir::FIRToMemRefTypeConverter`.
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/OpenACC/Analysis/FIROpenACCSupportAnalysis.h"
#include "flang/Optimizer/OpenACC/Passes.h"
#include "flang/Optimizer/OpenACC/Support/FIROpenACCUtils.h"
#include "flang/Optimizer/Transforms/FIRToMemRefTypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

#define GEN_PASS_DEF_ACCFIRTOMEMREF
#include "flang/Optimizer/OpenACC/Passes.h.inc"

using namespace mlir;

namespace {

static bool isFirBoxRefType(Type type) {
  return fir::isa_ref_type(type) &&
         fir::isa_box_type(fir::unwrapRefType(type));
}

/// Check whether a reduction operand type can be converted to a memref.
static bool canConvertReductionOperand(Type ty,
                                       fir::FIRToMemRefTypeConverter &tc) {
  if (isa<MemRefType>(ty))
    return true;
  if (auto boxTy = dyn_cast<fir::BoxType>(ty)) {
    auto seqTy =
        dyn_cast<fir::SequenceType>(fir::unwrapRefType(boxTy.getEleTy()));
    return seqTy && tc.convertibleMemrefType(ty);
  }
  return tc.convertibleMemrefType(ty);
}

/// Extract the data pointer, extents, and element strides from a `!fir.box`
/// array descriptor into a strided `memref` via `memref.reinterpret_cast`.
static Value extractBoxDataAsMemRef(Value boxVal, OpBuilder &b, Location loc,
                                    fir::FIRToMemRefTypeConverter &tc) {
  auto boxTy = cast<fir::BoxType>(boxVal.getType());
  auto seqTy = cast<fir::SequenceType>(fir::unwrapRefType(boxTy.getEleTy()));
  unsigned rank = seqTy.getDimension();

  Value addr = fir::BoxAddrOp::create(b, loc, boxVal);
  Type indexTy = b.getIndexType();
  Value elemSize = fir::BoxEleSizeOp::create(b, loc, indexTy, boxVal);

  // Fortran stores dimensions in column-major order; iterate in reverse so
  // sizes and strides match MLIR row-major memref convention.
  SmallVector<Value> sizes, strides;
  for (unsigned i = 0; i < rank; ++i) {
    auto dimOp = fir::BoxDimsOp::create(
        b, loc, indexTy, indexTy, indexTy, boxVal,
        arith::ConstantIndexOp::create(b, loc, rank - 1 - i));
    sizes.push_back(dimOp.getExtent());
    strides.push_back(
        arith::DivSIOp::create(b, loc, dimOp.getByteStride(), elemSize));
  }

  Type elemTy = tc.convertType(fir::getFortranElementType(boxTy.getEleTy()));
  Value flat = fir::ConvertOp::create(
      b, loc, MemRefType::get({ShapedType::kDynamic}, elemTy), addr);

  Value zero = arith::ConstantIndexOp::create(b, loc, 0);
  SmallVector<int64_t> dynDims(rank, ShapedType::kDynamic);
  return memref::ReinterpretCastOp::create(
      b, loc,
      MemRefType::get(dynDims, elemTy,
                      StridedLayoutAttr::get(b.getContext(),
                                             ShapedType::kDynamic, dynDims)),
      flat, zero, sizes, strides);
}

/// Convert a reduction operand to a memref:
///   - already a MemRef: returned as-is
///   - `!fir.box<T>`: extracted via `extractBoxDataAsMemRef`
///   - FIR ref/heap/ptr: `fir.convert`
static Value convertReductionOperand(Value val, IRRewriter &rewriter,
                                     Location loc,
                                     fir::FIRToMemRefTypeConverter &tc) {
  Type ty = val.getType();
  if (isa<MemRefType>(ty))
    return val;
  if (isa<fir::BoxType>(ty))
    return extractBoxDataAsMemRef(val, rewriter, loc, tc);
  return fir::ConvertOp::create(rewriter, loc, tc.convertMemrefType(ty), val);
}

/// Report an operation this pass cannot convert yet through OpenACCSupport.
/// The caller fails the pass once the walk has finished.
static LogicalResult emitUnsupported(mlir::acc::OpenACCSupport &support,
                                     Location loc, const Twine &message) {
  (void)support.emitNYI(loc, message);
  return failure();
}

/// Returns true if every user of \p v is an ACC reduction combine op.
static bool hasOnlyCombineUsers(Value v) {
  return llvm::all_of(v.getUsers(), [](Operation *user) {
    return isa<acc::ReductionCombineOp, acc::ReductionCombineRegionOp>(user);
  });
}

static LogicalResult rewriteReductionInitOp(acc::ReductionInitOp op,
                                            IRRewriter &rewriter,
                                            fir::FIRToMemRefTypeConverter &tc,
                                            mlir::acc::OpenACCSupport &support) {
  Type firType = op.getVar().getType();
  if (isa<MemRefType>(firType) || isFirBoxRefType(firType) ||
      !canConvertReductionOperand(firType, tc))
    return success();

  bool isBox = isa<fir::BoxType>(firType);
  // A boxed result is replaced by a strided memref, which only the combine ops
  // accept as an operand.
  if (isBox && !hasOnlyCombineUsers(op.getResult()))
    return emitUnsupported(support, op.getLoc(),
                           "boxed reduction init result used by an op other "
                           "than a reduction combine");

  Location loc = op.getLoc();
  rewriter.setInsertionPoint(op);

  Value convertedInput = convertReductionOperand(op.getVar(), rewriter, loc, tc);

  auto reductionInitOp = acc::ReductionInitOp::create(
      rewriter, loc, convertedInput, op.getBounds(),
      op.getReductionOperatorAttr());

  // Keep the original variable name if it has one. Otherwise derive it from the
  // variable operand, where FIR names (fir.declare, bindc_name) live.
  if (auto varNameAttr = op->getDiscardableAttrOfType<acc::VarNameAttr>(
          acc::getVarNameAttrName())) {
    reductionInitOp->setDiscardableAttr(acc::getVarNameAttrName(), varNameAttr);
  } else if (std::string name = fir::acc::getVariableName(op.getVar());
             !name.empty()) {
    reductionInitOp->setDiscardableAttr(
        acc::getVarNameAttrName(),
        acc::VarNameAttr::get(op->getContext(), name));
  }
  if (auto parDimsAttr = acc::getParDimsAttr(op))
    acc::setParDimsAttr(reductionInitOp, parDimsAttr);

  reductionInitOp.getRegion().takeBody(op.getRegion());

  Block *block = &reductionInitOp.getRegion().front();
  Operation *terminator = block->getTerminator();
  SmallVector<Value> convertedValues;
  rewriter.setInsertionPoint(terminator);
  for (Value operand : terminator->getOperands())
    convertedValues.push_back(
        convertReductionOperand(operand, rewriter, loc, tc));
  acc::YieldOp::create(rewriter, loc, convertedValues);
  terminator->erase();

  rewriter.setInsertionPointAfter(reductionInitOp);

  // For box inputs, expose the strided memref result directly so downstream
  // combine ops preserve the strided layout. For ref/heap/ptr inputs, convert
  // back to the original FIR type for remaining FIR consumers.
  if (isBox) {
    rewriter.replaceOp(op, reductionInitOp.getResult());
  } else {
    rewriter.replaceOp(op, fir::ConvertOp::create(rewriter, loc, firType,
                                                  reductionInitOp.getResult()));
  }
  return success();
}

static LogicalResult rewriteReductionCombineOp(acc::ReductionCombineOp op,
                                               IRRewriter &rewriter,
                                               fir::FIRToMemRefTypeConverter &tc,
                                               mlir::acc::OpenACCSupport &support) {
  Type srcTy = op.getSrcMemref().getType();
  Type destTy = op.getDestMemref().getType();
  // Ref-to-box operands are left for later descriptor legalization.
  if (isFirBoxRefType(srcTy) || isFirBoxRefType(destTy))
    return success();
  if (isa<MemRefType>(srcTy) && isa<MemRefType>(destTy))
    return success();
  if (!canConvertReductionOperand(srcTy, tc) ||
      !canConvertReductionOperand(destTy, tc))
    return emitUnsupported(support, op.getLoc(),
                           "reduction combine on a non-convertible memref type");

  rewriter.setInsertionPoint(op);
  Location loc = op.getLoc();
  Value newSrc = convertReductionOperand(op.getSrcMemref(), rewriter, loc, tc);
  Value newDest =
      convertReductionOperand(op.getDestMemref(), rewriter, loc, tc);

  rewriter.replaceOp(op, acc::ReductionCombineOp::create(
                             rewriter, loc, newDest, newSrc,
                             op.getReductionOperator()));
  return success();
}

static LogicalResult
rewriteReductionCombineRegionOp(acc::ReductionCombineRegionOp op,
                                IRRewriter &rewriter,
                                fir::FIRToMemRefTypeConverter &tc,
                                mlir::acc::OpenACCSupport &support) {
  Type srcTy = op.getSrcVar().getType();
  Type destTy = op.getDestVar().getType();
  // Ref-to-box operands are left for later descriptor legalization.
  if (isFirBoxRefType(srcTy) || isFirBoxRefType(destTy))
    return success();
  if (isa<MemRefType>(srcTy) && isa<MemRefType>(destTy))
    return success();
  if (!canConvertReductionOperand(srcTy, tc) ||
      !canConvertReductionOperand(destTy, tc))
    return emitUnsupported(
        support, op.getLoc(),
        "reduction combine region on a non-convertible memref type");

  rewriter.setInsertionPoint(op);
  Location loc = op.getLoc();
  Value newDest = convertReductionOperand(op.getDestVar(), rewriter, loc, tc);
  Value newSrc = convertReductionOperand(op.getSrcVar(), rewriter, loc, tc);

  auto newOp =
      acc::ReductionCombineRegionOp::create(rewriter, loc, newDest, newSrc);
  if (auto parDimsAttr = acc::getParDimsAttr(op))
    acc::setParDimsAttr(newOp, parDimsAttr);
  newOp.getRegion().takeBody(op.getRegion());
  rewriter.replaceOp(op, newOp);
  return success();
}

class ACCFIRToMemRef
    : public fir::acc::impl::ACCFIRToMemRefBase<ACCFIRToMemRef> {
public:
  using ACCFIRToMemRefBase::ACCFIRToMemRefBase;

  void runOnOperation() override;
};

void ACCFIRToMemRef::runOnOperation() {
  func::FuncOp func = getOperation();
  ModuleOp mod = func->getParentOfType<ModuleOp>();
  if (!mod)
    return;

  // Diagnostics go through OpenACCSupport. Use the FIR implementation
  // registered earlier in the pipeline, or register it when this pass runs on
  // its own.
  auto cachedAnalysis =
      getCachedParentAnalysis<mlir::acc::OpenACCSupport>(func->getParentOp());
  mlir::acc::OpenACCSupport *localSupport = nullptr;
  if (!cachedAnalysis) {
    localSupport = &getAnalysis<mlir::acc::OpenACCSupport>();
    localSupport->setImplementation(fir::acc::FIROpenACCSupportAnalysis());
  }
  mlir::acc::OpenACCSupport &accSupport =
      cachedAnalysis ? cachedAnalysis->get() : *localSupport;

  fir::FIRToMemRefTypeConverter typeConverter(mod);
  typeConverter.setConvertComplexTypes(true);
  typeConverter.setPreserveLogicalTypes(preserveLogicalOps);

  IRRewriter rewriter(func.getContext());
  bool unsupported = false;

  func.walk([&](Operation *op) {
    LogicalResult result = success();
    if (auto reductionInitOp = dyn_cast<acc::ReductionInitOp>(op))
      result = rewriteReductionInitOp(reductionInitOp, rewriter, typeConverter,
                                      accSupport);
    else if (auto reductionCombineOp = dyn_cast<acc::ReductionCombineOp>(op))
      result = rewriteReductionCombineOp(reductionCombineOp, rewriter,
                                         typeConverter, accSupport);
    else if (auto combineRegionOp = dyn_cast<acc::ReductionCombineRegionOp>(op))
      result = rewriteReductionCombineRegionOp(combineRegionOp, rewriter,
                                               typeConverter, accSupport);
    if (failed(result))
      unsupported = true;
  });

  if (unsupported)
    signalPassFailure();
}

} // namespace
