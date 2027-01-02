//===- SimplifyContiguousArrayCoor.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
/// \file
/// This pass rewrites fir.array_coor operations accessing the elements
/// of contiguous arrays described by boxes:
///   %addr = fir.array_coor %box(%shift) [%slice] %i, %j
/// into fir.array_coor operations on the base addresses of the arrays:
///   %base = fir.box_addr %box
///   %addr = fir.array_coor %base(%shape_shift) [%slice] %i, %j
/// where the shape is made of the original lower bounds and the extents
/// of the box. The address computation then uses the extents instead of
/// the byte strides from the box. In particular, the stride of the innermost
/// dimension is the element size, which is usually a compile time constant.
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Builder/Character.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/Dialect/Support/FIRContext.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"

#define GEN_PASS_DEF_SIMPLIFYCONTIGUOUSARRAYCOOR
#include "flang/Optimizer/Transforms/Passes.h.inc"

namespace {
class SimplifyContiguousArrayCoorPass
    : public fir::impl::SimplifyContiguousArrayCoorBase<
          SimplifyContiguousArrayCoorPass> {
public:
  void runOnOperation() override;
};
} // namespace

/// Returns true if the elements of type \p eleTy can be accessed
/// with fir.array_coor on the base address of their array.
static bool isSupportedElementType(mlir::Type eleTy) {
  // The size of an assumed type element is unknown.
  if (mlir::isa<mlir::NoneType>(eleTy))
    return false;
  // fir.array_coor on a box takes no length parameters, but on a reference
  // it needs those of a derived type, and code generation does not support
  // reading them from a box yet. The length of a CHARACTER element can be
  // read from the box.
  if (auto recTy = mlir::dyn_cast<fir::RecordType>(eleTy))
    return recTy.getNumLenParams() == 0;
  return true;
}

/// Rewrites \p coor into fir.array_coor on the base address of its box,
/// if the box describes a contiguous array. \p contiguity caches the
/// contiguity of the boxes.
static void rewriteArrayCoor(fir::ArrayCoorOp coor, fir::FirOpBuilder &builder,
                             llvm::DenseMap<mlir::Value, bool> &contiguity) {
  mlir::Value box = coor.getMemref();
  auto boxTy = mlir::dyn_cast<fir::BoxType>(box.getType());
  if (!boxTy)
    return;
  auto seqTy = mlir::dyn_cast_or_null<fir::SequenceType>(
      fir::dyn_cast_ptrOrBoxEleTy(boxTy));
  if (!seqTy || seqTy.hasUnknownShape() ||
      coor.getIndices().size() != seqTy.getDimension())
    return;
  mlir::Type eleTy = seqTy.getEleTy();
  if (!isSupportedElementType(eleTy))
    return;
  // Codegen accepts the length operand of an access through a reference
  // only if the result has a dynamic length.
  auto charTy = mlir::dyn_cast<fir::CharacterType>(eleTy);
  bool hasDynamicLen = charTy && charTy.hasDynamicLen();
  if (hasDynamicLen &&
      !fir::characterWithDynamicLen(fir::dyn_cast_ptrEleTy(coor.getType())))
    return;

  // Codegen takes the lower bounds of a box-based access from
  // the shift operand, and uses 1 without it.
  llvm::SmallVector<mlir::Value> lbounds;
  if (mlir::Value shape = coor.getShape()) {
    mlir::Operation *shapeDef = shape.getDefiningOp();
    if (auto shiftOp = mlir::dyn_cast_or_null<fir::ShiftOp>(shapeDef))
      llvm::append_range(lbounds, shiftOp.getOrigins());
    else if (auto shapeShiftOp =
                 mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef))
      llvm::append_range(lbounds, shapeShiftOp.getOrigins());
    else if (!mlir::isa_and_nonnull<fir::ShapeOp>(shapeDef))
      return;
  }

  // Until issue #256277 is fixed, an OPTIONAL dummy argument with the
  // CONTIGUOUS attribute may be discontiguous: flang does not copy
  // a discontiguous array that C passes to a CONTIGUOUS dummy argument of
  // a BIND(C) procedure, and the procedure may pass the array on to other
  // procedures. Lowering uses the strides from the box of such an argument
  // for the references to its array elements, e.g. x(i), and this pass
  // leaves the accesses through boxes that may be absent as they are.
  // The accesses through the associate names of such an argument in
  // ASSOCIATE and SELECT RANK constructs are not covered.
  auto [it, inserted] = contiguity.try_emplace(box, false);
  if (inserted)
    it->second = hlfir::isSimplyContiguous(box, /*checkWhole=*/true) &&
                 !fir::mayBeAbsentBox(box);
  if (!it->second)
    return;

  // Create the new operations right before the access, because a box
  // of an OPTIONAL argument may only be read when it is present.
  mlir::Location loc = coor.getLoc();
  builder.setInsertionPoint(coor);
  mlir::Type idxTy = builder.getIndexType();
  llvm::SmallVector<mlir::Value> extents;
  for (auto [dim, extent] : llvm::enumerate(seqTy.getShape())) {
    if (extent != fir::SequenceType::getUnknownExtent()) {
      extents.push_back(builder.createIntegerConstant(loc, idxTy, extent));
    } else {
      mlir::Value dimValue = builder.createIntegerConstant(loc, idxTy, dim);
      auto dims = fir::BoxDimsOp::create(builder, loc, idxTy, idxTy, idxTy, box,
                                         dimValue);
      extents.push_back(dims.getExtent());
    }
  }
  mlir::Value newShape = lbounds.empty()
                             ? builder.genShape(loc, extents)
                             : builder.genShape(loc, lbounds, extents);
  llvm::SmallVector<mlir::Value> typeParams;
  if (hasDynamicLen)
    typeParams.push_back(
        fir::factory::CharacterExprHelper{builder, loc}.readLengthFromBox(
            box, charTy));
  mlir::Value base =
      fir::BoxAddrOp::create(builder, loc, boxTy.getBaseAddressType(), box);
  auto newCoor =
      fir::ArrayCoorOp::create(builder, loc, coor.getType(), base, newShape,
                               coor.getSlice(), coor.getIndices(), typeParams);
  coor.replaceAllUsesWith(newCoor.getResult());
  coor.erase();
}

void SimplifyContiguousArrayCoorPass::runOnOperation() {
  mlir::func::FuncOp func = getOperation();
  llvm::SmallVector<fir::ArrayCoorOp> coors;
  func.walk([&](fir::ArrayCoorOp coor) {
    if (mlir::isa<fir::BoxType>(coor.getMemref().getType()))
      coors.push_back(coor);
  });
  if (coors.empty())
    return;

  fir::FirOpBuilder builder(func, fir::getKindMapping(func));
  llvm::DenseMap<mlir::Value, bool> contiguity;
  for (fir::ArrayCoorOp coor : coors)
    rewriteArrayCoor(coor, builder, contiguity);
}
