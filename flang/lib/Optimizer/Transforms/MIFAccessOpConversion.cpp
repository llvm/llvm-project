//===-- MIFAccessOpConversion.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "flang/Optimizer/Builder/MIFCommon.h"
#include "flang/Optimizer/Builder/Todo.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/MIF/MIFDialect.h"
#include "flang/Optimizer/Dialect/MIF/MIFOps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace fir {
#define GEN_PASS_DEF_MIFACCESSOPCONVERSION
#include "flang/Optimizer/Transforms/Passes.h.inc"
} // namespace fir

namespace {

/// Build a box that describes the designated coarray (without taking the
/// cosubscript into account). This provides the information needed to compute
/// the offset and size_in_bytes in MIFOpConversion since we are replacing
/// hlfir.designate.
static mlir::Value genCoarrayBox(mlir::PatternRewriter &rewriter,
                                 hlfir::DesignateOp designate) {
  fir::FirOpBuilder builder(rewriter, designate.getOperation());
  mlir::Location loc = designate.getLoc();

  bool isArrSection =
      llvm::any_of(designate.getIsTriplet(), [](bool t) { return t; });
  if (!isArrSection)
    return designate.getMemref();

  mlir::Type idxTy = builder.getIndexType();
  mlir::Value memref = designate.getMemref();

  llvm::SmallVector<mlir::Value> triples;
  mlir::Value undef;
  auto indices = designate.getIndices();
  unsigned pos = 0;
  for (bool isTriplet : designate.getIsTriplet()) {
    if (isTriplet) {
      for (int k = 0; k < 3; ++k)
        triples.push_back(builder.createConvert(loc, idxTy, indices[pos++]));
    } else {
      triples.push_back(builder.createConvert(loc, idxTy, indices[pos++]));
      triples.push_back(undef);
      triples.push_back(undef);
    }
  }
  mlir::Value slice = fir::SliceOp::create(builder, loc, triples,
                                           /*fields=*/mlir::ValueRange{},
                                           /*substr=*/mlir::ValueRange{});

  mlir::Type resTy = designate.getResult().getType();
  mlir::Type boxTy =
      mlir::isa<fir::BaseBoxType>(resTy)
          ? resTy
          : mlir::Type(fir::BoxType::get(fir::unwrapRefType(resTy)));
  if (mlir::isa<fir::BaseBoxType>(memref.getType()))
    return fir::ReboxOp::create(builder, loc, boxTy, memref,
                                /*shape=*/mlir::Value{}, slice);
  mlir::Value shape = hlfir::genShape(loc, builder, hlfir::Entity{memref});
  return fir::EmboxOp::create(builder, loc, boxTy, memref, shape, slice,
                              /*typeparams=*/mlir::ValueRange{});
}

struct DesignateOpConversion
    : public mlir::OpRewritePattern<hlfir::DesignateOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(hlfir::DesignateOp designate,
                  mlir::PatternRewriter &rewriter) const override {
    // hlfir.designate contains cosbuscripts, so we can use MIF to retrieve data
    // from the remote image if there is no attribute preventing it from being
    // replaced.
    if (!designate.getCosubscripts().empty() &&
        !designate->hasAttr(mifNoImplicitGetAttrName)) {
      fir::FirOpBuilder builder(rewriter, designate.getOperation());
      mlir::Location loc = designate.getLoc();
      mlir::Value empty;

      mlir::Value src = genCoarrayBox(rewriter, designate);
      auto [dest, cleanup] = hlfir::createTempFromMold(
          loc, builder, hlfir::Entity{designate.getResult()});
      if (mlir::isa<fir::BoxCharType>(dest.getType()))
        dest = hlfir::genVariableBox(loc, builder, dest);

      mif::GetCoarrayOp::create(builder, loc, src, designate.getCosubscripts(),
                                dest,
                                /*stat*/ empty, /*errmsg*/ empty);
      rewriter.replaceOp(designate, dest);
      return mlir::success();
    }
    if (designate->hasAttr(mifNoImplicitGetAttrName))
      designate->removeAttr(mifNoImplicitGetAttrName);
    return rewriter.notifyMatchFailure(designate,
                                       "hlfir.designate with no cosubscripts.");
  }
};

struct StoreOpConversion : public mlir::OpRewritePattern<fir::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(fir::StoreOp store,
                  mlir::PatternRewriter &rewriter) const override {
    auto designate = store.getMemref().getDefiningOp<hlfir::DesignateOp>();
    // hlfir.designate contains cosbuscripts, so we can use MIF to put data
    // to the remote image
    if (designate && !designate.getCosubscripts().empty()) {
      auto mod = store->template getParentOfType<mlir::ModuleOp>();
      fir::FirOpBuilder builder(rewriter, mod);
      mlir::Location loc = store.getLoc();
      mlir::Value empty;
      auto [tempSrc, cleanup] = hlfir::createTempFromMold(
          loc, builder, hlfir::Entity{store.getValue()});
      fir::StoreOp::create(builder, loc, store.getValue(), tempSrc);
      auto putOp = mif::PutCoarrayOp::create(
          rewriter, loc, /*coarray*/ designate.getMemref(),
          designate.getCosubscripts(), /*src*/ tempSrc,
          /*notifyPtr*/ empty, /*stat*/ empty,
          /*errmsg*/ empty);
      rewriter.replaceOp(store, putOp);
      return mlir::success();
    }
    return rewriter.notifyMatchFailure(store,
                                       "fir.store on a coindexed designate.");
  }
};

class MIFAccessOpConversion
    : public fir::impl::MIFAccessOpConversionBase<MIFAccessOpConversion> {
public:
  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *ctx = &getContext();
    mlir::ConversionTarget target(*ctx);
    target.addLegalOp<mlir::ModuleOp>();

    mlir::GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);
    config.enableFolding(false);
    // First, we replace all fir.store operations on hlfir.designate with
    // cosubscripts to mif.put_coarray.
    mlir::RewritePatternSet storePatterns(ctx);
    storePatterns.insert<StoreOpConversion>(ctx);
    if (mlir::failed(mlir::applyPatternsGreedily(
            module, std::move(storePatterns), config))) {
      mlir::emitError(module.getLoc(),
                      "error to replace fir.store in MIF access op conversion");
      signalPassFailure();
    }

    // Any hlfir.designate that remain with cosubscripts are replaced.
    mlir::RewritePatternSet designatePatterns(ctx);
    designatePatterns.insert<DesignateOpConversion>(ctx);
    if (mlir::failed(mlir::applyPatternsGreedily(
            module, std::move(designatePatterns), config))) {
      mlir::emitError(
          module.getLoc(),
          "error to replace hlfir.designate in MIF access op conversion");
      signalPassFailure();
    }
  }
};

} // namespace
