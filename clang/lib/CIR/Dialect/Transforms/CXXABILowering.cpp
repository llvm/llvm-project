//==- CXXABILowering.cpp - lower C++ operations to target-specific ABI form -=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PassDetail.h"
#include "RecordTypeConverter.h"
#include "TargetLowering/LowerModule.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenACC/OpenACCOpsDialect.h.inc"
#include "mlir/Dialect/OpenMP/OpenMPOpsDialect.h.inc"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDataLayout.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/CIRTransformUtils.h"

#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace cir;

#define GEN_PASS_DEF_CXXABILOWERING
#include "clang/CIR/Dialect/Passes.h.inc"

namespace {
// Check an attribute for legality. An attribute is only currently potentially
// illegal if it contains a type, member pointers are our source of illegality
// in regards to attributes.
bool isCXXABIAttributeLegal(const mlir::TypeConverter &tc,
                            mlir::Attribute attr) {
  // If we don't have an attribute, it can't have a type!
  if (!attr)
    return true;

  // None of the OpenACC/OMP attributes contain a type of concern, so we can
  // just treat them as legal.
  if (isa<mlir::acc::OpenACCDialect, mlir::omp::OpenMPDialect>(
          attr.getDialect()))
    return true;

  // These attributes either don't contain a type, or don't contain a type that
  // can have a data member/method.
  if (isa<mlir::DenseArrayAttr, mlir::FloatAttr, mlir::UnitAttr,
          mlir::StringAttr, mlir::IntegerAttr, mlir::SymbolRefAttr,
          cir::AnnotationAttr>(attr))
    return true;

  // Tablegen'ed always-legal attributes:
  if (isa<
#define CXX_ABI_ALWAYS_LEGAL_ATTRS
#include "clang/CIR/Dialect/IR/CIRLowering.inc"
#undef CXX_ABI_ALWAYS_LEGAL_ATTRS
          >(attr))
    return true;

  // A distinct attribute (such as the id of a loop) is only an identity, so
  // there is nothing in it to lower.
  if (isa<mlir::DistinctAttr>(attr))
    return true;

  // Data Member and method are ALWAYS illegal.
  if (isa<cir::DataMemberAttr, cir::DataMemberOffsetAttr, cir::MethodAttr>(
          attr))
    return false;

  return llvm::TypeSwitch<mlir::Attribute, bool>(attr)
      // These attributes just have a type, so they are legal if their type is.
      .Case<cir::ZeroAttr>(
          [&tc](cir::ZeroAttr za) { return tc.isLegal(za.getType()); })
      .Case<cir::PoisonAttr>(
          [&tc](cir::PoisonAttr pa) { return tc.isLegal(pa.getType()); })
      .Case<cir::UndefAttr>(
          [&tc](cir::UndefAttr uda) { return tc.isLegal(uda.getType()); })
      .Case<mlir::TypeAttr>(
          [&tc](mlir::TypeAttr ta) { return tc.isLegal(ta.getValue()); })
      .Case<cir::ConstPtrAttr>(
          [&tc](cir::ConstPtrAttr cpa) { return tc.isLegal(cpa.getType()); })
      .Case<cir::VTableOffsetAttr>([&tc](cir::VTableOffsetAttr voa) {
        return tc.isLegal(voa.getType());
      })
      .Case<cir::CXXCtorAttr>(
          [&tc](cir::CXXCtorAttr ca) { return tc.isLegal(ca.getType()); })
      .Case<cir::CXXDtorAttr>(
          [&tc](cir::CXXDtorAttr da) { return tc.isLegal(da.getType()); })
      .Case<cir::CXXAssignAttr>(
          [&tc](cir::CXXAssignAttr aa) { return tc.isLegal(aa.getType()); })

      // Collection attributes are legal if ALL of the attributes in them are
      // also legal.
      .Case<mlir::ArrayAttr>([&tc](mlir::ArrayAttr array) {
        return llvm::all_of(array.getValue(), [&tc](mlir::Attribute attr) {
          return isCXXABIAttributeLegal(tc, attr);
        });
      })
      .Case<mlir::DictionaryAttr>([&tc](mlir::DictionaryAttr dict) {
        return llvm::all_of(dict.getValue(), [&tc](mlir::NamedAttribute na) {
          return isCXXABIAttributeLegal(tc, na.getValue());
        });
      })
      // These attributes have sub-attributes that we should check for legality.
      .Case<cir::ConstArrayAttr>([&tc](cir::ConstArrayAttr array) {
        return tc.isLegal(array.getType()) &&
               isCXXABIAttributeLegal(tc, array.getElts());
      })
      .Case<cir::GlobalViewAttr>([&tc](cir::GlobalViewAttr gva) {
        return tc.isLegal(gva.getType()) &&
               isCXXABIAttributeLegal(tc, gva.getIndices());
      })
      .Case<cir::GlobalOffsetAttr>([&tc](cir::GlobalOffsetAttr goa) {
        return tc.isLegal(goa.getType());
      })
      .Case<cir::VTableAttr>([&tc](cir::VTableAttr vta) {
        return tc.isLegal(vta.getType()) &&
               isCXXABIAttributeLegal(tc, vta.getData());
      })
      .Case<cir::TypeInfoAttr>([&tc](cir::TypeInfoAttr tia) {
        return tc.isLegal(tia.getType()) &&
               isCXXABIAttributeLegal(tc, tia.getData());
      })
      .Case<cir::DynamicCastInfoAttr>([&tc](cir::DynamicCastInfoAttr dcia) {
        return isCXXABIAttributeLegal(tc, dcia.getSrcRtti()) &&
               isCXXABIAttributeLegal(tc, dcia.getDestRtti()) &&
               isCXXABIAttributeLegal(tc, dcia.getRuntimeFunc()) &&
               isCXXABIAttributeLegal(tc, dcia.getBadCastFunc());
      })
      .Case<cir::ConstRecordAttr>([&tc](cir::ConstRecordAttr cra) {
        return tc.isLegal(cra.getType()) &&
               isCXXABIAttributeLegal(tc, cra.getMembers());
      })
      // We did an audit of all of our attributes (both in OpenACC and CIR), so
      // it shouldn't be dangerous to consider everything we haven't considered
      // 'illegal'. Any 'new' attributes will end up asserting in
      // 'rewriteAttribute' to make sure we consider them here. Otherwise, we
      // wouldn't discover a problematic new attribute until it contains a
      // member/method.
      .Default(false);
}

mlir::Attribute rewriteAttribute(const mlir::TypeConverter &tc,
                                 mlir::MLIRContext *ctx, mlir::Attribute attr) {
  // If the attribute is legal, there is no reason to rewrite it. This also
  // filters out 'null' attributes.
  if (isCXXABIAttributeLegal(tc, attr))
    return attr;

  // This switch needs to be kept in sync with the potentially-legal type switch
  // from isCXXABIAttributeLegal. IF we miss any, this will end up causing
  // verification/transformation issues later, often in the form of
  // unrealized-conversion-casts.

  return llvm::TypeSwitch<mlir::Attribute, mlir::Attribute>(attr)
      // These attributes just have a type, so convert just the type.
      .Case<cir::ZeroAttr>([&tc](cir::ZeroAttr za) {
        return cir::ZeroAttr::get(tc.convertType(za.getType()));
      })
      .Case<cir::PoisonAttr>([&tc](cir::PoisonAttr pa) {
        return cir::PoisonAttr::get(tc.convertType(pa.getType()));
      })
      .Case<cir::UndefAttr>([&tc](cir::UndefAttr uda) {
        return cir::UndefAttr::get(tc.convertType(uda.getType()));
      })
      .Case<mlir::TypeAttr>([&tc](mlir::TypeAttr ta) {
        return mlir::TypeAttr::get(tc.convertType(ta.getValue()));
      })
      .Case<cir::ConstPtrAttr>([&tc](cir::ConstPtrAttr cpa) {
        return cir::ConstPtrAttr::get(tc.convertType(cpa.getType()),
                                      cpa.getValue());
      })
      .Case<cir::VTableOffsetAttr>([&tc, ctx](cir::VTableOffsetAttr voa) {
        return cir::VTableOffsetAttr::get(
            ctx,
            mlir::cast<cir::VTableEntryType>(tc.convertType(voa.getType())),
            voa.getValue());
      })
      .Case<cir::CXXCtorAttr>([&tc](cir::CXXCtorAttr ca) {
        return cir::CXXCtorAttr::get(tc.convertType(ca.getType()),
                                     ca.getCtorKind(), ca.getIsTrivial());
      })
      .Case<cir::CXXDtorAttr>([&tc](cir::CXXDtorAttr da) {
        return cir::CXXDtorAttr::get(tc.convertType(da.getType()),
                                     da.getIsTrivial());
      })
      .Case<cir::CXXAssignAttr>([&tc](cir::CXXAssignAttr aa) {
        return cir::CXXAssignAttr::get(tc.convertType(aa.getType()),
                                       aa.getAssignKind(), aa.getIsTrivial());
      })
      // Collection attributes need to transform all of the attributes inside of
      // them.
      .Case<mlir::ArrayAttr>([&tc, ctx](mlir::ArrayAttr array) {
        llvm::SmallVector<mlir::Attribute> elts;
        for (mlir::Attribute a : array.getValue())
          elts.push_back(rewriteAttribute(tc, ctx, a));
        return mlir::ArrayAttr::get(ctx, elts);
      })
      .Case<mlir::DictionaryAttr>([&tc, ctx](mlir::DictionaryAttr dict) {
        llvm::SmallVector<mlir::NamedAttribute> elts;
        for (mlir::NamedAttribute na : dict.getValue())
          elts.emplace_back(na.getName(),
                            rewriteAttribute(tc, ctx, na.getValue()));

        return mlir::DictionaryAttr::get(ctx, elts);
      })
      // These attributes have sub-attributes that need converting too.
      .Case<cir::ConstArrayAttr>([&tc, ctx](cir::ConstArrayAttr array) {
        return cir::ConstArrayAttr::get(
            ctx, tc.convertType(array.getType()),
            rewriteAttribute(tc, ctx, array.getElts()),
            array.getTrailingZerosNum());
      })
      .Case<cir::GlobalViewAttr>([&tc, ctx](cir::GlobalViewAttr gva) {
        return cir::GlobalViewAttr::get(
            tc.convertType(gva.getType()), gva.getSymbol(),
            mlir::cast<mlir::ArrayAttr>(
                rewriteAttribute(tc, ctx, gva.getIndices())),
            gva.getAddressPoint());
      })
      .Case<cir::GlobalOffsetAttr>([&tc](cir::GlobalOffsetAttr goa) {
        return cir::GlobalOffsetAttr::get(tc.convertType(goa.getType()),
                                          goa.getSymbol(), goa.getOffset(),
                                          goa.getInbounds());
      })
      .Case<cir::VTableAttr>([&tc, ctx](cir::VTableAttr vta) {
        return cir::VTableAttr::get(
            tc.convertType(vta.getType()),
            mlir::cast<mlir::ArrayAttr>(
                rewriteAttribute(tc, ctx, vta.getData())),
            vta.getAddressPoints());
      })
      .Case<cir::TypeInfoAttr>([&tc, ctx](cir::TypeInfoAttr tia) {
        return cir::TypeInfoAttr::get(
            tc.convertType(tia.getType()),
            mlir::cast<mlir::ArrayAttr>(
                rewriteAttribute(tc, ctx, tia.getData())));
      })
      .Case<cir::DynamicCastInfoAttr>([&tc,
                                       ctx](cir::DynamicCastInfoAttr dcia) {
        return cir::DynamicCastInfoAttr::get(
            mlir::cast<cir::GlobalViewAttr>(
                rewriteAttribute(tc, ctx, dcia.getSrcRtti())),
            mlir::cast<cir::GlobalViewAttr>(
                rewriteAttribute(tc, ctx, dcia.getDestRtti())),
            dcia.getRuntimeFunc(), dcia.getBadCastFunc(), dcia.getOffsetHint());
      })
      .Case<cir::ConstRecordAttr>([&tc, ctx](cir::ConstRecordAttr cra) {
        return cir::ConstRecordAttr::get(
            ctx, tc.convertType(cra.getType()),
            mlir::cast<mlir::ArrayAttr>(
                rewriteAttribute(tc, ctx, cra.getMembers())));
      })
      .DefaultUnreachable("unrewritten illegal attribute kind");
}

bool areCXXABIInherentAttrsLegal(mlir::Operation *op,
                                 const mlir::TypeConverter &typeConverter) {
  bool legal = true;
  op->getName().walkInherentAttrs(
      op, [&](llvm::StringRef, mlir::Attribute &attr) {
        legal &= isCXXABIAttributeLegal(typeConverter, attr);
      });
  return legal;
}

#define GET_ABI_LOWERING_PATTERNS
#include "clang/CIR/Dialect/IR/CIRLowering.inc"
#undef GET_ABI_LOWERING_PATTERNS

struct CXXABILoweringPass
    : public impl::CXXABILoweringBase<CXXABILoweringPass> {
  CXXABILoweringPass() = default;
  void runOnOperation() override;
};

/// A generic ABI lowering rewrite pattern. This conversion pattern matches any
/// CIR dialect operations with at least one operand or result of an
/// ABI-dependent type. This conversion pattern rewrites the matched operation
/// by replacing all its ABI-dependent operands and results with their
/// lowered counterparts.
class CIRGenericCXXABILoweringPattern : public mlir::ConversionPattern {
public:
  CIRGenericCXXABILoweringPattern(mlir::MLIRContext *context,
                                  const mlir::TypeConverter &typeConverter)
      : mlir::ConversionPattern(typeConverter, MatchAnyOpTypeTag(),
                                /*benefit=*/1, context) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op, llvm::ArrayRef<mlir::Value> operands,
                  mlir::ConversionPatternRewriter &rewriter) const override {
    // Do not match on operations that have dedicated ABI lowering rewrite rules
    if (llvm::isa<cir::AllocaOp, cir::BaseDataMemberOp, cir::BaseMethodOp,
                  cir::CastOp, cir::CmpOp, cir::ConstantOp, cir::DeleteArrayOp,
                  cir::DerivedDataMemberOp, cir::DerivedMethodOp, cir::FuncOp,
                  cir::GetMethodOp, cir::GetRuntimeMemberOp, cir::GlobalOp,
                  cir::NewArrayOp>(op))
      return mlir::failure();

    const mlir::TypeConverter *typeConverter = getTypeConverter();
    assert(typeConverter &&
           "CIRGenericCXXABILoweringPattern requires a type converter");
    bool operandsAndResultsLegal = typeConverter->isLegal(op);
    bool regionsLegal =
        std::all_of(op->getRegions().begin(), op->getRegions().end(),
                    [typeConverter](mlir::Region &region) {
                      return typeConverter->isLegal(&region);
                    });
    bool attrsLegal = areCXXABIInherentAttrsLegal(op, *typeConverter);

    if (operandsAndResultsLegal && regionsLegal && attrsLegal) {
      // The operation does not have any CXXABI-dependent operands or results,
      // the match fails.
      return mlir::failure();
    }

    mlir::OperationState loweredOpState(op->getLoc(), op->getName());
    loweredOpState.addOperands(operands);
    loweredOpState.addSuccessors(op->getSuccessors());

    // Lower inherent attributes while preserving auxiliary metadata verbatim.
    loweredOpState.propertiesAttr = op->getPropertiesAsAttribute();
    loweredOpState.addAttributes(op->getDiscardableAttrDictionary().getValue());

    // Lower all result types
    llvm::SmallVector<mlir::Type> loweredResultTypes;
    loweredResultTypes.reserve(op->getNumResults());
    for (mlir::Type result : op->getResultTypes())
      loweredResultTypes.push_back(typeConverter->convertType(result));
    loweredOpState.addTypes(loweredResultTypes);

    // Convert all regions before moving any blocks.
    for (mlir::Region &region : op->getRegions()) {
      if (mlir::failed(
              rewriter.convertRegionTypes(&region, *getTypeConverter())))
        return mlir::failure();
    }
    for (mlir::Region &region : op->getRegions()) {
      mlir::Region *loweredRegion = loweredOpState.addRegion();
      rewriter.inlineRegionBefore(region, *loweredRegion, loweredRegion->end());
    }

    // Clone the operation with lowered operand types and result types
    mlir::Operation *loweredOp = rewriter.create(loweredOpState);
    loweredOp->getName().walkInherentAttrs(
        loweredOp, [&](llvm::StringRef, mlir::Attribute &attr) {
          attr = rewriteAttribute(*typeConverter, op->getContext(), attr);
        });

    rewriter.replaceOp(op, loweredOp);
    return mlir::success();
  }
};

} // namespace

mlir::LogicalResult CIRAllocaOpABILowering::matchAndRewrite(
    cir::AllocaOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type allocaPtrTy = op.getType();
  mlir::Type loweredAllocaPtrTy = getTypeConverter()->convertType(allocaPtrTy);

  cir::AllocaOp loweredOp = cir::AllocaOp::create(
      rewriter, op.getLoc(), loweredAllocaPtrTy, op.getName(),
      op.getAlignmentAttr(), /*dynAllocSize=*/adaptor.getDynAllocSize());
  loweredOp.setInit(op.getInit());
  loweredOp.setConstant(op.getConstant());
  loweredOp.setReturnSlot(op.getReturnSlot());

  rewriter.replaceOp(op, loweredOp);
  return mlir::success();
}

mlir::LogicalResult CIRCastOpABILowering::matchAndRewrite(
    cir::CastOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type srcTy = op.getSrc().getType();

  if (mlir::isa<cir::DataMemberType, cir::MethodType>(srcTy)) {
    switch (op.getKind()) {
    case cir::CastKind::bitcast: {
      mlir::Type destTy = getTypeConverter()->convertType(op.getType());
      mlir::Value loweredResult;
      if (mlir::isa<cir::DataMemberType>(srcTy))
        loweredResult = lowerModule->getCXXABI().lowerDataMemberBitcast(
            op, destTy, adaptor.getSrc(), rewriter);
      else
        loweredResult = lowerModule->getCXXABI().lowerMethodBitcast(
            op, destTy, adaptor.getSrc(), rewriter);
      rewriter.replaceOp(op, loweredResult);
      return mlir::success();
    }
    case cir::CastKind::member_ptr_to_bool: {
      mlir::Value loweredResult;
      if (mlir::isa<cir::DataMemberType>(srcTy))
        loweredResult = lowerModule->getCXXABI().lowerDataMemberToBoolCast(
            op, adaptor.getSrc(), rewriter);
      else
        loweredResult = lowerModule->getCXXABI().lowerMethodToBoolCast(
            op, adaptor.getSrc(), rewriter);
      rewriter.replaceOp(op, loweredResult);
      return mlir::success();
    }
    default:
      break;
    }
  }

  mlir::Value loweredResult = cir::CastOp::create(
      rewriter, op.getLoc(), getTypeConverter()->convertType(op.getType()),
      adaptor.getKind(), adaptor.getSrc());
  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

// Helper function to lower a value for things like an initializer.
static mlir::TypedAttr lowerInitialValue(const LowerModule *lowerModule,
                                         const mlir::DataLayout &layout,
                                         const mlir::TypeConverter &tc,
                                         mlir::Type ty,
                                         mlir::Attribute initVal) {
  if (mlir::isa_and_present<cir::UndefAttr>(initVal))
    return cir::UndefAttr::get(tc.convertType(ty));

  if (mlir::isa_and_present<cir::PoisonAttr>(initVal))
    return cir::PoisonAttr::get(tc.convertType(ty));

  if (mlir::isa<cir::DataMemberType>(ty)) {
    // Members without a CIR field index (e.g. no_unique_address empty fields)
    // are represented by an explicit byte offset instead of a field path.
    if (auto offsetVal =
            mlir::dyn_cast_if_present<cir::DataMemberOffsetAttr>(initVal))
      return lowerModule->getCXXABI().lowerDataMemberOffsetConstant(offsetVal,
                                                                    layout, tc);
    auto dataMemberVal = mlir::cast_if_present<cir::DataMemberAttr>(initVal);
    return lowerModule->getCXXABI().lowerDataMemberConstant(dataMemberVal,
                                                            layout, tc);
  }
  if (mlir::isa<cir::MethodType>(ty)) {
    auto methodVal = mlir::cast_if_present<cir::MethodAttr>(initVal);
    return lowerModule->getCXXABI().lowerMethodConstant(methodVal, layout, tc);
  }

  if (auto arrTy = mlir::dyn_cast<cir::ArrayType>(ty)) {
    auto loweredArrTy = mlir::cast<cir::ArrayType>(tc.convertType(arrTy));

    if (!initVal)
      return {};

    if (auto zeroVal = mlir::dyn_cast_if_present<cir::ZeroAttr>(initVal))
      return cir::ZeroAttr::get(loweredArrTy);

    auto arrayVal = mlir::cast<cir::ConstArrayAttr>(initVal);

    // String-literal arrays store their bytes as a StringAttr in `elts`. The
    // backing i8 element type is never rewritten by the CXX ABI type
    // converter, so the attribute is already legal and can be passed through
    // unchanged.
    if (mlir::isa<mlir::StringAttr>(arrayVal.getElts())) {
      assert(loweredArrTy == arrTy &&
             "string-literal array type should not change under CXX ABI");
      return arrayVal;
    }

    auto arrayElts = mlir::cast<ArrayAttr>(arrayVal.getElts());
    SmallVector<mlir::Attribute> loweredElements;
    loweredElements.reserve(arrTy.getSize());
    for (const mlir::Attribute &attr : arrayElts) {
      auto typedAttr = cast<mlir::TypedAttr>(attr);
      loweredElements.push_back(lowerInitialValue(
          lowerModule, layout, tc, typedAttr.getType(), typedAttr));
    }

    return cir::ConstArrayAttr::get(
        loweredArrTy, mlir::ArrayAttr::get(ty.getContext(), loweredElements),
        arrayVal.getTrailingZerosNum());
  }

  if (auto recordTy = mlir::dyn_cast<cir::RecordType>(ty)) {
    auto convertedTy =
        mlir::dyn_cast<cir::RecordType>(tc.convertType(recordTy));
    if (!convertedTy)
      return {};

    if (auto recVal = mlir::dyn_cast_if_present<cir::ZeroAttr>(initVal))
      return cir::ZeroAttr::get(convertedTy);

    if (auto recVal =
            mlir::dyn_cast_if_present<cir::ConstRecordAttr>(initVal)) {
      auto recordMembers = mlir::cast<ArrayAttr>(recVal.getMembers());

      SmallVector<mlir::Attribute> loweredMembers;
      loweredMembers.reserve(recordMembers.size());

      for (const mlir::Attribute &attr : recordMembers) {
        auto typedAttr = cast<mlir::TypedAttr>(attr);
        loweredMembers.push_back(lowerInitialValue(
            lowerModule, layout, tc, typedAttr.getType(), typedAttr));
      }

      return cir::ConstRecordAttr::get(
          convertedTy, mlir::ArrayAttr::get(ty.getContext(), loweredMembers));
    }

    assert(!initVal && "Record init val type not handled");
    return {};
  }

  // Pointers can contain record types, which can change.
  if (auto ptrTy = mlir::dyn_cast<cir::PointerType>(ty)) {
    auto convertedTy = mlir::cast<cir::PointerType>(tc.convertType(ptrTy));
    // pointers don't change other than their types.

    if (auto gva = mlir::dyn_cast_if_present<cir::GlobalViewAttr>(initVal))
      return cir::GlobalViewAttr::get(convertedTy, gva.getSymbol(),
                                      gva.getIndices(), gva.getAddressPoint());

    if (auto goa = mlir::dyn_cast_if_present<cir::GlobalOffsetAttr>(initVal))
      return cir::GlobalOffsetAttr::get(convertedTy, goa.getSymbol(),
                                        goa.getOffset(), goa.getInbounds());

    if (auto blockAddr =
            mlir::dyn_cast_if_present<cir::BlockAddrInfoAttr>(initVal)) {
      assert(convertedTy == ptrTy && "BlockAddrInfo type should not change");
      return blockAddr;
    }

    auto constPtr = mlir::cast_if_present<cir::ConstPtrAttr>(initVal);
    if (!constPtr)
      return {};
    return cir::ConstPtrAttr::get(convertedTy, constPtr.getValue());
  }

  assert(ty == tc.convertType(ty) &&
         "cir.global or constant operand is not an CXXABI-dependent type");

  // Every other type can be left alone.
  return cast<mlir::TypedAttr>(initVal);
}

mlir::LogicalResult CIRConstantOpABILowering::matchAndRewrite(
    cir::ConstantOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {

  mlir::DataLayout layout(op->getParentOfType<mlir::ModuleOp>());
  mlir::TypedAttr newValue = lowerInitialValue(
      lowerModule, layout, *getTypeConverter(), op.getType(), op.getValue());
  rewriter.replaceOpWithNewOp<ConstantOp>(op, newValue);
  return mlir::success();
}

mlir::LogicalResult CIRCmpOpABILowering::matchAndRewrite(
    cir::CmpOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type type = op.getLhs().getType();

  mlir::Value loweredResult;
  if (mlir::isa<cir::DataMemberType>(type))
    loweredResult = lowerModule->getCXXABI().lowerDataMemberCmp(
        op, adaptor.getLhs(), adaptor.getRhs(), rewriter);
  else if (mlir::isa<cir::MethodType>(type))
    loweredResult = lowerModule->getCXXABI().lowerMethodCmp(
        op, adaptor.getLhs(), adaptor.getRhs(), rewriter);
  else
    loweredResult = cir::CmpOp::create(
        rewriter, op.getLoc(), getTypeConverter()->convertType(op.getType()),
        adaptor.getKind(), adaptor.getLhs(), adaptor.getRhs());

  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

mlir::LogicalResult CIRFuncOpABILowering::matchAndRewrite(
    cir::FuncOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  cir::FuncType opFuncType = op.getFunctionType();
  mlir::TypeConverter::SignatureConversion signatureConversion(
      opFuncType.getNumInputs());

  for (const auto &[i, argType] : llvm::enumerate(opFuncType.getInputs())) {
    mlir::Type loweredArgType = getTypeConverter()->convertType(argType);
    if (!loweredArgType)
      return mlir::failure();
    signatureConversion.addInputs(i, loweredArgType);
  }

  mlir::Type loweredResultType =
      getTypeConverter()->convertType(opFuncType.getReturnType());
  if (!loweredResultType)
    return mlir::failure();

  auto loweredFuncType =
      cir::FuncType::get(signatureConversion.getConvertedTypes(),
                         loweredResultType, /*isVarArg=*/opFuncType.isVarArg());

  // Convert the body types before moving it.
  if (mlir::failed(rewriter.convertRegionTypes(
          &op.getBody(), *getTypeConverter(), &signatureConversion)))
    return mlir::failure();

  // Create a new cir.func operation for the CXXABI-lowered function.
  cir::FuncOp loweredFuncOp = rewriter.cloneWithoutRegions(op);
  loweredFuncOp.setFunctionType(loweredFuncType);

  loweredFuncOp->getName().walkInherentAttrs(
      loweredFuncOp, [&](llvm::StringRef, mlir::Attribute &attr) {
        attr = rewriteAttribute(*getTypeConverter(), op->getContext(), attr);
      });
  rewriter.inlineRegionBefore(op.getBody(), loweredFuncOp.getBody(),
                              loweredFuncOp.end());

  rewriter.eraseOp(op);
  return mlir::success();
}

mlir::LogicalResult CIRGlobalOpABILowering::matchAndRewrite(
    cir::GlobalOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type ty = op.getSymType();
  mlir::Type loweredTy = getTypeConverter()->convertType(ty);
  if (!loweredTy)
    return mlir::failure();

  mlir::DataLayout layout(op->getParentOfType<mlir::ModuleOp>());

  mlir::Attribute loweredInit = lowerInitialValue(
      lowerModule, layout, *getTypeConverter(), ty, op.getInitialValueAttr());

  cir::GlobalOp newOp = rewriter.cloneWithoutRegions(op);
  newOp.setInitialValueAttr(loweredInit);
  newOp.setSymType(loweredTy);
  // Regions have to be separately moved(rather than cloned), else we cause
  // multi-block regions/eh stuff to be double-referenced, and thus can't be
  // removed properly during collectUnreachable.
  rewriter.inlineRegionBefore(op.getCtorRegion(), newOp.getCtorRegion(),
                              newOp.getCtorRegion().end());
  rewriter.inlineRegionBefore(op.getDtorRegion(), newOp.getDtorRegion(),
                              newOp.getDtorRegion().end());
  rewriter.replaceOp(op, newOp);
  return mlir::success();
}

mlir::LogicalResult CIRBaseDataMemberOpABILowering::matchAndRewrite(
    cir::BaseDataMemberOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value loweredResult = lowerModule->getCXXABI().lowerBaseDataMember(
      op, adaptor.getSrc(), rewriter);
  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

mlir::LogicalResult CIRBaseMethodOpABILowering::matchAndRewrite(
    cir::BaseMethodOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value loweredResult =
      lowerModule->getCXXABI().lowerBaseMethod(op, adaptor.getSrc(), rewriter);
  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

mlir::LogicalResult CIRDeleteArrayOpABILowering::matchAndRewrite(
    cir::DeleteArrayOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::FlatSymbolRefAttr deleteFn = op.getDeleteFnAttr();
  mlir::Location loc = op->getLoc();
  mlir::Value loweredAddress = adaptor.getAddress();

  cir::UsualDeleteParamsAttr deleteParams = op.getDeleteParamsAttr();
  if (!deleteParams)
    deleteParams = cir::UsualDeleteParamsAttr::get(op.getContext(), false,
                                                   std::nullopt, false, false);
  bool cookieRequired = op.hasArrayCookie();

  assert(!deleteParams.getDestroyingDelete() &&
         "destroying delete not legal on arrays");
  assert(!deleteParams.getTypeAwareDelete() &&
         "type-aware delete not legal on arrays");

  const CIRCXXABI &cxxABI = lowerModule->getCXXABI();
  CIRBaseBuilderTy cirBuilder(rewriter);

  // Read the array cookie (or compute the void* pointer for the
  // non-cookie case) before creating the cleanup scope. The cookie read
  // produces values that are needed by both the destruction loop in the
  // body region (numElements for the array.dtor) and the operator
  // delete[] call in the cleanup region (deletePtr / numElements for the
  // total-size computation), so it must dominate both regions.
  mlir::Value deletePtr;
  mlir::Value numElements;
  auto ptrTy = mlir::cast<cir::PointerType>(loweredAddress.getType());
  clang::CharUnits cookieSize;
  mlir::DataLayout dl(op->getParentOfType<mlir::ModuleOp>());
  unsigned ptrWidth =
      lowerModule->getTarget().getPointerWidth(clang::LangAS::Default);
  cir::IntType sizeTy = cirBuilder.getUIntNTy(ptrWidth);

  if (cookieRequired) {
    clang::CharUnits elementAlign =
        clang::CharUnits::fromQuantity(*op.getElementAlign());
    cxxABI.readArrayCookie(loc, loweredAddress, elementAlign, dl, cirBuilder,
                           numElements, deletePtr, cookieSize);
  } else {
    deletePtr = cir::CastOp::create(
        rewriter, loc, cirBuilder.getVoidPtrTy(ptrTy.getAddrSpace()),
        cir::CastKind::bitcast, loweredAddress);
  }

  // Create a cleanup scope to wrap the ArrayDtor operation (if needed) and
  // call the array delete operator from the cleanup region. If no exceptions
  // are thrown during the array dtor, the normal control flow will call the
  // delete operator. The ArrayDtor operation will get its own cleanup region
  // when it is expanded during LoweringPrepare. If an exception is thrown, the
  // exception handling flow will be connected to the cleanup region here to
  // call the delete operator on the exception path.
  mlir::FlatSymbolRefAttr dtorFn = op.getElementDtorAttr();

  auto deleteFnOp =
      mlir::SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(op, deleteFn);
  assert(deleteFnOp && "operator delete[] must be declared");

  // Some ABIs return 'this' for their destructors, so make sure we get the
  // return type correctly.
  cir::FuncOp dtorFnOp;
  if (dtorFn) {
    dtorFnOp =
        mlir::SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(op, dtorFn);
    assert(dtorFnOp && "element destructor must be declared");
  }

  cir::CleanupKind cleanupKind =
      op.getDtorMayThrow() ? cir::CleanupKind::All : cir::CleanupKind::Normal;
  cir::CleanupScopeOp::create(
      rewriter, loc, cleanupKind,
      /*bodyBuilder=*/
      [&](mlir::OpBuilder &b, mlir::Location l) {
        if (dtorFn) {
          auto arrayDtor = cir::ArrayDtor::create(
              b, l, loweredAddress, numElements,
              [&](mlir::OpBuilder &bb, mlir::Location ll) {
                mlir::Value arg =
                    bb.getInsertionBlock()->addArgument(ptrTy, ll);
                auto dtorCall = cir::CallOp::create(
                    bb, ll, dtorFn, dtorFnOp.getFunctionType().getReturnType(),
                    mlir::ValueRange{arg});
                dtorCall.setCallingConv(dtorFnOp.getCallingConv());
                if (!op.getDtorMayThrow())
                  dtorCall.setNothrowAttr(bb.getUnitAttr());
                cir::YieldOp::create(bb, ll);
              });
          if (op.getDtorMayThrow())
            arrayDtor.setDtorMayThrow(true);
        }
        cir::YieldOp::create(b, l);
      },
      /*cleanupBuilder=*/
      [&](mlir::OpBuilder &b, mlir::Location l) {
        llvm::SmallVector<mlir::Value> callArgs;
        callArgs.push_back(deletePtr);
        if (deleteParams.getSize()) {
          uint64_t eltSizeBytes = dl.getTypeSizeInBits(ptrTy.getPointee()) / 8;
          auto eltSizeVal = cir::ConstantOp::create(
              b, l, cir::IntAttr::get(sizeTy, eltSizeBytes));
          mlir::Value allocSize =
              cir::MulOp::create(b, l, sizeTy, eltSizeVal, numElements);
          auto cookieSizeVal = cir::ConstantOp::create(
              b, l, cir::IntAttr::get(sizeTy, cookieSize.getQuantity()));
          allocSize =
              cir::AddOp::create(b, l, sizeTy, allocSize, cookieSizeVal);
          callArgs.push_back(allocSize);
        }
        if (deleteParams.getAlignment()) {
          auto alignVal = cir::ConstantOp::create(
              b, l, cir::IntAttr::get(sizeTy, *deleteParams.getAlignment()));
          callArgs.push_back(alignVal);
        }

        auto deleteCall =
            cir::CallOp::create(b, l, deleteFn, cir::VoidType(), callArgs);
        deleteCall.setCallingConv(deleteFnOp.getCallingConv());
        // The call takes the same parameter attributes (noundef, allocptr) as
        // the callee's declaration.
        if (mlir::ArrayAttr calleeArgAttrs = deleteFnOp.getArgAttrsAttr()) {
          assert(calleeArgAttrs.size() == callArgs.size() &&
                 "delete call arguments must match the callee's parameters");
          deleteCall.setArgAttrsAttr(calleeArgAttrs);
        }
        // operator delete[] is implicitly nothrow per [basic.stc.dynamic],
        // matching classic CodeGen's `nounwind` attribute on the call.
        deleteCall.setNothrowAttr(b.getUnitAttr());
        cir::YieldOp::create(b, l);
      });

  rewriter.eraseOp(op);
  return mlir::success();
}

/// Compute the size to allocate for the array that \p op allocates, with room
/// for a cookie of \p cookiePadding bytes, if it has one. \p numElements is
/// the number of elements of \p op, which is replaced with the total number of
/// base elements, and \p sizeWithoutCookie is set to the size of the elements.
/// Those are only made if they are used.
static mlir::Value emitNewArraySize(cir::NewArrayOp op,
                                    mlir::Value &numElements,
                                    mlir::Value &sizeWithoutCookie,
                                    clang::CharUnits cookiePadding,
                                    mlir::ConversionPatternRewriter &rewriter) {
  CIRBaseBuilderTy builder(rewriter);
  mlir::Location loc = op.getLoc();
  auto sizeTy = mlir::cast<cir::IntType>(op.getAllocationSize().getType());
  unsigned minElements = op.getMinElements().value_or(0);

  // The width of size_t.
  unsigned sizeWidth = sizeTy.getWidth();

  // The number of elements can be have an arbitrary integer type;
  // essentially, we need to multiply it by a constant factor, add a
  // cookie size, and verify that the result is representable as a
  // size_t.  That's just a gloss, though, and it's wrong in one
  // important way: if the count is negative, it's an error even if
  // the cookie size would bring the total size >= 0.
  //
  // If the array size is constant, Sema will have prevented negative
  // values.

  // The constant factor.
  llvm::APInt arraySizeMultiplier(sizeWidth,
                                  op.getBaseElementsPerElement().value_or(1));

  llvm::APInt typeSizeMultiplier(sizeWidth, op.getElementSize());
  typeSizeMultiplier *= arraySizeMultiplier;

  // Figure out the cookie size.
  llvm::APInt cookieSize(sizeWidth, cookiePadding.getQuantity());

  // This will be a size_t.
  mlir::Value size;

  // The total number of elements is only made if something uses it.
  bool needNumElements = !op.getTotalElements().use_empty();

  if (auto constNumElements = numElements.getDefiningOp<cir::ConstantOp>()) {
    // Get an APInt from the constant
    auto numEltsAttr = mlir::cast<cir::IntAttr>(constNumElements.getValue());
    const llvm::APInt &count = numEltsAttr.getValue();

    [[maybe_unused]] unsigned numElementsWidth = count.getBitWidth();
    bool hasAnyOverflow = false;

    // The equivalent code in CodeGen/CGExprCXX.cpp handles these cases as
    // overflow, but that should never happen. The size argument is implicitly
    // cast to a size_t, so it can never be negative and numElementsWidth will
    // always equal sizeWidth. However, sometimes in operator-new, it seems that
    // `numElements` might remain an 'int', so we have to support smaller than
    // that.  We immediately do the zextOrTrunc below (which should really only
    // do zext, since our assert handles the trunc), but it will make sure the
    // width is correct.
    assert(!(numEltsAttr.isSigned() && count.isNegative()) &&
           "Expected non-negative array size");
    assert(numElementsWidth <= sizeWidth &&
           "Expected a size_t array size constant");

    // Only its value is needed, so remove it if nothing else uses it.
    if (constNumElements->hasOneUse())
      rewriter.eraseOp(constNumElements);

    // Okay, compute a count at the right width.
    llvm::APInt adjustedCount = count.zextOrTrunc(sizeWidth);

    // Scale numElements by that.  This might overflow, but we don't
    // care because it only overflows if allocationSize does too, and
    // if that overflows then we shouldn't use this.
    if (needNumElements)
      numElements =
          builder.getConstInt(loc, adjustedCount * arraySizeMultiplier);

    // Compute the size before cookie, and track whether it overflowed.
    bool overflow;
    llvm::APInt allocationSize =
        adjustedCount.umul_ov(typeSizeMultiplier, overflow);
    hasAnyOverflow |= overflow;

    // Add in the cookie, and check whether it's overflowed.
    if (cookieSize != 0) {
      // Save the current size without a cookie.  This shouldn't be
      // used if there was overflow
      if (!op.getElementsSize().use_empty())
        sizeWithoutCookie =
            builder.getConstInt(loc, allocationSize.zextOrTrunc(sizeWidth));

      allocationSize = allocationSize.uadd_ov(cookieSize, overflow);
      hasAnyOverflow |= overflow;
    }

    // On overflow, produce a -1 so operator new will fail
    if (hasAnyOverflow) {
      size = builder.getConstInt(loc, llvm::APInt::getAllOnes(sizeWidth));
    } else {
      size = builder.getConstInt(loc, allocationSize);
    }
  } else {
    auto numElementsType = mlir::cast<cir::IntType>(numElements.getType());
    unsigned numElementsWidth = numElementsType.getWidth();

    // The number of elements can have an arbitrary integer type;
    // essentially, we need to multiply it by a constant factor, add a
    // cookie size, and verify that the result is representable as a
    // size_t.  That's just a gloss, though, and it's wrong in one
    // important way: if the count is negative, it's an error even if
    // the cookie size would bring the total size >= 0.
    bool isSigned = numElementsType.isSigned();

    // There are up to five conditions we need to test for:
    // 1) if isSigned, we need to check whether numElements is negative;
    // 2) if numElementsWidth > sizeWidth, we need to check whether
    //    numElements is larger than something representable in size_t;
    // 3) if minElements > 0, we need to check whether numElements is smaller
    //    than that.
    // 4) we need to compute
    //      sizeWithoutCookie := numElements * typeSizeMultiplier
    //    and check whether it overflows; and
    // 5) if we need a cookie, we need to compute
    //      size := sizeWithoutCookie + cookieSize
    //    and check whether it overflows.

    mlir::Value hasOverflow;

    // If numElementsWidth > sizeWidth, then one way or another, we're
    // going to have to do a comparison for (2), and this happens to
    // take care of (1), too.
    if (numElementsWidth > sizeWidth) {
      llvm::APInt threshold =
          llvm::APInt::getOneBitSet(numElementsWidth, sizeWidth);

      // Use an unsigned comparison regardless of the sign of numElements.
      mlir::Value unsignedNumElements = numElements;
      if (isSigned)
        unsignedNumElements = builder.createIntCast(
            numElements, builder.getUIntNTy(numElementsWidth));

      mlir::Value thresholdV =
          builder.getConstInt(loc, threshold, /*isUnsigned=*/true);
      hasOverflow = builder.createCompare(loc, cir::CmpOpKind::ge,
                                          unsignedNumElements, thresholdV);
      numElements = builder.createIntCast(unsignedNumElements, sizeTy);

      // Otherwise, if we're signed, we want to sext up to size_t.
    } else if (isSigned) {
      if (numElementsWidth < sizeWidth)
        numElements =
            builder.createIntCast(numElements, builder.getSIntNTy(sizeWidth));

      // If there's a non-1 type size multiplier, then we can do the
      // signedness check at the same time as we do the multiply
      // because a negative number times anything will cause an
      // unsigned overflow.  Otherwise, we have to do it here. But at
      // least in this case, we can subsume the >= minElements check.
      if (typeSizeMultiplier == 1)
        hasOverflow = builder.createCompare(
            loc, cir::CmpOpKind::lt, numElements,
            builder.getConstInt(loc, numElements.getType(), minElements));

      numElements = builder.createIntCast(numElements, sizeTy);

      // Otherwise, zext up to size_t if necessary.
    } else if (numElementsWidth < sizeWidth) {
      numElements = builder.createIntCast(numElements, sizeTy);
    }

    assert(numElements.getType() == sizeTy);

    if (minElements) {
      // Don't allow allocation of fewer elements than we have initializers.
      if (!hasOverflow) {
        mlir::Value minElementsV =
            builder.getConstInt(loc, llvm::APInt(sizeWidth, minElements));
        hasOverflow = builder.createCompare(loc, cir::CmpOpKind::lt,
                                            numElements, minElementsV);
      } else if (numElementsWidth > sizeWidth) {
        // The other existing overflow subsumes this check.
        // We do an unsigned comparison, since any signed value < -1 is
        // taken care of either above or below.
        mlir::Value minElementsV =
            builder.getConstInt(loc, llvm::APInt(sizeWidth, minElements));
        hasOverflow =
            builder.createOr(loc, hasOverflow,
                             builder.createCompare(loc, cir::CmpOpKind::lt,
                                                   numElements, minElementsV));
      }
    }

    size = numElements;

    // Multiply by the type size if necessary.  This multiplier
    // includes all the factors for nested arrays.
    //
    // This step also causes numElements to be scaled up by the
    // nested-array factor if necessary.  Overflow on this computation
    // can be ignored because the result shouldn't be used if
    // allocation fails.
    if (typeSizeMultiplier != 1) {
      mlir::Value tsmV = builder.getConstInt(loc, typeSizeMultiplier);
      auto mulOp = cir::MulOverflowOp::create(builder, loc, sizeTy, size, tsmV);

      if (hasOverflow)
        hasOverflow = builder.createOr(loc, hasOverflow, mulOp.getOverflow());
      else
        hasOverflow = mulOp.getOverflow();

      size = mulOp.getResult();

      // Also scale up numElements by the array size multiplier.
      if (needNumElements && arraySizeMultiplier != 1) {
        // If the base element type size is 1, then we can re-use the
        // multiply we just did.
        if (op.getElementSize() == 1) {
          assert(arraySizeMultiplier == typeSizeMultiplier);
          numElements = size;

          // Otherwise we need a separate multiply.
        } else {
          mlir::Value asmV = builder.getConstInt(loc, arraySizeMultiplier);
          numElements = builder.createMul(loc, numElements, asmV);
        }
      }
    } else {
      // numElements doesn't need to be scaled.
      assert(arraySizeMultiplier == 1);
    }

    // Add in the cookie size if necessary.
    if (cookieSize != 0) {
      sizeWithoutCookie = size;
      mlir::Value cookieSizeV = builder.getConstInt(loc, cookieSize);
      auto addOp =
          cir::AddOverflowOp::create(builder, loc, sizeTy, size, cookieSizeV);

      if (hasOverflow)
        hasOverflow = builder.createOr(loc, hasOverflow, addOp.getOverflow());
      else
        hasOverflow = addOp.getOverflow();

      size = addOp.getResult();
    }

    // If we had any possibility of dynamic overflow, make a select to
    // overwrite 'size' with an all-ones value, which should cause
    // operator new to throw.
    if (hasOverflow) {
      mlir::Value allOnes =
          builder.getConstInt(loc, llvm::APInt::getAllOnes(sizeWidth));
      size = builder.createSelect(loc, hasOverflow, allOnes, size);
    }
  }

  if (cookieSize == 0)
    sizeWithoutCookie = size;

  return size;
}

/// If \p call is passed a constant power of two as the alignment of what it
/// allocates, raise the `align` of the pointer that it returns to it. CIRGen
/// does this for calls that it emits with the constant, but the alignment that
/// the allocation of an array is passed is not known then.
static void raiseAllocAlignReturnAlign(cir::CallOp call,
                                       mlir::PatternRewriter &rewriter) {
  mlir::ArrayAttr argAttrs = call.getArgAttrsAttr();
  if (!argAttrs)
    return;
  for (auto [idx, attr] : llvm::enumerate(argAttrs)) {
    auto dict = mlir::dyn_cast<mlir::DictionaryAttr>(attr);
    if (!dict ||
        !dict.contains(mlir::LLVM::LLVMDialect::getAllocAlignAttrName()))
      continue;
    auto constant = call.getArgOperands()[idx].getDefiningOp<cir::ConstantOp>();
    auto alignAttr =
        constant ? mlir::dyn_cast<cir::IntAttr>(constant.getValue()) : nullptr;
    if (!alignAttr || alignAttr.getUInt() <= 1 ||
        !llvm::isPowerOf2_64(alignAttr.getUInt()))
      return;

    mlir::NamedAttrList retAttrs;
    mlir::ArrayAttr resAttrs = call.getResAttrsAttr();
    uint64_t align = alignAttr.getUInt();
    if (resAttrs && !resAttrs.empty()) {
      auto oldDict = mlir::cast<mlir::DictionaryAttr>(resAttrs[0]);
      retAttrs = oldDict;
      if (auto oldAlign = oldDict.getAs<mlir::IntegerAttr>(
              mlir::LLVM::LLVMDialect::getAlignAttrName()))
        align = std::max<uint64_t>(align, oldAlign.getInt());
    }
    retAttrs.set(mlir::LLVM::LLVMDialect::getAlignAttrName(),
                 rewriter.getI64IntegerAttr(align));
    rewriter.modifyOpInPlace(call, [&] {
      call.setResAttrsAttr(rewriter.getArrayAttr(
          {retAttrs.getDictionary(rewriter.getContext())}));
    });
    return;
  }
}

mlir::LogicalResult CIRNewArrayOpABILowering::matchAndRewrite(
    cir::NewArrayOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Location loc = op.getLoc();
  const CIRCXXABI &cxxABI = lowerModule->getCXXABI();
  mlir::DataLayout dl(op->getParentOfType<mlir::ModuleOp>());

  auto sizeTy = mlir::cast<cir::IntType>(op.getAllocationSize().getType());

  // The ABI decides how large the array cookie is, if the allocation has one,
  // which it does if the array's deletion needs to know the number of elements.
  // The reserved placement operator new[], which has no callee, never has one.
  bool isPlacement = !op.getCalleeAttr();
  bool hasCookie = op.getElementDtorAttr() || op.getSizedDelete();
  clang::CharUnits elementAlign =
      clang::CharUnits::fromQuantity(op.getElementAlign());
  clang::CharUnits cookiePadding;
  if (hasCookie)
    cookiePadding = cxxABI.getArrayCookieSize(elementAlign);

  mlir::Value numElements = adaptor.getNumElements();
  mlir::Value sizeWithoutCookie;
  mlir::Value size = emitNewArraySize(op, numElements, sizeWithoutCookie,
                                      cookiePadding, rewriter);

  // The sizes that nothing uses are not made.
  if (!sizeWithoutCookie)
    sizeWithoutCookie = size;
  if (op.getTotalElements().use_empty())
    numElements = size;

  // The allocation is aligned for the element, and for the cookie, which is a
  // size_t. FIXME: Ask the ABI.
  clang::CharUnits allocAlign = elementAlign;
  if (hasCookie)
    allocAlign = std::max(allocAlign, clang::CharUnits::fromQuantity(
                                          dl.getTypeABIAlignment(sizeTy)));

  // A placement allocation is the pointer that it is passed.
  if (isPlacement) {
    rewriter.replaceOp(
        op, {adaptor.getArgs().front(), size, sizeWithoutCookie, numElements});
    return mlir::success();
  }

  // The allocation is a call to the allocation function, which has the
  // attributes of this operation, and is passed the size, and the alignment.
  auto callee = mlir::SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(
      op, op.getCalleeAttr());
  llvm::SmallVector<mlir::Value> operands{size};
  if (op.getPassAlignment())
    operands.push_back(cir::ConstantOp::create(
        rewriter, loc,
        cir::IntAttr::get(callee.getFunctionType().getInputs()[1],
                          allocAlign.getQuantity())));
  llvm::append_range(operands, adaptor.getArgs());
  mlir::Type allocationTy =
      getTypeConverter()->convertType(op.getAllocation().getType());
  auto call = cir::CallOp::create(rewriter, loc, op.getCalleeAttr(),
                                  allocationTy, operands);
  cir::copyCallAttrs(op, call);

  // FIXME: Classic skips this when sanitizing for alignment.
  if (op.getPassAlignment() && !op.getSanitizeAlignment())
    raiseAllocAlignReturnAlign(call, rewriter);

  rewriter.replaceOp(op,
                     {call.getResult(), size, sizeWithoutCookie, numElements});
  return mlir::success();
}

mlir::LogicalResult CIRDerivedDataMemberOpABILowering::matchAndRewrite(
    cir::DerivedDataMemberOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value loweredResult = lowerModule->getCXXABI().lowerDerivedDataMember(
      op, adaptor.getSrc(), rewriter);
  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

mlir::LogicalResult CIRDerivedMethodOpABILowering::matchAndRewrite(
    cir::DerivedMethodOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value loweredResult = lowerModule->getCXXABI().lowerDerivedMethod(
      op, adaptor.getSrc(), rewriter);
  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

mlir::LogicalResult CIRDynamicCastOpABILowering::matchAndRewrite(
    cir::DynamicCastOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value loweredResult =
      lowerModule->getCXXABI().lowerDynamicCast(op, rewriter);
  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

mlir::LogicalResult CIRGetMethodOpABILowering::matchAndRewrite(
    cir::GetMethodOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value callee;
  mlir::Value thisArg;
  lowerModule->getCXXABI().lowerGetMethod(
      op, callee, thisArg, adaptor.getMethod(), adaptor.getObject(), rewriter);
  rewriter.replaceOp(op, {callee, thisArg});
  return mlir::success();
}

mlir::LogicalResult CIRGetRuntimeMemberOpABILowering::matchAndRewrite(
    cir::GetRuntimeMemberOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Type resTy = getTypeConverter()->convertType(op.getType());
  mlir::Operation *newOp = lowerModule->getCXXABI().lowerGetRuntimeMember(
      op, resTy, adaptor.getAddr(), adaptor.getMember(), rewriter);
  rewriter.replaceOp(op, newOp);
  return mlir::success();
}

mlir::LogicalResult CIRVTableGetTypeInfoOpABILowering::matchAndRewrite(
    cir::VTableGetTypeInfoOp op, OpAdaptor adaptor,
    mlir::ConversionPatternRewriter &rewriter) const {
  mlir::Value loweredResult =
      lowerModule->getCXXABI().lowerVTableGetTypeInfo(op, rewriter);
  rewriter.replaceOp(op, loweredResult);
  return mlir::success();
}

namespace {
// A small type to handle type conversion for the the CXXABILoweringPass.
// Even though this is a CIR-to-CIR pass, we are eliminating some CIR types.
// The records that contain them are rebuilt by RecordRewritingTypeConverter.
class CIRABITypeConverter : public cir::RecordRewritingTypeConverter {
public:
  CIRABITypeConverter(mlir::MLIRContext &ctx, mlir::DataLayout &dataLayout,
                      cir::LowerModule &lowerModule)
      : RecordRewritingTypeConverter(ctx) {
    addConversion([&](cir::DataMemberType type) -> mlir::Type {
      mlir::Type abiType =
          lowerModule.getCXXABI().lowerDataMemberType(type, *this);
      return convertType(abiType);
    });
    addConversion([&](cir::MethodType type) -> mlir::Type {
      mlir::Type abiType = lowerModule.getCXXABI().lowerMethodType(type, *this);
      return convertType(abiType);
    });
  }

protected:
  // Only member pointer types are rewritten. Records that reach none of them
  // are left alone.
  bool typeMayChange(mlir::Type type) const override {
    return mlir::isa<cir::DataMemberType, cir::MethodType>(type);
  }
};
} // namespace

static void
populateCXXABIConversionTarget(mlir::ConversionTarget &target,
                               const mlir::TypeConverter &typeConverter) {
  target.addLegalOp<mlir::ModuleOp>();

  // The ABI lowering pass is interested in CIR operations with operands or
  // results of CXXABI-dependent types, or CIR operations with regions whose
  // block arguments are of CXXABI-dependent types.
  target.addDynamicallyLegalDialect<cir::CIRDialect>(
      [&typeConverter](mlir::Operation *op) {
        if (!typeConverter.isLegal(op))
          return false;

        bool attrs = areCXXABIInherentAttrsLegal(op, typeConverter);

        return attrs &&
               std::all_of(op->getRegions().begin(), op->getRegions().end(),
                           [&typeConverter](mlir::Region &region) {
                             return typeConverter.isLegal(&region);
                           });
      });

  target.addDynamicallyLegalDialect<mlir::acc::OpenACCDialect>(
      [&typeConverter](mlir::Operation *op) {
        if (!typeConverter.isLegal(op))
          return false;

        bool attrs = areCXXABIInherentAttrsLegal(op, typeConverter);

        return attrs &&
               std::all_of(op->getRegions().begin(), op->getRegions().end(),
                           [&typeConverter](mlir::Region &region) {
                             return typeConverter.isLegal(&region);
                           });
      });

  // TargetLowering leaves same-type casts behind. Keep them illegal so the
  // conversion driver folds them away.
  target.addDynamicallyLegalOp<cir::CastOp>([&typeConverter](cir::CastOp op) {
    if (op.getSrc().getType() == op.getType()) {
      switch (op.getKind()) {
      case cir::CastKind::bitcast:
      case cir::CastKind::address_space:
      case cir::CastKind::float_complex:
      case cir::CastKind::int_complex:
        return false;
      default:
        break;
      }
    }
    if (!typeConverter.isLegal(op.getOperation()))
      return false;
    // CastOp has no regions, so operand/result types and inherent
    // attributes are the whole legality check.
    return areCXXABIInherentAttrsLegal(op, typeConverter);
  });

  // Some CIR ops needs special checking for legality
  target.addDynamicallyLegalOp<cir::FuncOp>([&typeConverter](cir::FuncOp op) {
    bool attrs = areCXXABIInherentAttrsLegal(op, typeConverter);

    return attrs && typeConverter.isLegal(op.getFunctionType());
  });
  target.addDynamicallyLegalOp<cir::GlobalOp>(
      [&typeConverter](cir::GlobalOp op) {
        return typeConverter.isLegal(op.getSymType());
      });
  // Operations that do not use any special types must be explicitly marked as
  // illegal to trigger processing here.
  target.addIllegalOp<cir::DeleteArrayOp>();
  target.addIllegalOp<cir::DynamicCastOp>();
  target.addIllegalOp<cir::NewArrayOp>();
  target.addIllegalOp<cir::VTableGetTypeInfoOp>();
}

//===----------------------------------------------------------------------===//
// The Pass
//===----------------------------------------------------------------------===//

void CXXABILoweringPass::runOnOperation() {
  auto mod = mlir::cast<mlir::ModuleOp>(getOperation());
  mlir::MLIRContext *ctx = mod.getContext();

  std::unique_ptr<cir::LowerModule> lowerModule = cir::createLowerModule(mod);
  assert(lowerModule && "LowerModule shouldn't be null");
  if (!lowerModule->hasTarget()) {
    mod.emitError() << getArgument() << " requires a module with a supported '"
                    << cir::CIRDialect::getTripleAttrName() << "' attribute";
    return signalPassFailure();
  }

  if (!lowerModule->hasCXXABI()) {
    mod.emitError() << "C++ ABI '"
                    << clang::TargetCXXABI::getSpelling(
                           lowerModule->getCXXABIKind())
                    << "' is not yet supported by CIR";
    return signalPassFailure();
  }

  mlir::DataLayout dataLayout(mod);
  CIRABITypeConverter typeConverter(*ctx, dataLayout, *lowerModule);

  mlir::RewritePatternSet patterns(ctx);
  patterns.add<CIRGenericCXXABILoweringPattern>(patterns.getContext(),
                                                typeConverter);
  patterns.add<
#define GET_ABI_LOWERING_PATTERNS_LIST
#include "clang/CIR/Dialect/IR/CIRLowering.inc"
#undef GET_ABI_LOWERING_PATTERNS_LIST
      >(patterns.getContext(), typeConverter, dataLayout, *lowerModule);

  mlir::ConversionTarget target(*ctx);
  populateCXXABIConversionTarget(target, typeConverter);

  llvm::SmallVector<mlir::Operation *> ops;
  ops.push_back(mod);
  cir::collectUnreachable(mod, ops);

  // One-shot conversion (no pattern rollback): rewrites materialize
  // immediately, skipping the IRRewrite/value-mapping bookkeeping.
  mlir::ConversionConfig config;
  config.allowPatternRollback = false;
  if (failed(mlir::applyPartialConversion(ops, target, std::move(patterns),
                                          config)))
    signalPassFailure();

  typeConverter.restoreRecordTypeNames();
}

std::unique_ptr<Pass> mlir::createCXXABILoweringPass() {
  return std::make_unique<CXXABILoweringPass>();
}
