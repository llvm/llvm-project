//===---- LowerItaniumCXXABI.cpp - Emit CIR code Itanium-specific code  ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides CIR lowering logic targeting the Itanium C++ ABI. The class in
// this file generates records that follow the Itanium C++ ABI, which is
// documented at:
//  https://itanium-cxx-abi.github.io/cxx-abi/abi.html
//  https://itanium-cxx-abi.github.io/cxx-abi/abi-eh.html
//
// It also supports the closely-related ARM ABI, documented at:
// https://developer.arm.com/documentation/ihi0041/g/
//
// This file partially mimics clang/lib/CodeGen/ItaniumCXXABI.cpp. The queries
// are adapted to operate on the CIR dialect, however.
//
//===----------------------------------------------------------------------===//

#include "CIRCXXABI.h"
#include "LowerModule.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/Support/ErrorHandling.h"

namespace cir {

namespace {

class LowerItaniumCXXABI : public CIRCXXABI {
protected:
  bool useARMMethodPtrABI;
  bool use32BitVTableOffsetABI;

public:
  LowerItaniumCXXABI(LowerModule &lm, bool useARMMethodPtrABI = false,
                     bool use32BitVTableOffsetABI = false)
      : CIRCXXABI(lm), useARMMethodPtrABI(useARMMethodPtrABI),
        use32BitVTableOffsetABI(use32BitVTableOffsetABI) {}

  /// Lower the given data member pointer type to its ABI type. The returned
  /// type is also a CIR type.
  virtual mlir::Type
  lowerDataMemberType(cir::DataMemberType type,
                      const mlir::TypeConverter &typeConverter) const override;

  mlir::Type
  lowerMethodType(cir::MethodType type,
                  const mlir::TypeConverter &typeConverter) const override;

  mlir::TypedAttr lowerDataMemberConstant(
      cir::DataMemberAttr attr, const mlir::DataLayout &layout,
      const mlir::TypeConverter &typeConverter) const override;

  mlir::TypedAttr lowerDataMemberOffsetConstant(
      cir::DataMemberOffsetAttr attr, const mlir::DataLayout &layout,
      const mlir::TypeConverter &typeConverter) const override;

  mlir::TypedAttr
  lowerMethodConstant(cir::MethodAttr attr, const mlir::DataLayout &layout,
                      const mlir::TypeConverter &typeConverter) const override;

  mlir::Operation *
  lowerGetRuntimeMember(cir::GetRuntimeMemberOp op, mlir::Type loweredResultTy,
                        mlir::Value loweredAddr, mlir::Value loweredMember,
                        mlir::OpBuilder &builder) const override;

  void lowerGetMethod(cir::GetMethodOp op, mlir::Value &callee,
                      mlir::Value &thisArg, mlir::Value loweredMethod,
                      mlir::Value loweredObjectPtr,
                      mlir::ConversionPatternRewriter &rewriter) const override;

  mlir::Value lowerBaseDataMember(cir::BaseDataMemberOp op,
                                  mlir::Value loweredSrc,
                                  mlir::OpBuilder &builder) const override;

  mlir::Value lowerDerivedDataMember(cir::DerivedDataMemberOp op,
                                     mlir::Value loweredSrc,
                                     mlir::OpBuilder &builder) const override;

  mlir::Value lowerBaseMethod(cir::BaseMethodOp op, mlir::Value loweredSrc,
                              mlir::OpBuilder &builder) const override;

  mlir::Value lowerDerivedMethod(cir::DerivedMethodOp op,
                                 mlir::Value loweredSrc,
                                 mlir::OpBuilder &builder) const override;

  mlir::Value lowerDataMemberCmp(cir::CmpOp op, mlir::Value loweredLhs,
                                 mlir::Value loweredRhs,
                                 mlir::OpBuilder &builder) const override;

  mlir::Value lowerMethodCmp(cir::CmpOp op, mlir::Value loweredLhs,
                             mlir::Value loweredRhs,
                             mlir::OpBuilder &builder) const override;

  mlir::Value lowerDataMemberBitcast(cir::CastOp op, mlir::Type loweredDstTy,
                                     mlir::Value loweredSrc,
                                     mlir::OpBuilder &builder) const override;

  mlir::Value
  lowerDataMemberToBoolCast(cir::CastOp op, mlir::Value loweredSrc,
                            mlir::OpBuilder &builder) const override;

  mlir::Value lowerMethodBitcast(cir::CastOp op, mlir::Type loweredDstTy,
                                 mlir::Value loweredSrc,
                                 mlir::OpBuilder &builder) const override;

  mlir::Value lowerMethodToBoolCast(cir::CastOp op, mlir::Value loweredSrc,
                                    mlir::OpBuilder &builder) const override;

  mlir::Value lowerDynamicCast(cir::DynamicCastOp op,
                               mlir::OpBuilder &builder) const override;
  mlir::Value lowerVTableGetTypeInfo(cir::VTableGetTypeInfoOp op,
                                     mlir::OpBuilder &builder) const override;

  clang::CharUnits
  getArrayCookieSizeImpl(clang::CharUnits elementAlign) const override;

  void initArrayCookieImpl(mlir::Location loc, mlir::Value allocPtr,
                           mlir::Value totalElements,
                           clang::CharUnits cookieSize,
                           clang::CharUnits allocAlign, mlir::Type elementType,
                           const mlir::DataLayout &dataLayout,
                           CIRBaseBuilderTy &builder) const override;

  mlir::Value readArrayCookieImpl(mlir::Location loc, mlir::Value allocPtr,
                                  clang::CharUnits cookieSize,
                                  clang::CharUnits cookieAlignment,
                                  const mlir::DataLayout &dataLayout,
                                  CIRBaseBuilderTy &builder) const override;
};

/// The ARM ABI differs from the Itanium one in its array cookie, which
/// is always two size_t's at the start of the allocation (the element size,
/// then the element count). It always uses the ARM member pointer ABI.
class LowerARMCXXABI : public LowerItaniumCXXABI {
public:
  explicit LowerARMCXXABI(LowerModule &lm, bool use32BitVTableOffsetABI = false)
      : LowerItaniumCXXABI(lm, /*useARMMethodPtrABI=*/true,
                           use32BitVTableOffsetABI) {}

  clang::CharUnits
  getArrayCookieSizeImpl(clang::CharUnits elementAlign) const override;

  void initArrayCookieImpl(mlir::Location loc, mlir::Value allocPtr,
                           mlir::Value totalElements,
                           clang::CharUnits cookieSize,
                           clang::CharUnits allocAlign, mlir::Type elementType,
                           const mlir::DataLayout &dataLayout,
                           CIRBaseBuilderTy &builder) const override;

  mlir::Value readArrayCookieImpl(mlir::Location loc, mlir::Value allocPtr,
                                  clang::CharUnits cookieSize,
                                  clang::CharUnits cookieAlignment,
                                  const mlir::DataLayout &dataLayout,
                                  CIRBaseBuilderTy &builder) const override;
};

} // namespace

std::unique_ptr<CIRCXXABI> createItaniumCXXABI(LowerModule &lm) {
  switch (lm.getCXXABIKind()) {
  // Note that AArch64 uses the generic ItaniumCXXABI class since it doesn't
  // include the other 32-bit ARM oddities: constructor/destructor return values
  // and array cookies.
  case clang::TargetCXXABI::GenericAArch64:
    return std::make_unique<LowerItaniumCXXABI>(
        lm,
        /*useARMMethodPtrABI=*/true,
        /*use32BitVTableOffsetABI=*/false);
  case clang::TargetCXXABI::AppleARM64:
    return std::make_unique<LowerARMCXXABI>(lm,
                                            /*use32BitVTableOffsetABI=*/true);

  case clang::TargetCXXABI::GenericItanium:
  case clang::TargetCXXABI::Fuchsia:
    return std::make_unique<LowerItaniumCXXABI>(lm);

  // For IR-generation purposes, there's no significant difference between the
  // ARM and iOS ABIs.
  case clang::TargetCXXABI::GenericARM:
  case clang::TargetCXXABI::iOS:
  case clang::TargetCXXABI::WatchOS:
    return std::make_unique<LowerARMCXXABI>(lm);

  case clang::TargetCXXABI::GenericMIPS:
  case clang::TargetCXXABI::WebAssembly:
  case clang::TargetCXXABI::XL:
    // FIXME: these ABIS are not yet implemented by CIR. The error is reported
    // by consumers of LowerModule/CIRCXXABI when missing CIRCXXABI is
    // encountered.
    return nullptr;
  case clang::TargetCXXABI::Microsoft:
    llvm_unreachable("Microsoft ABI is not Itanium-based");
  }
  llvm_unreachable("bad ABI kind");
}

static cir::IntType getPtrDiffCIRTy(LowerModule &lm) {
  const clang::TargetInfo &target = lm.getTarget();
  clang::TargetInfo::IntType ptrdiffTy =
      target.getPtrDiffType(clang::LangAS::Default);
  return cir::IntType::get(lm.getMLIRContext(), target.getTypeWidth(ptrdiffTy),
                           target.isTypeSigned(ptrdiffTy));
}

mlir::Type LowerItaniumCXXABI::lowerDataMemberType(
    cir::DataMemberType type, const mlir::TypeConverter &typeConverter) const {
  // Itanium C++ ABI 2.3.1:
  //   A data member pointer is represented as the data member's offset in bytes
  //   from the address point of an object of the base type, as a ptrdiff_t.
  return getPtrDiffCIRTy(lm);
}

mlir::Type LowerItaniumCXXABI::lowerMethodType(
    cir::MethodType type, const mlir::TypeConverter &typeConverter) const {
  // Itanium C++ ABI 2.3.2:
  //    In all representations, the basic ABI properties of member function
  //    pointer types are those of the following class, where fnptr_t is the
  //    appropriate function-pointer type for a member function of this type:
  //
  //    struct {
  //      fnptr_t ptr;
  //      ptrdiff_t adj;
  //    };

  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);

  // Note that clang CodeGen emits struct{ptrdiff_t, ptrdiff_t} for member
  // function pointers. Let's follow this approach.
  mlir::Type members[] = {ptrdiffCIRTy, ptrdiffCIRTy};
  return cir::StructType::get(type.getContext(), members, /*packed=*/false,
                              /*is_class=*/false,
                              cir::RecordType::getAllDataKinds(members));
}

mlir::TypedAttr LowerItaniumCXXABI::lowerDataMemberConstant(
    cir::DataMemberAttr attr, const mlir::DataLayout &layout,
    const mlir::TypeConverter &typeConverter) const {
  int64_t memberOffset;
  if (attr.isNullPtr()) {
    // Itanium C++ ABI 2.3:
    //   A NULL pointer is represented as -1.
    memberOffset = -1;
  } else {
    // Itanium C++ ABI 2.3:
    //   A pointer to data member is an offset from the base address of
    //   the class object containing it, represented as a ptrdiff_t.
    // Walk the GEP-style path, accumulating the byte offset at each step.
    memberOffset = 0;
    mlir::Type currentTy = attr.getType().getClassTy();
    for (int32_t idx : attr.getPath()) {
      auto recTy = mlir::cast<cir::RecordType>(currentTy);
      memberOffset += static_cast<int64_t>(recTy.getElementOffset(layout, idx));
      currentTy = recTy.getMembers()[idx];
    }
  }

  mlir::Type abiTy = lowerDataMemberType(attr.getType(), typeConverter);
  return cir::IntAttr::get(abiTy, memberOffset);
}

mlir::TypedAttr LowerItaniumCXXABI::lowerDataMemberOffsetConstant(
    cir::DataMemberOffsetAttr attr, const mlir::DataLayout &layout,
    const mlir::TypeConverter &typeConverter) const {
  // Itanium C++ ABI 2.3:
  //   A pointer to data member is an offset from the base address of the class
  //   object containing it, represented as a ptrdiff_t.
  // The offset is already known (the member has no CIR field index).
  mlir::Type abiTy = lowerDataMemberType(attr.getType(), typeConverter);
  return cir::IntAttr::get(abiTy, static_cast<int64_t>(attr.getOffset()));
}

mlir::TypedAttr LowerItaniumCXXABI::lowerMethodConstant(
    cir::MethodAttr attr, const mlir::DataLayout &layout,
    const mlir::TypeConverter &typeConverter) const {
  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);

  auto loweredMethodTy = mlir::cast<cir::StructType>(
      lowerMethodType(attr.getType(), typeConverter));

  auto zero = cir::IntAttr::get(ptrdiffCIRTy, 0);

  // Itanium C++ ABI 2.3.2:
  //   In all representations, the basic ABI properties of member function
  //   pointer types are those of the following class, where fnptr_t is the
  //   appropriate function-pointer type for a member function of this type:
  //
  //   struct {
  //     fnptr_t ptr;
  //     ptrdiff_t adj;
  //   };

  if (attr.isNull()) {
    // Itanium C++ ABI 2.3.2:
    //
    //   In the standard representation, a null member function pointer is
    //   represented with ptr set to a null pointer. The value of adj is
    //   unspecified for null member function pointers.
    //
    // clang CodeGen emits struct{null, null} for null member function pointers.
    // Let's do the same here.
    return cir::ConstRecordAttr::get(
        loweredMethodTy, mlir::ArrayAttr::get(attr.getContext(), {zero, zero}));
  }

  if (attr.isVirtual()) {
    // The member pointer holds the offset in bytes of the vtable entry from the
    // address point.
    uint64_t vtableOffset = attr.getVtableIndex().value() *
                            cir::getVTableEntrySize(attr.getContext(), layout);

    if (useARMMethodPtrABI) {
      // ARM C++ ABI 3.2.1:
      //   This ABI specifies that adj contains twice the this
      //   adjustment, plus 1 if the member function is virtual. The
      //   least significant bit of adj then makes exactly the same
      //   discrimination as the least significant bit of ptr does for
      //   Itanium.
      assert(!cir::MissingFeatures::pointerAuthentication());
      auto ptr = cir::IntAttr::get(ptrdiffCIRTy, vtableOffset);
      auto one = cir::IntAttr::get(ptrdiffCIRTy, 1);
      return cir::ConstRecordAttr::get(
          loweredMethodTy, mlir::ArrayAttr::get(attr.getContext(), {ptr, one}));
    }

    // Itanium C++ ABI 2.3.2:
    //
    //   In the standard representation, a member function pointer for a
    //   virtual function is represented with ptr set to 1 plus the function's
    //   v-table entry offset (in bytes), converted to a function pointer as if
    //   by reinterpret_cast<fnptr_t>(uintfnptr_t(1 + offset)), where
    //   uintfnptr_t is an unsigned integer of the same size as fnptr_t.
    auto ptr = cir::IntAttr::get(ptrdiffCIRTy, 1 + vtableOffset);
    return cir::ConstRecordAttr::get(
        loweredMethodTy, mlir::ArrayAttr::get(attr.getContext(), {ptr, zero}));
  }

  // Itanium C++ ABI 2.3.2:
  //
  //   A member function pointer for a non-virtual member function is
  //   represented with ptr set to a pointer to the function, using the base
  //   ABI's representation of function pointers.
  auto ptr = cir::GlobalViewAttr::get(ptrdiffCIRTy, attr.getSymbol().value());
  return cir::ConstRecordAttr::get(
      loweredMethodTy, mlir::ArrayAttr::get(attr.getContext(), {ptr, zero}));
}

mlir::Operation *LowerItaniumCXXABI::lowerGetRuntimeMember(
    cir::GetRuntimeMemberOp op, mlir::Type loweredResultTy,
    mlir::Value loweredAddr, mlir::Value loweredMember,
    mlir::OpBuilder &builder) const {
  auto byteTy = cir::IntType::get(op.getContext(), 8, true);
  auto bytePtrTy = cir::PointerType::get(
      byteTy,
      mlir::cast<cir::PointerType>(op.getAddr().getType()).getAddrSpace());
  auto objectBytesPtr = cir::CastOp::create(
      builder, op.getLoc(), bytePtrTy, cir::CastKind::bitcast, op.getAddr());
  auto memberBytesPtr = cir::PtrStrideOp::create(
      builder, op.getLoc(), bytePtrTy, objectBytesPtr, loweredMember);
  return cir::CastOp::create(builder, op.getLoc(), op.getType(),
                             cir::CastKind::bitcast, memberBytesPtr);
}

void LowerItaniumCXXABI::lowerGetMethod(
    cir::GetMethodOp op, mlir::Value &callee, mlir::Value &thisArg,
    mlir::Value loweredMethod, mlir::Value loweredObjectPtr,
    mlir::ConversionPatternRewriter &rewriter) const {
  // In the Itanium and ARM ABIs, method pointers have the form:
  //   struct { ptrdiff_t ptr; ptrdiff_t adj; } memptr;
  //
  // In the Itanium ABI:
  //  - method pointers are virtual if (memptr.ptr & 1) is nonzero
  //  - the this-adjustment is (memptr.adj)
  //  - the virtual offset is (memptr.ptr - 1)
  //
  // In the ARM ABI:
  //  - method pointers are virtual if (memptr.adj & 1) is nonzero
  //  - the this-adjustment is (memptr.adj >> 1)
  //  - the virtual offset is (memptr.ptr)
  // ARM uses 'adj' for the virtual flag because Thumb functions
  // may be only single-byte aligned.
  //
  // If the member is virtual, the adjusted 'this' pointer points
  // to a vtable pointer from which the virtual offset is applied.
  //
  // If the member is non-virtual, memptr.ptr is the address of
  // the function to call.

  mlir::ImplicitLocOpBuilder locBuilder(op.getLoc(), rewriter);
  mlir::Type calleePtrTy = op.getCallee().getType();

  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);
  mlir::Value ptrdiffOne =
      cir::ConstantOp::create(locBuilder, cir::IntAttr::get(ptrdiffCIRTy, 1));

  mlir::Value rawAdj =
      cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredMethod, 1);
  mlir::Value adj = rawAdj;
  if (useARMMethodPtrABI)
    adj = cir::ShiftOp::create(locBuilder, ptrdiffCIRTy, adj, ptrdiffOne,
                               /*isLeftShift=*/false);

  // Apply the adjustment to the 'this' pointer.
  mlir::Type thisVoidPtrTy =
      cir::PointerType::get(cir::VoidType::get(locBuilder.getContext()),
                            op.getObject().getType().getAddrSpace());
  mlir::Value thisVoidPtr = cir::CastOp::create(
      locBuilder, thisVoidPtrTy, cir::CastKind::bitcast, loweredObjectPtr);
  thisArg = cir::PtrStrideOp::create(locBuilder, thisVoidPtrTy, thisVoidPtr,
                                     adj, /*in_bounds=*/true);

  // Load the "ptr" field of the member function pointer and determine if it
  // points to a virtual function.
  mlir::Value methodPtrField =
      cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredMethod, 0);
  mlir::Value virtualBit;
  if (useARMMethodPtrABI)
    virtualBit = cir::AndOp::create(locBuilder, rawAdj, ptrdiffOne);
  else
    virtualBit = cir::AndOp::create(locBuilder, methodPtrField, ptrdiffOne);
  mlir::Value isVirtual = cir::CmpOp::create(locBuilder, cir::CmpOpKind::eq,
                                             virtualBit, ptrdiffOne);

  assert(!cir::MissingFeatures::emitCFICheck());
  assert(!cir::MissingFeatures::emitVFEInfo());
  assert(!cir::MissingFeatures::emitWPDInfo());

  auto buildVirtualCallee = [&](mlir::OpBuilder &b, mlir::Location loc) {
    // Load vtable pointer.
    auto vtablePtrPtr = cir::VTableGetVPtrOp::create(b, loc, thisArg);
    auto vtablePtr = cir::LoadOp::create(b, loc, vtablePtrPtr);
    vtablePtr.setTbaaAttr(op.getTbaaAttr());

    // Apply the offset.
    // On ARM64, to reserve extra space in virtual member function pointers,
    // we only pay attention to the low 32 bits of the offset.
    mlir::Value vtableOffset = methodPtrField;
    if (!useARMMethodPtrABI)
      vtableOffset = cir::SubOp::create(b, loc, vtableOffset.getType(),
                                        vtableOffset, ptrdiffOne);
    if (use32BitVTableOffsetABI) {
      auto u32Ty = cir::IntType::get(b.getContext(), 32, /*isSigned=*/false);
      vtableOffset = cir::CastOp::create(b, loc, u32Ty, cir::CastKind::integral,
                                         vtableOffset);
      vtableOffset = cir::CastOp::create(b, loc, ptrdiffCIRTy,
                                         cir::CastKind::integral, vtableOffset);
    }

    assert(!cir::MissingFeatures::emitCFICheck());
    assert(!cir::MissingFeatures::emitVFEInfo());
    assert(!cir::MissingFeatures::emitWPDInfo());

    // Get the pointer to the target virtual function from the entry at that
    // offset of the vtable.
    mlir::Value fnPtr = cir::VTableGetVirtualFnByOffsetOp::create(
        b, loc, calleePtrTy, vtablePtr, vtableOffset);

    cir::YieldOp::create(b, loc, fnPtr);
    assert(!cir::MissingFeatures::emitCFICheck());
  };

  callee = cir::TernaryOp::create(
               locBuilder, isVirtual, /*thenBuilder=*/buildVirtualCallee,
               /*elseBuilder=*/
               [&](mlir::OpBuilder &b, mlir::Location loc) {
                 auto fnPtr = cir::CastOp::create(b, loc, calleePtrTy,
                                                  cir::CastKind::int_to_ptr,
                                                  methodPtrField);
                 cir::YieldOp::create(b, loc, fnPtr.getResult());
               })
               .getResult();
}

static mlir::Value lowerDataMemberCast(mlir::Operation *op,
                                       mlir::Value loweredSrc,
                                       std::int64_t offset,
                                       bool isDerivedToBase,
                                       mlir::OpBuilder &builder) {
  if (offset == 0)
    return loweredSrc;
  mlir::Location loc = op->getLoc();
  mlir::Type ty = loweredSrc.getType();

  auto getConstantInt = [&](int64_t value) -> cir::ConstantOp {
    return cir::ConstantOp::create(builder, loc, cir::IntAttr::get(ty, value));
  };

  cir::ConstantOp nullValue = getConstantInt(-1);
  auto isNull = cir::CmpOp::create(builder, loc, cir::CmpOpKind::eq, loweredSrc,
                                   nullValue);

  cir::ConstantOp offsetValue = getConstantInt(offset);
  mlir::Value adjustedPtr;
  if (isDerivedToBase)
    adjustedPtr = cir::SubOp::create(builder, loc, loweredSrc, offsetValue,
                                     cir::OverflowFlags::NoSignedWrap);
  else
    adjustedPtr = cir::AddOp::create(builder, loc, loweredSrc, offsetValue,
                                     cir::OverflowFlags::NoSignedWrap);

  return cir::SelectOp::create(builder, loc, ty, isNull, loweredSrc,
                               adjustedPtr);
}

mlir::Value
LowerItaniumCXXABI::lowerBaseDataMember(cir::BaseDataMemberOp op,
                                        mlir::Value loweredSrc,
                                        mlir::OpBuilder &builder) const {
  return lowerDataMemberCast(op, loweredSrc, op.getOffset().getSExtValue(),
                             /*isDerivedToBase=*/true, builder);
}

mlir::Value
LowerItaniumCXXABI::lowerDerivedDataMember(cir::DerivedDataMemberOp op,
                                           mlir::Value loweredSrc,
                                           mlir::OpBuilder &builder) const {
  return lowerDataMemberCast(op, loweredSrc, op.getOffset().getSExtValue(),
                             /*isDerivedToBase=*/false, builder);
}

static mlir::Value lowerMethodCast(mlir::Operation *op, mlir::Value loweredSrc,
                                   std::int64_t offset, bool isDerivedToBase,
                                   bool useARMMethodPtrABI,
                                   LowerModule &lowerMod,
                                   mlir::OpBuilder &builder) {
  if (offset == 0)
    return loweredSrc;

  // The this-adjustment is left-shifted by 1 on ARM, since the low bit of the
  // adjustment field is used to encode whether the member function is virtual.
  if (useARMMethodPtrABI)
    offset <<= 1;

  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lowerMod);
  auto adjField = cir::ExtractMemberOp::create(builder, op->getLoc(),
                                               ptrdiffCIRTy, loweredSrc, 1);

  auto offsetValue = cir::ConstantOp::create(
      builder, op->getLoc(), cir::IntAttr::get(ptrdiffCIRTy, offset));
  mlir::Value adjustedAdjField;
  if (isDerivedToBase)
    adjustedAdjField =
        cir::SubOp::create(builder, op->getLoc(), adjField, offsetValue,
                           cir::OverflowFlags::NoSignedWrap);
  else
    adjustedAdjField =
        cir::AddOp::create(builder, op->getLoc(), adjField, offsetValue,
                           cir::OverflowFlags::NoSignedWrap);

  return cir::InsertMemberOp::create(builder, op->getLoc(), loweredSrc, 1,
                                     adjustedAdjField);
}

mlir::Value
LowerItaniumCXXABI::lowerBaseMethod(cir::BaseMethodOp op,
                                    mlir::Value loweredSrc,
                                    mlir::OpBuilder &builder) const {
  return lowerMethodCast(op, loweredSrc, op.getOffset().getSExtValue(),
                         /*isDerivedToBase=*/true, useARMMethodPtrABI, lm,
                         builder);
}

mlir::Value
LowerItaniumCXXABI::lowerDerivedMethod(cir::DerivedMethodOp op,
                                       mlir::Value loweredSrc,
                                       mlir::OpBuilder &builder) const {
  return lowerMethodCast(op, loweredSrc, op.getOffset().getSExtValue(),
                         /*isDerivedToBase=*/false, useARMMethodPtrABI, lm,
                         builder);
}

mlir::Value
LowerItaniumCXXABI::lowerDataMemberCmp(cir::CmpOp op, mlir::Value loweredLhs,
                                       mlir::Value loweredRhs,
                                       mlir::OpBuilder &builder) const {
  return cir::CmpOp::create(builder, op.getLoc(), op.getKind(), loweredLhs,
                            loweredRhs);
}

mlir::Value LowerItaniumCXXABI::lowerMethodCmp(cir::CmpOp op,
                                               mlir::Value loweredLhs,
                                               mlir::Value loweredRhs,
                                               mlir::OpBuilder &builder) const {
  assert(op.getKind() == cir::CmpOpKind::eq ||
         op.getKind() == cir::CmpOpKind::ne);

  mlir::ImplicitLocOpBuilder locBuilder(op.getLoc(), builder);
  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);
  mlir::Value ptrdiffZero =
      cir::ConstantOp::create(locBuilder, cir::IntAttr::get(ptrdiffCIRTy, 0));

  mlir::Value lhsPtrField =
      cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredLhs, 0);
  mlir::Value rhsPtrField =
      cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredRhs, 0);
  mlir::Value ptrCmp =
      cir::CmpOp::create(locBuilder, op.getKind(), lhsPtrField, rhsPtrField);
  mlir::Value ptrCmpToNull =
      cir::CmpOp::create(locBuilder, op.getKind(), lhsPtrField, ptrdiffZero);

  mlir::Value lhsAdjField =
      cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredLhs, 1);
  mlir::Value rhsAdjField =
      cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredRhs, 1);
  mlir::Value adjCmp =
      cir::CmpOp::create(locBuilder, op.getKind(), lhsAdjField, rhsAdjField);

  auto create_and = [&](mlir::Value lhs, mlir::Value rhs) {
    return cir::AndOp::create(locBuilder, lhs.getType(), lhs, rhs);
  };
  auto create_or = [&](mlir::Value lhs, mlir::Value rhs) {
    return cir::OrOp::create(locBuilder, lhs.getType(), lhs, rhs);
  };

  // Null member function pointers on ARM clear the low bit of Adj,
  // so the zero condition has to check that neither low bit is set.
  if (useARMMethodPtrABI) {
    mlir::Value one =
        cir::ConstantOp::create(locBuilder, cir::IntAttr::get(ptrdiffCIRTy, 1));

    // The low bit of the adjustment field is used to encode whether the member
    // function is virtual, but the ARM ABI specifies that for null pointers
    // this bit must be clear. Therefore, to test whether the member pointer is
    // null, we need to check that bit.
    //
    // If we are performing an equality check, ptrCmpToNull indicates that both
    // pointers are null (if they are equal -- we only actually test lhs).
    // If we are performing an inequality check, ptrCmpToNull indicates that
    // one of the pointers is not null.
    //
    // To apply the ARM-specific logic, if either virtual bit is set, they
    // cannot both be null (equality case -- ptrCmpToNull &= orAdjAnd1CmpZero),
    // and if either virtual bit is set, one of the pointers is not null
    // (inequality case -- ptrCmpToNull |= orAdjAnd1CmpZero).
    mlir::Value orAdj = create_or(lhsAdjField, rhsAdjField);
    mlir::Value orAdjAnd1 = create_and(orAdj, one);
    mlir::Value orAdjAnd1CmpZero =
        cir::CmpOp::create(locBuilder, op.getKind(), orAdjAnd1, ptrdiffZero);

    if (op.getKind() == cir::CmpOpKind::eq)
      ptrCmpToNull = create_and(ptrCmpToNull, orAdjAnd1CmpZero);
    else
      ptrCmpToNull = create_or(ptrCmpToNull, orAdjAnd1CmpZero);
  }

  mlir::Value result;
  if (op.getKind() == cir::CmpOpKind::eq) {
    // (lhs.ptr == null || lhs.adj == rhs.adj) && lhs.ptr == rhs.ptr
    result = create_and(ptrCmp, create_or(ptrCmpToNull, adjCmp));
  } else {
    // lhs.ptr == rhs.ptr && (lhs.ptr == null || lhs.adj == rhs.adj)
    result = create_or(ptrCmp, create_and(ptrCmpToNull, adjCmp));
  }

  return result;
}

mlir::Value LowerItaniumCXXABI::lowerDataMemberBitcast(
    cir::CastOp op, mlir::Type loweredDstTy, mlir::Value loweredSrc,
    mlir::OpBuilder &builder) const {
  if (loweredSrc.getType() == loweredDstTy)
    return loweredSrc;

  return cir::CastOp::create(builder, op.getLoc(), loweredDstTy,
                             cir::CastKind::bitcast, loweredSrc);
}

mlir::Value LowerItaniumCXXABI::lowerDataMemberToBoolCast(
    cir::CastOp op, mlir::Value loweredSrc, mlir::OpBuilder &builder) const {
  // Itanium C++ ABI 2.3:
  //   A NULL pointer is represented as -1.
  auto nullAttr = cir::IntAttr::get(getPtrDiffCIRTy(lm), -1);
  auto nullValue = cir::ConstantOp::create(builder, op.getLoc(), nullAttr);
  return cir::CmpOp::create(builder, op.getLoc(), cir::CmpOpKind::ne,
                            loweredSrc, nullValue);
}

mlir::Value
LowerItaniumCXXABI::lowerMethodBitcast(cir::CastOp op, mlir::Type loweredDstTy,
                                       mlir::Value loweredSrc,
                                       mlir::OpBuilder &builder) const {
  if (loweredSrc.getType() == loweredDstTy)
    return loweredSrc;

  return loweredSrc;
}

mlir::Value LowerItaniumCXXABI::lowerMethodToBoolCast(
    cir::CastOp op, mlir::Value loweredSrc, mlir::OpBuilder &builder) const {
  mlir::ImplicitLocOpBuilder locBuilder(op.getLoc(), builder);

  // Itanium C++ ABI 2.3.2:
  //
  //   In the standard representation, a null member function pointer is
  //   represented with ptr set to a null pointer. The value of adj is
  //   unspecified for null member function pointers.
  cir::IntType ptrdiffCIRTy = getPtrDiffCIRTy(lm);
  mlir::Value ptrdiffZero =
      cir::ConstantOp::create(locBuilder, cir::IntAttr::get(ptrdiffCIRTy, 0));
  mlir::Value ptrField =
      cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredSrc, 0);

  mlir::Value result =
      cir::CmpOp::create(locBuilder, cir::CmpOpKind::ne, ptrField, ptrdiffZero);

  // On ARM, a member function pointer is also non-null if the low bit of 'adj'
  // (the virtual bit) is set.
  if (useARMMethodPtrABI) {
    mlir::Value one =
        cir::ConstantOp::create(locBuilder, cir::IntAttr::get(ptrdiffCIRTy, 1));
    mlir::Value adj =
        cir::ExtractMemberOp::create(locBuilder, ptrdiffCIRTy, loweredSrc, 1);
    mlir::Value virtualBit =
        cir::AndOp::create(locBuilder, ptrdiffCIRTy, adj, one);
    mlir::Value isVirtual = cir::CmpOp::create(locBuilder, cir::CmpOpKind::ne,
                                               virtualBit, ptrdiffZero);
    result = cir::OrOp::create(locBuilder, result, isVirtual);
  }

  return result;
}

static void buildBadCastCall(mlir::OpBuilder &builder, mlir::Location loc,
                             mlir::FlatSymbolRefAttr badCastFuncRef) {
  // TODO(cir): set the runtime calling convention to this call.
  assert(!cir::MissingFeatures::opFuncCallingConv());
  auto callOp = cir::CallOp::create(builder, loc, badCastFuncRef,
                                    /*resType=*/cir::VoidType(),
                                    /*operands=*/mlir::ValueRange{});
  cir::setUnitAttr(callOp, cir::UnitAttrKind::NoReturn);

  cir::UnreachableOp::create(builder, loc);
  builder.clearInsertionPoint();
}

static mlir::Value buildDynamicCastAfterNullCheck(cir::DynamicCastOp op,
                                                  mlir::OpBuilder &builder) {
  mlir::Location loc = op->getLoc();
  mlir::Value srcValue = op.getSrc();
  cir::DynamicCastInfoAttr castInfo = op.getInfo().value();

  // TODO(cir): consider address space
  assert(!cir::MissingFeatures::addressSpace());

  auto voidPtrTy =
      cir::PointerType::get(cir::VoidType::get(builder.getContext()));

  mlir::Value srcPtr = cir::CastOp::create(builder, loc, voidPtrTy,
                                           cir::CastKind::bitcast, srcValue);
  mlir::Value srcRtti =
      cir::ConstantOp::create(builder, loc, castInfo.getSrcRtti());
  mlir::Value destRtti =
      cir::ConstantOp::create(builder, loc, castInfo.getDestRtti());
  mlir::Value offsetHint =
      cir::ConstantOp::create(builder, loc, castInfo.getOffsetHint());

  mlir::FlatSymbolRefAttr dynCastFuncRef = castInfo.getRuntimeFunc();
  mlir::Value dynCastFuncArgs[4] = {srcPtr, srcRtti, destRtti, offsetHint};

  // TODO(cir): set the runtime calling convention to this call.
  assert(!cir::MissingFeatures::opFuncCallingConv());

  cir::CallOp dynCastCall = cir::CallOp::create(builder, loc, dynCastFuncRef,
                                                voidPtrTy, dynCastFuncArgs);
  // Like classic codegen, which emits a nounwind runtime call.
  dynCastCall.setNounwind(true);
  mlir::Value castedPtr = dynCastCall.getResult();

  assert(mlir::isa<cir::PointerType>(castedPtr.getType()) &&
         "the return value of __dynamic_cast should be a ptr");

  /// C++ [expr.dynamic.cast]p9:
  ///   A failed cast to reference type throws std::bad_cast
  if (op.isRefCast()) {
    // Emit a cir.if that checks the casted value.
    mlir::Value null = cir::ConstantOp::create(
        builder, loc,
        cir::ConstPtrAttr::get(castedPtr.getType(),
                               builder.getI64IntegerAttr(0)));
    mlir::Value castedPtrIsNull =
        cir::CmpOp::create(builder, loc, cir::CmpOpKind::eq, castedPtr, null);
    cir::IfOp::create(builder, loc, castedPtrIsNull, false,
                      [&](mlir::OpBuilder &, mlir::Location) {
                        buildBadCastCall(builder, loc,
                                         castInfo.getBadCastFunc());
                      });
  }

  // Note that castedPtr is a void*. Cast it to a pointer to the destination
  // type before return.
  return cir::CastOp::create(builder, loc, op.getType(), cir::CastKind::bitcast,
                             castedPtr);
}

static mlir::Value buildDynamicCastToVoidAfterNullCheck(
    cir::DynamicCastOp op, cir::LowerModule &lm, mlir::OpBuilder &builder) {
  mlir::Location loc = op.getLoc();

  // TODO(cir): consider address space of the vtable pointer.
  assert(!cir::MissingFeatures::addressSpace());

  // Access vtable to get the offset from the given object to its containing
  // complete object.
  uint64_t vptrAlign = llvm::divideCeil(
      lm.getTarget().getPointerAlign(clang::LangAS::Default), 8);
  auto vptrPtr = cir::VTableGetVPtrOp::create(builder, loc, op.getSrc());
  mlir::Value vptr =
      cir::LoadOp::create(builder, loc, vptrPtr,
                          /*isDeref=*/false,
                          /*is_volatile=*/false,
                          /*isNontemporal=*/false,
                          /*alignment=*/builder.getI64IntegerAttr(vptrAlign),
                          /*sync_scope=*/cir::SyncScopeKindAttr(),
                          /*mem_order=*/cir::MemOrderAttr(),
                          /*invariant=*/false, op.getTbaaAttr());
  // The Itanium ABI always places an offset to the complete object at entry -2
  // in the vtable.
  mlir::Value offsetToTop = cir::VTableGetOffsetOp::create(
      builder, loc, getPtrDiffCIRTy(lm), vptr, /*index=*/-2,
      /*in_bounds=*/true);

  // Add the offset to the given pointer to get the cast result.
  // Cast the input pointer to a uint8_t* to allow pointer arithmetic.
  mlir::Type u8PtrTy =
      cir::PointerType::get(cir::IntType::get(builder.getContext(), /*width=*/8,
                                              /*isSigned=*/false),
                            op.getSrc().getType().getAddrSpace());
  mlir::Value srcBytePtr = cir::CastOp::create(
      builder, loc, u8PtrTy, cir::CastKind::bitcast, op.getSrc());
  auto dstBytePtr = cir::PtrStrideOp::create(builder, loc, u8PtrTy, srcBytePtr,
                                             offsetToTop, /*in_bounds=*/true);
  // Cast the result to a void*.
  return cir::CastOp::create(builder, loc, op.getType(), cir::CastKind::bitcast,
                             dstBytePtr);
}

mlir::Value
LowerItaniumCXXABI::lowerDynamicCast(cir::DynamicCastOp op,
                                     mlir::OpBuilder &builder) const {
  mlir::Location loc = op->getLoc();
  mlir::Value srcValue = op.getSrc();

  assert(!cir::MissingFeatures::emitTypeCheck());

  if (op.isRefCast())
    return buildDynamicCastAfterNullCheck(op, builder);

  mlir::Value srcValueIsNotNull = cir::CastOp::create(
      builder, loc, cir::BoolType::get(builder.getContext()),
      cir::CastKind::ptr_to_bool, srcValue);
  return cir::TernaryOp::create(
             builder, loc, srcValueIsNotNull,
             [&](mlir::OpBuilder &, mlir::Location) {
               mlir::Value castedValue =
                   op.isCastToVoid()
                       ? buildDynamicCastToVoidAfterNullCheck(op, lm, builder)
                       : buildDynamicCastAfterNullCheck(op, builder);
               cir::YieldOp::create(builder, loc, castedValue);
             },
             [&](mlir::OpBuilder &, mlir::Location) {
               mlir::Value null = cir::ConstantOp::create(
                   builder, loc,
                   cir::ConstPtrAttr::get(op.getType(),
                                          builder.getI64IntegerAttr(0)));
               cir::YieldOp::create(builder, loc, null);
             })
      .getResult();
}
mlir::Value
LowerItaniumCXXABI::lowerVTableGetTypeInfo(cir::VTableGetTypeInfoOp op,
                                           mlir::OpBuilder &builder) const {
  // The Itanium ABI always places the pointer to the type_info at entry -1 in
  // the vtable.
  mlir::Location loc = op->getLoc();
  if (!cir::usesRelativeVTables(op->getParentOfType<mlir::ModuleOp>()))
    return cir::VTableGetEntryOp::create(builder, loc, op.getType(),
                                         op.getVptr(), /*index=*/-1);

  // In the relative layout the entry refers to a hidden proxy of the type_info
  // pointer, which has to be loaded.
  auto proxyPtrTy = cir::PointerType::get(op.getType());
  mlir::Value proxy = cir::VTableGetEntryOp::create(builder, loc, proxyPtrTy,
                                                    op.getVptr(), /*index=*/-1);
  unsigned ptrAlign =
      lm.getTarget().getPointerAlign(clang::LangAS::Default) / 8;
  return cir::LoadOp::create(
      builder, loc, proxy, /*isDeref=*/false, /*isVolatile=*/false,
      /*isNontemporal=*/false, builder.getI64IntegerAttr(ptrAlign),
      cir::SyncScopeKindAttr(), cir::MemOrderAttr(),
      /*invariant=*/false, /*tbaa=*/{});
}

clang::CharUnits LowerItaniumCXXABI::getArrayCookieSizeImpl(
    clang::CharUnits elementAlign) const {
  // The array cookie is a size_t; pad that up to the element alignment.
  // The cookie is actually right-justified in that space.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(getPtrSizeInBits() / 8);
  return std::max(sizeOfSizeT, elementAlign);
}

void LowerItaniumCXXABI::initArrayCookieImpl(
    mlir::Location loc, mlir::Value allocPtr, mlir::Value totalElements,
    clang::CharUnits cookieSize, clang::CharUnits allocAlign,
    mlir::Type elementType, const mlir::DataLayout &dataLayout,
    CIRBaseBuilderTy &builder) const {
  unsigned ptrSizeInBits = getPtrSizeInBits();
  mlir::ptr::MemorySpaceAttrInterface addrSpace =
      mlir::cast<cir::PointerType>(allocPtr.getType()).getAddrSpace();
  auto u8PtrTy = builder.getPointerTo(builder.getUIntNTy(8), addrSpace);
  auto ptrDiffTy = builder.getSIntNTy(ptrSizeInBits);

  // The element count is right-justified in the cookie.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(ptrSizeInBits / 8);
  clang::CharUnits countOffset = cookieSize - sizeOfSizeT;

  mlir::Value countBytePtr = allocPtr;
  clang::CharUnits countAlignment = allocAlign;
  if (!countOffset.isZero()) {
    mlir::Value offsetVal = cir::ConstantOp::create(
        builder, loc, cir::IntAttr::get(ptrDiffTy, countOffset.getQuantity()));
    countBytePtr = cir::PtrStrideOp::create(builder, loc, u8PtrTy, allocPtr,
                                            offsetVal, /*in_bounds=*/true);
    countAlignment = allocAlign.alignmentAtOffset(countOffset);
  }

  builder.createStore(loc, totalElements, countBytePtr, /*isVolatile=*/false,
                      /*isNontemporal=*/false,
                      builder.getAlignmentAttr(countAlignment));
}

mlir::Value LowerItaniumCXXABI::readArrayCookieImpl(
    mlir::Location loc, mlir::Value allocPtr, clang::CharUnits cookieSize,
    clang::CharUnits cookieAlignment, const mlir::DataLayout &dataLayout,
    CIRBaseBuilderTy &builder) const {
  unsigned ptrSizeInBits = getPtrSizeInBits();
  mlir::ptr::MemorySpaceAttrInterface addrSpace =
      mlir::cast<cir::PointerType>(allocPtr.getType()).getAddrSpace();
  auto u8PtrTy = builder.getPointerTo(builder.getUIntNTy(8), addrSpace);
  auto ptrDiffTy = builder.getSIntNTy(ptrSizeInBits);
  auto sizeTy = builder.getUIntNTy(ptrSizeInBits);

  // The element count is right-justified in the cookie.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(ptrSizeInBits / 8);
  clang::CharUnits countOffset = cookieSize - sizeOfSizeT;

  mlir::Value countBytePtr = allocPtr;
  clang::CharUnits countAlignment = cookieAlignment;
  if (!countOffset.isZero()) {
    mlir::Value offsetVal = cir::ConstantOp::create(
        builder, loc, cir::IntAttr::get(ptrDiffTy, countOffset.getQuantity()));
    countBytePtr = cir::PtrStrideOp::create(builder, loc, u8PtrTy, allocPtr,
                                            offsetVal, /*in_bounds=*/true);
    countAlignment = cookieAlignment.alignmentAtOffset(countOffset);
  }

  auto countPtrTy = cir::PointerType::get(sizeTy, addrSpace);
  mlir::Value countPtr = cir::CastOp::create(
      builder, loc, countPtrTy, cir::CastKind::bitcast, countBytePtr);
  return cir::LoadOp::create(
      builder, loc, countPtr, /*isDeref=*/false, /*isVolatile=*/false,
      /*isNontemporal=*/false, builder.getAlignmentAttr(countAlignment),
      cir::SyncScopeKindAttr(), cir::MemOrderAttr(),
      /*invariant=*/false, /*tbaa=*/{});
}

clang::CharUnits
LowerARMCXXABI::getArrayCookieSizeImpl(clang::CharUnits elementAlign) const {
  // ARM says that the cookie is always:
  //   struct array_cookie {
  //     std::size_t element_size; // element_size != 0
  //     std::size_t element_count;
  //   };
  // But the base ABI doesn't give anything an alignment greater than
  // 8, so we can dismiss this as typical ABI-author blindness to
  // actual language complexity and round up to the element alignment.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(getPtrSizeInBits() / 8);
  return std::max(2 * sizeOfSizeT, elementAlign);
}

void LowerARMCXXABI::initArrayCookieImpl(
    mlir::Location loc, mlir::Value allocPtr, mlir::Value totalElements,
    clang::CharUnits cookieSize, clang::CharUnits allocAlign,
    mlir::Type elementType, const mlir::DataLayout &dataLayout,
    CIRBaseBuilderTy &builder) const {
  unsigned ptrSizeInBits = getPtrSizeInBits();
  mlir::ptr::MemorySpaceAttrInterface addrSpace =
      mlir::cast<cir::PointerType>(allocPtr.getType()).getAddrSpace();
  auto u8PtrTy = builder.getPointerTo(builder.getUIntNTy(8), addrSpace);
  auto ptrDiffTy = builder.getSIntNTy(ptrSizeInBits);
  auto sizeTy = builder.getUIntNTy(ptrSizeInBits);

  // The cookie is always at the start of the buffer. The first element is the
  // element size.
  uint64_t elementSize = dataLayout.getTypeSizeInBits(elementType) / 8;
  mlir::Value elementSizeVal = cir::ConstantOp::create(
      builder, loc, cir::IntAttr::get(sizeTy, elementSize));
  builder.createStore(loc, elementSizeVal, allocPtr, /*isVolatile=*/false,
                      /*isNontemporal=*/false,
                      builder.getAlignmentAttr(allocAlign));

  // The second element is the element count.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(ptrSizeInBits / 8);
  mlir::Value offsetVal = cir::ConstantOp::create(
      builder, loc, cir::IntAttr::get(ptrDiffTy, sizeOfSizeT.getQuantity()));
  mlir::Value countBytePtr = cir::PtrStrideOp::create(
      builder, loc, u8PtrTy, allocPtr, offsetVal, /*in_bounds=*/true);
  builder.createStore(
      loc, totalElements, countBytePtr, /*isVolatile=*/false,
      /*isNontemporal=*/false,
      builder.getAlignmentAttr(allocAlign.alignmentAtOffset(sizeOfSizeT)));
}

mlir::Value LowerARMCXXABI::readArrayCookieImpl(
    mlir::Location loc, mlir::Value allocPtr, clang::CharUnits cookieSize,
    clang::CharUnits cookieAlignment, const mlir::DataLayout &dataLayout,
    CIRBaseBuilderTy &builder) const {
  unsigned ptrSizeInBits = getPtrSizeInBits();
  mlir::ptr::MemorySpaceAttrInterface addrSpace =
      mlir::cast<cir::PointerType>(allocPtr.getType()).getAddrSpace();
  auto u8PtrTy = builder.getPointerTo(builder.getUIntNTy(8), addrSpace);
  auto ptrDiffTy = builder.getSIntNTy(ptrSizeInBits);
  auto sizeTy = builder.getUIntNTy(ptrSizeInBits);

  // The number of elements is at offset sizeof(size_t) relative to the
  // allocated pointer.
  clang::CharUnits sizeOfSizeT =
      clang::CharUnits::fromQuantity(ptrSizeInBits / 8);
  mlir::Value offsetVal = cir::ConstantOp::create(
      builder, loc, cir::IntAttr::get(ptrDiffTy, sizeOfSizeT.getQuantity()));
  mlir::Value countBytePtr = cir::PtrStrideOp::create(
      builder, loc, u8PtrTy, allocPtr, offsetVal, /*in_bounds=*/true);
  clang::CharUnits countAlignment =
      cookieAlignment.alignmentAtOffset(sizeOfSizeT);

  auto countPtrTy = cir::PointerType::get(sizeTy, addrSpace);
  mlir::Value countPtr = cir::CastOp::create(
      builder, loc, countPtrTy, cir::CastKind::bitcast, countBytePtr);
  return cir::LoadOp::create(
      builder, loc, countPtr, /*isDeref=*/false, /*isVolatile=*/false,
      /*isNontemporal=*/false, builder.getAlignmentAttr(countAlignment),
      cir::SyncScopeKindAttr(), cir::MemOrderAttr(),
      /*invariant=*/false, /*tbaa=*/{});
}

} // namespace cir
