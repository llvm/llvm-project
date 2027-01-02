//===- PPC.cpp - PowerPC ABI Implementation -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The 64-bit PowerPC ELFv2 ABI. This mirrors PPC64_SVR4_ABIInfo in Clang's
// classic CodeGen for ELFv2.
//
//===----------------------------------------------------------------------===//

#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/TargetInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>

namespace llvm {
namespace abi {

namespace {

class PPC64SVR4TargetInfo : public TargetInfo {
  static constexpr unsigned GPRBits = 64;

public:
  PPC64SVR4TargetInfo(TypeBuilder &TB, const PPC64SVR4ABIOptions &Opts)
      : TargetInfo(TB), Opts(Opts) {}

  const ABICompatInfo &getABICompatInfo() const override {
    return Opts.CompatInfo;
  }

  void computeInfo(FunctionInfo &FI) const override {
    if (!maybeCommonClassifyReturnType(FI))
      FI.getReturnInfo() = classifyReturnType(FI.getReturnType());

    for (auto &I : FI.arguments()) {
      // We rely on the default argument classification for the most part.
      // One exception: an aggregate containing a single floating-point or
      // vector item must be passed in a register if one is available.
      if (const Type *T = getSingleElementFPOrVectorType(I.ABIType)) {
        I.Info = ArgInfo::getDirectInReg(T);
        continue;
      }
      I.Info = classifyArgumentType(I.ABIType);
    }
  }

private:
  PPC64SVR4ABIOptions Opts;

  ArgInfo classifyReturnType(const Type *RetTy) const;
  ArgInfo classifyArgumentType(const Type *Ty) const;

  bool isPromotableTypeForABI(const Type *Ty) const;
  llvm::Align getParamTypeAlignment(const Type *Ty) const;
  const Type *getSingleElementFPOrVectorType(const Type *Ty) const;
  const Type *getIntegerTy(uint64_t Bits) const;

  bool isHomogeneousAggregateBaseType(const Type *Ty) const override;
  bool isHomogeneousAggregateSmallEnough(const Type *Base,
                                         uint64_t Members) const override;
  bool isZeroLengthBitfieldPermittedInHomogeneousAggregate() const override {
    return Opts.IsCXX;
  }
};

} // namespace

std::unique_ptr<TargetInfo>
createPPC64SVR4TargetInfo(TypeBuilder &TB, const PPC64SVR4ABIOptions &Opts) {
  return std::make_unique<PPC64SVR4TargetInfo>(TB, Opts);
}

static bool isIEEEQuad(const Type *Ty) {
  const auto *FT = dyn_cast<FloatType>(Ty);
  return FT && FT->getSemantics() == &APFloat::IEEEquad();
}

// An unsigned integer of \p Bits bits, aligned to the smallest power-of-two
// number of bytes that holds it.
const Type *PPC64SVR4TargetInfo::getIntegerTy(uint64_t Bits) const {
  return TB.getIntegerType(Bits, llvm::Align(PowerOf2Ceil(Bits / 8)),
                           /*Signed=*/false);
}

// Return true if the ABI requires Ty to be passed sign- or zero-extended to 64
// bits. Besides the integer types promoted by the C rules, this includes every
// 32-bit integer and every _BitInt narrower than 64 bits.
bool PPC64SVR4TargetInfo::isPromotableTypeForABI(const Type *Ty) const {
  const auto *IT = dyn_cast<IntegerType>(Ty);
  return IT && IT->getSizeInBits().getFixedValue() < GPRBits;
}

/// Determine whether a type requires 16-byte or higher alignment in the
/// parameter area. Always returns at least 8.
llvm::Align PPC64SVR4TargetInfo::getParamTypeAlignment(const Type *Ty) const {
  // Complex types are passed just like their elements.
  if (const auto *CT = dyn_cast<ComplexType>(Ty))
    Ty = CT->getElementType();

  // Only vector types of size 16 bytes need alignment (larger types are
  // passed via reference, smaller types are not aligned).
  if (const auto *VT = dyn_cast<VectorType>(Ty))
    return llvm::Align(VT->getABISizeInBits() == 128 ? 16 : 8);

  // According to the ABI document section 'Optional Save Areas': if extended
  // precision floating-point values in IEEE BINARY 128 QUADRUPLE PRECISION
  // format are supported, map them to a single quadword, quadword aligned.
  if (isIEEEQuad(Ty))
    return llvm::Align(16);

  // For single-element float/vector structs, we consider the whole type to
  // have the same alignment requirements as its single element.
  const Type *AlignAsType = getSingleElementFPOrVectorType(Ty);

  // Likewise for homogeneous aggregates.
  const Type *Base = nullptr;
  uint64_t Members = 0;
  if (!AlignAsType && isAggregateTypeForABI(Ty) &&
      isHomogeneousAggregate(Ty, Base, Members))
    AlignAsType = Base;

  // With special case aggregates, only vector base types need alignment.
  if (AlignAsType)
    return llvm::Align(AlignAsType->isVector() || isIEEEQuad(AlignAsType) ? 16
                                                                          : 8);

  // Otherwise, we only need alignment for any aggregate type that has an
  // alignment requirement of >= 16 bytes.
  if (isAggregateTypeForABI(Ty) && Ty->getAlignment().value() >= 16)
    return llvm::Align(16);

  return llvm::Align(8);
}

/// If Ty is a one-member aggregate wrapping a floating-point or 128-bit vector
/// type, return that type. A union is unwrapped like a struct, which is what
/// ELFv2 wants.
const Type *
PPC64SVR4TargetInfo::getSingleElementFPOrVectorType(const Type *Ty) const {
  const Type *EltType = isSingleElementStruct(Ty);
  if (!EltType)
    return nullptr;
  if (EltType->isFloat())
    return EltType;
  if (const auto *VT = dyn_cast<VectorType>(EltType))
    if (VT->getABISizeInBits() == 128)
      return EltType;
  return nullptr;
}

bool PPC64SVR4TargetInfo::isHomogeneousAggregateBaseType(const Type *Ty) const {
  // Homogeneous aggregates for ELFv2 must have base types of float, double,
  // long double, or 128-bit vectors.
  if (const auto *FT = dyn_cast<FloatType>(Ty)) {
    const fltSemantics *Sem = FT->getSemantics();
    if (Sem == &APFloat::IEEEsingle() || Sem == &APFloat::IEEEdouble() ||
        Sem == &APFloat::PPCDoubleDouble() || Sem == &APFloat::IEEEquad())
      return !Opts.SoftFloat;
    return false;
  }
  if (const auto *VT = dyn_cast<VectorType>(Ty))
    return VT->getABISizeInBits() == 128;
  return false;
}

bool PPC64SVR4TargetInfo::isHomogeneousAggregateSmallEnough(
    const Type *Base, uint64_t Members) const {
  // Vector and fp128 types require one register, other floating point types
  // require one or two registers depending on their size.
  uint64_t NumRegs = isIEEEQuad(Base) || Base->isVector()
                         ? 1
                         : (Base->getSizeInBits().getFixedValue() + 63) / 64;

  // Homogeneous Aggregates may occupy at most 8 registers.
  return Members * NumRegs <= 8;
}

ArgInfo PPC64SVR4TargetInfo::classifyArgumentType(const Type *Ty) const {
  Ty = useFirstFieldIfTransparentUnion(Ty);

  if (Ty->isComplex())
    return ArgInfo::getDirect();

  // Non-Altivec vector types are passed in GPRs (smaller than 16 bytes) or via
  // reference (larger than 16 bytes).
  if (const auto *VT = dyn_cast<VectorType>(Ty)) {
    uint64_t Size = VT->getABISizeInBits();
    if (Size > 128)
      return getNaturalAlignIndirect(Ty, getAllocaAddrSpace(),
                                     /*ByVal=*/false);
    if (Size < 128)
      return ArgInfo::getDirect(getIntegerTy(Size));
  }

  if (const auto *IT = dyn_cast<IntegerType>(Ty))
    if (IT->isBitInt() && IT->getSizeInBits().getFixedValue() > 128)
      return getNaturalAlignIndirect(Ty, getAllocaAddrSpace(),
                                     /*ByVal=*/true);

  if (isAggregateTypeForABI(Ty)) {
    if (auto RAA = getRecordArgABI(Ty))
      return getNaturalAlignIndirect(Ty, getAllocaAddrSpace(),
                                     /*ByVal=*/RAA == RAA_DirectInMemory);

    llvm::Align ABIAlign = getParamTypeAlignment(Ty);
    llvm::Align TyAlign = Ty->getAlignment();

    // Homogeneous aggregates are passed as array types.
    const Type *Base = nullptr;
    uint64_t Members = 0;
    if (isHomogeneousAggregate(Ty, Base, Members)) {
      uint64_t BaseBits = Base->getTypeAllocSize().getFixedValue() * 8;
      return ArgInfo::getDirect(
          TB.getArrayType(Base, Members, Members * BaseBits));
    }

    // If an aggregate may end up fully in registers, we do not use the ByVal
    // method, but pass the aggregate as array. This is usually beneficial
    // since we avoid forcing the back-end to store the argument to memory.
    uint64_t Bits = Ty->getFixedSizeInBitsOrZero();
    if (Bits > 0 && Bits <= 8 * GPRBits) {
      // Types up to 8 bytes are passed as integer type (which will be properly
      // aligned in the argument save area doubleword).
      if (Bits <= GPRBits)
        return ArgInfo::getDirect(getIntegerTy(alignTo(Bits, 8)));

      // Larger types are passed as arrays, with the base type selected
      // according to the required alignment in the save area.
      uint64_t RegBits = ABIAlign.value() * 8;
      uint64_t NumRegs = alignTo(Bits, RegBits) / RegBits;
      const Type *RegTy = getIntegerTy(RegBits);
      return ArgInfo::getDirect(
          TB.getArrayType(RegTy, NumRegs, NumRegs * RegBits));
    }

    // All other aggregates are passed ByVal.
    return ArgInfo::getIndirect(ABIAlign, /*ByVal=*/true, getAllocaAddrSpace(),
                                /*Realign=*/TyAlign > ABIAlign);
  }

  if (isPromotableTypeForABI(Ty))
    return ArgInfo::getExtend(cast<IntegerType>(Ty));
  return ArgInfo::getDirect();
}

ArgInfo PPC64SVR4TargetInfo::classifyReturnType(const Type *RetTy) const {
  if (RetTy->isVoid())
    return ArgInfo::getIgnore();

  if (RetTy->isComplex())
    return ArgInfo::getDirect();

  // Non-Altivec vector types are returned in GPRs (smaller than 16 bytes) or
  // via reference (larger than 16 bytes).
  if (const auto *VT = dyn_cast<VectorType>(RetTy)) {
    uint64_t Size = VT->getABISizeInBits();
    if (Size > 128)
      return getNaturalAlignIndirect(RetTy, getAllocaAddrSpace());
    if (Size < 128)
      return ArgInfo::getDirect(getIntegerTy(Size));
  }

  if (const auto *IT = dyn_cast<IntegerType>(RetTy))
    if (IT->isBitInt() && IT->getSizeInBits().getFixedValue() > 128)
      return getNaturalAlignIndirect(RetTy, getAllocaAddrSpace(),
                                     /*ByVal=*/false);

  if (isAggregateTypeForABI(RetTy)) {
    // Homogeneous aggregates are returned as array types.
    const Type *Base = nullptr;
    uint64_t Members = 0;
    if (isHomogeneousAggregate(RetTy, Base, Members)) {
      uint64_t BaseBits = Base->getTypeAllocSize().getFixedValue() * 8;
      return ArgInfo::getDirect(
          TB.getArrayType(Base, Members, Members * BaseBits));
    }

    // Small aggregates are returned in up to two registers.
    uint64_t Bits = RetTy->getFixedSizeInBitsOrZero();
    if (Bits <= 2 * GPRBits) {
      if (Bits == 0)
        return ArgInfo::getIgnore();

      if (Bits > GPRBits) {
        const Type *GPR = getIntegerTy(GPRBits);
        FieldInfo Fields[] = {FieldInfo(GPR, 0), FieldInfo(GPR, GPRBits)};
        return ArgInfo::getDirect(TB.getRecordType(
            Fields, TypeSize::getFixed(2 * GPRBits), llvm::Align(8),
            /*UnadjustedAlign=*/llvm::Align(8)));
      }
      return ArgInfo::getDirect(getIntegerTy(alignTo(Bits, 8)));
    }

    // All other aggregates are returned indirectly.
    return getNaturalAlignIndirect(RetTy, getAllocaAddrSpace());
  }

  if (isPromotableTypeForABI(RetTy))
    return ArgInfo::getExtend(cast<IntegerType>(RetTy));
  return ArgInfo::getDirect();
}

} // namespace abi
} // namespace llvm
