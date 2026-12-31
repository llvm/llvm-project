//===- AMDGPU.cpp - AMDGPU ABI Implementation ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ABI/DefaultTargetInfo.h"
#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/TargetInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/TypeSize.h"
#include <algorithm>
#include <cassert>
#include <cstdint>

namespace llvm {
namespace abi {

class AMDGPUTargetInfo final : public DefaultTargetInfo {
private:
  static const unsigned MaxNumRegsForArgsRet = 16;

  ABICompatInfo CompatInfo;

  AMDGPUABIOptions Opts;

  ArgInfo classifyReturnType(const Type *RetTy) const;
  ArgInfo classifyKernelArgumentType(const Type *Ty) const;
  ArgInfo classifyArgumentType(const Type *Ty, bool Variadic,
                               unsigned &NumRegsLeft) const;

  /// Estimate number of registers the type will use when passed in registers.
  uint64_t getNumRegsForType(const Type *Ty) const;

public:
  AMDGPUTargetInfo(TypeBuilder &TypeBuilder, const ABICompatInfo &Compat,
                   const AMDGPUABIOptions &Opts)
      : DefaultTargetInfo(TypeBuilder), CompatInfo(Compat), Opts(Opts) {}

  const ABICompatInfo &getABICompatInfo() const override { return CompatInfo; }

  /// Indirect arguments live in the private (alloca) address space on AMDGPU.
  unsigned getAllocaAddrSpace() const override { return Opts.PrivateAddrSpace; }

  unsigned getSRetAddrSpace() const override { return Opts.GenericAddrSpace; }

  void computeInfo(FunctionInfo &FI) const override;
};

uint64_t AMDGPUTargetInfo::getNumRegsForType(const Type *Ty) const {
  uint64_t NumRegs = 0;

  if (const auto *VT = dyn_cast<VectorType>(Ty)) {
    // Compute from the number of elements. The reported size is based on the
    // in-memory size, which includes the padding 4th element for 3-vectors.
    const Type *EltTy = VT->getElementType();
    uint64_t EltSize = EltTy->getSizeInBits().getFixedValue();
    unsigned NumElts = VT->getNumElements().getFixedValue();

    // 16-bit element vectors should be passed as packed.
    if (EltSize == 16)
      return (NumElts + 1) / 2;

    uint64_t EltNumRegs = (EltSize + 31) / 32;
    return EltNumRegs * NumElts;
  }

  if (const auto *RT = dyn_cast<RecordType>(Ty)) {
    for (const FieldInfo &Base : RT->getBaseClasses())
      if (!Base.FieldType->isEmptyRecord())
        NumRegs += getNumRegsForType(Base.FieldType);
    for (const FieldInfo &Field : RT->getFields())
      NumRegs += getNumRegsForType(Field.FieldType);
    return NumRegs;
  }

  return (Ty->getSizeInBits().getFixedValue() + 31) / 32;
}

ArgInfo AMDGPUTargetInfo::classifyReturnType(const Type *RetTy) const {
  if (RetTy->isVoid())
    return ArgInfo::getIgnore();

  if (isAggregateTypeForABI(RetTy)) {
    // Records with non-trivial destructors/copy-constructors should not be
    // returned by value.
    if (getRecordArgABI(RetTy) == RAA_Default) {
      const auto *RT = dyn_cast<RecordType>(RetTy);

      // Ignore empty structs/unions.
      if (RT && RT->isEmpty())
        return ArgInfo::getIgnore();

      // Lower single-element structs to just return a regular value.
      if (const Type *SeltTy = isSingleElementStruct(RetTy))
        return ArgInfo::getDirect(SeltTy);

      if (RT && RT->hasFlexibleArrayMember())
        return DefaultTargetInfo::classifyReturnType(RetTy);

      // Pack aggregates <= 4 bytes into single VGPR or pair.
      uint64_t Size = RetTy->getSizeInBits().getFixedValue();
      if (Size <= 16)
        return ArgInfo::getDirect(TB.getIntegerType(16, Align(2), false));

      if (Size <= 32)
        return ArgInfo::getDirect(TB.getIntegerType(32, Align(4), false));

      if (Size <= 64) {
        const Type *I32Ty = TB.getIntegerType(32, Align(4), false);
        return ArgInfo::getDirect(TB.getArrayType(I32Ty, 2, /*SizeInBits=*/64));
      }

      if (getNumRegsForType(RetTy) <= MaxNumRegsForArgsRet)
        return ArgInfo::getDirect();
    }
  }

  // Otherwise just do the default thing.
  return DefaultTargetInfo::classifyReturnType(RetTy);
}

/// For kernels all parameters are really passed in a special buffer. It doesn't
/// make sense to pass anything byval, so everything must be direct.
ArgInfo AMDGPUTargetInfo::classifyKernelArgumentType(const Type *Ty) const {
  Ty = useFirstFieldIfTransparentUnion(Ty);

  if (const Type *SeltTy = isSingleElementStruct(Ty))
    Ty = SeltTy;

  // HIP passes a generic scalar pointer as a global pointer; a pointer is not
  // an aggregate, so this stays on the direct path.
  if (Opts.CoerceGenericPtrArgToGlobal) {
    // An atomic pointer lowers to a plain pointer in classic CodeGen.
    const Type *ValTy = Ty;
    if (const auto *AT = dyn_cast<AtomicType>(ValTy))
      ValTy = AT->getValueType();
    if (const auto *PtrTy = dyn_cast<PointerType>(ValTy);
        PtrTy && PtrTy->getAddrSpace() == Opts.GenericAddrSpace) {
      const Type *Coerced =
          TB.getPointerType(PtrTy->getSizeInBits().getFixedValue(),
                            PtrTy->getAlignment(), AMDGPUAS::GLOBAL_ADDRESS,
                            /*HasAddressSpaceQualifier=*/true);
      return ArgInfo::getDirect(Coerced, /*Offset=*/0, /*Align=*/std::nullopt,
                                /*CanBeFlattened=*/false);
    }
  }

  // FIXME: This doesn't apply the optimization of coercing pointers in structs
  // to global address space when using byref. This would require implementing a
  // new kind of coercion of the in-memory type when for indirect arguments.
  if (isAggregateTypeForABI(Ty))
    return ArgInfo::getIndirectAliased(Ty->getAlignment(),
                                       /*AddrSpace=*/Opts.ConstantAddrSpace);

  // CanBeFlattened=false keeps the struct intact.
  return ArgInfo::getDirect(Ty, /*Offset=*/0, /*Align=*/std::nullopt,
                            /*CanBeFlattened=*/false);
}

ArgInfo AMDGPUTargetInfo::classifyArgumentType(const Type *Ty, bool Variadic,
                                               unsigned &NumRegsLeft) const {
  assert(NumRegsLeft <= MaxNumRegsForArgsRet && "register estimate underflow");

  Ty = useFirstFieldIfTransparentUnion(Ty);

  // Variadic aggregates are kept intact rather than flattened into fields.
  if (Variadic)
    return ArgInfo::getDirect(/*T=*/nullptr, /*Offset=*/0,
                              /*Align=*/std::nullopt, /*CanBeFlattened=*/false);

  if (isAggregateTypeForABI(Ty)) {
    // Records with non-trivial destructors/copy-constructors should not be
    // passed by value.
    if (RecordArgABI RAA = getRecordArgABI(Ty); RAA != RAA_Default)
      return ArgInfo::getIndirect(Ty->getAlignment(),
                                  /*ByVal=*/RAA == RAA_DirectInMemory,
                                  /*AddrSpace=*/Opts.PrivateAddrSpace);

    // Ignore empty structs/unions.
    if (Ty->isEmptyRecord())
      return ArgInfo::getIgnore();

    // Lower single-element structs to just pass a regular value.
    if (const Type *SeltTy = isSingleElementStruct(Ty))
      return ArgInfo::getDirect(SeltTy);

    if (const auto *RT = dyn_cast<RecordType>(Ty);
        RT && RT->hasFlexibleArrayMember())
      return DefaultTargetInfo::classifyArgumentType(Ty);

    // Pack aggregates <= 8 bytes into single VGPR or pair.
    uint64_t Size = Ty->getSizeInBits().getFixedValue();
    if (Size <= 64) {
      unsigned NumRegs = (Size + 31) / 32;
      NumRegsLeft -= std::min(NumRegsLeft, NumRegs);

      if (Size <= 16)
        return ArgInfo::getDirect(TB.getIntegerType(16, Align(2), false));

      if (Size <= 32)
        return ArgInfo::getDirect(TB.getIntegerType(32, Align(4), false));

      const Type *I32Ty = TB.getIntegerType(32, Align(4), false);
      return ArgInfo::getDirect(TB.getArrayType(I32Ty, 2, /*SizeInBits=*/64));
    }

    if (NumRegsLeft > 0) {
      uint64_t NumRegs = getNumRegsForType(Ty);
      if (NumRegsLeft >= NumRegs) {
        NumRegsLeft -= NumRegs;
        return ArgInfo::getDirect();
      }
    }

    // Pass a struct argument by reference rather than by value.
    return ArgInfo::getIndirectAliased(Ty->getAlignment(),
                                       /*AddrSpace=*/Opts.PrivateAddrSpace);
  }

  // Otherwise just do the default thing.
  ArgInfo AI = DefaultTargetInfo::classifyArgumentType(Ty);
  if (!AI.isIndirect()) {
    uint64_t NumRegs = getNumRegsForType(Ty);
    NumRegsLeft -= std::min(NumRegs, uint64_t{NumRegsLeft});
  }

  return AI;
}

void AMDGPUTargetInfo::computeInfo(FunctionInfo &FI) const {
  CallingConv::ID CC = FI.getCallingConvention();

  // Non-trivial C++ records are returned indirectly
  // in the flat address space.
  if (!maybeCommonClassifyReturnType(FI))
    FI.getReturnInfo() = classifyReturnType(FI.getReturnType());

  unsigned ArgumentIndex = 0;
  const unsigned NumFixedArguments = FI.getNumRequiredArgs();

  unsigned NumRegsLeft = MaxNumRegsForArgsRet;
  for (ArgEntry &Arg : FI.arguments()) {
    if (CC == CallingConv::AMDGPU_KERNEL || CC == CallingConv::SPIR_KERNEL) {
      Arg.Info = classifyKernelArgumentType(Arg.ABIType);
    } else {
      bool FixedArgument = ArgumentIndex++ < NumFixedArguments;
      Arg.Info = classifyArgumentType(Arg.ABIType, !FixedArgument, NumRegsLeft);
    }
  }
}

std::unique_ptr<TargetInfo>
createAMDGPUTargetInfo(TypeBuilder &TB, const AMDGPUABIOptions &Opts) {
  return std::make_unique<AMDGPUTargetInfo>(TB, ABICompatInfo(), Opts);
}

} // namespace abi
} // namespace llvm
