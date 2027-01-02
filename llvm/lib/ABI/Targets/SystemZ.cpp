//===- SystemZ.cpp - SystemZ ABI Implementation ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This target currently implements only SystemZ integer extension
// classification. Integer arguments and returns narrower than 64 bits are
// extended; other types pass through unchanged.
//
//===----------------------------------------------------------------------===//

#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/TargetInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/Support/Casting.h"

namespace llvm::abi {

class SystemZTargetInfo final : public TargetInfo {
private:
  ABICompatInfo CompatInfo;

  ArgInfo classifyType(const Type *Ty) const {
    if (Ty->isVoid())
      return ArgInfo::getIgnore();

    if (const auto *IntTy = dyn_cast<IntegerType>(Ty)) {
      if (isPromotableInteger(IntTy))
        return ArgInfo::getExtend(IntTy);
    }

    // Non-integer classification is not implemented yet. Pass the type
    // through unchanged rather than applying another target's rules.
    return ArgInfo::getDirect();
  }

protected:
  bool isPromotableInteger(const IntegerType *IT) const override {
    // The SystemZ C ABI extends all integer types narrower than 64 bits,
    // including i32 and narrow _BitInt types.
    return IT->getSizeInBits().getFixedValue() < 64;
  }

public:
  explicit SystemZTargetInfo(TypeBuilder &Builder) : TargetInfo(Builder) {}

  const ABICompatInfo &getABICompatInfo() const override { return CompatInfo; }

  void computeInfo(FunctionInfo &FI) const override {
    FI.getReturnInfo() = classifyType(FI.getReturnType());
    for (auto &I : FI.arguments())
      I.Info = classifyType(I.ABIType);
  }
};

std::unique_ptr<TargetInfo> createSystemZTargetInfo(TypeBuilder &TB) {
  return std::make_unique<SystemZTargetInfo>(TB);
}

} // namespace llvm::abi
