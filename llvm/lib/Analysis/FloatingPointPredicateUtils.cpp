//===- FloatingPointPredicateUtils.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Analysis/FloatingPointPredicateUtils.h"
#include "llvm/IR/PatternMatch.h"
#include <optional>

namespace llvm {

using namespace PatternMatch;

template <>
DenormalMode FloatingPointPredicateUtils::queryDenormalMode(const Function &F,
                                                            Value *Val) {
  Type *Ty = Val->getType()->getScalarType();
  return F.getDenormalMode(Ty->getFltSemantics());
}

template <>
bool FloatingPointPredicateUtils::lookThroughFAbs(const Function &F, Value *LHS,
                                                  Value *&Src) {
  return match(LHS, m_FAbs(m_Value(Src)));
}

template <>
std::optional<APFloat>
FloatingPointPredicateUtils::matchConstantFloat(const Function &F, Value *Val) {
  const APFloat *ConstVal;

  if (!match(Val, m_APFloatAllowPoison(ConstVal)))
    return std::nullopt;

  return *ConstVal;
}

FCmpInst::Predicate fpClassTestToFCmpZero(FPClassTest Mask, DenormalMode Mode) {
  if (Mode.Input != DenormalMode::IEEE && !Mode.inputsAreZero())
    return FCmpInst::BAD_FCMP_PREDICATE;

  // When inputs are flushed, subnormals of either sign compare equal to zero.
  FPClassTest Zero = Mode.inputsAreZero() ? fcZero | fcSubnormal : fcZero;

  // A predicate is the union of the relations it accepts. Each relation must be
  // tested as a whole.
  const std::pair<FPClassTest, FCmpInst::Predicate> Relations[] = {
      {Zero, FCmpInst::FCMP_OEQ},
      {fcPositive & ~Zero, FCmpInst::FCMP_OGT},
      {fcNegative & ~Zero, FCmpInst::FCMP_OLT},
      {fcNan, FCmpInst::FCMP_UNO}};
  unsigned Pred = FCmpInst::FCMP_FALSE;
  for (auto [Class, Relation] : Relations) {
    if ((Mask & Class) == Class)
      Pred |= Relation;
    else if (Mask & Class)
      return FCmpInst::BAD_FCMP_PREDICATE;
  }
  return static_cast<FCmpInst::Predicate>(Pred);
}

} // namespace llvm
