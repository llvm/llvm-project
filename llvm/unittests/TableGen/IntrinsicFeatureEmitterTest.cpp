//===- IntrinsicFeatureEmitterTest.cpp - Generated table tests ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/GuardedIntrinsicInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsAArch64.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "llvm/TargetParser/Triple.h"
#include "gtest/gtest.h"
#include <iterator>

using namespace llvm;

// Supply the synthetic target and the IDs needed by the generated table.
namespace TestTarget {
enum { FeatureExample = 0, FeatureOther = 1 };
}

namespace llvm::Intrinsic {
constexpr ID test_one_guard = 100000;
constexpr ID test_typed = 100001;
constexpr ID test_two_guards = 100002;
constexpr ID test_type_specific_guards = 100003;
constexpr ID test_z_pointer_overloads = aarch64_sve_st2;
} // namespace llvm::Intrinsic

namespace llvm {
struct TestTargetSubtarget : TargetSubtargetInfo {
  bool Enabled;
  TestTargetSubtarget()
      : TargetSubtargetInfo(Triple(""), "", "", "", "", {}, {}, {}, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr),
        Enabled(false) {}
  const TargetRegisterInfo *getRegisterInfo() const override { return nullptr; }
  const FeatureBitset &getInlineIgnoreFeatures() const override {
    return EmptyFeatures;
  }
  const FeatureBitset &getInlineInverseFeatures() const override {
    return EmptyFeatures;
  }
  const FeatureBitset &getInlineMustMatchFeatures() const override {
    return EmptyFeatures;
  }

private:
  const FeatureBitset EmptyFeatures;
};
} // namespace llvm

#include "IntrinsicFeatureChecksGuards.inc"

namespace {

using TestIntrinsicInfo = TestTargetGuardedIntrinsicInfo;

static bool isVariantAvailable(const TestIntrinsicInfo &Info,
                               const IntrinsicFeatureVariant &Variant,
                               const TargetSubtargetInfo &STI) {
  bool HasAvailableGuard = false;
  for (unsigned I = 0; I < Variant.NumGuards; ++I) {
    const IntrinsicFeatureGuard &Guard = Info.getGuard(Variant, I);
    switch (Info.checkGuard(Guard, STI)) {
    case IntrinsicGuardCheckResult::Inactive:
      break;
    case IntrinsicGuardCheckResult::MissingFeatures:
      return false;
    case IntrinsicGuardCheckResult::Available:
      HasAvailableGuard = true;
      break;
    }
  }
  return HasAvailableGuard;
}

TEST(IntrinsicFeatureEmitterTest, SingleGuard) {
  TestTargetSubtarget ST;
  TestIntrinsicInfo Info;
  ArrayRef<IntrinsicFeatureVariant> Untyped =
      Info.getVariants(Intrinsic::test_one_guard);
  ASSERT_EQ(Untyped.size(), 1u);
  EXPECT_EQ(Untyped[0].NumTypeBytes, 0u);
  EXPECT_EQ(Untyped[0].NumGuards, 1u);
  const IntrinsicFeatureGuard &UntypedGuard = Info.getGuard(Untyped[0], 0);
  EXPECT_EQ(UntypedGuard.FirstClause, 0u);
  EXPECT_EQ(UntypedGuard.NumClauses, 1u);
  EXPECT_EQ(Info.getGuardExpression(UntypedGuard), "example");
  ArrayRef<FeatureBitset> Alternatives = Info.getAlternatives(UntypedGuard);
  ASSERT_EQ(Alternatives.size(), 1u);
  EXPECT_EQ(Alternatives[0], FeatureBitset{TestTarget::FeatureExample});

  ArrayRef<IntrinsicFeatureVariant> Typed =
      Info.getVariants(Intrinsic::test_typed);
  ASSERT_EQ(Typed.size(), 1u);
  EXPECT_EQ(Typed[0].NumTypeBytes, 0u);
  EXPECT_EQ(Typed[0].NumGuards, 1u);
  EXPECT_EQ(&Info.getGuard(Typed[0], 0), &UntypedGuard);

  EXPECT_TRUE(Info.getVariants(static_cast<Intrinsic::ID>(0)).empty());
}

TEST(IntrinsicFeatureEmitterTest, MultipleGuards) {
  TestTargetSubtarget ST;
  ST.setFeatureBits({TestTarget::FeatureOther});
  TestIntrinsicInfo Info;
  ArrayRef<IntrinsicFeatureVariant> Variants =
      Info.getVariants(Intrinsic::test_two_guards);
  ASSERT_EQ(Variants.size(), 1u);
  EXPECT_EQ(Variants[0].NumTypeBytes, 0u);
  ASSERT_EQ(Variants[0].NumGuards, 2u);

  const IntrinsicFeatureGuard &First = Info.getGuard(Variants[0], 0);
  const IntrinsicFeatureGuard &Second = Info.getGuard(Variants[0], 1);
  EXPECT_EQ(Info.getGuardExpression(First), "example");
  EXPECT_EQ(Info.getGuardExpression(Second), "other");
  EXPECT_NE(&First, &Second);

  ArrayRef<FeatureBitset> FirstAlternatives = Info.getAlternatives(First);
  ASSERT_EQ(FirstAlternatives.size(), 1u);
  EXPECT_EQ(FirstAlternatives[0], FeatureBitset{TestTarget::FeatureExample});
  ArrayRef<FeatureBitset> SecondAlternatives = Info.getAlternatives(Second);
  ASSERT_EQ(SecondAlternatives.size(), 1u);
  EXPECT_EQ(SecondAlternatives[0], FeatureBitset{TestTarget::FeatureOther});
  EXPECT_EQ(Info.getImpliedFeatures(Second),
            FeatureBitset{TestTarget::FeatureOther});

  EXPECT_EQ(Info.checkGuard(First, ST),
            IntrinsicGuardCheckResult::MissingFeatures);
  EXPECT_EQ(Info.checkGuard(Second, ST), IntrinsicGuardCheckResult::Inactive);
  EXPECT_FALSE(isVariantAvailable(Info, Variants[0], ST));
  ST.setFeatureBits({TestTarget::FeatureExample});
  EXPECT_TRUE(isVariantAvailable(Info, Variants[0], ST));
  ST.setFeatureBits({});
  ST.Enabled = true;
  EXPECT_EQ(Info.checkGuard(Second, ST), IntrinsicGuardCheckResult::Available);
  ST.setFeatureBits({TestTarget::FeatureOther});
  EXPECT_EQ(Info.checkGuard(Second, ST), IntrinsicGuardCheckResult::Available);
  EXPECT_FALSE(isVariantAvailable(Info, Variants[0], ST));
  ST.setFeatureBits({TestTarget::FeatureExample, TestTarget::FeatureOther});
  EXPECT_TRUE(isVariantAvailable(Info, Variants[0], ST));
}

TEST(IntrinsicFeatureEmitterTest, TypeSpecificGuards) {
  TestTargetSubtarget ST;
  TestIntrinsicInfo Info;
  ArrayRef<IntrinsicFeatureVariant> Variants =
      Info.getVariants(Intrinsic::test_type_specific_guards);
  ASSERT_EQ(Variants.size(), 2u);
  EXPECT_EQ(Variants[0].NumTypeBytes, 1u);
  EXPECT_EQ(Variants[1].NumTypeBytes, 1u);
  EXPECT_NE(Variants[0].FirstTypeByte, Variants[1].FirstTypeByte);
  ASSERT_EQ(Variants[0].NumGuards, 2u);
  ASSERT_EQ(Variants[1].NumGuards, 2u);

  const IntrinsicFeatureGuard &I32First = Info.getGuard(Variants[0], 0);
  const IntrinsicFeatureGuard &I32Second = Info.getGuard(Variants[0], 1);
  const IntrinsicFeatureGuard &I64First = Info.getGuard(Variants[1], 0);
  const IntrinsicFeatureGuard &I64Second = Info.getGuard(Variants[1], 1);
  EXPECT_EQ(Info.getGuardExpression(I32First), "example");
  EXPECT_EQ(Info.getGuardExpression(I32Second), "other");
  EXPECT_EQ(&I32First, &I64Second);
  EXPECT_NE(&I32Second, &I64First);
  EXPECT_EQ(I32First.Index, I32Second.Index);
  EXPECT_NE(I32Second.Index, I64First.Index);

  ArrayRef<FeatureBitset> I32Alternatives = Info.getAlternatives(I32First);
  ArrayRef<FeatureBitset> I64Alternatives = Info.getAlternatives(I64First);
  ASSERT_EQ(I32Alternatives.size(), 1u);
  ASSERT_EQ(I64Alternatives.size(), 1u);
  EXPECT_EQ(I32Alternatives[0], FeatureBitset{TestTarget::FeatureExample});
  EXPECT_EQ(I64Alternatives[0], FeatureBitset{TestTarget::FeatureOther});
}

// Exercise signature matching and the complete intrinsic check with real IR.
// This fixture supplies variants for target-independent intrinsics.
class SignatureTestInfo final : public GuardedIntrinsicInfo {
  static constexpr FeatureBitset Clauses[] = {{TestTarget::FeatureExample}};
  static constexpr FeatureBitset ImpliedFeatures[] = {{}};
  static constexpr unsigned char Types[] = {4, 5}; // IIT_I32, IIT_I64
  static constexpr unsigned GuardIndices[] = {0};
  static constexpr IntrinsicFeatureGuard Guards[] = {{0, 1, 1, 0, 9}};
  static constexpr StringTable GuardStrings = "\0example\0conditional\0";
  static constexpr IntrinsicFeatureVariant Variants[] = {
      {0, 1, 0, 1}, {1, 1, 0, 1}, {0, 0, 0, 1}};
  static constexpr GuardedIntrinsicEntry Entries[] = {
      {Intrinsic::ctpop, 0, 2}, {Intrinsic::bitreverse, 2, 1}};

public:
  SignatureTestInfo()
      : GuardedIntrinsicInfo(Clauses, ImpliedFeatures, Types, GuardIndices,
                             Guards, Variants, Entries, GuardStrings) {}

private:
  bool checkGuardPredicate(const IntrinsicFeatureGuard &,
                           const TargetSubtargetInfo &) const override {
    return true;
  }
};

TEST(IntrinsicFeatureEmitterTest, CheckIntrinsicSignature) {
  LLVMContext Context;
  Module M("guarded-signatures", Context);
  TestTargetSubtarget ST;
  SignatureTestInfo Info;
  Function *Caller =
      Function::Create(FunctionType::get(Type::getVoidTy(Context), false),
                       Function::ExternalLinkage, "caller", M);
  IRBuilder<> Builder(BasicBlock::Create(Context, "entry", Caller));
  auto MakeCall = [&](Type *Ty,
                      Intrinsic::ID ID = Intrinsic::ctpop) -> IntrinsicInst & {
    Function *Callee = Intrinsic::getOrInsertDeclaration(&M, ID, {Ty});
    return *cast<IntrinsicInst>(
        Builder.CreateCall(Callee, {ConstantInt::get(Ty, 1)}));
  };

  IntrinsicInst &I32 = MakeCall(Type::getInt32Ty(Context));
  auto Result = Info.checkIntrinsic(I32, ST);
  EXPECT_TRUE(Result.HasGuards);
  EXPECT_TRUE(Result.FoundSignature);
  EXPECT_FALSE(Result.Valid);
  ASSERT_NE(Result.Failed, nullptr);
  EXPECT_EQ(Info.getGuardExpression(*Result.Failed), "example");
  EXPECT_EQ(Info.getGuardName(*Result.Failed), "conditional");

  ST.setFeatureBits({TestTarget::FeatureExample});
  Result = Info.checkIntrinsic(I32, ST);
  EXPECT_TRUE(Result.FoundSignature);
  EXPECT_TRUE(Result.Valid);

  IntrinsicInst &I64 = MakeCall(Type::getInt64Ty(Context));
  EXPECT_TRUE(Info.checkIntrinsic(I64, ST).Valid);

  IntrinsicInst &I16 = MakeCall(Type::getInt16Ty(Context));
  Result = Info.checkIntrinsic(I16, ST);
  EXPECT_TRUE(Result.HasGuards);
  EXPECT_FALSE(Result.FoundSignature);
  EXPECT_FALSE(Result.Valid);

  IntrinsicInst &Untyped = MakeCall(I16.getType(), Intrinsic::bitreverse);
  EXPECT_TRUE(Info.checkIntrinsic(Untyped, ST).Valid);
}

TEST(IntrinsicFeatureEmitterTest, PointerOverloadTypes) {
  LLVMContext Context;
  Module M("guarded-pointers", Context);
  TestTargetSubtarget ST;
  ST.setFeatureBits({TestTarget::FeatureExample});
  TestIntrinsicInfo Info;
  Function *Caller =
      Function::Create(FunctionType::get(Type::getVoidTy(Context), false),
                       Function::ExternalLinkage, "caller", M);
  IRBuilder<> Builder(BasicBlock::Create(Context, "entry", Caller));

  // The generated test record uses st2's data vector and scalar base pointer
  // overloads. Its guard specifies address space 3 for both pointer types.
  constexpr Intrinsic::ID ID = Intrinsic::aarch64_sve_st2;
  Type *Ptr0 = PointerType::getUnqual(Context);
  Type *Ptr3 = PointerType::get(Context, 3);
  Type *Vec3 = ScalableVectorType::get(Ptr3, 2);
  ArrayRef<IntrinsicFeatureVariant> Variants = Info.getVariants(ID);
  ASSERT_EQ(Variants.size(), 1u);
  auto Check = [&](Type *Data, Type *Base) {
    Function *Callee = Intrinsic::getOrInsertDeclaration(&M, ID, {Data, Base});
    SmallVector<Value *> Args;
    for (Type *Ty : Callee->getFunctionType()->params())
      Args.push_back(PoisonValue::get(Ty));
    return Info.checkIntrinsic(
        *cast<IntrinsicInst>(Builder.CreateCall(Callee, Args)), ST);
  };
  EXPECT_TRUE(Check(Vec3, Ptr3).Valid);

  // Change the scalar and vector pointer address spaces independently.
  EXPECT_FALSE(Check(Vec3, Ptr0).FoundSignature);
  EXPECT_FALSE(Check(ScalableVectorType::get(Ptr0, 2), Ptr3).FoundSignature);

  // An integer vector with the same shape is a distinct overload.
  EXPECT_FALSE(
      Check(ScalableVectorType::get(Type::getInt64Ty(Context), 2), Ptr3)
          .FoundSignature);
}

} // namespace
