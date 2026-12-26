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
constexpr ID test_two_guards = bswap;
constexpr ID test_type_specific_guards = 100003;
constexpr ID test_z_pointer_overloads = aarch64_sve_st2;
constexpr ID test_signature_ctpop = ctpop;
constexpr ID test_signature_bitreverse = bitreverse;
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

TEST(IntrinsicFeatureEmitterTest, SingleGuard) {
  TestTargetSubtarget ST;
  TestIntrinsicInfo Info;
  ArrayRef<GuardedIntrinsicVariant> Untyped =
      Info.getVariants(Intrinsic::test_one_guard);
  ASSERT_EQ(Untyped.size(), 1u);
  EXPECT_EQ(Untyped[0].NumTypeBytes, 0u);
  EXPECT_EQ(Untyped[0].NumGuards, 1u);
  const IntrinsicFeatureGuard &UntypedGuard = Info.getGuard(Untyped[0], 0);
  EXPECT_EQ(UntypedGuard.NumClauses, 1u);
  EXPECT_EQ(Info.getGuardExpression(UntypedGuard), "example");
  ArrayRef<FeatureBitset> Alternatives = Info.getAlternatives(UntypedGuard);
  ASSERT_EQ(Alternatives.size(), 1u);
  EXPECT_EQ(Alternatives[0], FeatureBitset{TestTarget::FeatureExample});

  ArrayRef<GuardedIntrinsicVariant> Typed =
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
  LLVMContext Context;
  Module M("multiple-guards", Context);
  Function *Callee = Intrinsic::getOrInsertDeclaration(
      &M, Intrinsic::bswap, {Type::getInt32Ty(Context)});
  Function *Caller =
      Function::Create(FunctionType::get(Type::getVoidTy(Context), false),
                       Function::ExternalLinkage, "caller", M);
  IRBuilder<> Builder(BasicBlock::Create(Context, "entry", Caller));
  auto &Call = *cast<IntrinsicInst>(Builder.CreateCall(
      Callee, {ConstantInt::get(Type::getInt32Ty(Context), 1)}));
  ArrayRef<GuardedIntrinsicVariant> Variants =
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
  EXPECT_FALSE(Info.verifyIntrinsicInst(Call, ST).Valid);
  ST.setFeatureBits({TestTarget::FeatureExample});
  EXPECT_TRUE(Info.verifyIntrinsicInst(Call, ST).Valid);
  ST.setFeatureBits({});
  ST.Enabled = true;
  EXPECT_EQ(Info.checkGuard(Second, ST), IntrinsicGuardCheckResult::Available);
  ST.setFeatureBits({TestTarget::FeatureOther});
  EXPECT_EQ(Info.checkGuard(Second, ST), IntrinsicGuardCheckResult::Available);
  EXPECT_FALSE(Info.verifyIntrinsicInst(Call, ST).Valid);
  ST.setFeatureBits({TestTarget::FeatureExample, TestTarget::FeatureOther});
  EXPECT_TRUE(Info.verifyIntrinsicInst(Call, ST).Valid);
}

TEST(IntrinsicFeatureEmitterTest, TypeSpecificGuards) {
  TestTargetSubtarget ST;
  TestIntrinsicInfo Info;
  ArrayRef<GuardedIntrinsicVariant> Variants =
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
  EXPECT_EQ(I32First.PredicateIndex, I32Second.PredicateIndex);
  EXPECT_NE(I32Second.PredicateIndex, I64First.PredicateIndex);

  ArrayRef<FeatureBitset> I32Alternatives = Info.getAlternatives(I32First);
  ArrayRef<FeatureBitset> I64Alternatives = Info.getAlternatives(I64First);
  ASSERT_EQ(I32Alternatives.size(), 1u);
  ASSERT_EQ(I64Alternatives.size(), 1u);
  EXPECT_EQ(I32Alternatives[0], FeatureBitset{TestTarget::FeatureExample});
  EXPECT_EQ(I64Alternatives[0], FeatureBitset{TestTarget::FeatureOther});
}

TEST(IntrinsicFeatureEmitterTest, CheckIntrinsicSignature) {
  LLVMContext Context;
  Module M("guarded-signatures", Context);
  TestTargetSubtarget ST;
  TestIntrinsicInfo Info;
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
  auto Result = Info.verifyIntrinsicInst(I32, ST);
  EXPECT_TRUE(Result.HasGuards);
  EXPECT_TRUE(Result.FoundSignature);
  EXPECT_FALSE(Result.Valid);
  ASSERT_NE(Result.Failed, nullptr);
  EXPECT_EQ(Info.getGuardExpression(*Result.Failed), "example");
  EXPECT_EQ(Info.getGuardName(*Result.Failed), "conditional");

  ST.setFeatureBits({TestTarget::FeatureExample});
  Result = Info.verifyIntrinsicInst(I32, ST);
  EXPECT_TRUE(Result.FoundSignature);
  EXPECT_TRUE(Result.Valid);

  IntrinsicInst &I64 = MakeCall(Type::getInt64Ty(Context));
  EXPECT_TRUE(Info.verifyIntrinsicInst(I64, ST).Valid);

  IntrinsicInst &I16 = MakeCall(Type::getInt16Ty(Context));
  Result = Info.verifyIntrinsicInst(I16, ST);
  EXPECT_TRUE(Result.HasGuards);
  EXPECT_FALSE(Result.FoundSignature);
  EXPECT_FALSE(Result.Valid);

  IntrinsicInst &Untyped = MakeCall(I16.getType(), Intrinsic::bitreverse);
  EXPECT_TRUE(Info.verifyIntrinsicInst(Untyped, ST).Valid);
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

  // test_z_pointer_overloads aliases aarch64_sve_st2's ID so this synthetic
  // guard table entry can be checked against a real intrinsic call. The guard
  // requires address space 3 for both pointer overloads.
  constexpr Intrinsic::ID ID = Intrinsic::aarch64_sve_st2;
  Type *Ptr0 = PointerType::getUnqual(Context);
  Type *Ptr3 = PointerType::get(Context, 3);
  Type *Vec3 = ScalableVectorType::get(Ptr3, 2);
  ArrayRef<GuardedIntrinsicVariant> Variants = Info.getVariants(ID);
  ASSERT_EQ(Variants.size(), 1u);
  auto Check = [&](Type *Data, Type *Base) {
    Function *Callee = Intrinsic::getOrInsertDeclaration(&M, ID, {Data, Base});
    SmallVector<Value *> Args;
    for (Type *Ty : Callee->getFunctionType()->params())
      Args.push_back(PoisonValue::get(Ty));
    return Info.verifyIntrinsicInst(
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
