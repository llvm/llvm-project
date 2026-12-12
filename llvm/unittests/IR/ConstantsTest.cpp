//===- llvm/unittest/IR/ConstantsTest.cpp - Constants unit tests ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/IR/Constants.h"
#include "llvm-c/Core.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/ConstantFPRange.h"
#include "llvm/IR/ConstantFold.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

// Check that use count checks treat ConstantData like they have no uses.
TEST(ConstantsTest, UseCounts) {
  LLVMContext Context;
  Type *Int32Ty = Type::getInt32Ty(Context);
  Constant *Zero = ConstantInt::get(Int32Ty, 0);

  EXPECT_TRUE(Zero->use_empty());
  EXPECT_EQ(Zero->getNumUses(), 0u);
  EXPECT_TRUE(Zero->hasNUses(0));
  EXPECT_FALSE(Zero->hasOneUse());
  EXPECT_FALSE(Zero->hasOneUser());
  EXPECT_FALSE(Zero->hasNUses(1));
  EXPECT_FALSE(Zero->hasNUsesOrMore(1));
  EXPECT_FALSE(Zero->hasNUses(2));
  EXPECT_FALSE(Zero->hasNUsesOrMore(2));

  std::unique_ptr<Module> M(new Module("MyModule", Context));

  // Introduce some uses
  new GlobalVariable(*M, Int32Ty, /*isConstant=*/false,
                     GlobalValue::ExternalLinkage, /*Initializer=*/Zero,
                     "gv_user0");
  new GlobalVariable(*M, Int32Ty, /*isConstant=*/false,
                     GlobalValue::ExternalLinkage, /*Initializer=*/Zero,
                     "gv_user1");

  // Still looks like use_empty with uses.
  EXPECT_TRUE(Zero->use_empty());
  EXPECT_EQ(Zero->getNumUses(), 0u);
  EXPECT_TRUE(Zero->hasNUses(0));
  EXPECT_FALSE(Zero->hasOneUse());
  EXPECT_FALSE(Zero->hasOneUser());
  EXPECT_FALSE(Zero->hasNUses(1));
  EXPECT_FALSE(Zero->hasNUsesOrMore(1));
  EXPECT_FALSE(Zero->hasNUses(2));
  EXPECT_FALSE(Zero->hasNUsesOrMore(2));
}

TEST(ConstantsTest, Integer_i1) {
  LLVMContext Context;
  IntegerType *Int1 = IntegerType::get(Context, 1);
  Constant *One = ConstantInt::get(Int1, 1);
  Constant *Zero = ConstantInt::get(Int1, 0);
  Constant *NegOne = ConstantInt::get(Int1, static_cast<uint64_t>(-1), true);
  EXPECT_EQ(NegOne, ConstantInt::getSigned(Int1, -1));
  Constant *Poison = PoisonValue::get(Int1);

  // Input:  @b = constant i1 add(i1 1 , i1 1)
  // Output: @b = constant i1 false
  EXPECT_EQ(Zero, ConstantExpr::getAdd(One, One));

  // @c = constant i1 add(i1 -1, i1 1)
  // @c = constant i1 false
  EXPECT_EQ(Zero, ConstantExpr::getAdd(NegOne, One));

  // @d = constant i1 add(i1 -1, i1 -1)
  // @d = constant i1 false
  EXPECT_EQ(Zero, ConstantExpr::getAdd(NegOne, NegOne));

  // @e = constant i1 sub(i1 -1, i1 1)
  // @e = constant i1 false
  EXPECT_EQ(Zero, ConstantExpr::getSub(NegOne, One));

  // @f = constant i1 sub(i1 1 , i1 -1)
  // @f = constant i1 false
  EXPECT_EQ(Zero, ConstantExpr::getSub(One, NegOne));

  // @g = constant i1 sub(i1 1 , i1 1)
  // @g = constant i1 false
  EXPECT_EQ(Zero, ConstantExpr::getSub(One, One));

  // @h = constant i1 shl(i1 1 , i1 1)  ; poison
  // @h = constant i1 poison
  EXPECT_EQ(Poison, ConstantFoldBinaryInstruction(Instruction::Shl, One, One));

  // @i = constant i1 shl(i1 1 , i1 0)
  // @i = constant i1 true
  EXPECT_EQ(One, ConstantFoldBinaryInstruction(Instruction::Shl, One, Zero));

  // @n = constant i1 mul(i1 -1, i1 1)
  // @n = constant i1 true
  EXPECT_EQ(One, ConstantFoldBinaryInstruction(Instruction::Mul, NegOne, One));

  // @o = constant i1 sdiv(i1 -1, i1 1) ; overflow
  // @o = constant i1 true
  EXPECT_EQ(One, ConstantFoldBinaryInstruction(Instruction::SDiv, NegOne, One));

  // @p = constant i1 sdiv(i1 1 , i1 -1); overflow
  // @p = constant i1 true
  EXPECT_EQ(One, ConstantFoldBinaryInstruction(Instruction::SDiv, One, NegOne));

  // @q = constant i1 udiv(i1 -1, i1 1)
  // @q = constant i1 true
  EXPECT_EQ(One, ConstantFoldBinaryInstruction(Instruction::UDiv, NegOne, One));

  // @r = constant i1 udiv(i1 1, i1 -1)
  // @r = constant i1 true
  EXPECT_EQ(One, ConstantFoldBinaryInstruction(Instruction::UDiv, One, NegOne));

  // @s = constant i1 srem(i1 -1, i1 1) ; overflow
  // @s = constant i1 false
  EXPECT_EQ(Zero,
            ConstantFoldBinaryInstruction(Instruction::SRem, NegOne, One));

  // @u = constant i1 srem(i1  1, i1 -1) ; overflow
  // @u = constant i1 false
  EXPECT_EQ(Zero,
            ConstantFoldBinaryInstruction(Instruction::SRem, One, NegOne));
}

TEST(ConstantsTest, IntSigns) {
  LLVMContext Context;
  IntegerType *Int8Ty = Type::getInt8Ty(Context);
  EXPECT_EQ(100, ConstantInt::get(Int8Ty, 100, false)->getSExtValue());
  EXPECT_EQ(100, ConstantInt::get(Int8Ty, 100, true)->getSExtValue());
  EXPECT_EQ(100, ConstantInt::getSigned(Int8Ty, 100)->getSExtValue());
  EXPECT_EQ(-50, ConstantInt::get(Int8Ty, 206)->getSExtValue());
  EXPECT_EQ(-50, ConstantInt::getSigned(Int8Ty, -50)->getSExtValue());
  EXPECT_EQ(206U, ConstantInt::getSigned(Int8Ty, -50)->getZExtValue());

  // Overflow is handled by truncation.
  EXPECT_EQ(0x3b, ConstantInt::get(Int8Ty, 0x13b, /*IsSigned=*/false,
                                   /*ImplicitTrunc=*/true)
                      ->getSExtValue());
}

TEST(ConstantsTest, PointerCast) {
  LLVMContext C;
  Type *PtrTy = PointerType::get(C, 0);
  Type *Int64Ty = Type::getInt64Ty(C);
  VectorType *PtrVecTy = FixedVectorType::get(PtrTy, 4);
  VectorType *Int64VecTy = FixedVectorType::get(Int64Ty, 4);
  VectorType *PtrScalableVecTy = ScalableVectorType::get(PtrTy, 4);
  VectorType *Int64ScalableVecTy = ScalableVectorType::get(Int64Ty, 4);

  // ptrtoint ptr to i64
  EXPECT_EQ(
      Constant::getNullValue(Int64Ty),
      ConstantExpr::getPointerCast(Constant::getNullValue(PtrTy), Int64Ty));

  // bitcast ptr to ptr
  EXPECT_EQ(Constant::getNullValue(PtrTy),
            ConstantExpr::getPointerCast(Constant::getNullValue(PtrTy), PtrTy));

  // ptrtoint <4 x ptr> to <4 x i64>
  EXPECT_EQ(Constant::getNullValue(Int64VecTy),
            ConstantExpr::getPointerCast(Constant::getNullValue(PtrVecTy),
                                         Int64VecTy));

  // ptrtoint <vscale x 4 x ptr> to <vscale x 4 x i64>
  EXPECT_EQ(Constant::getNullValue(Int64ScalableVecTy),
            ConstantExpr::getPointerCast(
                Constant::getNullValue(PtrScalableVecTy), Int64ScalableVecTy));

  // bitcast <4 x ptr> to <4 x ptr>
  EXPECT_EQ(
      Constant::getNullValue(PtrVecTy),
      ConstantExpr::getPointerCast(Constant::getNullValue(PtrVecTy), PtrVecTy));

  // bitcast <vscale x 4 x ptr> to <vscale x 4 x ptr>
  EXPECT_EQ(Constant::getNullValue(PtrScalableVecTy),
            ConstantExpr::getPointerCast(
                Constant::getNullValue(PtrScalableVecTy), PtrScalableVecTy));

  Type *Ptr1Ty = PointerType::get(C, 1);
  ConstantInt *K = ConstantInt::get(Type::getInt64Ty(C), 1234);

  // Make sure that addrspacecast of inttoptr is not folded away.
  EXPECT_NE(K, ConstantExpr::getAddrSpaceCast(
                   ConstantExpr::getIntToPtr(K, PtrTy), Ptr1Ty));
  EXPECT_NE(K, ConstantExpr::getAddrSpaceCast(
                   ConstantExpr::getIntToPtr(K, Ptr1Ty), PtrTy));

  Constant *NullPtr0 = Constant::getNullValue(PtrTy);
  Constant *NullPtr1 = Constant::getNullValue(Ptr1Ty);

  // Make sure that addrspacecast of null is not folded away.
  EXPECT_NE(Constant::getNullValue(PtrTy),
            ConstantExpr::getAddrSpaceCast(NullPtr0, Ptr1Ty));

  EXPECT_NE(Constant::getNullValue(Ptr1Ty),
            ConstantExpr::getAddrSpaceCast(NullPtr1, PtrTy));
}

#define CHECK(x, y)                                                            \
  {                                                                            \
    std::string __s;                                                           \
    raw_string_ostream __o(__s);                                               \
    Instruction *__I = cast<ConstantExpr>(x)->getAsInstruction();              \
    __I->print(__o);                                                           \
    __I->deleteValue();                                                        \
    EXPECT_EQ(std::string("  <badref> = " y), __s);                            \
  }

TEST(ConstantsTest, AsInstructionsTest) {
  LLVMContext Context;
  std::unique_ptr<Module> M(new Module("MyModule", Context));

  Type *Int64Ty = Type::getInt64Ty(Context);
  Type *Int32Ty = Type::getInt32Ty(Context);
  Type *Int16Ty = Type::getInt16Ty(Context);

  Constant *Global =
      M->getOrInsertGlobal("dummy", PointerType::getUnqual(Context));
  Constant *Global2 =
      M->getOrInsertGlobal("dummy2", PointerType::getUnqual(Context));

  Constant *P0 = ConstantExpr::getPtrToInt(Global, Int32Ty);
  Constant *P4 = ConstantExpr::getPtrToInt(Global2, Int32Ty);
  Constant *P6 = ConstantExpr::getBitCast(P4, FixedVectorType::get(Int16Ty, 2));

  Constant *One = ConstantInt::get(Int32Ty, 1);
  Constant *Two = ConstantInt::get(Int64Ty, 2);
  Constant *Big = ConstantInt::get(Context, APInt{256, uint64_t(-1), true});
  Constant *Elt = ConstantInt::get(Int16Ty, 2015);
  Constant *Poison16 = PoisonValue::get(Int16Ty);
  Constant *Undef64 = UndefValue::get(Int64Ty);
  Constant *PoisonV16 = PoisonValue::get(P6->getType());

#define P0STR "ptrtoint (ptr @dummy to i32)"
#define P3STR "ptrtoint (ptr @dummy to i1)"
#define P4STR "ptrtoint (ptr @dummy2 to i32)"
#define P6STR "bitcast (i32 ptrtoint (ptr @dummy2 to i32) to <2 x i16>)"

  CHECK(ConstantExpr::getNeg(P0), "sub i32 0, " P0STR);
  CHECK(ConstantExpr::getNot(P0), "xor i32 " P0STR ", -1");
  CHECK(ConstantExpr::getAdd(P0, P0), "add i32 " P0STR ", " P0STR);
  CHECK(ConstantExpr::getAdd(P0, P0, false, true),
        "add nsw i32 " P0STR ", " P0STR);
  CHECK(ConstantExpr::getAdd(P0, P0, true, true),
        "add nuw nsw i32 " P0STR ", " P0STR);
  CHECK(ConstantExpr::getSub(P0, P0), "sub i32 " P0STR ", " P0STR);
  CHECK(ConstantExpr::getXor(P0, P0), "xor i32 " P0STR ", " P0STR);

  std::vector<Constant *> V;
  V.push_back(One);
  // FIXME: getGetElementPtr() actually creates an inbounds ConstantGEP,
  //        not a normal one!
  // CHECK(ConstantExpr::getGetElementPtr(Global, V, false),
  //      "getelementptr ptr, ptr @dummy, i32 1");
  LLVM_SUPPRESS_DEPRECATED_DECLARATIONS_PUSH
  CHECK(ConstantExpr::getInBoundsGetElementPtr(PointerType::getUnqual(Context),
                                               Global, V),
        "getelementptr inbounds ptr, ptr @dummy, i32 1");
  LLVM_SUPPRESS_DEPRECATED_DECLARATIONS_POP

  CHECK(ConstantExpr::getExtractElement(P6, One),
        "extractelement <2 x i16> " P6STR ", i32 1");

  EXPECT_EQ(Poison16, ConstantExpr::getExtractElement(P6, Two));
  EXPECT_EQ(Poison16, ConstantExpr::getExtractElement(P6, Big));
  EXPECT_EQ(Poison16, ConstantExpr::getExtractElement(P6, Undef64));

  EXPECT_EQ(Elt, ConstantExpr::getExtractElement(
                 ConstantExpr::getInsertElement(P6, Elt, One), One));
  EXPECT_EQ(PoisonV16, ConstantExpr::getInsertElement(P6, Elt, Two));
  EXPECT_EQ(PoisonV16, ConstantExpr::getInsertElement(P6, Elt, Big));
  EXPECT_EQ(PoisonV16, ConstantExpr::getInsertElement(P6, Elt, Undef64));
}

#ifdef GTEST_HAS_DEATH_TEST
#ifndef NDEBUG
TEST(ConstantsTest, ReplaceWithConstantTest) {
  LLVMContext Context;
  std::unique_ptr<Module> M(new Module("MyModule", Context));

  Type *Int32Ty = Type::getInt32Ty(Context);
  Constant *One = ConstantInt::get(Int32Ty, 1);

  Constant *Global =
      M->getOrInsertGlobal("dummy", PointerType::getUnqual(Context));
  Constant *GEP = ConstantExpr::getPtrAdd(Global, One);
  EXPECT_DEATH(Global->replaceAllUsesWith(GEP),
               "this->replaceAllUsesWith\\(expr\\(this\\)\\) is NOT valid!");
}

#endif
#endif

#undef CHECK

TEST(ConstantsTest, ConstantArrayReplaceWithConstant) {
  LLVMContext Context;
  std::unique_ptr<Module> M(new Module("MyModule", Context));

  Type *IntTy = Type::getInt8Ty(Context);
  ArrayType *ArrayTy = ArrayType::get(IntTy, 2);
  Constant *A01Vals[2] = {ConstantInt::get(IntTy, 0),
                          ConstantInt::get(IntTy, 1)};
  Constant *A01 = ConstantArray::get(ArrayTy, A01Vals);

  Constant *Global = new GlobalVariable(*M, IntTy, false,
                                        GlobalValue::ExternalLinkage, nullptr);
  Constant *GlobalInt = ConstantExpr::getPtrToInt(Global, IntTy);
  Constant *A0GVals[2] = {ConstantInt::get(IntTy, 0), GlobalInt};
  Constant *A0G = ConstantArray::get(ArrayTy, A0GVals);
  ASSERT_NE(A01, A0G);

  GlobalVariable *RefArray =
      new GlobalVariable(*M, ArrayTy, false, GlobalValue::ExternalLinkage, A0G);
  ASSERT_EQ(A0G, RefArray->getInitializer());

  GlobalInt->replaceAllUsesWith(ConstantInt::get(IntTy, 1));
  ASSERT_EQ(A01, RefArray->getInitializer());
}

TEST(ConstantsTest, ConstantExprReplaceWithConstant) {
  LLVMContext Context;
  std::unique_ptr<Module> M(new Module("MyModule", Context));

  Type *IntTy = Type::getInt8Ty(Context);
  Constant *G1 = new GlobalVariable(*M, IntTy, false,
                                    GlobalValue::ExternalLinkage, nullptr);
  Constant *G2 = new GlobalVariable(*M, IntTy, false,
                                    GlobalValue::ExternalLinkage, nullptr);
  ASSERT_NE(G1, G2);

  Constant *Int1 = ConstantExpr::getPtrToInt(G1, IntTy);
  Constant *Int2 = ConstantExpr::getPtrToInt(G2, IntTy);
  ASSERT_NE(Int1, Int2);

  GlobalVariable *Ref =
      new GlobalVariable(*M, IntTy, false, GlobalValue::ExternalLinkage, Int1);
  ASSERT_EQ(Int1, Ref->getInitializer());

  G1->replaceAllUsesWith(G2);
  ASSERT_EQ(Int2, Ref->getInitializer());
}

TEST(ConstantsTest, GEPReplaceWithConstant) {
  LLVMContext Context;
  std::unique_ptr<Module> M(new Module("MyModule", Context));

  Type *IntTy = Type::getInt32Ty(Context);
  Type *PtrTy = PointerType::get(Context, 0);
  auto *C1 = ConstantInt::get(IntTy, 1);
  auto *Placeholder = new GlobalVariable(
      *M, IntTy, false, GlobalValue::ExternalWeakLinkage, nullptr);
  auto *GEP = ConstantExpr::getPtrAdd(Placeholder, C1);
  ASSERT_EQ(GEP->getOperand(0), Placeholder);

  auto *Ref =
      new GlobalVariable(*M, PtrTy, false, GlobalValue::ExternalLinkage, GEP);
  ASSERT_EQ(GEP, Ref->getInitializer());

  auto *Global = new GlobalVariable(*M, IntTy, false,
                                    GlobalValue::ExternalLinkage, nullptr);
  auto *Alias = GlobalAlias::create(IntTy, 0, GlobalValue::ExternalLinkage,
                                    "alias", Global, M.get());
  Placeholder->replaceAllUsesWith(Alias);
  ASSERT_EQ(GEP, Ref->getInitializer());
  ASSERT_EQ(GEP->getOperand(0), Alias);
}

TEST(ConstantsTest, MayHaveConstantUsers) {
  LLVMContext Context;
  Module M("MyModule", Context);

  Type *IntTy = Type::getInt64Ty(Context);
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(Context), false);
  Function *F = Function::Create(FTy, GlobalValue::InternalLinkage, "f", M);
  auto *G1 = new GlobalVariable(M, IntTy, false, GlobalValue::ExternalLinkage,
                                nullptr);
  auto *G2 = new GlobalVariable(M, IntTy, false, GlobalValue::ExternalLinkage,
                                nullptr);
  EXPECT_FALSE(F->mayHaveConstantUsers());
  EXPECT_FALSE(G1->mayHaveConstantUsers());

  // A global used only by another global's initializer has no constant users
  // that removeDeadConstantUsers could remove.
  auto *Ref = new GlobalVariable(M, F->getType(), false,
                                 GlobalValue::ExternalLinkage, F);
  EXPECT_FALSE(F->mayHaveConstantUsers());

  // Creating a constant expression marks its global operand.
  Constant *Int1 = ConstantExpr::getPtrToInt(G1, IntTy);
  EXPECT_TRUE(G1->mayHaveConstantUsers());

  // Updating a constant in place marks the new operand.
  auto *Ref2 =
      new GlobalVariable(M, IntTy, false, GlobalValue::ExternalLinkage, Int1);
  G1->replaceAllUsesWith(G2);
  EXPECT_TRUE(G2->mayHaveConstantUsers());

  // A live constant user keeps the flag set.
  G2->removeDeadConstantUsers();
  EXPECT_TRUE(G2->mayHaveConstantUsers());

  // Once the constant users are gone, the next walk clears the flag.
  Ref2->setInitializer(nullptr);
  G2->removeDeadConstantUsers();
  EXPECT_TRUE(G2->use_empty());
  EXPECT_FALSE(G2->mayHaveConstantUsers());

  // DSOLocalEquivalent is not uniqued through ConstantUniqueMap.
  Ref->setInitializer(DSOLocalEquivalent::get(F));
  EXPECT_TRUE(F->mayHaveConstantUsers());
}

TEST(ConstantsTest, DSOLocalEquivalentReplaceWithAlias) {
  LLVMContext Context;
  std::unique_ptr<Module> M(new Module("MyModule", Context));

  Type *VoidTy = Type::getVoidTy(Context);
  FunctionType *FTy = FunctionType::get(VoidTy, false);
  Function *F =
      Function::Create(FTy, GlobalValue::InternalLinkage, "f", M.get());
  auto *Equiv = DSOLocalEquivalent::get(F);

  GlobalVariable *Ref = new GlobalVariable(*M, Equiv->getType(), false,
                                           GlobalValue::ExternalLinkage, Equiv);
  ASSERT_EQ(Equiv, Ref->getInitializer());

  auto *Alias = GlobalAlias::create(FTy, 0, GlobalValue::ExternalLinkage,
                                    "alias", F, M.get());
  F->replaceAllUsesWith(Alias);

  auto *NewEquiv = cast<DSOLocalEquivalent>(Ref->getInitializer());
  ASSERT_EQ(NewEquiv->getGlobalValue(), Alias);
}

TEST(ConstantsTest, AliasCAPI) {
  LLVMContext Context;
  SMDiagnostic Error;
  std::unique_ptr<Module> M =
      parseAssemblyString("@g = global i32 42", Error, Context);
  GlobalVariable *G = M->getGlobalVariable("g");
  Type *I16Ty = Type::getInt16Ty(Context);
  Type *I16PTy = PointerType::get(Context, 0);
  Constant *Aliasee = ConstantExpr::getBitCast(G, I16PTy);
  LLVMValueRef AliasRef =
      LLVMAddAlias2(wrap(M.get()), wrap(I16Ty), 0, wrap(Aliasee), "a");
  ASSERT_EQ(unwrap<GlobalAlias>(AliasRef)->getAliasee(), Aliasee);
}

static std::string getNameOfType(Type *T) {
  std::string S;
  raw_string_ostream RSOS(S);
  T->print(RSOS);
  return S;
}

TEST(ConstantsTest, BuildConstantDataArrays) {
  LLVMContext Context;

  for (Type *T : {Type::getInt8Ty(Context), Type::getInt16Ty(Context),
                  Type::getInt32Ty(Context), Type::getInt64Ty(Context)}) {
    ArrayType *ArrayTy = ArrayType::get(T, 2);
    Constant *Vals[] = {ConstantInt::get(T, 0), ConstantInt::get(T, 1)};
    Constant *CA = ConstantArray::get(ArrayTy, Vals);
    ASSERT_TRUE(isa<ConstantDataArray>(CA)) << " T = " << getNameOfType(T);
    auto *CDA = cast<ConstantDataArray>(CA);
    Constant *CA2 = ConstantDataArray::getRaw(
        CDA->getRawDataValues(), CDA->getNumElements(), CDA->getElementType());
    ASSERT_TRUE(CA == CA2) << " T = " << getNameOfType(T);
  }

  for (Type *T : {Type::getHalfTy(Context), Type::getBFloatTy(Context),
                  Type::getFloatTy(Context), Type::getDoubleTy(Context)}) {
    ArrayType *ArrayTy = ArrayType::get(T, 2);
    Constant *Vals[] = {ConstantFP::get(T, 0), ConstantFP::get(T, 1)};
    Constant *CA = ConstantArray::get(ArrayTy, Vals);
    ASSERT_TRUE(isa<ConstantDataArray>(CA)) << " T = " << getNameOfType(T);
    auto *CDA = cast<ConstantDataArray>(CA);
    Constant *CA2 = ConstantDataArray::getRaw(
        CDA->getRawDataValues(), CDA->getNumElements(), CDA->getElementType());
    ASSERT_TRUE(CA == CA2) << " T = " << getNameOfType(T);
  }
}

TEST(ConstantsTest, BuildConstantDataVectors) {
  LLVMContext Context;

  for (Type *T : {Type::getInt8Ty(Context), Type::getInt16Ty(Context),
                  Type::getInt32Ty(Context), Type::getInt64Ty(Context)}) {
    Constant *Vals[] = {ConstantInt::get(T, 0), ConstantInt::get(T, 1)};
    Constant *CV = ConstantVector::get(Vals);
    ASSERT_TRUE(isa<ConstantDataVector>(CV)) << " T = " << getNameOfType(T);
    auto *CDV = cast<ConstantDataVector>(CV);
    Constant *CV2 = ConstantDataVector::getRaw(
        CDV->getRawDataValues(), CDV->getNumElements(), CDV->getElementType());
    ASSERT_TRUE(CV == CV2) << " T = " << getNameOfType(T);
  }

  for (Type *T : {Type::getHalfTy(Context), Type::getBFloatTy(Context),
                  Type::getFloatTy(Context), Type::getDoubleTy(Context)}) {
    Constant *Vals[] = {ConstantFP::get(T, 0), ConstantFP::get(T, 1)};
    Constant *CV = ConstantVector::get(Vals);
    ASSERT_TRUE(isa<ConstantDataVector>(CV)) << " T = " << getNameOfType(T);
    auto *CDV = cast<ConstantDataVector>(CV);
    Constant *CV2 = ConstantDataVector::getRaw(
        CDV->getRawDataValues(), CDV->getNumElements(), CDV->getElementType());
    ASSERT_TRUE(CV == CV2) << " T = " << getNameOfType(T);
  }
}

TEST(ConstantsTest, ConstantDataFPElementAsInteger) {
  LLVMContext Context;

  for (Type *T : {Type::getHalfTy(Context), Type::getBFloatTy(Context),
                  Type::getFloatTy(Context), Type::getDoubleTy(Context)}) {
    Constant *Vals[] = {
        ConstantFP::get(T, 1.5),
        ConstantFP::getNaN(T, /*Negative=*/true, /*Payload=*/1)};
    for (Constant *C : {ConstantVector::get(Vals),
                        ConstantArray::get(ArrayType::get(T, 2), Vals)}) {
      auto *CDS = cast<ConstantDataSequential>(C);
      for (unsigned I = 0; I != 2; ++I) {
        APInt Bits = cast<ConstantFP>(Vals[I])->getValueAPF().bitcastToAPInt();
        EXPECT_EQ(CDS->getElementAsAPInt(I), Bits)
            << " T = " << getNameOfType(C->getType());
        EXPECT_EQ(CDS->getElementAsInteger(I), Bits.getZExtValue())
            << " T = " << getNameOfType(C->getType());
      }
    }
  }
}

TEST(ConstantsTest, BitcastToGEP) {
  LLVMContext Context;
  std::unique_ptr<Module> M(new Module("MyModule", Context));

  auto *i32 = Type::getInt32Ty(Context);
  auto *U = StructType::create(Context, "Unsized");
  Type *EltTys[] = {i32, U};
  auto *S = StructType::create(EltTys);

  auto *G =
      new GlobalVariable(*M, S, false, GlobalValue::ExternalLinkage, nullptr);
  auto *PtrTy = PointerType::get(Context, 0);
  auto *C = ConstantExpr::getBitCast(G, PtrTy);
  /* With opaque pointers, no cast is necessary. */
  EXPECT_EQ(C, G);
}

bool foldFuncPtrAndConstToNull(LLVMContext &Context, Module *TheModule,
                               uint64_t AndValue,
                               MaybeAlign FunctionAlign = std::nullopt) {
  Type *VoidType(Type::getVoidTy(Context));
  FunctionType *FuncType(FunctionType::get(VoidType, false));
  Function *Func(
      Function::Create(FuncType, GlobalValue::ExternalLinkage, "", TheModule));

  if (FunctionAlign)
    Func->setAlignment(*FunctionAlign);

  IntegerType *ConstantIntType(Type::getInt32Ty(Context));
  ConstantInt *TheConstant(ConstantInt::get(ConstantIntType, AndValue));

  Constant *TheConstantExpr(ConstantExpr::getPtrToInt(Func, ConstantIntType));

  Constant *C = ConstantFoldBinaryInstruction(Instruction::And, TheConstantExpr,
                                              TheConstant);
  bool Result = C && C->isNullValue();

  if (!TheModule) {
    // If the Module exists then it will delete the Function.
    delete Func;
  }

  return Result;
}

TEST(ConstantsTest, FoldFunctionPtrAlignUnknownAnd2) {
  LLVMContext Context;
  Module TheModule("TestModule", Context);
  // When the DataLayout doesn't specify a function pointer alignment we
  // assume in this case that it is 4 byte aligned. This is a bug but we can't
  // fix it directly because it causes a code size regression on X86.
  // FIXME: This test should be changed once existing targets have
  // appropriate defaults. See associated FIXME in ConstantFoldBinaryInstruction
  ASSERT_TRUE(foldFuncPtrAndConstToNull(Context, &TheModule, 2));
}

TEST(ConstantsTest, DontFoldFunctionPtrAlignUnknownAnd4) {
  LLVMContext Context;
  Module TheModule("TestModule", Context);
  ASSERT_FALSE(foldFuncPtrAndConstToNull(Context, &TheModule, 4));
}

TEST(ConstantsTest, FoldFunctionPtrAlign4) {
  LLVMContext Context;
  Module TheModule("TestModule", Context);
  const char *AlignmentStrings[] = {"Fi32", "Fn32"};

  for (unsigned AndValue = 1; AndValue <= 2; ++AndValue) {
    for (const char *AlignmentString : AlignmentStrings) {
      TheModule.setDataLayout(AlignmentString);
      ASSERT_TRUE(foldFuncPtrAndConstToNull(Context, &TheModule, AndValue));
    }
  }
}

TEST(ConstantsTest, DontFoldFunctionPtrAlign1) {
  LLVMContext Context;
  Module TheModule("TestModule", Context);
  const char *AlignmentStrings[] = {"Fi8", "Fn8"};

  for (const char *AlignmentString : AlignmentStrings) {
    TheModule.setDataLayout(AlignmentString);
    ASSERT_FALSE(foldFuncPtrAndConstToNull(Context, &TheModule, 2));
  }
}

TEST(ConstantsTest, FoldFunctionAlign4PtrAlignMultiple) {
  LLVMContext Context;
  Module TheModule("TestModule", Context);
  TheModule.setDataLayout("Fn8");
  ASSERT_TRUE(foldFuncPtrAndConstToNull(Context, &TheModule, 2, Align(4)));
}

TEST(ConstantsTest, DontFoldFunctionAlign4PtrAlignIndependent) {
  LLVMContext Context;
  Module TheModule("TestModule", Context);
  TheModule.setDataLayout("Fi8");
  ASSERT_FALSE(foldFuncPtrAndConstToNull(Context, &TheModule, 2, Align(4)));
}

TEST(ConstantsTest, DontFoldFunctionPtrIfNoModule) {
  LLVMContext Context;
  // Even though the function is explicitly 4 byte aligned, in the absence of a
  // DataLayout we can't assume that the function pointer is aligned.
  ASSERT_FALSE(foldFuncPtrAndConstToNull(Context, nullptr, 2, Align(4)));
}

TEST(ConstantsTest, FoldGlobalVariablePtr) {
  LLVMContext Context;

  IntegerType *IntType(Type::getInt32Ty(Context));

  std::unique_ptr<GlobalVariable> Global(
      new GlobalVariable(IntType, true, GlobalValue::ExternalLinkage));

  Global->setAlignment(Align(4));

  ConstantInt *TheConstant = ConstantInt::get(IntType, 2);

  Constant *PtrToInt = ConstantExpr::getPtrToInt(Global.get(), IntType);
  ASSERT_TRUE(
      ConstantFoldBinaryInstruction(Instruction::And, PtrToInt, TheConstant)
          ->isNullValue());

  Constant *PtrToAddr = ConstantExpr::getPtrToAddr(Global.get(), IntType);
  ASSERT_TRUE(
      ConstantFoldBinaryInstruction(Instruction::And, PtrToAddr, TheConstant)
          ->isNullValue());
}

// Check that containsUndefOrPoisonElement and containsPoisonElement is working
// great

TEST(ConstantsTest, containsUndefElemTest) {
  LLVMContext Context;

  Type *Int32Ty = Type::getInt32Ty(Context);
  Constant *CU = UndefValue::get(Int32Ty);
  Constant *CP = PoisonValue::get(Int32Ty);
  Constant *C1 = ConstantInt::get(Int32Ty, 1);
  Constant *C2 = ConstantInt::get(Int32Ty, 2);

  {
    Constant *V1 = ConstantVector::get({C1, C2});
    EXPECT_FALSE(V1->containsUndefOrPoisonElement());
    EXPECT_FALSE(V1->containsPoisonElement());
  }

  {
    Constant *V2 = ConstantVector::get({C1, CU});
    EXPECT_TRUE(V2->containsUndefOrPoisonElement());
    EXPECT_FALSE(V2->containsPoisonElement());
  }

  {
    Constant *V3 = ConstantVector::get({C1, CP});
    EXPECT_TRUE(V3->containsUndefOrPoisonElement());
    EXPECT_TRUE(V3->containsPoisonElement());
  }

  {
    Constant *V4 = ConstantVector::get({CU, CP});
    EXPECT_TRUE(V4->containsUndefOrPoisonElement());
    EXPECT_TRUE(V4->containsPoisonElement());
  }
}

// Check that poison elements in vector constants are matched
// correctly for both integer and floating-point types. Just don't
// crash on vectors of pointers (could be handled?).

TEST(ConstantsTest, isElementWiseEqual) {
  LLVMContext Context;

  Type *Int32Ty = Type::getInt32Ty(Context);
  Constant *CU = UndefValue::get(Int32Ty);
  Constant *CP = PoisonValue::get(Int32Ty);
  Constant *C1 = ConstantInt::get(Int32Ty, 1);
  Constant *C2 = ConstantInt::get(Int32Ty, 2);

  Constant *C1211 = ConstantVector::get({C1, C2, C1, C1});
  Constant *C12U1 = ConstantVector::get({C1, C2, CU, C1});
  Constant *C12U2 = ConstantVector::get({C1, C2, CU, C2});
  Constant *C12U21 = ConstantVector::get({C1, C2, CU, C2, C1});
  Constant *C12P1 = ConstantVector::get({C1, C2, CP, C1});
  Constant *C12P2 = ConstantVector::get({C1, C2, CP, C2});
  Constant *C12P21 = ConstantVector::get({C1, C2, CP, C2, C1});

  EXPECT_FALSE(C1211->isElementWiseEqual(C12U1));
  EXPECT_FALSE(C12U1->isElementWiseEqual(C1211));
  EXPECT_FALSE(C12U2->isElementWiseEqual(C12U1));
  EXPECT_FALSE(C12U1->isElementWiseEqual(C12U2));
  EXPECT_FALSE(C12U21->isElementWiseEqual(C12U2));

  EXPECT_TRUE(C1211->isElementWiseEqual(C12P1));
  EXPECT_TRUE(C12P1->isElementWiseEqual(C1211));
  EXPECT_FALSE(C12P2->isElementWiseEqual(C12P1));
  EXPECT_FALSE(C12P1->isElementWiseEqual(C12P2));
  EXPECT_FALSE(C12P21->isElementWiseEqual(C12P2));

  Type *FltTy = Type::getFloatTy(Context);
  Constant *CFU = UndefValue::get(FltTy);
  Constant *CFP = PoisonValue::get(FltTy);
  Constant *CF1 = ConstantFP::get(FltTy, 1.0);
  Constant *CF2 = ConstantFP::get(FltTy, 2.0);

  Constant *CF1211 = ConstantVector::get({CF1, CF2, CF1, CF1});
  Constant *CF12U1 = ConstantVector::get({CF1, CF2, CFU, CF1});
  Constant *CF12U2 = ConstantVector::get({CF1, CF2, CFU, CF2});
  Constant *CFUU1U = ConstantVector::get({CFU, CFU, CF1, CFU});
  Constant *CF12P1 = ConstantVector::get({CF1, CF2, CFP, CF1});
  Constant *CF12P2 = ConstantVector::get({CF1, CF2, CFP, CF2});
  Constant *CFPP1P = ConstantVector::get({CFP, CFP, CF1, CFP});

  EXPECT_FALSE(CF1211->isElementWiseEqual(CF12U1));
  EXPECT_FALSE(CF12U1->isElementWiseEqual(CF1211));
  EXPECT_FALSE(CFUU1U->isElementWiseEqual(CF12U1));
  EXPECT_FALSE(CF12U2->isElementWiseEqual(CF12U1));
  EXPECT_FALSE(CF12U1->isElementWiseEqual(CF12U2));

  EXPECT_TRUE(CF1211->isElementWiseEqual(CF12P1));
  EXPECT_TRUE(CF12P1->isElementWiseEqual(CF1211));
  EXPECT_TRUE(CFPP1P->isElementWiseEqual(CF12P1));
  EXPECT_FALSE(CF12P2->isElementWiseEqual(CF12P1));
  EXPECT_FALSE(CF12P1->isElementWiseEqual(CF12P2));

  PointerType *PtrTy = PointerType::get(Context, 0);
  Constant *CPU = UndefValue::get(PtrTy);
  Constant *CPP = PoisonValue::get(PtrTy);
  Constant *CP0 = ConstantPointerNull::get(PtrTy);

  Constant *CP0000 = ConstantVector::get({CP0, CP0, CP0, CP0});
  Constant *CP00U0 = ConstantVector::get({CP0, CP0, CPU, CP0});
  Constant *CP00U = ConstantVector::get({CP0, CP0, CPU});
  Constant *CP00P0 = ConstantVector::get({CP0, CP0, CPP, CP0});
  Constant *CP00P = ConstantVector::get({CP0, CP0, CPP});

  EXPECT_FALSE(CP0000->isElementWiseEqual(CP00U0));
  EXPECT_FALSE(CP00U0->isElementWiseEqual(CP0000));
  EXPECT_FALSE(CP0000->isElementWiseEqual(CP00U));
  EXPECT_FALSE(CP00U->isElementWiseEqual(CP00U0));
  EXPECT_FALSE(CP0000->isElementWiseEqual(CP00P0));
  EXPECT_FALSE(CP00P0->isElementWiseEqual(CP0000));
  EXPECT_FALSE(CP0000->isElementWiseEqual(CP00P));
  EXPECT_FALSE(CP00P->isElementWiseEqual(CP00P0));
}

// Check that vector/aggregate constants correctly store undef and poison
// elements.

TEST(ConstantsTest, CheckElementWiseUndefPoison) {
  LLVMContext Context;

  Type *Int32Ty = Type::getInt32Ty(Context);
  StructType *STy = StructType::get(Int32Ty, Int32Ty);
  ArrayType *ATy = ArrayType::get(Int32Ty, 2);
  Constant *CU = UndefValue::get(Int32Ty);
  Constant *CP = PoisonValue::get(Int32Ty);

  {
    Constant *CUU = ConstantVector::get({CU, CU});
    Constant *CPP = ConstantVector::get({CP, CP});
    Constant *CUP = ConstantVector::get({CU, CP});
    Constant *CPU = ConstantVector::get({CP, CU});
    EXPECT_EQ(CUU, UndefValue::get(CUU->getType()));
    EXPECT_EQ(CPP, PoisonValue::get(CPP->getType()));
    EXPECT_NE(CUP, UndefValue::get(CUP->getType()));
    EXPECT_NE(CPU, UndefValue::get(CPU->getType()));
  }

  {
    Constant *CUU = ConstantStruct::get(STy, {CU, CU});
    Constant *CPP = ConstantStruct::get(STy, {CP, CP});
    Constant *CUP = ConstantStruct::get(STy, {CU, CP});
    Constant *CPU = ConstantStruct::get(STy, {CP, CU});
    EXPECT_EQ(CUU, UndefValue::get(CUU->getType()));
    EXPECT_EQ(CPP, PoisonValue::get(CPP->getType()));
    EXPECT_NE(CUP, UndefValue::get(CUP->getType()));
    EXPECT_NE(CPU, UndefValue::get(CPU->getType()));
  }

  {
    Constant *CUU = ConstantArray::get(ATy, {CU, CU});
    Constant *CPP = ConstantArray::get(ATy, {CP, CP});
    Constant *CUP = ConstantArray::get(ATy, {CU, CP});
    Constant *CPU = ConstantArray::get(ATy, {CP, CU});
    EXPECT_EQ(CUU, UndefValue::get(CUU->getType()));
    EXPECT_EQ(CPP, PoisonValue::get(CPP->getType()));
    EXPECT_NE(CUP, UndefValue::get(CUP->getType()));
    EXPECT_NE(CPU, UndefValue::get(CPU->getType()));
  }
}

TEST(ConstantsTest, GetSplatValueRoundTrip) {
  LLVMContext Context;

  Type *FloatTy = Type::getFloatTy(Context);
  Type *Int32Ty = Type::getInt32Ty(Context);
  Type *Int8Ty = Type::getInt8Ty(Context);

  for (unsigned Min : {1, 2, 8}) {
    auto ScalableEC = ElementCount::getScalable(Min);
    auto FixedEC = ElementCount::getFixed(Min);

    for (auto EC : {ScalableEC, FixedEC}) {
      for (auto *Ty : {FloatTy, Int32Ty, Int8Ty}) {
        Constant *Zero = Constant::getNullValue(Ty);
        Constant *One = Constant::getAllOnesValue(Ty);

        for (auto *C : {Zero, One}) {
          Constant *Splat = ConstantVector::getSplat(EC, C);
          ASSERT_NE(nullptr, Splat);

          Constant *SplatVal = Splat->getSplatValue();
          EXPECT_NE(nullptr, SplatVal);
          EXPECT_EQ(SplatVal, C);
        }
      }
    }
  }
}

TEST(ConstantsTest, ConstantPointerNullVectorSplat) {
  LLVMContext Context;

  PointerType *PtrTy = PointerType::getUnqual(Context);
  Constant *ScalarNull = ConstantPointerNull::get(PtrTy);

  for (unsigned Min : {1, 2, 8}) {
    ElementCount ScalableEC = ElementCount::getScalable(Min);
    ElementCount FixedEC = ElementCount::getFixed(Min);

    for (ElementCount EC : {ScalableEC, FixedEC}) {
      VectorType *VecTy = VectorType::get(PtrTy, EC);
      Constant *Null = Constant::getNullValue(VecTy);

      ASSERT_TRUE(isa<ConstantPointerNull>(Null));
      EXPECT_EQ(VecTy, Null->getType());
      EXPECT_TRUE(Null->isNullValue());
      EXPECT_EQ(ScalarNull, Null->getSplatValue());
      EXPECT_EQ(ScalarNull, Null->getAggregateElement(0U));
      EXPECT_EQ(PtrTy, cast<ConstantPointerNull>(Null)->getPointerType());

      Constant *Splat = ConstantVector::getSplat(EC, ScalarNull);
      EXPECT_EQ(Null, Splat);
      EXPECT_EQ(ScalarNull, Splat->getSplatValue());
    }
  }
}

TEST(ConstantsTest, ComdatUserTracking) {
  LLVMContext Context;
  Module M("MyModule", Context);

  Comdat *C = M.getOrInsertComdat("comdat");
  const SmallPtrSetImpl<GlobalObject *> &Users = C->getUsers();
  EXPECT_TRUE(Users.size() == 0);

  Type *Ty = Type::getInt8Ty(Context);
  GlobalVariable *GV1 = M.getOrInsertGlobal("gv1", Ty);
  GV1->setComdat(C);
  EXPECT_TRUE(Users.size() == 1);
  EXPECT_TRUE(Users.contains(GV1));

  GlobalVariable *GV2 = M.getOrInsertGlobal("gv2", Ty);
  GV2->setComdat(C);
  EXPECT_TRUE(Users.size() == 2);
  EXPECT_TRUE(Users.contains(GV2));

  GV1->eraseFromParent();
  EXPECT_TRUE(Users.size() == 1);
  EXPECT_TRUE(Users.contains(GV2));

  GV2->eraseFromParent();
  EXPECT_TRUE(Users.size() == 0);
}

// Verify that the C API getters for BlockAddress work
TEST(ConstantsTest, BlockAddressCAPITest) {
  const char *BlockAddressIR = R"(
    define void @test_block_address_func() {
    entry:
      br label %block_bb_0
    block_bb_0:
      ret void
    }
  )";

  LLVMContext Context;
  SMDiagnostic Error;
  std::unique_ptr<Module> M =
      parseAssemblyString(BlockAddressIR, Error, Context);

  EXPECT_TRUE(M.get() != nullptr);

  // Get the function
  auto *Func = M->getFunction("test_block_address_func");
  EXPECT_TRUE(Func != nullptr);

  // Get the second basic block, since we can't use the entry one
  const BasicBlock &BB = *(++Func->begin());
  EXPECT_EQ(BB.getName(), "block_bb_0");

  // Construct the C API values
  LLVMValueRef BlockAddr = LLVMBlockAddress(wrap(Func), wrap(&BB));
  EXPECT_TRUE(LLVMIsABlockAddress(BlockAddr));

  // Get the Function/BasicBlock values back out
  auto *OutFunc = unwrap(LLVMGetBlockAddressFunction(BlockAddr));
  auto *OutBB = unwrap(LLVMGetBlockAddressBasicBlock(BlockAddr));

  // Verify that they round-tripped properly
  EXPECT_EQ(Func, OutFunc);
  EXPECT_EQ(&BB, OutBB);
}

TEST(ConstantsTest, Float128Test) {
  LLVMContextRef C = LLVMContextCreate();
  LLVMModuleRef M = LLVMModuleCreateWithNameInContext("", C);
  LLVMTypeRef Ty128 = LLVMFP128TypeInContext(C);
  LLVMTypeRef TyPPC128 = LLVMPPCFP128TypeInContext(C);
  LLVMTypeRef TyFloat = LLVMFloatTypeInContext(C);
  LLVMTypeRef TyDouble = LLVMDoubleTypeInContext(C);
  LLVMTypeRef TyHalf = LLVMHalfTypeInContext(C);
  LLVMBuilderRef Builder = LLVMCreateBuilderForModule(M);
  uint64_t n[2] = {0x4000000000000000, 0x0}; //+2
  uint64_t m[2] = {0xC000000000000000, 0x0}; //-2
  LLVMValueRef val1 = LLVMConstFPFromBits(Ty128, n);
  EXPECT_TRUE(val1 != nullptr);
  LLVMValueRef val2 = LLVMConstFPFromBits(Ty128, m);
  EXPECT_TRUE(val2 != nullptr);
  LLVMValueRef val3 = LLVMBuildFAdd(Builder, val1, val2, "test");
  EXPECT_TRUE(val3 != nullptr);
  LLVMValueRef val4 = LLVMConstFPFromBits(TyPPC128, n);
  EXPECT_TRUE(val4 != nullptr);
  uint64_t p[1] = {0x0000000040000000}; //+2
  LLVMValueRef val5 = LLVMConstFPFromBits(TyFloat, p);
  EXPECT_EQ(APFloat(2.0f), unwrap<ConstantFP>(val5)->getValue());
  uint64_t q[1] = {0x4000000000000000}; //+2
  LLVMValueRef val6 = LLVMConstFPFromBits(TyDouble, q);
  EXPECT_EQ(APFloat(2.0), unwrap<ConstantFP>(val6)->getValue());
  uint64_t r[1] = {0x0000000000003c00}; //+1
  LLVMValueRef val7 = LLVMConstFPFromBits(TyHalf, r);
  EXPECT_TRUE(val7 != nullptr);
  LLVMDisposeBuilder(Builder);
  LLVMDisposeModule(M);
  LLVMContextDispose(C);
}

TEST(ConstantsTest, ToConstantRangeConstantByteVector) {
  LLVMContext Context;
  // Use 7-bit ByteType so the vector is not folded into ConstantDataVector
  // (ConstantDataSequential only supports 8/16/32/64-bit element types).
  ByteType *B7Ty = Type::getByteNTy(Context, 7);

  ConstantByte *CB1 = ConstantByte::get(B7Ty, 10);
  ConstantByte *CB2 = ConstantByte::get(B7Ty, 20);
  Constant *Elts[] = {CB1, CB2};
  Constant *CV = ConstantVector::get(Elts);
  ASSERT_TRUE(isa<ConstantVector>(CV));

  ConstantRange CR = CV->toConstantRange();
  EXPECT_EQ(CR, ConstantRange(APInt(7, 10), APInt(7, 21)));

  Constant *CVWithPoison =
      ConstantVector::get({CB1, PoisonValue::get(B7Ty), CB2});
  ASSERT_TRUE(isa<ConstantVector>(CVWithPoison));
  ConstantRange CRPoison = CVWithPoison->toConstantRange();
  EXPECT_EQ(CRPoison, ConstantRange(APInt(7, 10), APInt(7, 21)));
}

TEST(ConstantsTest, ToConstantFPRangeScalar) {
  LLVMContext Context;
  Type *FloatTy = Type::getFloatTy(Context);
  const fltSemantics &Sem = APFloat::IEEEsingle();

  EXPECT_EQ(ConstantFP::get(FloatTy, 1.5)->toConstantFPRange(),
            ConstantFPRange(APFloat(1.5f)));
  EXPECT_EQ(UndefValue::get(FloatTy)->toConstantFPRange(),
            ConstantFPRange::getFull(Sem));
  EXPECT_EQ(PoisonValue::get(FloatTy)->toConstantFPRange(),
            ConstantFPRange::getFull(Sem));
}

TEST(ConstantsTest, ToConstantFPRangeVector) {
  LLVMContext Context;
  Type *FloatTy = Type::getFloatTy(Context);
  auto *VecTy = FixedVectorType::get(FloatTy, 3);
  const fltSemantics &Sem = APFloat::IEEEsingle();
  auto GetFP = [&](float V) { return ConstantFP::get(FloatTy, V); };

  EXPECT_EQ(ConstantFP::get(VecTy, 2.0)->toConstantFPRange(),
            ConstantFPRange(APFloat(2.0f)));
  EXPECT_EQ(Constant::getNullValue(VecTy)->toConstantFPRange(),
            ConstantFPRange(APFloat(0.0f)));

  Constant *SplatWithPoison = ConstantVector::get(
      {GetFP(2.0f), PoisonValue::get(FloatTy), GetFP(2.0f)});
  ASSERT_TRUE(isa<ConstantVector>(SplatWithPoison));
  EXPECT_EQ(SplatWithPoison->toConstantFPRange(),
            ConstantFPRange(APFloat(2.0f)));

  Constant *CDV = ConstantVector::get({GetFP(1.0f), GetFP(-2.0f), GetFP(0.5f)});
  ASSERT_TRUE(isa<ConstantDataVector>(CDV));
  EXPECT_EQ(CDV->toConstantFPRange(),
            ConstantFPRange::getNonNaN(APFloat(-2.0f), APFloat(1.0f)));

  Constant *Zeros =
      ConstantVector::get({GetFP(-0.0f), GetFP(0.0f), GetFP(-0.0f)});
  ASSERT_TRUE(isa<ConstantDataVector>(Zeros));
  EXPECT_EQ(Zeros->toConstantFPRange(),
            ConstantFPRange::getNonNaN(APFloat(-0.0f), APFloat(0.0f)));

  Constant *WithNaN = ConstantVector::get(
      {GetFP(1.0f), ConstantFP::get(FloatTy, APFloat::getQNaN(Sem)),
       GetFP(1.0f)});
  ASSERT_TRUE(isa<ConstantDataVector>(WithNaN));
  EXPECT_EQ(WithNaN->toConstantFPRange(),
            ConstantFPRange(APFloat(1.0f))
                .unionWith(ConstantFPRange(APFloat::getQNaN(Sem))));

  Constant *WithPoison = ConstantVector::get(
      {GetFP(1.0f), PoisonValue::get(FloatTy), GetFP(3.0f)});
  ASSERT_TRUE(isa<ConstantVector>(WithPoison));
  EXPECT_EQ(WithPoison->toConstantFPRange(),
            ConstantFPRange::getNonNaN(APFloat(1.0f), APFloat(3.0f)));

  Constant *WithUndef = ConstantVector::get(
      {GetFP(1.0f), UndefValue::get(FloatTy), GetFP(3.0f)});
  ASSERT_TRUE(isa<ConstantVector>(WithUndef));
  EXPECT_EQ(WithUndef->toConstantFPRange(), ConstantFPRange::getFull(Sem));
}

TEST(ConstantsTest, GetElementPtrDataLayout) {
  LLVMContext Context;
  DataLayout DL;
  Module M("", Context);

  Type *I8 = Type::getInt8Ty(Context);
  Type *I32 = Type::getInt32Ty(Context);
  Type *I64 = Type::getInt64Ty(Context);
  Type *I128 = Type::getInt128Ty(Context);
  Type *A4I32 = ArrayType::get(I32, 4);
  Constant *I32_10 = ConstantInt::get(I32, 10);
  Constant *I64_1 = ConstantInt::get(I64, 1);
  Constant *I64_10 = ConstantInt::get(I64, 10);
  Constant *I64_40 = ConstantInt::get(I64, 40);
  Constant *I128_10 = ConstantInt::get(I128, 10);
  Constant *V2I64_10 =
      ConstantVector::getSplat(ElementCount::getFixed(2), I64_10);
  Constant *V2I64_40 =
      ConstantVector::getSplat(ElementCount::getFixed(2), I64_40);

  Constant *Ptr = M.getOrInsertGlobal("dummy", I8);
  Constant *PtrVec = ConstantVector::getSplat(ElementCount::getFixed(2), Ptr);
  Constant *PtrToInt64 = ConstantExpr::getPtrToInt(Ptr, I64);
  Constant *PtrToInt32 = ConstantExpr::getPtrToInt(Ptr, I32);

  // No-op.
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, I8, Ptr, I64_10),
            ConstantExpr::getPtrAdd(Ptr, I64_10));
  // Index type is canonicalized.
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, I8, Ptr, I32_10),
            ConstantExpr::getPtrAdd(Ptr, I64_10));
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, I8, Ptr, I128_10),
            ConstantExpr::getPtrAdd(Ptr, I64_10));
  // Non-i8 base type.
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, I32, Ptr, I64_10),
            ConstantExpr::getPtrAdd(Ptr, I64_40));
  // Multiple indices.
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, A4I32, Ptr, {I64_1, I64_10}),
            ConstantExpr::getPtrAdd(Ptr, ConstantInt::get(I64, 56)));
  // Vector base pointer, scalar index.
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, I32, PtrVec, I64_10),
            ConstantExpr::getPtrAdd(PtrVec, I64_40));
  // Scalar base pointer, vector index
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, I32, Ptr, V2I64_10),
            ConstantExpr::getPtrAdd(Ptr, V2I64_40));
  // Vector base pointer, vector index.
  EXPECT_EQ(ConstantExpr::getGetElementPtr(DL, I32, PtrVec, V2I64_10),
            ConstantExpr::getPtrAdd(PtrVec, V2I64_40));

  // Can't represent scale * constexpr.
  EXPECT_EQ(nullptr, ConstantExpr::getGetElementPtr(DL, I32, Ptr, PtrToInt64));
  // Can't represent sext(constexpr).
  EXPECT_EQ(nullptr, ConstantExpr::getGetElementPtr(DL, I8, Ptr, PtrToInt32));
}

TEST(ConstantsTest, PointerIntCastDataLayout) {
  LLVMContext Context;
  // The null pointers of address spaces 3 and 5 are all ones. The addresses of
  // address space 5 have 16 bits.
  DataLayout DL("e-p:64:64-po3:32:32-po5:32:32:32:16");

  Type *I8 = Type::getInt8Ty(Context);
  Type *I16 = Type::getInt16Ty(Context);
  Type *I32 = Type::getInt32Ty(Context);
  Type *I64 = Type::getInt64Ty(Context);
  Type *Ptr0 = PointerType::get(Context, 0);
  Type *Ptr3 = PointerType::get(Context, 3);
  Constant *I8Zero = ConstantInt::get(I8, 0);
  Constant *I32Zero = ConstantInt::get(I32, 0);
  Constant *I32Ones = ConstantInt::getAllOnesValue(I32);
  Constant *I64Zero = ConstantInt::get(I64, 0);
  Constant *Null0 = ConstantPointerNull::get(Ptr0);
  Constant *Null3 = ConstantPointerNull::get(Ptr3);

  // Zero is the zero pointer `inttoptr (i8 0)`, not null.
  Constant *Zero3 = ConstantExpr::getIntToPtr(DL, I32Zero, Ptr3);
  auto *Zero3CE = dyn_cast<ConstantExpr>(Zero3);
  ASSERT_TRUE(Zero3CE);
  EXPECT_EQ(Instruction::IntToPtr, Zero3CE->getOpcode());
  EXPECT_EQ(I8Zero, Zero3CE->getOperand(0));
  EXPECT_EQ(Zero3, ConstantExpr::getIntToPtr(DL, I8Zero, Ptr3));
  EXPECT_EQ(Zero3, ConstantExpr::getIntToPtr(DL, I64Zero, Ptr3));
  // A value that truncates to zero.
  EXPECT_EQ(Zero3, ConstantExpr::getIntToPtr(
                       DL, ConstantInt::get(I64, 1ULL << 32), Ptr3));

  // The bits of null are null, after zero extension or truncation.
  EXPECT_EQ(Null3, ConstantExpr::getIntToPtr(DL, I32Ones, Ptr3));
  EXPECT_EQ(Null3, ConstantExpr::getIntToPtr(
                       DL, ConstantInt::get(I64, 0xFFFFFFFF), Ptr3));
  EXPECT_EQ(Null3, ConstantExpr::getIntToPtr(
                       DL, ConstantInt::getAllOnesValue(I64), Ptr3));
  // i8 -1 zero extends to 0xFF, which is not null.
  Constant *I8Ones = ConstantInt::getAllOnesValue(I8);
  EXPECT_EQ(ConstantExpr::getIntToPtr(I8Ones, Ptr3),
            ConstantExpr::getIntToPtr(DL, I8Ones, Ptr3));

  // ptrtoint and ptrtoaddr of null give the bits of null.
  EXPECT_EQ(I32Ones, ConstantExpr::getPtrToInt(DL, Null3, I32));
  EXPECT_EQ(ConstantInt::get(I64, 0xFFFFFFFF),
            ConstantExpr::getPtrToInt(DL, Null3, I64));
  EXPECT_EQ(ConstantInt::get(I8, 0xFF),
            ConstantExpr::getPtrToInt(DL, Null3, I8));
  EXPECT_EQ(I32Ones, ConstantExpr::getPtrToAddr(DL, Null3, I32));
  // ptrtoaddr gives the address bits only.
  Constant *Null5 = ConstantPointerNull::get(PointerType::get(Context, 5));
  EXPECT_EQ(ConstantInt::getAllOnesValue(I16),
            ConstantExpr::getPtrToAddr(DL, Null5, I16));
  EXPECT_EQ(I32Ones, ConstantExpr::getPtrToInt(DL, Null5, I32));
  // ptrtoint and ptrtoaddr of the zero pointer give zero.
  EXPECT_EQ(I32Zero, ConstantExpr::getPtrToInt(DL, Zero3, I32));
  EXPECT_EQ(I32Zero, ConstantExpr::getPtrToAddr(DL, Zero3, I32));

  // Other values fold as without a DataLayout.
  Constant *I32Five = ConstantInt::get(I32, 5);
  Constant *Five3 = ConstantExpr::getIntToPtr(I32Five, Ptr3);
  EXPECT_EQ(Five3, ConstantExpr::getIntToPtr(DL, I32Five, Ptr3));
  EXPECT_EQ(ConstantExpr::getPtrToInt(Five3, I32),
            ConstantExpr::getPtrToInt(DL, Five3, I32));

  // The null pointer of address space 0 is zero.
  EXPECT_EQ(Null0, ConstantExpr::getIntToPtr(DL, I64Zero, Ptr0));
  EXPECT_EQ(Null0, ConstantExpr::getIntToPtr(DL, I32Zero, Ptr0));
  EXPECT_EQ(I64Zero, ConstantExpr::getPtrToInt(DL, Null0, I64));
  EXPECT_EQ(I64Zero, ConstantExpr::getPtrToAddr(DL, Null0, I64));

  // Splats fold like their scalar value.
  for (ElementCount EC :
       {ElementCount::getFixed(2), ElementCount::getScalable(2)}) {
    Type *VecI32 = VectorType::get(I32, EC);
    Type *VecPtr3 = VectorType::get(Ptr3, EC);
    Constant *VecNull3 = ConstantPointerNull::get(VecPtr3);
    Constant *VecI32Zero = Constant::getNullValue(VecI32);
    Constant *VecI32Ones = Constant::getAllOnesValue(VecI32);

    // The zero pointer of a vector is a splat of the scalar zero pointer.
    Constant *VecZero3 = ConstantExpr::getIntToPtr(DL, VecI32Zero, VecPtr3);
    EXPECT_EQ(ConstantVector::getSplat(EC, Zero3), VecZero3);
    EXPECT_EQ(VecNull3, ConstantExpr::getIntToPtr(DL, VecI32Ones, VecPtr3));
    EXPECT_EQ(VecI32Ones, ConstantExpr::getPtrToInt(DL, VecNull3, VecI32));
    EXPECT_EQ(VecI32Zero, ConstantExpr::getPtrToInt(DL, VecZero3, VecI32));
    // The elements of a zeroinitializer are null pointers.
    EXPECT_EQ(VecI32Ones, ConstantExpr::getPtrToInt(
                              DL, ConstantAggregateZero::get(VecPtr3), VecI32));
  }

  // Vectors with different elements fold each element.
  Type *V2I32 = FixedVectorType::get(I32, 2);
  Type *V2Ptr3 = FixedVectorType::get(Ptr3, 2);
  Constant *V2I32Mixed = ConstantVector::get({I32Zero, I32Ones});
  Constant *V2Ptr3Mixed = ConstantVector::get({Zero3, Null3});
  EXPECT_EQ(V2Ptr3Mixed, ConstantExpr::getIntToPtr(DL, V2I32Mixed, V2Ptr3));
  EXPECT_EQ(V2I32Mixed, ConstantExpr::getPtrToInt(DL, V2Ptr3Mixed, V2I32));
  Constant *I32Poison = PoisonValue::get(I32);
  EXPECT_EQ(ConstantVector::get({Zero3, PoisonValue::get(Ptr3)}),
            ConstantExpr::getIntToPtr(
                DL, ConstantVector::get({I32Zero, I32Poison}), V2Ptr3));
  // Also the elements of a constant expression. The first element of this
  // getelementptr is null.
  Constant *V2Ptr3Gep = ConstantExpr::getPtrAdd(
      Null3, ConstantVector::get({I32Zero, ConstantInt::get(I32, 4)}));
  ASSERT_TRUE(isa<ConstantExpr>(V2Ptr3Gep));
  EXPECT_EQ(
      I32Ones,
      ConstantExpr::getPtrToInt(DL, V2Ptr3Gep, V2I32)->getAggregateElement(0U));

  // getCast folds the same casts, and forwards the others.
  EXPECT_EQ(Zero3,
            ConstantExpr::getCast(DL, Instruction::IntToPtr, I32Zero, Ptr3));
  EXPECT_EQ(I32Ones,
            ConstantExpr::getCast(DL, Instruction::PtrToInt, Null3, I32));
  EXPECT_EQ(I32Ones,
            ConstantExpr::getCast(DL, Instruction::PtrToAddr, Null3, I32));
  EXPECT_EQ(ConstantExpr::getAddrSpaceCast(Null3, Ptr0),
            ConstantExpr::getCast(DL, Instruction::AddrSpaceCast, Null3, Ptr0));
}

TEST(ConstantsTest, PtrAddCAPI) {
  LLVMContext Context;
  DataLayout DL;
  Module M("", Context);

  Type *I8 = Type::getInt8Ty(Context);
  Type *I32 = Type::getInt32Ty(Context);
  Type *I64 = Type::getInt64Ty(Context);
  Constant *Ptr = M.getOrInsertGlobal("dummy", I8);
  Constant *PtrToInt = ConstantExpr::getPtrToInt(Ptr, I64);
  Constant *I64_1 = ConstantInt::get(I64, 1);

  EXPECT_EQ(
      unwrap(LLVMConstPtrAdd(wrap(Ptr), wrap(I64_1), LLVMGEPFlagNUW)),
      ConstantExpr::getPtrAdd(Ptr, I64_1, GEPNoWrapFlags::noUnsignedWrap()));

  LLVMValueRef Indices[1] = {wrap(I64_1)};
  EXPECT_EQ(unwrap(LLVMConstPtrAddFromIndices(wrap(&DL), wrap(I32), wrap(Ptr),
                                              Indices, 1, LLVMGEPFlagInBounds)),
            ConstantExpr::getGetElementPtr(DL, I32, Ptr, I64_1,
                                           GEPNoWrapFlags::inBounds()));

  LLVMValueRef Indices2[1] = {wrap(PtrToInt)};
  EXPECT_EQ(unwrap(LLVMConstPtrAddFromIndices(wrap(&DL), wrap(I32), wrap(Ptr),
                                              Indices2, 1, 0)),
            nullptr);
}

TEST(ConstantsTest, RelocationInfo) {
  LLVMContext Context;
  Type *Int32Ty = Type::getInt32Ty(Context);
  Type *Int64Ty = Type::getInt64Ty(Context);
  PointerType *PtrTy = PointerType::getUnqual(Context);

  Module M("MyModule", Context);
  auto *GV1 =
      new GlobalVariable(M, Int32Ty, false, GlobalValue::ExternalLinkage,
                         ConstantInt::get(Int32Ty, 1), "g1");
  auto *GV2 =
      new GlobalVariable(M, Int32Ty, false, GlobalValue::ExternalLinkage,
                         ConstantInt::get(Int32Ty, 2), "g2");
  GV1->setDSOLocal(true);
  GV2->setDSOLocal(true);

  Constant *Zero = ConstantInt::get(Int32Ty, 0);
  EXPECT_FALSE(Zero->needsRelocation());
  EXPECT_FALSE(Zero->needsDynamicRelocation());

  // Relative pointer between two dso_local globals is a LocalRelocation.
  Constant *LocalReloc =
      ConstantExpr::getSub(ConstantExpr::getPtrToInt(GV1, Int64Ty),
                           ConstantExpr::getPtrToInt(GV2, Int64Ty));
  EXPECT_TRUE(LocalReloc->needsRelocation());
  EXPECT_FALSE(LocalReloc->needsDynamicRelocation());

  // Direct global reference is a GlobalRelocation.
  EXPECT_TRUE(GV1->needsRelocation());
  EXPECT_TRUE(GV1->needsDynamicRelocation());

  Constant *StructLocalFirst =
      ConstantStruct::getAnon(Context, {LocalReloc, GV1});
  EXPECT_TRUE(StructLocalFirst->needsRelocation());
  EXPECT_TRUE(StructLocalFirst->needsDynamicRelocation());

  Constant *StructGlobalFirst =
      ConstantStruct::getAnon(Context, {GV1, LocalReloc});
  EXPECT_TRUE(StructGlobalFirst->needsRelocation());
  EXPECT_TRUE(StructGlobalFirst->needsDynamicRelocation());

  Constant *ArrayInt =
      ConstantArray::get(ArrayType::get(Int32Ty, 2), {Zero, Zero});
  EXPECT_FALSE(ArrayInt->needsRelocation());
  EXPECT_FALSE(ArrayInt->needsDynamicRelocation());

  Constant *ArrayGV = ConstantArray::get(ArrayType::get(PtrTy, 2), {GV1, GV2});
  EXPECT_TRUE(ArrayGV->needsRelocation());
  EXPECT_TRUE(ArrayGV->needsDynamicRelocation());
}

} // end anonymous namespace
