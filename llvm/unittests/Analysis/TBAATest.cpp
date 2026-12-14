//===--- TBAATest.cpp - Mixed TBAA unit tests -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/CommandLine.h"
#include "gtest/gtest.h"

namespace llvm {
namespace {

class TBAATest : public testing::Test {
protected:
  TBAATest() : M("TBAATest", C), MD(C) {}

  LLVMContext C;
  Module M;
  MDBuilder MD;
};

static StoreInst *getFunctionWithSingleStore(Module *M, StringRef Name) {
  auto &C = M->getContext();
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(C), {});
  auto *F = Function::Create(FTy, Function::ExternalLinkage, Name, M);
  auto *BB = BasicBlock::Create(C, "entry", F);
  auto *IntType = Type::getInt32Ty(C);
  auto *PtrType = PointerType::get(C, 0);
  auto *SI = new StoreInst(ConstantInt::get(IntType, 42),
                           ConstantPointerNull::get(PtrType), BB);
  ReturnInst::Create(C, nullptr, BB);

  return SI;
}

TEST_F(TBAATest, checkVerifierBehaviorForOldTBAA) {
  auto *SI = getFunctionWithSingleStore(&M, "f1");
  auto *F = SI->getFunction();

  // C++ unit test case to avoid going through the auto upgrade logic.
  auto *RootMD = MD.createTBAARoot("Simple C/C++ TBAA");
  auto *MD1 = MD.createTBAANode("omnipotent char", RootMD);
  auto *MD2 = MD.createTBAANode("int", MD1);
  SI->setMetadata(LLVMContext::MD_tbaa, MD2);

  SmallVector<char, 0> ErrorMsg;
  raw_svector_ostream Outs(ErrorMsg);

  StringRef ExpectedFailureMsg(
      "Old-style TBAA is no longer allowed, use struct-path TBAA instead");

  EXPECT_TRUE(verifyFunction(*F, &Outs));
  EXPECT_TRUE(StringRef(ErrorMsg.begin(), ErrorMsg.size())
                  .starts_with(ExpectedFailureMsg));
}

TEST_F(TBAATest, checkTBAAMerging) {
  auto *SI = getFunctionWithSingleStore(&M, "f2");
  auto *F = SI->getFunction();

  auto *RootMD = MD.createTBAARoot("tbaa-root");
  auto *MD1 = MD.createTBAANode("scalar-a", RootMD);
  auto *StructTag1 = MD.createTBAAStructTagNode(MD1, MD1, 0);
  auto *MD2 = MD.createTBAANode("scalar-b", RootMD);
  auto *StructTag2 = MD.createTBAAStructTagNode(MD2, MD2, 0);

  auto *GenericMD = MDNode::getMostGenericTBAA(StructTag1, StructTag2);

  EXPECT_EQ(GenericMD, nullptr);

  // Despite GenericMD being nullptr, we expect the setMetadata call to be well
  // defined and produce a well-formed function.
  SI->setMetadata(LLVMContext::MD_tbaa, GenericMD);

  EXPECT_TRUE(!verifyFunction(*F));
}

TEST_F(TBAATest, AdjustAccessWithinField) {
  auto *Ty = MD.createTBAAScalarTypeNode("long", MD.createTBAARoot("root"));
  auto *Tag = MD.createTBAAStructTagNode(Ty, Ty, 0);
  AAMDNodes AA;
  AA.TBAAStruct = MDNode::get(
      C,
      {ConstantAsMetadata::get(ConstantInt::get(Type::getInt64Ty(C), 0)),
       ConstantAsMetadata::get(ConstantInt::get(Type::getInt64Ty(C), 8)), Tag});
  EXPECT_EQ(AA.adjustForAccess(4).TBAA, Tag);
  EXPECT_EQ(AA.adjustForAccess(8).TBAA, Tag);
  EXPECT_EQ(AA.adjustForAccess(12).TBAA, nullptr);
}

TEST_F(TBAATest, extendToTBAAStruct) {
  // A 16-byte { double, float } copy: fields at [0, 8) and [8, 12), with
  // 4 bytes of tail padding.
  auto *Root = MD.createTBAARoot("Simple C++ TBAA");
  auto *Double = MD.createTBAAScalarTypeNode("double", Root);
  auto *Float = MD.createTBAAScalarTypeNode("float", Root);
  MDNode *DoubleTag = MD.createTBAAStructTagNode(Double, Double, 0);
  MDNode *FloatTag = MD.createTBAAStructTagNode(Float, Float, 0);
  MDNode *Struct =
      MD.createTBAAStructNode({{0, 8, DoubleTag}, {8, 4, FloatTag}});
  AAMDNodes AA;
  AA.TBAAStruct = Struct;

  // Unknown or zero length.
  EXPECT_EQ(AA.extendTo(std::nullopt).TBAAStruct, nullptr);
  EXPECT_EQ(AA.extendTo(0, 16).TBAAStruct, nullptr);

  // Same length: kept, including the trailing padding when PrevLen is known.
  EXPECT_EQ(AA.extendTo(16, 16).TBAAStruct, Struct);
  EXPECT_EQ(AA.extendTo(12).TBAAStruct, Struct);
  // Without PrevLen, the bytes past the last field may be newly added.
  EXPECT_EQ(AA.extendTo(16).TBAAStruct, nullptr);

  // Growing the access: the new bytes would be read as padding.
  EXPECT_EQ(AA.extendTo(32, 16).TBAAStruct, nullptr);
  EXPECT_EQ(AA.extendTo(32).TBAAStruct, nullptr);

  // Shrinking the access: fields past the end are dropped, and a field that
  // straddles the end is truncated.
  EXPECT_EQ(AA.extendTo(8, 16).TBAAStruct,
            MD.createTBAAStructNode({{0, 8, DoubleTag}}));
  EXPECT_EQ(AA.extendTo(4, 16).TBAAStruct,
            MD.createTBAAStructNode({{0, 4, DoubleTag}}));
  EXPECT_EQ(AA.extendTo(10).TBAAStruct,
            MD.createTBAAStructNode({{0, 8, DoubleTag}, {8, 2, FloatTag}}));

  // Non-constant sizes: kept only if the size is the same value as before.
  auto *I64 = Type::getInt64Ty(C);
  auto *F =
      Function::Create(FunctionType::get(Type::getVoidTy(C), {I64, I64}, false),
                       Function::ExternalLinkage, "f", M);
  Value *N = F->getArg(0), *K = F->getArg(1);
  EXPECT_EQ(AA.extendTo(N, N).TBAAStruct, Struct);
  EXPECT_EQ(AA.extendTo(N, K).TBAAStruct, nullptr);
  EXPECT_EQ(AA.extendTo(N).TBAAStruct, nullptr);
  EXPECT_EQ(AA.extendTo(N, ConstantInt::get(I64, 16)).TBAAStruct, nullptr);
  EXPECT_EQ(AA.extendTo(ConstantInt::get(I64, 16), ConstantInt::get(I64, 16))
                .TBAAStruct,
            Struct);
}

TEST_F(TBAATest, EnzymeTrueTypeOperations) {
  auto *I64 = Type::getInt64Ty(C);
  auto *I32 = Type::getInt32Ty(C);
  auto MakeTrueType =
      [&](std::initializer_list<std::pair<const char *, uint64_t>> Entries) {
        SmallVector<Metadata *, 8> Ops;
        for (auto [Ty, Off] : Entries) {
          Ops.push_back(MDString::get(C, Ty));
          Ops.push_back(ConstantAsMetadata::get(ConstantInt::get(I64, Off)));
        }
        return MDNode::get(C, Ops);
      };

  MDNode *Double = MakeTrueType({{"Float@double", 0}});
  MDNode *Int = MakeTrueType({{"Integer", 0}});
  MDNode *Mixed = MakeTrueType({{"Float@double", 0}, {"Integer", 8}});
  MDNode *ThreeRun =
      MakeTrueType({{"Float@double", 0}, {"Integer", 8}, {"Float@double", 16}});

  // shiftEnzymeTrueType
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Double, 0), Double);
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Double, 8), Double);
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Double, std::nullopt), Double);
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Mixed, 0), Mixed);
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Mixed, 4),
            MakeTrueType({{"Float@double", 0}, {"Integer", 4}}));
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Mixed, 8), Int);
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Mixed, 12), Int);
  EXPECT_EQ(AAMDNodes::shiftEnzymeTrueType(Mixed, std::nullopt), nullptr);

  // extendToEnzymeTrueType
  AAMDNodes AADouble;
  AADouble.EnzymeTrueType = Double;
  EXPECT_EQ(AADouble.extendTo(uint64_t(0)).EnzymeTrueType, nullptr);
  EXPECT_EQ(AADouble.extendTo(std::nullopt).EnzymeTrueType, Double);
  EXPECT_EQ(AADouble.extendTo(uint64_t(64)).EnzymeTrueType, Double);
  EXPECT_EQ(AADouble.extendTo(8, 16).EnzymeTrueType, Double);
  EXPECT_EQ(AADouble.extendTo(32, 16).EnzymeTrueType, nullptr);

  AAMDNodes AAMixed;
  AAMixed.EnzymeTrueType = Mixed;
  EXPECT_EQ(AAMixed.extendTo(0, 16).EnzymeTrueType, nullptr);
  EXPECT_EQ(AAMixed.extendTo(16, 16).EnzymeTrueType, Mixed);
  EXPECT_EQ(AAMixed.extendTo(12, 16).EnzymeTrueType, Mixed);
  EXPECT_EQ(AAMixed.extendTo(8, 16).EnzymeTrueType, Double);
  EXPECT_EQ(AAMixed.extendTo(4, 16).EnzymeTrueType, Double);
  EXPECT_EQ(AAMixed.extendTo(32, 16).EnzymeTrueType, nullptr);
  EXPECT_EQ(AAMixed.extendTo(16).EnzymeTrueType, nullptr);
  EXPECT_EQ(AAMixed.extendTo(8).EnzymeTrueType, Double);

  auto *F =
      Function::Create(FunctionType::get(Type::getVoidTy(C), {I64, I64}, false),
                       Function::ExternalLinkage, "enzyme_ext", M);
  Value *N = F->getArg(0), *K = F->getArg(1);
  EXPECT_EQ(AAMixed.extendTo(N, N).EnzymeTrueType, Mixed);
  EXPECT_EQ(AAMixed.extendTo(N, K).EnzymeTrueType, nullptr);
  EXPECT_EQ(AAMixed.extendTo(N).EnzymeTrueType, nullptr);
  EXPECT_EQ(AADouble.extendTo(N).EnzymeTrueType, Double);

  // repeatEnzymeTrueType
  EXPECT_EQ(AAMDNodes::repeatEnzymeTrueType(Double, 8, std::nullopt), Double);
  EXPECT_EQ(AAMDNodes::repeatEnzymeTrueType(Double, 8, 64), Double);
  EXPECT_EQ(AAMDNodes::repeatEnzymeTrueType(Mixed, 16, std::nullopt), nullptr);
  EXPECT_EQ(AAMDNodes::repeatEnzymeTrueType(Mixed, 16, 24), nullptr);
  EXPECT_EQ(AAMDNodes::repeatEnzymeTrueType(Mixed, 16, 32),
            MakeTrueType({{"Float@double", 0},
                          {"Integer", 8},
                          {"Float@double", 16},
                          {"Integer", 24}}));
  // Adjacent runs of the same type merge across iteration boundaries.
  EXPECT_EQ(AAMDNodes::repeatEnzymeTrueType(ThreeRun, 24, 48),
            MakeTrueType({{"Float@double", 0},
                          {"Integer", 8},
                          {"Float@double", 16},
                          {"Integer", 32},
                          {"Float@double", 40}}));

  // merge / combine / concat
  AAMDNodes AAEmpty;
  EXPECT_EQ(AADouble.merge(AADouble).EnzymeTrueType, Double);
  EXPECT_EQ(AADouble.merge(AAEmpty).EnzymeTrueType, nullptr);
  EXPECT_EQ(AADouble.merge(AAMixed).EnzymeTrueType, nullptr);
  EXPECT_EQ(AAMDNodes::combineEnzymeTrueType(Double, nullptr), Double);
  EXPECT_EQ(AAMDNodes::combineEnzymeTrueType(nullptr, Double), Double);
  EXPECT_EQ(AAMDNodes::combineEnzymeTrueType(Double, Double), Double);
  EXPECT_EQ(AAMDNodes::combineEnzymeTrueType(Double, Int), nullptr);
  EXPECT_EQ(AADouble.concat(AADouble).EnzymeTrueType, Double);
  EXPECT_EQ(AAMixed.concat(AAMixed).EnzymeTrueType, nullptr);

  // concatEnzymeTrueType
  EXPECT_EQ(
      AAMDNodes::concatEnzymeTrueType(
          {{8, 8, Int}, {0, 8, Double}, {24, 8, Int}, {16, 8, Double}}, 32),
      MakeTrueType({{"Float@double", 0},
                    {"Integer", 8},
                    {"Float@double", 16},
                    {"Integer", 24}}));
  // Gap (unannotated range) drops annotation.
  EXPECT_EQ(
      AAMDNodes::concatEnzymeTrueType({{0, 8, Double}, {8, 8, nullptr}}, 16),
      nullptr);
  // Overlapping agreeing vs conflicting ranges.
  EXPECT_EQ(
      AAMDNodes::concatEnzymeTrueType({{0, 8, Double}, {4, 8, Double}}, 12),
      Double);
  EXPECT_EQ(AAMDNodes::concatEnzymeTrueType({{0, 8, Double}, {4, 8, Int}}, 12),
            nullptr);

  // adjustForAccess
  EXPECT_EQ(AAMixed.adjustForAccess(0, 8).EnzymeTrueType, Double);
  EXPECT_EQ(AAMixed.adjustForAccess(8, 8).EnzymeTrueType, Int);
  EXPECT_EQ(AAMixed.adjustForAccess(4, 8).EnzymeTrueType,
            MakeTrueType({{"Float@double", 0}, {"Integer", 4}}));

  // Instruction::getAAMetadata / setAAMetadata with !enzyme_type &
  // !enzyme_stored_type
  auto *BB = BasicBlock::Create(C, "entry", F);
  auto *PtrTy = PointerType::get(C, 0);
  auto *NullPtr = ConstantPointerNull::get(PtrTy);
  auto *LD = new LoadInst(Type::getDoubleTy(C), NullPtr, "ld", BB);
  MDNode *EnzymeTypeDouble =
      MDNode::get(C, {MDString::get(C, "Unknown"),
                      ConstantAsMetadata::get(ConstantInt::getSigned(I32, -1)),
                      MDNode::get(C, {MDString::get(C, "Float@double")})});
  LD->setMetadata("enzyme_type", EnzymeTypeDouble);
  EXPECT_EQ(LD->getAAMetadata().EnzymeTrueType, Double);

  // Partial !enzyme_type on a 16-byte struct leaves bytes [8, 16) unknown.
  auto *PairTy = StructType::get(C, {Type::getDoubleTy(C), I64});
  auto *LDPair = new LoadInst(PairTy, NullPtr, "ldp", BB);
  MDNode *PartialType =
      MDNode::get(C, {MDString::get(C, "Unknown"),
                      ConstantAsMetadata::get(ConstantInt::getSigned(I32, 0)),
                      MDNode::get(C, {MDString::get(C, "Float@double")})});
  LDPair->setMetadata("enzyme_type", PartialType);
  EXPECT_EQ(LDPair->getAAMetadata().EnzymeTrueType, nullptr);

  // Complete !enzyme_type on a 16-byte struct converts to !enzyme_truetype.
  MDNode *CompletePairType =
      MDNode::get(C, {MDString::get(C, "Unknown"),
                      ConstantAsMetadata::get(ConstantInt::getSigned(I32, 0)),
                      MDNode::get(C, {MDString::get(C, "Float@double")}),
                      ConstantAsMetadata::get(ConstantInt::getSigned(I32, 8)),
                      MDNode::get(C, {MDString::get(C, "Integer")})});
  LDPair->setMetadata("enzyme_type", CompletePairType);
  EXPECT_EQ(LDPair->getAAMetadata().EnzymeTrueType, Mixed);

  // !enzyme_stored_type on StoreInst converts to !enzyme_truetype.
  auto *ST =
      new StoreInst(ConstantFP::get(Type::getDoubleTy(C), 0.0), NullPtr, BB);
  ST->setMetadata("enzyme_stored_type", EnzymeTypeDouble);
  EXPECT_EQ(ST->getAAMetadata().EnzymeTrueType, Double);

  // !enzyme_type on AllocaInst describes the allocation, not accessed bytes.
  auto *AI = new AllocaInst(Type::getDoubleTy(C), 0, "a", BB);
  AI->setMetadata("enzyme_type", EnzymeTypeDouble);
  EXPECT_EQ(AI->getAAMetadata().EnzymeTrueType, nullptr);

  // setAAMetadata sets and clears !enzyme_truetype.
  ST->setAAMetadata(AADouble);
  EXPECT_EQ(ST->getMetadata("enzyme_truetype"), Double);
  ST->setAAMetadata(AAMDNodes());
  EXPECT_EQ(ST->getMetadata("enzyme_truetype"), nullptr);

  ReturnInst::Create(C, nullptr, BB);
}

} // namespace
} // namespace llvm
