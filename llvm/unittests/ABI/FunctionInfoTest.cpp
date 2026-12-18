//===- FunctionInfoTest.cpp - ArgInfo and FunctionInfo unit tests ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Allocator.h"
#include "gtest/gtest.h"
#include <optional>

namespace {

using ABIType = llvm::abi::Type;
using llvm::abi::ArgEntry;
using llvm::abi::ArgInfo;
using llvm::abi::FieldInfo;
using llvm::abi::FunctionInfo;
using llvm::abi::StructPacking;
using llvm::abi::TypeBuilder;

class FunctionInfoTest : public ::testing::Test {
protected:
  llvm::BumpPtrAllocator Alloc;
  TypeBuilder TB;
  const ABIType *I32;
  const ABIType *I64;
  /// A two-i64 record: the shape a classifier coerces a 16-byte struct to when
  /// it lands in two registers, and so the shape a rewriter may flatten.
  const ABIType *TwoI64;

  FunctionInfoTest()
      : TB(Alloc), I32(TB.getIntegerType(32, llvm::Align(4), /*Signed=*/true)),
        I64(TB.getIntegerType(64, llvm::Align(8), /*Signed=*/true)),
        TwoI64(TB.getRecordType({FieldInfo(I64, 0), FieldInfo(I64, 64)},
                                llvm::TypeSize::getFixed(128), llvm::Align(8),
                                /*UnadjustedAlign=*/llvm::Align(8),
                                StructPacking::Default)) {}
};

TEST_F(FunctionInfoTest, DirectCanBeFlattenedByDefault) {
  EXPECT_TRUE(ArgInfo::getDirect().getCanBeFlattened());
  EXPECT_TRUE(ArgInfo::getDirect(TwoI64).getCanBeFlattened());
  EXPECT_TRUE(ArgInfo::getDirect(I64, /*Offset=*/8).getCanBeFlattened());
}

TEST_F(FunctionInfoTest, SetCanBeFlattenedRoundTrips) {
  ArgInfo Info = ArgInfo::getDirect(TwoI64);
  EXPECT_EQ(&Info.setCanBeFlattened(false), &Info);
  EXPECT_FALSE(Info.getCanBeFlattened());
  // Clearing the flag leaves the rest of the classification alone.
  EXPECT_TRUE(Info.isDirect());
  EXPECT_EQ(Info.getCoerceToType(), TwoI64);
  EXPECT_EQ(Info.getDirectOffset(), 0u);

  Info.setCanBeFlattened(true);
  EXPECT_TRUE(Info.getCanBeFlattened());
}

TEST_F(FunctionInfoTest, GetDirectTakesCanBeFlattened) {
  // The spelling a classifier uses to keep an aggregate in one piece.
  ArgInfo Info = ArgInfo::getDirect(TwoI64, /*Offset=*/0, std::nullopt,
                                    /*CanBeFlattened=*/false);
  EXPECT_TRUE(Info.isDirect());
  EXPECT_EQ(Info.getCoerceToType(), TwoI64);
  EXPECT_EQ(Info.getDirectOffset(), 0u);
  EXPECT_FALSE(Info.getCanBeFlattened());

  EXPECT_TRUE(ArgInfo::getDirect(TwoI64, /*Offset=*/0, std::nullopt,
                                 /*CanBeFlattened=*/true)
                  .getCanBeFlattened());
}

TEST_F(FunctionInfoTest, CanBeFlattenedSurvivesFunctionInfo) {
  std::unique_ptr<FunctionInfo> FI =
      FunctionInfo::create(llvm::CallingConv::C, TwoI64, {TwoI64, I32});
  // Both spellings that clear the flag land in the same place.
  FI->getReturnInfo() = ArgInfo::getDirect(TwoI64, /*Offset=*/0, std::nullopt,
                                           /*CanBeFlattened=*/false);
  FI->getArgInfo(0).Info = ArgInfo::getDirect(TwoI64).setCanBeFlattened(false);
  FI->getArgInfo(1).Info = ArgInfo::getDirect(I32);

  const FunctionInfo &ConstFI = *FI;
  EXPECT_FALSE(ConstFI.getReturnInfo().getCanBeFlattened());
  EXPECT_FALSE(ConstFI.arguments()[0].Info.getCanBeFlattened());
  EXPECT_TRUE(ConstFI.arguments()[1].Info.getCanBeFlattened());

  // The flag rides along with the rest of the classification on copy.
  ArgEntry Copy = ConstFI.getArgInfo(0);
  EXPECT_FALSE(Copy.Info.getCanBeFlattened());
}

TEST_F(FunctionInfoTest, IndirectAliasedCarriesAddrSpaceAndAlign) {
  ArgInfo Info = ArgInfo::getIndirectAliased(llvm::Align(8), /*AddrSpace=*/5,
                                             /*Realign=*/true);
  EXPECT_TRUE(Info.isIndirectAliased());
  // Aliased is its own kind, distinct from a plain indirect.
  EXPECT_FALSE(Info.isIndirect());
  EXPECT_EQ(Info.getIndirectAlign(), llvm::Align(8));
  EXPECT_EQ(Info.getIndirectAddrSpace(), 5u);
  EXPECT_TRUE(Info.getIndirectRealign());
}

TEST_F(FunctionInfoTest, IndirectAliasedDefaultsToNoRealign) {
  ArgInfo Info = ArgInfo::getIndirectAliased(llvm::Align(4), /*AddrSpace=*/0);
  EXPECT_TRUE(Info.isIndirectAliased());
  EXPECT_FALSE(Info.getIndirectRealign());
}

TEST_F(FunctionInfoTest, PlainIndirectIsNotAliased) {
  ArgInfo Info = ArgInfo::getIndirect(llvm::Align(8), /*ByVal=*/true);
  EXPECT_TRUE(Info.isIndirect());
  EXPECT_FALSE(Info.isIndirectAliased());
  EXPECT_TRUE(Info.getIndirectByVal());
}

TEST_F(FunctionInfoTest, IndirectAliasedSurvivesFunctionInfo) {
  std::unique_ptr<FunctionInfo> FI =
      FunctionInfo::create(llvm::CallingConv::C, TwoI64, {TwoI64});
  FI->getArgInfo(0).Info =
      ArgInfo::getIndirectAliased(llvm::Align(8), /*AddrSpace=*/5);

  const ArgInfo &Info =
      static_cast<const FunctionInfo &>(*FI).getArgInfo(0).Info;
  EXPECT_TRUE(Info.isIndirectAliased());
  EXPECT_EQ(Info.getIndirectAddrSpace(), 5u);
  EXPECT_EQ(Info.getIndirectAlign(), llvm::Align(8));
}

TEST_F(FunctionInfoTest, ExpandKind) {
  ArgInfo Info = ArgInfo::getExpand();
  EXPECT_EQ(Info.getKind(), ArgInfo::Expand);
  EXPECT_TRUE(Info.isExpand());
  EXPECT_FALSE(Info.isDirect());
  EXPECT_FALSE(Info.isExtend());
  EXPECT_FALSE(Info.isIndirect());
  EXPECT_FALSE(Info.isIndirectAliased());
  EXPECT_FALSE(Info.isIgnore());
  EXPECT_FALSE(Info.isCoerceAndExpand());
}

TEST_F(FunctionInfoTest, InRegDefaultsAndRoundTrip) {
  ArgInfo Direct = ArgInfo::getDirect(TwoI64, /*Offset=*/0, std::nullopt,
                                      /*CanBeFlattened=*/false);
  EXPECT_FALSE(Direct.isInReg());
  EXPECT_EQ(&Direct.setInReg(true), &Direct);
  EXPECT_TRUE(Direct.isInReg());
  EXPECT_EQ(Direct.getCoerceToType(), TwoI64);
  EXPECT_FALSE(Direct.getCanBeFlattened());
  Direct.setInReg(false);
  EXPECT_FALSE(Direct.isInReg());

  ArgInfo Ext = ArgInfo::getExtend(I32);
  EXPECT_FALSE(Ext.isInReg());
  EXPECT_EQ(&Ext.setInReg(true), &Ext);
  EXPECT_TRUE(Ext.isInReg());
  EXPECT_TRUE(Ext.isSignExt());
  Ext.setInReg(false);
  EXPECT_FALSE(Ext.isInReg());

  ArgInfo Ind =
      ArgInfo::getIndirect(llvm::Align(8), /*ByVal=*/false, /*AddrSpace=*/2);
  EXPECT_FALSE(Ind.isInReg());
  EXPECT_EQ(&Ind.setInReg(true), &Ind);
  EXPECT_TRUE(Ind.isInReg());
  EXPECT_EQ(Ind.getIndirectAlign(), llvm::Align(8));
  EXPECT_EQ(Ind.getIndirectAddrSpace(), 2u);
  EXPECT_FALSE(Ind.getIndirectByVal());
  Ind.setInReg(false);
  EXPECT_FALSE(Ind.isInReg());
}

TEST_F(FunctionInfoTest, SRetAfterThisDefaultsAndRoundTrip) {
  ArgInfo Ind =
      ArgInfo::getIndirect(llvm::Align(8), /*ByVal=*/false, /*AddrSpace=*/3);
  EXPECT_FALSE(Ind.isSRetAfterThis());
  EXPECT_EQ(&Ind.setSRetAfterThis(true), &Ind);
  EXPECT_TRUE(Ind.isSRetAfterThis());
  EXPECT_EQ(Ind.getIndirectAlign(), llvm::Align(8));
  EXPECT_EQ(Ind.getIndirectAddrSpace(), 3u);
  EXPECT_FALSE(Ind.getIndirectByVal());
  EXPECT_FALSE(Ind.isInReg());

  Ind.setInReg(true);
  EXPECT_TRUE(Ind.isSRetAfterThis());
  EXPECT_TRUE(Ind.isInReg());

  Ind.setSRetAfterThis(false);
  EXPECT_FALSE(Ind.isSRetAfterThis());
  EXPECT_TRUE(Ind.isInReg());
}

TEST_F(FunctionInfoTest, FunctionInfoIsInstanceMethod) {
  std::unique_ptr<FunctionInfo> DefaultFI =
      FunctionInfo::create(llvm::CallingConv::C, I32, {I64});
  EXPECT_FALSE(DefaultFI->isInstanceMethod());

  std::unique_ptr<FunctionInfo> MethodFI = FunctionInfo::create(
      llvm::CallingConv::C, TwoI64, {I64, I32}, llvm::abi::RequiredArgs::All,
      /*IsInstanceMethod=*/true);
  EXPECT_TRUE(MethodFI->isInstanceMethod());
  EXPECT_FALSE(MethodFI->isVariadic());

  std::unique_ptr<FunctionInfo> VarArgMethodFI = FunctionInfo::create(
      llvm::CallingConv::C, TwoI64, {I64, I32}, llvm::abi::RequiredArgs(1),
      /*IsInstanceMethod=*/true);
  EXPECT_TRUE(VarArgMethodFI->isInstanceMethod());
  EXPECT_TRUE(VarArgMethodFI->isVariadic());
  EXPECT_EQ(VarArgMethodFI->getNumRequiredArgs(), 1u);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG)
TEST_F(FunctionInfoTest, CanBeFlattenedIsDirectOnly) {
  EXPECT_DEATH((void)ArgInfo::getIgnore().getCanBeFlattened(), "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getExpand().getCanBeFlattened(), "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getExtend(I32).getCanBeFlattened(),
               "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getIndirect(llvm::Align(8), /*ByVal=*/true)
                   .getCanBeFlattened(),
               "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getIgnore().setCanBeFlattened(false),
               "Invalid Kind");
}

TEST_F(FunctionInfoTest, InRegKindAssertions) {
  EXPECT_DEATH((void)ArgInfo::getIgnore().isInReg(), "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getExpand().isInReg(), "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getIndirectAliased(llvm::Align(8), 0).isInReg(),
               "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getCoerceAndExpand(TwoI64, TwoI64).isInReg(),
               "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getExpand().setInReg(true), "Invalid Kind");
}

TEST_F(FunctionInfoTest, SRetAfterThisIsIndirectOnly) {
  EXPECT_DEATH((void)ArgInfo::getDirect().isSRetAfterThis(), "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getExtend(I32).isSRetAfterThis(), "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getIgnore().isSRetAfterThis(), "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getExpand().isSRetAfterThis(), "Invalid Kind");
  EXPECT_DEATH(
      (void)ArgInfo::getIndirectAliased(llvm::Align(8), 0).isSRetAfterThis(),
      "Invalid Kind");
  EXPECT_DEATH((void)ArgInfo::getDirect().setSRetAfterThis(true),
               "Invalid Kind");
}

TEST_F(FunctionInfoTest, IndirectAliasedHasNoByVal) {
  EXPECT_DEATH(
      (void)ArgInfo::getIndirectAliased(llvm::Align(8), /*AddrSpace=*/0)
          .getIndirectByVal(),
      "Invalid Kind");
}
#endif

} // namespace
