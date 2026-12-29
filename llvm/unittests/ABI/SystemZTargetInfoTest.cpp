//===- SystemZTargetInfoTest.cpp - SystemZ ABI unit tests ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/TargetInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Allocator.h"
#include "gtest/gtest.h"
#include <memory>

namespace {

using ABIType = llvm::abi::Type;
using llvm::abi::ArgInfo;
using llvm::abi::FunctionInfo;
using llvm::abi::TargetInfo;
using llvm::abi::TypeBuilder;

class SystemZTargetInfoTest : public ::testing::Test {
protected:
  llvm::BumpPtrAllocator Alloc;
  TypeBuilder TB;

  const ABIType *S1;
  const ABIType *U1;
  const ABIType *S8;
  const ABIType *U8;
  const ABIType *S16;
  const ABIType *U16;
  const ABIType *S32;
  const ABIType *U32;
  const ABIType *S33;
  const ABIType *U33;
  const ABIType *S64;
  const ABIType *U64;
  const ABIType *SBitInt7;
  const ABIType *UBitInt7;
  const ABIType *SBitInt63;
  const ABIType *UBitInt63;
  const ABIType *SBitInt64;
  const ABIType *UBitInt64;
  const ABIType *Void;

  SystemZTargetInfoTest()
      : TB(Alloc),
        S1(TB.getIntegerType(1, llvm::Align(1), /*Signed=*/true)),
        U1(TB.getIntegerType(1, llvm::Align(1), /*Signed=*/false)),
        S8(TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true)),
        U8(TB.getIntegerType(8, llvm::Align(1), /*Signed=*/false)),
        S16(TB.getIntegerType(16, llvm::Align(2), /*Signed=*/true)),
        U16(TB.getIntegerType(16, llvm::Align(2), /*Signed=*/false)),
        S32(TB.getIntegerType(32, llvm::Align(4), /*Signed=*/true)),
        U32(TB.getIntegerType(32, llvm::Align(4), /*Signed=*/false)),
        S33(TB.getIntegerType(33, llvm::Align(8), /*Signed=*/true)),
        U33(TB.getIntegerType(33, llvm::Align(8), /*Signed=*/false)),
        S64(TB.getIntegerType(64, llvm::Align(8), /*Signed=*/true)),
        U64(TB.getIntegerType(64, llvm::Align(8), /*Signed=*/false)),
        SBitInt7(TB.getIntegerType(7, llvm::Align(1), /*Signed=*/true,
                                   /*IsBitInt=*/true)),
        UBitInt7(TB.getIntegerType(7, llvm::Align(1), /*Signed=*/false,
                                   /*IsBitInt=*/true)),
        SBitInt63(TB.getIntegerType(63, llvm::Align(8), /*Signed=*/true,
                                    /*IsBitInt=*/true)),
        UBitInt63(TB.getIntegerType(63, llvm::Align(8), /*Signed=*/false,
                                    /*IsBitInt=*/true)),
        SBitInt64(TB.getIntegerType(64, llvm::Align(8), /*Signed=*/true,
                                    /*IsBitInt=*/true)),
        UBitInt64(TB.getIntegerType(64, llvm::Align(8), /*Signed=*/false,
                                    /*IsBitInt=*/true)),
        Void(TB.getVoidType()) {}

  std::unique_ptr<TargetInfo> makeTargetInfo() {
    return llvm::abi::createSystemZTargetInfo(TB);
  }

  ArgInfo classifyArg(const ABIType *Ty) {
    auto TI = makeTargetInfo();
    auto FI =
        FunctionInfo::create(llvm::CallingConv::C, Void, {Ty});
    TI->computeInfo(*FI);
    return FI->getArgInfo(0).Info;
  }

  ArgInfo classifyReturn(const ABIType *Ty) {
    auto TI = makeTargetInfo();
    auto FI = FunctionInfo::create(llvm::CallingConv::C, Ty, {});
    TI->computeInfo(*FI);
    return FI->getReturnInfo();
  }
};

static void expectExtend(const ArgInfo &Info, const ABIType *Ty,
                         bool IsSigned) {
  EXPECT_TRUE(Info.isExtend());
  EXPECT_EQ(Info.isSignExt(), IsSigned);
  EXPECT_EQ(Info.isZeroExt(), !IsSigned);
  EXPECT_EQ(Info.getCoerceToType(), Ty);
}

static void expectDirect(const ArgInfo &Info) {
  EXPECT_TRUE(Info.isDirect());
  EXPECT_EQ(Info.getCoerceToType(), nullptr);
}

TEST_F(SystemZTargetInfoTest, SignedNarrowArgsExtend) {
  for (const ABIType *Ty : {S1, S8, S16, S32, S33})
    expectExtend(classifyArg(Ty), Ty, /*IsSigned=*/true);
}

TEST_F(SystemZTargetInfoTest, UnsignedNarrowArgsExtend) {
  for (const ABIType *Ty : {U1, U8, U16, U32, U33})
    expectExtend(classifyArg(Ty), Ty, /*IsSigned=*/false);
}

TEST_F(SystemZTargetInfoTest, SignedNarrowReturnsExtend) {
  for (const ABIType *Ty : {S1, S8, S16, S32, S33})
    expectExtend(classifyReturn(Ty), Ty, /*IsSigned=*/true);
}

TEST_F(SystemZTargetInfoTest, UnsignedNarrowReturnsExtend) {
  for (const ABIType *Ty : {U1, U8, U16, U32, U33})
    expectExtend(classifyReturn(Ty), Ty, /*IsSigned=*/false);
}

TEST_F(SystemZTargetInfoTest, Int64ArgsAndReturnsAreDirect) {
  for (const ABIType *Ty : {S64, U64}) {
    expectDirect(classifyArg(Ty));
    expectDirect(classifyReturn(Ty));
  }
}

TEST_F(SystemZTargetInfoTest, NarrowBitIntArgsAndReturnsExtend) {
  for (const ABIType *Ty : {SBitInt7, SBitInt63}) {
    expectExtend(classifyArg(Ty), Ty, /*IsSigned=*/true);
    expectExtend(classifyReturn(Ty), Ty, /*IsSigned=*/true);
  }
  for (const ABIType *Ty : {UBitInt7, UBitInt63}) {
    expectExtend(classifyArg(Ty), Ty, /*IsSigned=*/false);
    expectExtend(classifyReturn(Ty), Ty, /*IsSigned=*/false);
  }
}

TEST_F(SystemZTargetInfoTest, BitInt64ArgsAndReturnsAreDirect) {
  for (const ABIType *Ty : {SBitInt64, UBitInt64}) {
    expectDirect(classifyArg(Ty));
    expectDirect(classifyReturn(Ty));
  }
}

} // namespace
