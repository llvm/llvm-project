//===- ConstantFoldingTest.cpp - Constant folding tests
//--------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include "gtest/gtest.h"

using namespace llvm;

TEST(ConstantFoldingTest, IntrinsicDenormalContext) {
  LLVMContext Context;
  SMDiagnostic Err;
  auto M = parseAssemblyString(R"(
    define void @ieee() denormal_fpenv(ieee) { ret void }
    define void @ftz() denormal_fpenv(preservesign) { ret void }
  )",
                               Err, Context);
  ASSERT_TRUE(M);

  Type *Ty = Type::getFloatTy(Context);
  Constant *Denorm =
      ConstantFP::get(Context, APFloat::getSmallest(APFloat::IEEEsingle()));
  Constant *Zero = ConstantFP::get(Ty, 0.0);
  Constant *One = ConstantFP::get(Ty, 1.0);

  // Exercise the intrinsic-ID API directly: folding a parented CallBase first
  // would hide missing propagation of the explicit function context.
  auto Check = [&](Intrinsic::ID ID, ArrayRef<Constant *> Ops,
                   Constant *IEEEResult, Constant *FTZResult) {
    SCOPED_TRACE(ID);
    Type *ResultTy = IEEEResult->getType();
    EXPECT_EQ(IEEEResult,
              ConstantFoldIntrinsic(ID, Ops, ResultTy, M->getDataLayout(),
                                    M->getFunction("ieee")));
    EXPECT_EQ(FTZResult,
              ConstantFoldIntrinsic(ID, Ops, ResultTy, M->getDataLayout(),
                                    M->getFunction("ftz")));
    EXPECT_EQ(nullptr, ConstantFoldIntrinsic(ID, Ops, ResultTy,
                                             M->getDataLayout(), nullptr));
  };

  Check(Intrinsic::ceil, {Denorm}, One, Zero);
  Check(Intrinsic::minnum, {Denorm, One}, Denorm, Zero);
  Check(Intrinsic::fma, {Denorm, One, Zero}, Denorm, Zero);

  // The fixed-vector wrapper must pass the context on to each scalar fold.
  Constant *Two = ConstantFP::get(Ty, 2.0);
  Constant *Vector = ConstantVector::get({Denorm, ConstantFP::get(Ty, 1.5)});
  Check(Intrinsic::ceil, {Vector}, ConstantVector::get({One, Two}),
        ConstantVector::get({Zero, Two}));

  // An exact normal rounding fold is still possible without a function.
  EXPECT_EQ(One, ConstantFoldIntrinsic(Intrinsic::ceil, {One}, Ty,
                                       M->getDataLayout(), nullptr));
}
