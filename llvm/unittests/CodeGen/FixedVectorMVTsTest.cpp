//===- llvm/unittest/CodeGen/FixedVectorMVTsTest.cpp ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/ValueTypes.h"
#include "llvm/CodeGenTypes/MachineValueType.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/TypeSize.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(FixedVectorMVTsTest, V8192Types) {
  for (MVT VecTy : {MVT::v8192i1, MVT::v8192i8}) {
    EXPECT_TRUE(VecTy.isValid());
    EXPECT_TRUE(VecTy.isInteger());
    EXPECT_TRUE(VecTy.isVector());
    EXPECT_TRUE(VecTy.isFixedLengthVector());
    EXPECT_FALSE(VecTy.isScalableVector());
    EXPECT_EQ(VecTy.getVectorNumElements(), 8192U);
    EXPECT_EQ(MVT::getVectorVT(VecTy.getVectorElementType(), 8192), VecTy);
    EXPECT_EQ(MVT::getVectorVT(VecTy.getVectorElementType(),
                               ElementCount::getFixed(8192)),
              VecTy);
  }

  EXPECT_EQ(MVT(MVT::v8192i1).getVectorElementType(), MVT::i1);
  EXPECT_EQ(MVT(MVT::v8192i1).getFixedSizeInBits(), 8192U);

  EXPECT_EQ(MVT(MVT::v8192i8).getVectorElementType(), MVT::i8);
  EXPECT_EQ(MVT(MVT::v8192i8).getFixedSizeInBits(), 65536U);

  EXPECT_EQ(MVT::getVectorVT(MVT::i1, 4096), MVT::v4096i1);
  EXPECT_EQ(MVT::getVectorVT(MVT::i8, 4096), MVT::v4096i8);
  EXPECT_EQ(MVT(MVT::v4096i1).getDoubleNumVectorElementsVT(), MVT::v8192i1);
  EXPECT_EQ(MVT(MVT::v4096i8).getDoubleNumVectorElementsVT(), MVT::v8192i8);
  EXPECT_EQ(MVT(MVT::v8192i1).getHalfNumVectorElementsVT(), MVT::v4096i1);
  EXPECT_EQ(MVT(MVT::v8192i8).getHalfNumVectorElementsVT(), MVT::v4096i8);

  EXPECT_EQ(MVT::getVectorVT(MVT::i8, 8193), MVT::INVALID_SIMPLE_VALUE_TYPE);
}

TEST(FixedVectorMVTsTest, IRTranslation) {
  LLVMContext Ctx;

  VectorType *V8192I1Ty = FixedVectorType::get(Type::getInt1Ty(Ctx), 8192);
  VectorType *V8192I8Ty = FixedVectorType::get(Type::getInt8Ty(Ctx), 8192);

  EXPECT_EQ(MVT::getVT(V8192I1Ty), MVT::v8192i1);
  EXPECT_EQ(MVT::getVT(V8192I8Ty), MVT::v8192i8);

  EXPECT_EQ(EVT(MVT::v8192i1).getTypeForEVT(Ctx), V8192I1Ty);
  EXPECT_EQ(EVT(MVT::v8192i8).getTypeForEVT(Ctx), V8192I8Ty);
}

} // namespace
