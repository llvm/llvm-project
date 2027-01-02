//===- PPCTargetInfoTest.cpp - PowerPC ABI unit tests ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/TargetInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Allocator.h"
#include "gtest/gtest.h"

namespace {

// RecordFlags' bitmask operators are declared in namespace llvm, so combining
// two of them needs that namespace visible.
using namespace llvm;

using ABIType = llvm::abi::Type;
using llvm::abi::ArgInfo;
using llvm::abi::createPPC64SVR4TargetInfo;
using llvm::abi::FieldInfo;
using llvm::abi::FunctionInfo;
using llvm::abi::PPC64SVR4ABIOptions;
using llvm::abi::RecordFlags;
using llvm::abi::StructPacking;
using llvm::abi::TargetInfo;
using llvm::abi::TypeBuilder;

class PPC64SVR4TargetInfoTest : public ::testing::Test {
protected:
  llvm::BumpPtrAllocator Alloc;
  TypeBuilder TB;
  const ABIType *I8;
  const ABIType *U8;
  const ABIType *I16;
  const ABIType *I32;
  const ABIType *I64;
  const ABIType *I128;
  const ABIType *F32;
  const ABIType *F64;
  /// IEEE binary128.
  const ABIType *F128;
  /// ppc_fp128, the IBM double-double format.
  const ABIType *IBM128;
  const ABIType *Ptr;
  const ABIType *Void;
  const ABIType *V4I32;
  const ABIType *V2I32;
  const ABIType *V8I32;

  PPC64SVR4TargetInfoTest()
      : TB(Alloc), I8(TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true)),
        U8(TB.getIntegerType(8, llvm::Align(1), /*Signed=*/false)),
        I16(TB.getIntegerType(16, llvm::Align(2), /*Signed=*/true)),
        I32(TB.getIntegerType(32, llvm::Align(4), /*Signed=*/true)),
        I64(TB.getIntegerType(64, llvm::Align(8), /*Signed=*/true)),
        I128(TB.getIntegerType(128, llvm::Align(16), /*Signed=*/true)),
        F32(TB.getFloatType(llvm::APFloat::IEEEsingle(), llvm::Align(4))),
        F64(TB.getFloatType(llvm::APFloat::IEEEdouble(), llvm::Align(8))),
        F128(TB.getFloatType(llvm::APFloat::IEEEquad(), llvm::Align(16))),
        IBM128(
            TB.getFloatType(llvm::APFloat::PPCDoubleDouble(), llvm::Align(16))),
        Ptr(TB.getPointerType(64, llvm::Align(8))), Void(TB.getVoidType()),
        V4I32(
            TB.getVectorType(I32, ElementCount::getFixed(4), llvm::Align(16))),
        V2I32(TB.getVectorType(I32, ElementCount::getFixed(2), llvm::Align(8))),
        V8I32(TB.getVectorType(I32, ElementCount::getFixed(8),
                               llvm::Align(32))) {}

  std::unique_ptr<TargetInfo> target(bool SoftFloat = false) const {
    PPC64SVR4ABIOptions Opts;
    Opts.SoftFloat = SoftFloat;
    return createPPC64SVR4TargetInfo(const_cast<TypeBuilder &>(TB), Opts);
  }

  /// A register-passable record with the given fields, size and alignment.
  const ABIType *recordOf(llvm::ArrayRef<FieldInfo> Fields, uint64_t SizeInBits,
                          llvm::Align Alignment,
                          RecordFlags Flags = RecordFlags::CanPassInRegisters) {
    return TB.getRecordType(Fields, llvm::TypeSize::getFixed(SizeInBits),
                            Alignment, Alignment, StructPacking::Default, {},
                            {}, Flags);
  }

  const ABIType *unionOf(llvm::ArrayRef<FieldInfo> Fields, uint64_t SizeInBits,
                         llvm::Align Alignment,
                         RecordFlags Flags = RecordFlags::CanPassInRegisters) {
    return TB.getUnionType(Fields, llvm::TypeSize::getFixed(SizeInBits),
                           Alignment, Alignment, StructPacking::Default, Flags);
  }

  /// A record of \p N consecutive members of type \p Elt.
  const ABIType *repeated(const ABIType *Elt, unsigned N) {
    llvm::SmallVector<FieldInfo, 8> Fields;
    uint64_t Bits = Elt->getSizeInBits().getFixedValue();
    for (unsigned I = 0; I != N; ++I)
      Fields.emplace_back(Elt, I * Bits);
    return recordOf(Fields, N * Bits, Elt->getAlignment());
  }

  /// A record holding one array of \p N members of type \p Elt.
  const ABIType *arrayRecord(const ABIType *Elt, unsigned N) {
    uint64_t Bits = Elt->getSizeInBits().getFixedValue();
    const ABIType *AT = TB.getArrayType(Elt, N, N * Bits);
    return recordOf({FieldInfo(AT, 0)}, N * Bits, Elt->getAlignment());
  }

  const ArgInfo &classifyArg(const ABIType *ArgTy,
                             std::unique_ptr<FunctionInfo> &FI,
                             std::unique_ptr<TargetInfo> &TI,
                             bool SoftFloat = false) {
    TI = target(SoftFloat);
    FI = FunctionInfo::create(CallingConv::C, Void, {ArgTy});
    TI->computeInfo(*FI);
    return FI->getArgInfo(0).Info;
  }

  const ArgInfo &classifyRet(const ABIType *RetTy,
                             std::unique_ptr<FunctionInfo> &FI,
                             std::unique_ptr<TargetInfo> &TI) {
    TI = target();
    FI = FunctionInfo::create(CallingConv::C, RetTy, {});
    TI->computeInfo(*FI);
    return FI->getReturnInfo();
  }
};

static void expectUncoercedDirect(const ArgInfo &Info) {
  ASSERT_TRUE(Info.isDirect());
  EXPECT_EQ(Info.getCoerceToType(), nullptr);
  EXPECT_FALSE(Info.isInReg());
}

static void expectDirectInteger(const ArgInfo &Info, unsigned Bits) {
  ASSERT_TRUE(Info.isDirect());
  EXPECT_FALSE(Info.isInReg());
  const auto *IT =
      llvm::dyn_cast_or_null<llvm::abi::IntegerType>(Info.getCoerceToType());
  ASSERT_NE(IT, nullptr);
  EXPECT_EQ(IT->getSizeInBits().getFixedValue(), Bits);
}

// A direct array of \p N members that are \p Elt.
static void expectDirectArray(const ArgInfo &Info, const ABIType *Elt,
                              unsigned N) {
  ASSERT_TRUE(Info.isDirect());
  const auto *AT =
      llvm::dyn_cast_or_null<llvm::abi::ArrayType>(Info.getCoerceToType());
  ASSERT_NE(AT, nullptr);
  EXPECT_EQ(AT->getNumElements(), N);
  EXPECT_EQ(AT->getElementType(), Elt);
}

// A direct array of \p N integers that are \p Bits wide.
static void expectDirectIntegerArray(const ArgInfo &Info, unsigned Bits,
                                     unsigned N) {
  ASSERT_TRUE(Info.isDirect());
  const auto *AT =
      llvm::dyn_cast_or_null<llvm::abi::ArrayType>(Info.getCoerceToType());
  ASSERT_NE(AT, nullptr);
  EXPECT_EQ(AT->getNumElements(), N);
  const auto *IT = llvm::dyn_cast<llvm::abi::IntegerType>(AT->getElementType());
  ASSERT_NE(IT, nullptr);
  EXPECT_EQ(IT->getSizeInBits().getFixedValue(), Bits);
}

static void expectInRegDirect(const ArgInfo &Info, const ABIType *Elt) {
  ASSERT_TRUE(Info.isDirect());
  EXPECT_TRUE(Info.isInReg());
  EXPECT_EQ(Info.getCoerceToType(), Elt);
}

static void expectIndirect(const ArgInfo &Info, llvm::Align ExpectedAlign,
                           bool ByVal, bool Realign = false) {
  ASSERT_TRUE(Info.isIndirect());
  EXPECT_EQ(Info.getIndirectAlign(), ExpectedAlign);
  EXPECT_EQ(Info.getIndirectByVal(), ByVal);
  EXPECT_EQ(Info.getIndirectRealign(), Realign);
  EXPECT_EQ(Info.getIndirectAddrSpace(), 0u);
}

//===----------------------------------------------------------------------===//
// Scalars
//===----------------------------------------------------------------------===//

// Integers narrower than 64 bits are extended to a full register; the
// extension follows the signedness of the type.
TEST_F(PPC64SVR4TargetInfoTest, NarrowIntegerExtends) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  for (const ABIType *Ty : {I8, I16, I32}) {
    const ArgInfo &Arg = classifyArg(Ty, FI, TI);
    ASSERT_TRUE(Arg.isExtend());
    EXPECT_TRUE(Arg.isSignExt());
  }
  const ArgInfo &UArg = classifyArg(U8, FI, TI);
  ASSERT_TRUE(UArg.isExtend());
  EXPECT_TRUE(UArg.isZeroExt());

  const ArgInfo &Ret = classifyRet(I32, FI, TI);
  ASSERT_TRUE(Ret.isExtend());
  EXPECT_TRUE(Ret.isSignExt());
}

TEST_F(PPC64SVR4TargetInfoTest, WideScalarsPassDirect) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  for (const ABIType *Ty : {I64, I128, Ptr, F32, F64, F128, IBM128, V4I32}) {
    expectUncoercedDirect(classifyArg(Ty, FI, TI));
    expectUncoercedDirect(classifyRet(Ty, FI, TI));
  }
}

TEST_F(PPC64SVR4TargetInfoTest, VoidReturnIgnored) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  EXPECT_TRUE(classifyRet(Void, FI, TI).isIgnore());
}

TEST_F(PPC64SVR4TargetInfoTest, ComplexPassesDirect) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  const ABIType *CD = TB.getComplexType(F64, llvm::Align(8));
  expectUncoercedDirect(classifyArg(CD, FI, TI));
  expectUncoercedDirect(classifyRet(CD, FI, TI));
}

// A _BitInt narrower than 64 bits is extended, one of up to 128 bits is
// direct, and a wider one goes through memory.
TEST_F(PPC64SVR4TargetInfoTest, BitInt) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  const ABIType *B33 =
      TB.getIntegerType(33, llvm::Align(8), /*Signed=*/true, /*IsBitInt=*/true);
  EXPECT_TRUE(classifyArg(B33, FI, TI).isExtend());
  EXPECT_TRUE(classifyRet(B33, FI, TI).isExtend());

  const ABIType *B64 =
      TB.getIntegerType(64, llvm::Align(8), /*Signed=*/true, /*IsBitInt=*/true);
  expectUncoercedDirect(classifyArg(B64, FI, TI));

  const ABIType *B128 = TB.getIntegerType(128, llvm::Align(16),
                                          /*Signed=*/true, /*IsBitInt=*/true);
  expectUncoercedDirect(classifyArg(B128, FI, TI));

  const ABIType *B129 = TB.getIntegerType(129, llvm::Align(16),
                                          /*Signed=*/true, /*IsBitInt=*/true);
  expectIndirect(classifyArg(B129, FI, TI), llvm::Align(16), /*ByVal=*/true);
  expectIndirect(classifyRet(B129, FI, TI), llvm::Align(16), /*ByVal=*/false);
}

//===----------------------------------------------------------------------===//
// Vectors
//===----------------------------------------------------------------------===//

// A vector narrower than 128 bits travels in a GPR as an integer, one wider
// goes through memory.
TEST_F(PPC64SVR4TargetInfoTest, NonAltivecVectors) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectInteger(classifyArg(V2I32, FI, TI), 64);
  expectDirectInteger(classifyRet(V2I32, FI, TI), 64);
  expectIndirect(classifyArg(V8I32, FI, TI), llvm::Align(32), /*ByVal=*/false);
  expectIndirect(classifyRet(V8I32, FI, TI), llvm::Align(32), /*ByVal=*/true);
}

//===----------------------------------------------------------------------===//
// Aggregate arguments
//===----------------------------------------------------------------------===//

// An aggregate of up to 8 bytes is an integer of its size rounded up to bytes.
TEST_F(PPC64SVR4TargetInfoTest, SmallAggregateArgIsInteger) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectInteger(classifyArg(repeated(I32, 2), FI, TI), 64);
  expectDirectInteger(classifyArg(repeated(I8, 3), FI, TI), 24);
  expectDirectInteger(classifyArg(repeated(I8, 1), FI, TI), 8);
}

// A larger aggregate is an array of doublewords, or of quadwords when it is
// 16-byte aligned, covering up to 8 doublewords.
TEST_F(PPC64SVR4TargetInfoTest, LargerAggregateArgIsArray) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectIntegerArray(classifyArg(repeated(I64, 2), FI, TI), 64, 2);
  expectDirectIntegerArray(classifyArg(repeated(I8, 12), FI, TI), 64, 2);
  expectDirectIntegerArray(classifyArg(repeated(I64, 8), FI, TI), 64, 8);

  const ABIType *Aligned = recordOf({FieldInfo(I128, 0)}, 128, llvm::Align(16));
  expectDirectIntegerArray(classifyArg(Aligned, FI, TI), 128, 1);
}

// An aggregate of more than 8 doublewords is passed byval at its parameter
// area alignment, which the caller must realign for an overaligned type.
TEST_F(PPC64SVR4TargetInfoTest, HugeAggregateArgIsByVal) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectIndirect(classifyArg(repeated(I64, 9), FI, TI), llvm::Align(8),
                 /*ByVal=*/true);

  const ABIType *Aligned16 =
      recordOf({FieldInfo(I128, 0), FieldInfo(I128, 128), FieldInfo(I128, 256),
                FieldInfo(I128, 384), FieldInfo(I128, 512)},
               640, llvm::Align(16));
  expectIndirect(classifyArg(Aligned16, FI, TI), llvm::Align(16),
                 /*ByVal=*/true);

  const ABIType *Aligned32 =
      recordOf({FieldInfo(I64, 0)}, 768, llvm::Align(32));
  expectIndirect(classifyArg(Aligned32, FI, TI), llvm::Align(16),
                 /*ByVal=*/true, /*Realign=*/true);
}

// A zero-sized aggregate is passed byval, as in classic CodeGen.
TEST_F(PPC64SVR4TargetInfoTest, EmptyAggregateArgIsByVal) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  const ABIType *Empty = recordOf({}, 0, llvm::Align(1));
  expectIndirect(classifyArg(Empty, FI, TI), llvm::Align(8), /*ByVal=*/true);
}

// A record that cannot be passed in registers is passed by reference, and
// returned through a hidden pointer without byval.
TEST_F(PPC64SVR4TargetInfoTest, NonTrivialRecordIsIndirect) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  const ABIType *NonTrivial =
      recordOf({FieldInfo(I32, 0)}, 32, llvm::Align(4), RecordFlags::None);
  expectIndirect(classifyArg(NonTrivial, FI, TI), llvm::Align(4),
                 /*ByVal=*/false);
  expectIndirect(classifyRet(NonTrivial, FI, TI), llvm::Align(4),
                 /*ByVal=*/false);
}

// A transparent union is passed as its first field.
TEST_F(PPC64SVR4TargetInfoTest, TransparentUnion) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  const ABIType *TU =
      unionOf({FieldInfo(Ptr, 0), FieldInfo(I64, 0)}, 64, llvm::Align(8),
              RecordFlags::CanPassInRegisters | RecordFlags::IsTransparent);
  expectUncoercedDirect(classifyArg(TU, FI, TI));
}

//===----------------------------------------------------------------------===//
// Homogeneous aggregates
//===----------------------------------------------------------------------===//

TEST_F(PPC64SVR4TargetInfoTest, FloatAggregateIsArray) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectArray(classifyArg(repeated(F32, 2), FI, TI), F32, 2);
  expectDirectArray(classifyRet(repeated(F32, 2), FI, TI), F32, 2);
  expectDirectArray(classifyArg(repeated(F64, 3), FI, TI), F64, 3);
  expectDirectArray(classifyRet(repeated(F64, 3), FI, TI), F64, 3);
  expectDirectArray(classifyArg(arrayRecord(F64, 3), FI, TI), F64, 3);

  const ABIType *CD = TB.getComplexType(F64, llvm::Align(8));
  const ABIType *ComplexRec = recordOf({FieldInfo(CD, 0)}, 128, llvm::Align(8));
  expectDirectArray(classifyArg(ComplexRec, FI, TI), F64, 2);
}

// A homogeneous aggregate occupies at most 8 registers, and a double takes
// one, so the ninth member makes it an ordinary aggregate.
TEST_F(PPC64SVR4TargetInfoTest, FloatAggregateRegisterLimit) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectArray(classifyArg(arrayRecord(F64, 8), FI, TI), F64, 8);
  expectDirectArray(classifyRet(arrayRecord(F64, 8), FI, TI), F64, 8);
  expectIndirect(classifyArg(arrayRecord(F64, 9), FI, TI), llvm::Align(8),
                 /*ByVal=*/true);
  expectIndirect(classifyRet(arrayRecord(F64, 9), FI, TI), llvm::Align(8),
                 /*ByVal=*/true);
}

// A quad-precision value takes one register and a double-double two.
TEST_F(PPC64SVR4TargetInfoTest, QuadAndDoubleDoubleAggregates) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectArray(classifyArg(arrayRecord(F128, 8), FI, TI), F128, 8);
  expectDirectArray(classifyArg(arrayRecord(IBM128, 4), FI, TI), IBM128, 4);
  expectIndirect(classifyArg(arrayRecord(IBM128, 5), FI, TI), llvm::Align(16),
                 /*ByVal=*/true);
}

TEST_F(PPC64SVR4TargetInfoTest, VectorAggregateIsArray) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  const ABIType *Rec = repeated(V4I32, 2);
  const ArgInfo &Arg = classifyArg(Rec, FI, TI);
  ASSERT_TRUE(Arg.isDirect());
  const auto *AT = llvm::dyn_cast<llvm::abi::ArrayType>(Arg.getCoerceToType());
  ASSERT_NE(AT, nullptr);
  EXPECT_EQ(AT->getNumElements(), 2u);
  EXPECT_EQ(AT->getElementType(), V4I32);
}

// Mixed members do not form a homogeneous aggregate.
TEST_F(PPC64SVR4TargetInfoTest, MixedAggregateIsNotHomogeneous) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  const ABIType *Mixed =
      recordOf({FieldInfo(F32, 0), FieldInfo(F64, 64)}, 128, llvm::Align(8));
  expectDirectIntegerArray(classifyArg(Mixed, FI, TI), 64, 2);
}

// With a soft-float ABI no aggregate is homogeneous.
TEST_F(PPC64SVR4TargetInfoTest, SoftFloatHasNoHomogeneousAggregates) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectInteger(classifyArg(repeated(F32, 2), FI, TI, /*SoftFloat=*/true),
                      64);
}

//===----------------------------------------------------------------------===//
// Single-element aggregates
//===----------------------------------------------------------------------===//

// An aggregate holding one floating-point or 128-bit vector member is passed
// as that member and must go in a register.
TEST_F(PPC64SVR4TargetInfoTest, SingleElementAggregateIsInReg) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectInRegDirect(classifyArg(repeated(F32, 1), FI, TI), F32);
  expectInRegDirect(classifyArg(repeated(F64, 1), FI, TI), F64);
  expectInRegDirect(classifyArg(arrayRecord(F64, 1), FI, TI), F64);
  expectInRegDirect(classifyArg(repeated(V4I32, 1), FI, TI), V4I32);
  expectInRegDirect(classifyArg(repeated(repeated(F64, 1), 1), FI, TI), F64);
  expectInRegDirect(
      classifyArg(unionOf({FieldInfo(F64, 0)}, 64, llvm::Align(8)), FI, TI),
      F64);
}

// The return value is not classified like an argument: a one-member aggregate
// is a homogeneous aggregate of one.
TEST_F(PPC64SVR4TargetInfoTest, SingleElementAggregateReturn) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectArray(classifyRet(repeated(F64, 1), FI, TI), F64, 1);
}

// A single integer member is an ordinary small aggregate.
TEST_F(PPC64SVR4TargetInfoTest, SingleIntegerAggregateIsNotInReg) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectInteger(classifyArg(repeated(I32, 1), FI, TI), 32);
}

//===----------------------------------------------------------------------===//
// Aggregate return values
//===----------------------------------------------------------------------===//

// An aggregate of up to 16 bytes is returned in registers.
TEST_F(PPC64SVR4TargetInfoTest, SmallAggregateReturn) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectDirectInteger(classifyRet(repeated(I32, 2), FI, TI), 64);
  expectDirectInteger(classifyRet(repeated(I8, 3), FI, TI), 24);

  const ArgInfo &Pair = classifyRet(repeated(I64, 2), FI, TI);
  ASSERT_TRUE(Pair.isDirect());
  const auto *RT =
      llvm::dyn_cast<llvm::abi::RecordType>(Pair.getCoerceToType());
  ASSERT_NE(RT, nullptr);
  ASSERT_EQ(RT->getNumFields(), 2u);
  for (const FieldInfo &Field : RT->getFields()) {
    const auto *IT = llvm::dyn_cast<llvm::abi::IntegerType>(Field.FieldType);
    ASSERT_NE(IT, nullptr);
    EXPECT_EQ(IT->getSizeInBits().getFixedValue(), 64u);
  }
  EXPECT_EQ(RT->getFields()[1].OffsetInBits, 64u);
}

TEST_F(PPC64SVR4TargetInfoTest, LargeAggregateReturnIsIndirect) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  expectIndirect(classifyRet(repeated(I64, 3), FI, TI), llvm::Align(8),
                 /*ByVal=*/true);
}

TEST_F(PPC64SVR4TargetInfoTest, EmptyAggregateReturnIgnored) {
  std::unique_ptr<FunctionInfo> FI;
  std::unique_ptr<TargetInfo> TI;
  EXPECT_TRUE(classifyRet(recordOf({}, 0, llvm::Align(1)), FI, TI).isIgnore());
}

// A zero-length bitfield keeps an aggregate homogeneous in C++ only.
TEST_F(PPC64SVR4TargetInfoTest, ZeroLengthBitfieldInHomogeneousAggregate) {
  const ABIType *Rec =
      recordOf({FieldInfo(F32, 0), FieldInfo(I32, 32, /*IsBitField=*/true, 0)},
               32, llvm::Align(4));
  for (bool IsCXX : {false, true}) {
    PPC64SVR4ABIOptions Opts;
    Opts.IsCXX = IsCXX;
    std::unique_ptr<TargetInfo> TI =
        createPPC64SVR4TargetInfo(const_cast<TypeBuilder &>(TB), Opts);
    std::unique_ptr<FunctionInfo> FI =
        FunctionInfo::create(CallingConv::C, Rec, {});
    TI->computeInfo(*FI);
    if (IsCXX)
      expectDirectArray(FI->getReturnInfo(), F32, 1);
    else
      expectDirectInteger(FI->getReturnInfo(), 32);
  }
}

} // namespace
