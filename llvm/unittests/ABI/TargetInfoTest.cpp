//===- TargetInfoTest.cpp - shared ABI TargetInfo unit tests --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for target-independent helpers on TargetInfo and the shared default
// classification in DefaultTargetInfo. These are exercised through a minimal
// concrete target so any new shared default lands here rather than in a
// per-target test file.
//
//===----------------------------------------------------------------------===//

#include "llvm/ABI/TargetInfo.h"
#include "llvm/ABI/DefaultTargetInfo.h"
#include "llvm/ABI/FunctionInfo.h"
#include "llvm/ABI/Types.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Allocator.h"
#include "gtest/gtest.h"

namespace {

// RecordFlags' bitmask operators are declared in namespace llvm, so combining
// two of them needs that namespace visible.
using namespace llvm;

using ABIType = llvm::abi::Type;
using llvm::abi::ArgInfo;
using llvm::abi::DefaultTargetInfo;
using llvm::abi::FieldInfo;
using llvm::abi::FunctionInfo;
using llvm::abi::RecordFlags;
using llvm::abi::StructPacking;
using llvm::abi::TargetInfo;
using llvm::abi::TypeBuilder;

// A minimal concrete target that inherits the shared default classifiers so
// they can be exercised directly, independent of any real target. Only
// getABICompatInfo() is left to supply.
class TestTargetInfo : public DefaultTargetInfo {
public:
  explicit TestTargetInfo(TypeBuilder &Builder) : DefaultTargetInfo(Builder) {}
  const llvm::abi::ABICompatInfo &getABICompatInfo() const override {
    return Compat;
  }
  using TargetInfo::getNaturalAlignIndirect;
  using TargetInfo::isSingleElementStruct;

private:
  llvm::abi::ABICompatInfo Compat;
};

// A target whose stack/alloca lives in a non-zero address space, so indirect
// arguments must be allocated there rather than in AS 0.
class AllocaAS5TargetInfo : public TargetInfo {
public:
  explicit AllocaAS5TargetInfo(TypeBuilder &Builder) : TargetInfo(Builder) {}
  void computeInfo(FunctionInfo &) const override {}
  const llvm::abi::ABICompatInfo &getABICompatInfo() const override {
    return Compat;
  }
  unsigned getAllocaAddrSpace() const override { return 5; }
  using TargetInfo::getNaturalAlignIndirect;

private:
  llvm::abi::ABICompatInfo Compat;
};

// Exposes convertTypeForMem, which is protected on TargetInfo.
class MemTargetInfo : public TestTargetInfo {
public:
  using TargetInfo::convertTypeForMem;
  using TestTargetInfo::TestTargetInfo;
};

// A target lacking a 128-bit integer type, so the _BitInt register threshold
// is the width of `long long`.
class NoInt128TargetInfo : public TestTargetInfo {
public:
  using TestTargetInfo::TestTargetInfo;
  bool hasInt128Type() const override { return false; }
};

// A default-classifying target whose alloca space is non-zero, so indirect
// classifications must carry that address space.
class AllocaAS5DefaultTargetInfo : public TestTargetInfo {
public:
  using TestTargetInfo::TestTargetInfo;
  unsigned getAllocaAddrSpace() const override { return 5; }
};

class MicrosoftCXXTestTargetInfo : public TestTargetInfo {
  bool MicrosoftCXXABI;
  bool SRetInReg;
  bool HVATrivialForReturn;
  unsigned SRetAS;

public:
  MicrosoftCXXTestTargetInfo(TypeBuilder &Builder, bool MicrosoftCXXABI = true,
                             bool SRetInReg = false,
                             bool HVATrivialForReturn = false,
                             unsigned SRetAS = 0)
      : TestTargetInfo(Builder), MicrosoftCXXABI(MicrosoftCXXABI),
        SRetInReg(SRetInReg), HVATrivialForReturn(HVATrivialForReturn),
        SRetAS(SRetAS) {}

  bool isMicrosoftCXXABI() const override { return MicrosoftCXXABI; }
  bool isSRetInReg() const override { return SRetInReg; }
  bool isMicrosoftCXXHVATrivialForReturn() const override {
    return HVATrivialForReturn;
  }
  unsigned getSRetAddrSpace() const override { return SRetAS; }

  bool isHomogeneousAggregateBaseType(const ABIType *Ty) const override {
    if (Ty->isFloat())
      return true;
    if (const auto *VT = dyn_cast<llvm::abi::VectorType>(Ty))
      return !VT->isScalable() && VT->getABISizeInBits() == 128;
    return false;
  }

  bool isHomogeneousAggregateSmallEnough(const ABIType * /*Base*/,
                                         uint64_t Members) const override {
    return Members <= 4;
  }

  using TargetInfo::classifyMicrosoftCXXRecordReturnType;
  using TargetInfo::maybeCommonClassifyReturnType;
};

class TargetInfoTest : public ::testing::Test {
protected:
  llvm::BumpPtrAllocator Alloc;
  TypeBuilder TB;
  const ABIType *I16;
  const ABIType *I32;
  const ABIType *F32;
  const ABIType *Void;
  /// An empty class: a record with no fields, one byte wide.
  const ABIType *Empty;
  /// A _BitInt wider than 128 bits, which cannot be passed in registers.
  const ABIType *WideBitInt;
  /// A _BitInt between `long long` (64) and 128 bits wide.
  const ABIType *MidBitInt;

  TargetInfoTest()
      : TB(Alloc), I16(TB.getIntegerType(16, llvm::Align(2), /*Signed=*/true)),
        I32(TB.getIntegerType(32, llvm::Align(4), /*Signed=*/true)),
        F32(TB.getFloatType(llvm::APFloat::IEEEsingle(), llvm::Align(4))),
        Void(TB.getVoidType()),
        Empty(TB.getRecordType({}, llvm::TypeSize::getFixed(8), llvm::Align(1),
                               /*UnadjustedAlign=*/llvm::Align(1),
                               StructPacking::Default, {}, {},
                               RecordFlags::CanPassInRegisters)),
        WideBitInt(TB.getIntegerType(129, llvm::Align(8), /*Signed=*/true,
                                     /*IsBitInt=*/true)),
        MidBitInt(TB.getIntegerType(100, llvm::Align(8), /*Signed=*/true,
                                    /*IsBitInt=*/true)) {}

  /// A record with a single int field, passable in registers.
  const ABIType *recordInReg() {
    return TB.getRecordType({FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32),
                            llvm::Align(4), /*UnadjustedAlign=*/llvm::Align(4),
                            StructPacking::Default, {}, {},
                            RecordFlags::CanPassInRegisters);
  }

  /// The same record marked as unable to pass in registers, e.g. a non-trivial
  /// C++ type. This takes the RAA_Indirect path.
  const ABIType *recordInMemory() {
    return TB.getRecordType({FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32),
                            llvm::Align(4), /*UnadjustedAlign=*/llvm::Align(4),
                            StructPacking::Default, {}, {}, RecordFlags::None);
  }

  ArgInfo classifyArg(const ABIType *Ty) {
    TestTargetInfo TI(TB);
    return TI.classifyArgumentType(Ty);
  }

  ArgInfo classifyRet(const ABIType *Ty) {
    TestTargetInfo TI(TB);
    return TI.classifyReturnType(Ty);
  }

  ArgInfo classifyArgNoInt128(const ABIType *Ty) {
    NoInt128TargetInfo TI(TB);
    return TI.classifyArgumentType(Ty);
  }

  const ABIType *recordOf(llvm::ArrayRef<FieldInfo> Fields, uint64_t SizeInBits,
                          llvm::Align Alignment) {
    return TB.getRecordType(Fields, llvm::TypeSize::getFixed(SizeInBits),
                            Alignment, Alignment, StructPacking::Default, {},
                            {}, RecordFlags::CanPassInRegisters);
  }

  /// The single-element reduction of \p Ty, or null if it is not a
  /// single-element struct. Exercises the shared TargetInfo helper directly.
  const ABIType *singleElement(const ABIType *Ty) {
    TestTargetInfo TI(TB);
    return TI.isSingleElementStruct(Ty);
  }
};

// --- Argument classification -------------------------------------------------

// A word-sized integer is passed directly.
TEST_F(TargetInfoTest, DefaultArgIntIsDirect) {
  ArgInfo Info = classifyArg(I32);
  EXPECT_TRUE(Info.isDirect());
}

// A sub-word integer is promoted.
TEST_F(TargetInfoTest, DefaultArgSmallIntIsExtended) {
  EXPECT_TRUE(classifyArg(I16).isExtend());
}

// A record that fits in registers is passed indirectly by value.
TEST_F(TargetInfoTest, DefaultArgRecordInRegIsIndirectByVal) {
  ArgInfo Info = classifyArg(recordInReg());
  ASSERT_TRUE(Info.isIndirect());
  EXPECT_TRUE(Info.getIndirectByVal());
}

// A record that cannot pass in registers goes indirect without ByVal.
TEST_F(TargetInfoTest, DefaultArgRecordInMemoryIsIndirectNoByVal) {
  ArgInfo Info = classifyArg(recordInMemory());
  ASSERT_TRUE(Info.isIndirect());
  EXPECT_FALSE(Info.getIndirectByVal());
}

// The default classifier routes indirect args through the target's alloca
// space.
TEST_F(TargetInfoTest, DefaultArgIndirectUsesAllocaAddrSpace) {
  AllocaAS5DefaultTargetInfo TI(TB);
  ArgInfo Info = TI.classifyArgumentType(recordInMemory());
  ASSERT_TRUE(Info.isIndirect());
  EXPECT_EQ(Info.getIndirectAddrSpace(), 5u);
}

// A _BitInt wider than 128 bits is passed indirectly.
TEST_F(TargetInfoTest, DefaultArgWideBitIntIsIndirect) {
  EXPECT_TRUE(classifyArg(WideBitInt).isIndirect());
}

// With a 128-bit integer type, a _BitInt no wider than 128 stays direct.
TEST_F(TargetInfoTest, DefaultArgMidBitIntIsDirectWithInt128) {
  EXPECT_TRUE(classifyArg(MidBitInt).isDirect());
}

// Without a 128-bit integer type the threshold drops to long long (64), so the
// same _BitInt is passed indirectly.
TEST_F(TargetInfoTest, DefaultArgMidBitIntIsIndirectWithoutInt128) {
  EXPECT_TRUE(classifyArgNoInt128(MidBitInt).isIndirect());
}

// A transparent union is classified as its first field, so a union of one int
// is passed directly rather than as an aggregate.
TEST_F(TargetInfoTest, DefaultArgTransparentUnionUsesFirstField) {
  const ABIType *U = TB.getUnionType(
      {FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32), llvm::Align(4),
      /*UnadjustedAlign=*/llvm::Align(4), StructPacking::Default,
      RecordFlags::IsTransparent | RecordFlags::CanPassInRegisters);
  EXPECT_TRUE(classifyArg(U).isDirect());
}

// --- Return classification ---------------------------------------------------

// Void returns are ignored.
TEST_F(TargetInfoTest, DefaultReturnVoidIsIgnored) {
  EXPECT_TRUE(classifyRet(Void).isIgnore());
}

// A word-sized integer is returned directly.
TEST_F(TargetInfoTest, DefaultReturnIntIsDirect) {
  EXPECT_TRUE(classifyRet(I32).isDirect());
}

// A sub-word integer is promoted on return.
TEST_F(TargetInfoTest, DefaultReturnSmallIntIsExtended) {
  EXPECT_TRUE(classifyRet(I16).isExtend());
}

// An aggregate is returned indirectly, with ByVal=true.
TEST_F(TargetInfoTest, DefaultReturnRecordIsIndirect) {
  ArgInfo Info = classifyRet(recordInReg());
  ASSERT_TRUE(Info.isIndirect());
  EXPECT_TRUE(Info.getIndirectByVal());
}

// A _BitInt wider than 128 bits is returned indirectly.
TEST_F(TargetInfoTest, DefaultReturnWideBitIntIsIndirect) {
  ArgInfo Info = classifyRet(WideBitInt);
  ASSERT_TRUE(Info.isIndirect());
  EXPECT_TRUE(Info.getIndirectByVal());
}

// --- Single-element struct reduction -----------------------------------------

// The shared single-element-struct reduction, used by getByteVectorType and by
// other targets, looks through single-element wrappers to the scalar element.

// A struct of one float reduces to its single float element.
TEST_F(TargetInfoTest, SingleElementStructSingleScalarFieldReduces) {
  const ABIType *S = recordOf({FieldInfo(F32, 0)}, 32, llvm::Align(4));
  EXPECT_EQ(singleElement(S), F32);
}

// A single-element array is transparent, so a struct of one float[1] reduces
// to the element type.
TEST_F(TargetInfoTest, SingleElementStructSingleElementArrayReduces) {
  const ABIType *Arr =
      TB.getArrayType(F32, /*NumElements=*/1, /*SizeInBits=*/32);
  const ABIType *S = recordOf({FieldInfo(Arr, 0)}, 32, llvm::Align(4));
  EXPECT_EQ(singleElement(S), F32);
}

// A multi-element array is an aggregate that does not itself reduce, so a
// struct of one short[2] is NOT a single-element struct.
TEST_F(TargetInfoTest, SingleElementStructMultiElementArrayDoesNotReduce) {
  const ABIType *Arr =
      TB.getArrayType(I16, /*NumElements=*/2, /*SizeInBits=*/32);
  const ABIType *S = recordOf({FieldInfo(Arr, 0)}, 32, llvm::Align(2));
  EXPECT_EQ(singleElement(S), nullptr);
}

// Two data members: not a single-element struct.
TEST_F(TargetInfoTest, SingleElementStructTwoFieldsDoNotReduce) {
  const ABIType *S =
      recordOf({FieldInfo(I32, 0), FieldInfo(I32, 32)}, 64, llvm::Align(4));
  EXPECT_EQ(singleElement(S), nullptr);
}

// A single member that leaves tail padding does not cover the record, so it
// does not reduce.
TEST_F(TargetInfoTest, SingleElementStructTailPaddingDoesNotReduce) {
  const ABIType *S = recordOf({FieldInfo(I32, 0)}, 64, llvm::Align(8));
  EXPECT_EQ(singleElement(S), nullptr);
}

// An empty member supplies no data and is skipped, so a struct of an empty
// member plus an int reduces to the int.
TEST_F(TargetInfoTest, SingleElementStructEmptyMemberIsSkipped) {
  const ABIType *S =
      recordOf({FieldInfo(Empty, 0), FieldInfo(I32, 0)}, 32, llvm::Align(4));
  EXPECT_EQ(singleElement(S), I32);
}

// A nested single-element struct reduces to the inner scalar.
TEST_F(TargetInfoTest, SingleElementStructNestedSingleElementReduces) {
  const ABIType *Inner = recordOf({FieldInfo(F32, 0)}, 32, llvm::Align(4));
  const ABIType *Outer = recordOf({FieldInfo(Inner, 0)}, 32, llvm::Align(4));
  EXPECT_EQ(singleElement(Outer), F32);
}

// A vector's padding is part of the vector, so a struct holding only a
// three-float vector or a one-element x87 vector reduces to the vector. Padding
// past the vector still keeps the struct from reducing.
TEST_F(TargetInfoTest, SingleElementStructPaddedVectorReduces) {
  const ABIType *V3F32 =
      TB.getVectorType(F32, llvm::ElementCount::getFixed(3), llvm::Align(16));
  EXPECT_EQ(
      singleElement(recordOf({FieldInfo(V3F32, 0)}, 128, llvm::Align(16))),
      V3F32);
  EXPECT_EQ(
      singleElement(recordOf({FieldInfo(V3F32, 0)}, 256, llvm::Align(32))),
      nullptr);

  const ABIType *F80 =
      TB.getFloatType(llvm::APFloat::x87DoubleExtended(), llvm::Align(16));
  const ABIType *V1F80 =
      TB.getVectorType(F80, llvm::ElementCount::getFixed(1), llvm::Align(16));
  EXPECT_EQ(
      singleElement(recordOf({FieldInfo(V1F80, 0)}, 128, llvm::Align(16))),
      V1F80);
}

// A scalar's padding is part of the scalar, so a struct holding only an x87
// long double, a bool or a _BitInt(17) reduces to it.  Padding past the scalar
// still keeps the struct from reducing.
TEST_F(TargetInfoTest, SingleElementStructPaddedScalarReduces) {
  const ABIType *F80 =
      TB.getFloatType(llvm::APFloat::x87DoubleExtended(), llvm::Align(16));
  EXPECT_EQ(singleElement(recordOf({FieldInfo(F80, 0)}, 128, llvm::Align(16))),
            F80);
  EXPECT_EQ(singleElement(recordOf({FieldInfo(F80, 0)}, 256, llvm::Align(32))),
            nullptr);

  const ABIType *Bool = TB.getIntegerType(1, llvm::Align(1), /*Signed=*/false);
  EXPECT_EQ(singleElement(recordOf({FieldInfo(Bool, 0)}, 8, llvm::Align(1))),
            Bool);
  EXPECT_EQ(singleElement(recordOf({FieldInfo(Bool, 0)}, 16, llvm::Align(2))),
            nullptr);

  const ABIType *BitInt17 = TB.getIntegerType(17, llvm::Align(4),
                                              /*Signed=*/true,
                                              /*IsBitInt=*/true);
  EXPECT_EQ(
      singleElement(recordOf({FieldInfo(BitInt17, 0)}, 32, llvm::Align(4))),
      BitInt17);
  EXPECT_EQ(
      singleElement(recordOf({FieldInfo(BitInt17, 0)}, 64, llvm::Align(8))),
      nullptr);
}

// A non-record type is never a single-element struct.
TEST_F(TargetInfoTest, SingleElementStructNonRecordReturnsNull) {
  EXPECT_EQ(singleElement(I32), nullptr);
}

// Indirect args land in the target's alloca space.
TEST_F(TargetInfoTest, NaturalAlignIndirectUsesAllocaAddrSpace) {
  AllocaAS5TargetInfo TI(TB);
  ArgInfo AI = TI.getNaturalAlignIndirect(I32, TI.getAllocaAddrSpace());
  EXPECT_TRUE(AI.isIndirect());
  EXPECT_EQ(AI.getIndirectAddrSpace(), 5u);
  EXPECT_TRUE(AI.getIndirectByVal());
}

// The default alloca space is 0, matching classic's DefaultABIInfo.
TEST_F(TargetInfoTest, NaturalAlignIndirectDefaultsToZeroAddrSpace) {
  TestTargetInfo TI(TB);
  ArgInfo AI = TI.getNaturalAlignIndirect(I32, TI.getAllocaAddrSpace());
  EXPECT_TRUE(AI.isIndirect());
  EXPECT_EQ(AI.getIndirectAddrSpace(), 0u);
}

// --- convertTypeForMem -------------------------------------------------------

static const llvm::abi::RecordType *asRecord(const ABIType *Ty) {
  return llvm::dyn_cast<llvm::abi::RecordType>(Ty);
}

static const llvm::abi::ArrayType *asI8Array(const ABIType *Ty) {
  const auto *AT = llvm::dyn_cast<llvm::abi::ArrayType>(Ty);
  if (!AT || AT->getElementType()->getSizeInBits().getFixedValue() != 8)
    return nullptr;
  return AT;
}

// A naturally aligned struct keeps the gap implicit and is not packed.
TEST_F(TargetInfoTest, ConvertTypeForMemNaturalStructIsUnpacked) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  const ABIType *S =
      recordOf({FieldInfo(I8, 0), FieldInfo(I32, 32)}, 64, llvm::Align(4));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Default);
  ASSERT_EQ(Mem->getNumFields(), 2u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, I8);
  EXPECT_EQ(Mem->getFields()[1].FieldType, I32);
}

// The record has tail padding, but rounding the members up by the most aligned
// member reaches the record size, so a non-packed struct produces that padding
// without an array for it.
TEST_F(TargetInfoTest, ConvertTypeForMemTailCoveredByMemberAlignIsImplicit) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  // int at 0, char at byte 4, size 8 from the int's alignment.
  const ABIType *S =
      recordOf({FieldInfo(I32, 0), FieldInfo(I8, 32)}, 64, llvm::Align(4));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Default);
  ASSERT_EQ(Mem->getNumFields(), 2u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, I32);
  EXPECT_EQ(Mem->getFields()[1].FieldType, I8);
}

// alignas on the record does not raise the converted member alignment, so the
// tail is an explicit i8 array. The record stays unpacked.
TEST_F(TargetInfoTest, ConvertTypeForMemOveralignedTailIsExplicit) {
  MemTargetInfo TI(TB);
  const ABIType *S = recordOf({FieldInfo(I32, 0)}, 128, llvm::Align(16));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Default);
  ASSERT_EQ(Mem->getNumFields(), 2u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, I32);
  const llvm::abi::ArrayType *Tail = asI8Array(Mem->getFields()[1].FieldType);
  ASSERT_NE(Tail, nullptr);
  EXPECT_EQ(Tail->getNumElements(), 12u);
}

// An over-aligned member widens the gap before it and the tail. Both are
// explicit, and the record stays unpacked.
TEST_F(TargetInfoTest, ConvertTypeForMemOveralignedMemberPadsGapAndTail) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  // char at 0, int at byte 16, size 32 from the member's alignment.
  const ABIType *S =
      recordOf({FieldInfo(I8, 0), FieldInfo(I32, 128)}, 256, llvm::Align(16));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Default);
  ASSERT_EQ(Mem->getNumFields(), 4u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, I8);
  const llvm::abi::ArrayType *Gap = asI8Array(Mem->getFields()[1].FieldType);
  ASSERT_NE(Gap, nullptr);
  EXPECT_EQ(Gap->getNumElements(), 15u);
  EXPECT_EQ(Mem->getFields()[2].FieldType, I32);
  const llvm::abi::ArrayType *Tail = asI8Array(Mem->getFields()[3].FieldType);
  ASSERT_NE(Tail, nullptr);
  EXPECT_EQ(Tail->getNumElements(), 12u);
}

// A misaligned field makes the record packed. A later field that sits at its
// natural alignment still gets an explicit gap, and so does the tail.
TEST_F(TargetInfoTest, ConvertTypeForMemPackedRecordKeepsNaturalGap) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  // char, misaligned int at byte 1, naturally aligned int at byte 8, char at
  // byte 12. Size 16.
  const ABIType *S = recordOf({FieldInfo(I8, 0), FieldInfo(I32, 8),
                               FieldInfo(I32, 64), FieldInfo(I8, 96)},
                              128, llvm::Align(4));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Packed);
  ASSERT_EQ(Mem->getNumFields(), 6u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, I8);
  EXPECT_EQ(Mem->getFields()[1].FieldType, I32);
  const llvm::abi::ArrayType *Gap = asI8Array(Mem->getFields()[2].FieldType);
  ASSERT_NE(Gap, nullptr);
  EXPECT_EQ(Gap->getNumElements(), 3u);
  EXPECT_EQ(Mem->getFields()[3].FieldType, I32);
  EXPECT_EQ(Mem->getFields()[4].FieldType, I8);
  const llvm::abi::ArrayType *Tail = asI8Array(Mem->getFields()[5].FieldType);
  ASSERT_NE(Tail, nullptr);
  EXPECT_EQ(Tail->getNumElements(), 3u);
}

// A vector is converted with the alignment of its size rounded up to a power
// of two, not the alignment the source language gave it. An AArch64
// fixed-length SVE type wider than 16 bytes carries the smaller alignment, so
// a record laid out from it is packed and the gap before the vector is an
// explicit array.
TEST_F(TargetInfoTest, ConvertTypeForMemVectorAlignsToItsSize) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  // A 256-bit SVE predicate and data vector, both 16-byte aligned in C.
  const ABIType *Pred =
      TB.getVectorType(I8, llvm::ElementCount::getFixed(4), llvm::Align(2),
                       llvm::abi::VectorKind::SVEPredicate);
  const ABIType *Data =
      TB.getVectorType(I32, llvm::ElementCount::getFixed(8), llvm::Align(16),
                       llvm::abi::VectorKind::SVEData);
  // 4-byte predicate, 32-byte vector at byte 16. Size 48.
  const ABIType *S = recordOf({FieldInfo(Pred, 0), FieldInfo(Data, 128)}, 384,
                              llvm::Align(16));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Packed);
  ASSERT_EQ(Mem->getNumFields(), 3u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, Pred);
  const llvm::abi::ArrayType *Gap = asI8Array(Mem->getFields()[1].FieldType);
  ASSERT_NE(Gap, nullptr);
  EXPECT_EQ(Gap->getNumElements(), 12u);
  EXPECT_EQ(Mem->getFields()[2].FieldType, Data);
}

// The same alignment rule applies to the tail. The record size is a multiple
// of the source alignment but not of the vector's converted alignment, so the
// record is packed and the tail padding is an explicit array.
TEST_F(TargetInfoTest, ConvertTypeForMemVectorTailIsExplicit) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  const ABIType *Pred =
      TB.getVectorType(I8, llvm::ElementCount::getFixed(4), llvm::Align(2),
                       llvm::abi::VectorKind::SVEPredicate);
  const ABIType *Data =
      TB.getVectorType(I32, llvm::ElementCount::getFixed(8), llvm::Align(16),
                       llvm::abi::VectorKind::SVEData);
  // 32-byte vector, 4-byte predicate at byte 32. Size 48.
  const ABIType *S = recordOf({FieldInfo(Data, 0), FieldInfo(Pred, 256)}, 384,
                              llvm::Align(16));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Packed);
  ASSERT_EQ(Mem->getNumFields(), 3u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, Data);
  EXPECT_EQ(Mem->getFields()[1].FieldType, Pred);
  const llvm::abi::ArrayType *Tail = asI8Array(Mem->getFields()[2].FieldType);
  ASSERT_NE(Tail, nullptr);
  EXPECT_EQ(Tail->getNumElements(), 12u);
}

// The tail is reached by an integer as wide as the most aligned member, so
// the alignment that covers it is capped at getMaxIntegerAlign(). A member
// aligned beyond that does not carry the tail, which is an explicit array even
// though the record is not packed.
TEST_F(TargetInfoTest, ConvertTypeForMemTailAlignCappedAtWidestInteger) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  const ABIType *Pred =
      TB.getVectorType(I8, llvm::ElementCount::getFixed(4), llvm::Align(2),
                       llvm::abi::VectorKind::SVEPredicate);
  const ABIType *Data =
      TB.getVectorType(I32, llvm::ElementCount::getFixed(8), llvm::Align(16),
                       llvm::abi::VectorKind::SVEData);
  // 32-byte vector, 4-byte predicate at byte 32, alignas(64). Size 64. The
  // members reach byte 36, which the vector's alignment of 32 would round to
  // the record size, but the 16-byte cap only reaches byte 48.
  const ABIType *S = recordOf({FieldInfo(Data, 0), FieldInfo(Pred, 256)}, 512,
                              llvm::Align(64));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(S));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Default);
  ASSERT_EQ(Mem->getNumFields(), 3u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, Data);
  EXPECT_EQ(Mem->getFields()[1].FieldType, Pred);
  const llvm::abi::ArrayType *Tail = asI8Array(Mem->getFields()[2].FieldType);
  ASSERT_NE(Tail, nullptr);
  EXPECT_EQ(Tail->getNumElements(), 28u);
}

// A packed member has converted alignment 1, so placing it at byte 1 does not
// pack the outer record, and the naturally aligned field after it has no
// explicit padding array.
TEST_F(TargetInfoTest, ConvertTypeForMemPackedMemberHasAlignOne) {
  MemTargetInfo TI(TB);
  const ABIType *I8 = TB.getIntegerType(8, llvm::Align(1), /*Signed=*/true);
  const ABIType *Inner =
      recordOf({FieldInfo(I8, 0), FieldInfo(I32, 8)}, 40, llvm::Align(1));
  // char, packed inner at byte 1, int at byte 8. Size 12.
  const ABIType *Outer =
      recordOf({FieldInfo(I8, 0), FieldInfo(Inner, 8), FieldInfo(I32, 64)}, 96,
               llvm::Align(4));
  const llvm::abi::RecordType *Mem = asRecord(TI.convertTypeForMem(Outer));
  ASSERT_NE(Mem, nullptr);
  EXPECT_EQ(Mem->getPacking(), StructPacking::Default);
  ASSERT_EQ(Mem->getNumFields(), 3u);
  EXPECT_EQ(Mem->getFields()[0].FieldType, I8);
  const llvm::abi::RecordType *InnerMem =
      asRecord(Mem->getFields()[1].FieldType);
  ASSERT_NE(InnerMem, nullptr);
  EXPECT_EQ(InnerMem->getPacking(), StructPacking::Packed);
  EXPECT_EQ(Mem->getFields()[2].FieldType, I32);
}

TEST_F(TargetInfoTest, WinX86_64ABIOptionsDefaults) {
  llvm::abi::WinX86_64ABIOptions Opts;
  EXPECT_EQ(Opts.AVXLevel, llvm::abi::X86AVXABILevel::None);
  EXPECT_FALSE(Opts.IsMingw64);
  EXPECT_FALSE(Opts.IsMicrosoftCXXABI);
  EXPECT_TRUE(Opts.CompatInfo.IsMatrixHA);
}

TEST_F(TargetInfoTest, MicrosoftCXXRecordReturnFreeFunction) {
  MicrosoftCXXTestTargetInfo X64TI(TB, /*MicrosoftCXXABI=*/true,
                                   /*SRetInReg=*/false);
  MicrosoftCXXTestTargetInfo AArch64TI(TB, /*MicrosoftCXXABI=*/true,
                                       /*SRetInReg=*/true,
                                       /*HVATrivialForReturn=*/true,
                                       /*SRetAS=*/1);

  const ABIType *TrivialCXX = TB.getRecordType(
      {FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32), llvm::Align(4),
      llvm::Align(4), StructPacking::Default, {}, {},
      RecordFlags::IsCXXRecord | RecordFlags::CanPassInRegisters |
          RecordFlags::IsTrivialForMSVC);
  const ABIType *NonTrivialForMSVCCXX = TB.getRecordType(
      {FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32), llvm::Align(4),
      llvm::Align(4), StructPacking::Default, {}, {},
      RecordFlags::IsCXXRecord | RecordFlags::CanPassInRegisters);
  const ABIType *CannotPassCXX = TB.getRecordType(
      {FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32), llvm::Align(8),
      llvm::Align(8), StructPacking::Default, {}, {},
      RecordFlags::IsCXXRecord | RecordFlags::IsTrivialForMSVC);

  auto TrivialFI = FunctionInfo::create(llvm::CallingConv::C, TrivialCXX, {});
  EXPECT_FALSE(X64TI.maybeCommonClassifyReturnType(*TrivialFI));
  EXPECT_FALSE(AArch64TI.maybeCommonClassifyReturnType(*TrivialFI));

  auto NonTrivialX64FI =
      FunctionInfo::create(llvm::CallingConv::C, NonTrivialForMSVCCXX, {});
  ASSERT_TRUE(X64TI.maybeCommonClassifyReturnType(*NonTrivialX64FI));
  const ArgInfo &X64Ret = NonTrivialX64FI->getReturnInfo();
  EXPECT_TRUE(X64Ret.isIndirect());
  EXPECT_FALSE(X64Ret.getIndirectByVal());
  EXPECT_EQ(X64Ret.getIndirectAlign(), llvm::Align(4));
  EXPECT_EQ(X64Ret.getIndirectAddrSpace(), 0u);
  EXPECT_FALSE(X64Ret.isSRetAfterThis());
  EXPECT_FALSE(X64Ret.isInReg());

  auto NonTrivialArmFI =
      FunctionInfo::create(llvm::CallingConv::C, NonTrivialForMSVCCXX, {});
  ASSERT_TRUE(AArch64TI.maybeCommonClassifyReturnType(*NonTrivialArmFI));
  const ArgInfo &ArmRet = NonTrivialArmFI->getReturnInfo();
  EXPECT_TRUE(ArmRet.isIndirect());
  EXPECT_FALSE(ArmRet.getIndirectByVal());
  EXPECT_EQ(ArmRet.getIndirectAlign(), llvm::Align(4));
  EXPECT_EQ(ArmRet.getIndirectAddrSpace(), 1u);
  EXPECT_FALSE(ArmRet.isSRetAfterThis());
  EXPECT_TRUE(ArmRet.isInReg());

  auto CannotPassArmFI =
      FunctionInfo::create(llvm::CallingConv::C, CannotPassCXX, {});
  ASSERT_TRUE(AArch64TI.maybeCommonClassifyReturnType(*CannotPassArmFI));
  const ArgInfo &CannotPassRet = CannotPassArmFI->getReturnInfo();
  EXPECT_TRUE(CannotPassRet.isIndirect());
  EXPECT_FALSE(CannotPassRet.getIndirectByVal());
  EXPECT_EQ(CannotPassRet.getIndirectAlign(), llvm::Align(8));
  EXPECT_FALSE(CannotPassRet.isSRetAfterThis());
  EXPECT_TRUE(CannotPassRet.isInReg());
}

TEST_F(TargetInfoTest, MicrosoftCXXRecordReturnInstanceMethod) {
  MicrosoftCXXTestTargetInfo X64TI(TB, /*MicrosoftCXXABI=*/true,
                                   /*SRetInReg=*/false);
  MicrosoftCXXTestTargetInfo AArch64TI(TB, /*MicrosoftCXXABI=*/true,
                                       /*SRetInReg=*/true);

  const ABIType *TrivialCXX = TB.getRecordType(
      {FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32), llvm::Align(4),
      llvm::Align(4), StructPacking::Default, {}, {},
      RecordFlags::IsCXXRecord | RecordFlags::CanPassInRegisters |
          RecordFlags::IsTrivialForMSVC);
  const ABIType *CRecord = recordInReg();

  auto X64MethodFI = FunctionInfo::create(llvm::CallingConv::C, TrivialCXX, {},
                                          llvm::abi::RequiredArgs::All,
                                          /*IsInstanceMethod=*/true);
  ASSERT_TRUE(X64TI.maybeCommonClassifyReturnType(*X64MethodFI));
  const ArgInfo &X64Ret = X64MethodFI->getReturnInfo();
  EXPECT_TRUE(X64Ret.isIndirect());
  EXPECT_FALSE(X64Ret.getIndirectByVal());
  EXPECT_EQ(X64Ret.getIndirectAlign(), llvm::Align(4));
  EXPECT_TRUE(X64Ret.isSRetAfterThis());
  EXPECT_FALSE(X64Ret.isInReg());

  auto ArmMethodFI = FunctionInfo::create(llvm::CallingConv::C, TrivialCXX, {},
                                          llvm::abi::RequiredArgs::All,
                                          /*IsInstanceMethod=*/true);
  ASSERT_TRUE(AArch64TI.maybeCommonClassifyReturnType(*ArmMethodFI));
  const ArgInfo &ArmRet = ArmMethodFI->getReturnInfo();
  EXPECT_TRUE(ArmRet.isIndirect());
  EXPECT_FALSE(ArmRet.getIndirectByVal());
  EXPECT_TRUE(ArmRet.isSRetAfterThis());
  EXPECT_TRUE(ArmRet.isInReg());

  auto CRecordMethodFI = FunctionInfo::create(llvm::CallingConv::C, CRecord, {},
                                              llvm::abi::RequiredArgs::All,
                                              /*IsInstanceMethod=*/true);
  EXPECT_FALSE(X64TI.maybeCommonClassifyReturnType(*CRecordMethodFI));

  auto ScalarMethodFI = FunctionInfo::create(llvm::CallingConv::C, I32, {},
                                             llvm::abi::RequiredArgs::All,
                                             /*IsInstanceMethod=*/true);
  EXPECT_FALSE(X64TI.maybeCommonClassifyReturnType(*ScalarMethodFI));
}

TEST_F(TargetInfoTest, MicrosoftCXXRecordReturnHVAOnAArch64) {
  MicrosoftCXXTestTargetInfo X64TI(TB, /*MicrosoftCXXABI=*/true,
                                   /*SRetInReg=*/false,
                                   /*HVATrivialForReturn=*/false);
  MicrosoftCXXTestTargetInfo AArch64TI(TB, /*MicrosoftCXXABI=*/true,
                                       /*SRetInReg=*/true,
                                       /*HVATrivialForReturn=*/true);

  const ABIType *V4F32 =
      TB.getVectorType(F32, llvm::ElementCount::getFixed(4), llvm::Align(16));
  const ABIType *NonTrivialHVA = TB.getRecordType(
      {FieldInfo(V4F32, 0), FieldInfo(V4F32, 128)},
      llvm::TypeSize::getFixed(256), llvm::Align(16), llvm::Align(16),
      StructPacking::Default, {}, {},
      RecordFlags::IsCXXRecord | RecordFlags::CanPassInRegisters);
  const ABIType *NonTrivialHFA = TB.getRecordType(
      {FieldInfo(F32, 0), FieldInfo(F32, 32)}, llvm::TypeSize::getFixed(64),
      llvm::Align(4), llvm::Align(4), StructPacking::Default, {}, {},
      RecordFlags::IsCXXRecord | RecordFlags::CanPassInRegisters);
  const ABIType *CannotPassHVA =
      TB.getRecordType({FieldInfo(V4F32, 0)}, llvm::TypeSize::getFixed(128),
                       llvm::Align(16), llvm::Align(16), StructPacking::Default,
                       {}, {}, RecordFlags::IsCXXRecord);

  auto HVAFreeFI =
      FunctionInfo::create(llvm::CallingConv::C, NonTrivialHVA, {});
  EXPECT_FALSE(AArch64TI.maybeCommonClassifyReturnType(*HVAFreeFI));
  EXPECT_TRUE(X64TI.maybeCommonClassifyReturnType(*HVAFreeFI));

  auto HVAMethodFI = FunctionInfo::create(llvm::CallingConv::C, NonTrivialHVA,
                                          {}, llvm::abi::RequiredArgs::All,
                                          /*IsInstanceMethod=*/true);
  ASSERT_TRUE(AArch64TI.maybeCommonClassifyReturnType(*HVAMethodFI));
  EXPECT_TRUE(HVAMethodFI->getReturnInfo().isSRetAfterThis());
  EXPECT_TRUE(HVAMethodFI->getReturnInfo().isInReg());

  auto HFAFreeFI =
      FunctionInfo::create(llvm::CallingConv::C, NonTrivialHFA, {});
  ASSERT_TRUE(AArch64TI.maybeCommonClassifyReturnType(*HFAFreeFI));
  EXPECT_TRUE(HFAFreeFI->getReturnInfo().isInReg());

  auto CannotPassHVAFI =
      FunctionInfo::create(llvm::CallingConv::C, CannotPassHVA, {});
  ASSERT_TRUE(AArch64TI.maybeCommonClassifyReturnType(*CannotPassHVAFI));
  EXPECT_TRUE(CannotPassHVAFI->getReturnInfo().isInReg());
}

TEST_F(TargetInfoTest, NonMicrosoftCXXABIIgnoresMSVCFlags) {
  MicrosoftCXXTestTargetInfo NonMSVCTI(TB, /*MicrosoftCXXABI=*/false,
                                       /*SRetInReg=*/true);
  const ABIType *NonTrivialForMSVCCXX = TB.getRecordType(
      {FieldInfo(I32, 0)}, llvm::TypeSize::getFixed(32), llvm::Align(4),
      llvm::Align(4), StructPacking::Default, {}, {},
      RecordFlags::IsCXXRecord | RecordFlags::CanPassInRegisters);

  auto FI = FunctionInfo::create(llvm::CallingConv::C, NonTrivialForMSVCCXX, {},
                                 llvm::abi::RequiredArgs::All,
                                 /*IsInstanceMethod=*/true);
  EXPECT_FALSE(NonMSVCTI.maybeCommonClassifyReturnType(*FI));
}

} // namespace
