//===- AttributeTest.cpp - Attribute unit tests ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "gtest/gtest.h"
#include <limits>
#include <optional>

#include "TestDialect.h"

using namespace mlir;
using namespace mlir::detail;

//===----------------------------------------------------------------------===//
// DenseElementsAttr
//===----------------------------------------------------------------------===//

template <typename EltTy>
static void testSplat(Type eltType, const EltTy &splatElt) {
  RankedTensorType shape = RankedTensorType::get({2, 1}, eltType);

  // Check that the generated splat is the same for 1 element and N elements.
  DenseElementsAttr splat = DenseElementsAttr::get(shape, splatElt);
  EXPECT_TRUE(splat.isSplat());

  auto detectedSplat =
      DenseElementsAttr::get(shape, llvm::ArrayRef({splatElt, splatElt}));
  EXPECT_EQ(detectedSplat, splat);

  for (auto newValue : detectedSplat.template getValues<EltTy>())
    EXPECT_TRUE(newValue == splatElt);
}

namespace {
TEST(DenseSplatTest, BoolSplat) {
  MLIRContext context;
  IntegerType boolTy = IntegerType::get(&context, 1);
  RankedTensorType shape = RankedTensorType::get({2, 2}, boolTy);

  // Check that splat is automatically detected for boolean values.
  /// True.
  DenseElementsAttr trueSplat = DenseElementsAttr::get(shape, true);
  EXPECT_TRUE(trueSplat.isSplat());
  /// False.
  DenseElementsAttr falseSplat = DenseElementsAttr::get(shape, false);
  EXPECT_TRUE(falseSplat.isSplat());
  EXPECT_NE(falseSplat, trueSplat);

  /// Detect and handle splat within 8 elements (bool values are bit-packed).
  /// True.
  auto detectedSplat = DenseElementsAttr::get(shape, {true, true, true, true});
  EXPECT_EQ(detectedSplat, trueSplat);
  /// False.
  detectedSplat = DenseElementsAttr::get(shape, {false, false, false, false});
  EXPECT_EQ(detectedSplat, falseSplat);
}
TEST(DenseSplatTest, BoolSplatRawRoundtrip) {
  MLIRContext context;
  IntegerType boolTy = IntegerType::get(&context, 1);
  RankedTensorType shape = RankedTensorType::get({2, 2}, boolTy);

  // Check that splat booleans properly round trip via the raw API.
  DenseElementsAttr trueSplat = DenseElementsAttr::get(shape, true);
  EXPECT_TRUE(trueSplat.isSplat());
  DenseElementsAttr trueSplatFromRaw =
      DenseElementsAttr::getFromRawBuffer(shape, trueSplat.getRawData());
  EXPECT_TRUE(trueSplatFromRaw.isSplat());

  EXPECT_EQ(trueSplat, trueSplatFromRaw);
}

TEST(DenseSplatTest, LargeBoolSplat) {
  constexpr int64_t boolCount = 56;

  MLIRContext context;
  IntegerType boolTy = IntegerType::get(&context, 1);
  RankedTensorType shape = RankedTensorType::get({boolCount}, boolTy);

  // Check that splat is automatically detected for boolean values.
  /// True.
  DenseElementsAttr trueSplat = DenseElementsAttr::get(shape, true);
  DenseElementsAttr falseSplat = DenseElementsAttr::get(shape, false);
  EXPECT_TRUE(trueSplat.isSplat());
  EXPECT_TRUE(falseSplat.isSplat());

  /// Detect that the large boolean arrays are properly splatted.
  /// True.
  SmallVector<bool, 64> trueValues(boolCount, true);
  auto detectedSplat = DenseElementsAttr::get(shape, trueValues);
  EXPECT_EQ(detectedSplat, trueSplat);
  /// False.
  SmallVector<bool, 64> falseValues(boolCount, false);
  detectedSplat = DenseElementsAttr::get(shape, falseValues);
  EXPECT_EQ(detectedSplat, falseSplat);
}

TEST(DenseSplatTest, BoolNonSplat) {
  MLIRContext context;
  IntegerType boolTy = IntegerType::get(&context, 1);
  RankedTensorType shape = RankedTensorType::get({6}, boolTy);

  // Check that we properly handle non-splat values.
  DenseElementsAttr nonSplat =
      DenseElementsAttr::get(shape, {false, false, true, false, false, true});
  EXPECT_FALSE(nonSplat.isSplat());
}

TEST(DenseSplatTest, OddIntSplat) {
  // Test detecting a splat with an odd(non 8-bit) integer bitwidth.
  MLIRContext context;
  constexpr size_t intWidth = 19;
  IntegerType intTy = IntegerType::get(&context, intWidth);
  APInt value(intWidth, 10);

  testSplat(intTy, value);
}

TEST(DenseSplatTest, Int32Splat) {
  MLIRContext context;
  IntegerType intTy = IntegerType::get(&context, 32);
  int value = 64;

  testSplat(intTy, value);
}

TEST(DenseSplatTest, IntAttrSplat) {
  MLIRContext context;
  IntegerType intTy = IntegerType::get(&context, 85);
  Attribute value = IntegerAttr::get(intTy, 109);

  testSplat(intTy, value);
}

TEST(DenseSplatTest, F32Splat) {
  MLIRContext context;
  FloatType floatTy = Float32Type::get(&context);
  float value = 10.0;

  testSplat(floatTy, value);
}

TEST(DenseSplatTest, F64Splat) {
  MLIRContext context;
  FloatType floatTy = Float64Type::get(&context);
  double value = 10.0;

  testSplat(floatTy, APFloat(value));
}

TEST(DenseSplatTest, FloatAttrSplat) {
  MLIRContext context;
  FloatType floatTy = Float32Type::get(&context);
  Attribute value = FloatAttr::get(floatTy, 10.0);

  testSplat(floatTy, value);
}

TEST(DenseSplatTest, BF16Splat) {
  MLIRContext context;
  FloatType floatTy = BFloat16Type::get(&context);
  Attribute value = FloatAttr::get(floatTy, 10.0);

  testSplat(floatTy, value);
}

TEST(DenseSplatTest, StringSplat) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Type stringType =
      OpaqueType::get(StringAttr::get(&context, "test"), "string");
  StringRef value = "test-string";
  testSplat(stringType, value);
}

TEST(DenseSplatTest, StringAttrSplat) {
  MLIRContext context;
  context.allowUnregisteredDialects();
  Type stringType =
      OpaqueType::get(StringAttr::get(&context, "test"), "string");
  Attribute stringAttr = StringAttr::get("test-string", stringType);
  testSplat(stringType, stringAttr);
}

TEST(DenseComplexTest, ComplexFloatSplat) {
  MLIRContext context;
  ComplexType complexType = ComplexType::get(Float32Type::get(&context));
  mlir::Complex<float> value(10.0, 15.0);
  testSplat(complexType, value);
}

TEST(DenseComplexTest, ComplexIntSplat) {
  MLIRContext context;
  ComplexType complexType = ComplexType::get(IntegerType::get(&context, 64));
  mlir::Complex<int64_t> value(10, 15);
  testSplat(complexType, value);
}

TEST(DenseComplexTest, ComplexAPFloatSplat) {
  MLIRContext context;
  ComplexType complexType = ComplexType::get(Float32Type::get(&context));
  mlir::Complex<APFloat> value(APFloat(10.0f), APFloat(15.0f));
  testSplat(complexType, value);
}

TEST(DenseComplexTest, ComplexAPIntSplat) {
  MLIRContext context;
  ComplexType complexType = ComplexType::get(IntegerType::get(&context, 64));
  mlir::Complex<APInt> value(APInt(64, 10), APInt(64, 15));
  testSplat(complexType, value);
}

TEST(DenseScalarTest, ExtractZeroRankElement) {
  MLIRContext context;
  const int elementValue = 12;
  IntegerType intTy = IntegerType::get(&context, 32);
  Attribute value = IntegerAttr::get(intTy, elementValue);
  RankedTensorType shape = RankedTensorType::get({}, intTy);

  auto attr = DenseElementsAttr::get(shape, llvm::ArrayRef({elementValue}));
  EXPECT_TRUE(attr.getValues<Attribute>()[0] == value);
}

TEST(DenseSplatMapValuesTest, I32ToTrue) {
  MLIRContext context;
  const int elementValue = 12;
  IntegerType boolTy = IntegerType::get(&context, 1);
  IntegerType intTy = IntegerType::get(&context, 32);
  RankedTensorType shape = RankedTensorType::get({4}, intTy);

  auto attr =
      DenseElementsAttr::get(shape, llvm::ArrayRef({elementValue}))
          .mapValues(boolTy, [](const APInt &x) {
            return x.isZero() ? APInt::getZero(1) : APInt::getAllOnes(1);
          });
  EXPECT_EQ(attr.getNumElements(), 4);
  EXPECT_TRUE(attr.isSplat());
  EXPECT_TRUE(attr.getSplatValue<BoolAttr>().getValue());
}

TEST(DenseSplatMapValuesTest, I32ToFalse) {
  MLIRContext context;
  const int elementValue = 0;
  IntegerType boolTy = IntegerType::get(&context, 1);
  IntegerType intTy = IntegerType::get(&context, 32);
  RankedTensorType shape = RankedTensorType::get({4}, intTy);

  auto attr =
      DenseElementsAttr::get(shape, llvm::ArrayRef({elementValue}))
          .mapValues(boolTy, [](const APInt &x) {
            return x.isZero() ? APInt::getZero(1) : APInt::getAllOnes(1);
          });
  EXPECT_EQ(attr.getNumElements(), 4);
  EXPECT_TRUE(attr.isSplat());
  EXPECT_FALSE(attr.getSplatValue<BoolAttr>().getValue());
}
} // namespace

//===----------------------------------------------------------------------===//
// AsmResourceBlob
//===----------------------------------------------------------------------===//

namespace {
TEST(AsmResourceBlobTest, DefaultBlobIsImmutable) {
  AsmResourceBlob blob;
  EXPECT_FALSE(blob.isMutable());
}
} // namespace

//===----------------------------------------------------------------------===//
// DenseResourceElementsAttr
//===----------------------------------------------------------------------===//

template <typename AttrT, typename T>
static void checkNativeAccess(MLIRContext *ctx, ArrayRef<T> data,
                              Type elementType) {
  auto type = RankedTensorType::get(data.size(), elementType);
  auto attr = AttrT::get(type, "resource",
                         UnmanagedAsmResourceBlob::allocateInferAlign(data));

  // Check that we can access and iterate the data properly.
  std::optional<ArrayRef<T>> attrData = attr.tryGetAsArrayRef();
  EXPECT_TRUE(attrData.has_value());
  EXPECT_EQ(*attrData, data);

  // Check that we cast to this attribute when possible.
  Attribute genericAttr = attr;
  EXPECT_TRUE(isa<AttrT>(genericAttr));
}
template <typename AttrT, typename T>
static void checkNativeIntAccess(Builder &builder, size_t intWidth) {
  T data[] = {0, 1, 2};
  checkNativeAccess<AttrT, T>(builder.getContext(), llvm::ArrayRef(data),
                              builder.getIntegerType(intWidth));
}

namespace {
TEST(DenseResourceElementsAttrTest, CheckNativeAccess) {
  MLIRContext context;
  Builder builder(&context);

  // Bool
  bool boolData[] = {true, false, true};
  checkNativeAccess<DenseBoolResourceElementsAttr>(
      &context, llvm::ArrayRef(boolData), builder.getI1Type());

  // Unsigned integers
  checkNativeIntAccess<DenseUI8ResourceElementsAttr, uint8_t>(builder, 8);
  checkNativeIntAccess<DenseUI16ResourceElementsAttr, uint16_t>(builder, 16);
  checkNativeIntAccess<DenseUI32ResourceElementsAttr, uint32_t>(builder, 32);
  checkNativeIntAccess<DenseUI64ResourceElementsAttr, uint64_t>(builder, 64);

  // Signed integers
  checkNativeIntAccess<DenseI8ResourceElementsAttr, int8_t>(builder, 8);
  checkNativeIntAccess<DenseI16ResourceElementsAttr, int16_t>(builder, 16);
  checkNativeIntAccess<DenseI32ResourceElementsAttr, int32_t>(builder, 32);
  checkNativeIntAccess<DenseI64ResourceElementsAttr, int64_t>(builder, 64);

  // Float
  float floatData[] = {0, 1, 2};
  checkNativeAccess<DenseF32ResourceElementsAttr>(
      &context, llvm::ArrayRef(floatData), builder.getF32Type());

  // Double
  double doubleData[] = {0, 1, 2};
  checkNativeAccess<DenseF64ResourceElementsAttr>(
      &context, llvm::ArrayRef(doubleData), builder.getF64Type());
}

TEST(DenseResourceElementsAttrTest, CheckNoCast) {
  MLIRContext context;
  Builder builder(&context);

  // Create a i32 attribute.
  ArrayRef<uint32_t> data;
  auto type = RankedTensorType::get(data.size(), builder.getI32Type());
  Attribute i32ResourceAttr = DenseI32ResourceElementsAttr::get(
      type, "resource", UnmanagedAsmResourceBlob::allocateInferAlign(data));

  EXPECT_TRUE(isa<DenseI32ResourceElementsAttr>(i32ResourceAttr));
  EXPECT_FALSE(isa<DenseF32ResourceElementsAttr>(i32ResourceAttr));
  EXPECT_FALSE(isa<DenseBoolResourceElementsAttr>(i32ResourceAttr));
}

TEST(DenseResourceElementsAttrTest, CheckNotMutableAllocateAndCopy) {
  MLIRContext context;
  Builder builder(&context);

  // Create a i32 attribute.
  std::vector<int32_t> data = {10, 20, 30};
  auto type = RankedTensorType::get(data.size(), builder.getI32Type());
  Attribute i32ResourceAttr = DenseI32ResourceElementsAttr::get(
      type, "resource",
      HeapAsmResourceBlob::allocateAndCopyInferAlign<int32_t>(
          data, /*is_mutable=*/false));

  EXPECT_TRUE(isa<DenseI32ResourceElementsAttr>(i32ResourceAttr));
}

TEST(DenseResourceElementsAttrTest, CheckInvalidData) {
  MLIRContext context;
  Builder builder(&context);

  // Create a bool attribute with data of the incorrect type.
  ArrayRef<uint32_t> data;
  auto type = RankedTensorType::get(data.size(), builder.getI32Type());
  EXPECT_DEBUG_DEATH(
      {
        DenseBoolResourceElementsAttr::get(
            type, "resource",
            UnmanagedAsmResourceBlob::allocateInferAlign(data));
      },
      "alignment mismatch between expected alignment and blob alignment");
}

TEST(DenseResourceElementsAttrTest, CheckInvalidType) {
  MLIRContext context;
  Builder builder(&context);

  // Create a bool attribute with incorrect type.
  ArrayRef<bool> data;
  auto type = RankedTensorType::get(data.size(), builder.getI32Type());
  EXPECT_DEBUG_DEATH(
      {
        DenseBoolResourceElementsAttr::get(
            type, "resource",
            UnmanagedAsmResourceBlob::allocateInferAlign(data));
      },
      "invalid shape element type for provided type `T`");
}
} // namespace

//===----------------------------------------------------------------------===//
// SparseElementsAttr
//===----------------------------------------------------------------------===//

namespace {
TEST(SparseElementsAttrTest, GetZero) {
  MLIRContext context;
  context.allowUnregisteredDialects();

  IntegerType intTy = IntegerType::get(&context, 32);
  FloatType floatTy = Float32Type::get(&context);
  Type mxi8Ty = MXI8Type::get(&context);
  Type stringTy = OpaqueType::get(StringAttr::get(&context, "test"), "string");

  ShapedType tensorI32 = RankedTensorType::get({2, 2}, intTy);
  ShapedType tensorF32 = RankedTensorType::get({2, 2}, floatTy);
  ShapedType tensorMXI8 = RankedTensorType::get({2, 2}, mxi8Ty);
  ShapedType tensorString = RankedTensorType::get({2, 2}, stringTy);

  auto indicesType =
      RankedTensorType::get({1, 2}, IntegerType::get(&context, 64));
  auto indices =
      DenseIntElementsAttr::get(indicesType, {APInt(64, 0), APInt(64, 0)});

  RankedTensorType intValueTy = RankedTensorType::get({1}, intTy);
  auto intValue = DenseIntElementsAttr::get(intValueTy, {1});

  RankedTensorType floatValueTy = RankedTensorType::get({1}, floatTy);
  auto floatValue = DenseFPElementsAttr::get(floatValueTy, {1.0f});

  RankedTensorType mxi8ValueTy = RankedTensorType::get({1}, mxi8Ty);
  Attribute mxi8EncodedValue =
      IntegerAttr::get(IntegerType::get(&context, 8), 64);
  auto mxi8Value = DenseElementsAttr::get(
      mxi8ValueTy, ArrayRef<Attribute>(mxi8EncodedValue));

  RankedTensorType stringValueTy = RankedTensorType::get({1}, stringTy);
  auto stringValue = DenseElementsAttr::get(stringValueTy, {StringRef("foo")});

  auto sparseInt = SparseElementsAttr::get(tensorI32, indices, intValue);
  auto sparseFloat = SparseElementsAttr::get(tensorF32, indices, floatValue);
  auto sparseMXI8 = SparseElementsAttr::get(tensorMXI8, indices, mxi8Value);
  auto sparseString =
      SparseElementsAttr::get(tensorString, indices, stringValue);

  // Only index (0, 0) contains an element, others are supposed to return
  // the zero/empty value.
  auto zeroIntValue =
      cast<IntegerAttr>(sparseInt.getValues<Attribute>()[{1, 1}]);
  EXPECT_EQ(zeroIntValue.getInt(), 0);
  EXPECT_TRUE(zeroIntValue.getType() == intTy);

  auto zeroFloatValue =
      cast<FloatAttr>(sparseFloat.getValues<Attribute>()[{1, 1}]);
  EXPECT_EQ(zeroFloatValue.getValueAsDouble(), 0.0f);
  EXPECT_TRUE(zeroFloatValue.getType() == floatTy);

  auto zeroMXI8Value =
      cast<IntegerAttr>(sparseMXI8.getValues<Attribute>()[{1, 1}]);
  EXPECT_EQ(zeroMXI8Value.getInt(), 0);
  EXPECT_TRUE(zeroMXI8Value.getType().isSignlessInteger(8));
  auto storedMXI8Value =
      cast<IntegerAttr>(sparseMXI8.getValues<Attribute>()[{0, 0}]);
  EXPECT_EQ(storedMXI8Value.getInt(), 64);
  EXPECT_TRUE(storedMXI8Value.getType().isSignlessInteger(8));

  auto zeroStringValue =
      cast<StringAttr>(sparseString.getValues<Attribute>()[{1, 1}]);
  EXPECT_TRUE(zeroStringValue.empty());
  EXPECT_TRUE(zeroStringValue.getType() == stringTy);
}

//===----------------------------------------------------------------------===//
// SubElements
//===----------------------------------------------------------------------===//

TEST(SubElementTest, Nested) {
  MLIRContext context;
  Builder builder(&context);

  BoolAttr trueAttr = builder.getBoolAttr(true);
  BoolAttr falseAttr = builder.getBoolAttr(false);
  ArrayAttr boolArrayAttr =
      builder.getArrayAttr({trueAttr, falseAttr, trueAttr});
  StringAttr strAttr = builder.getStringAttr("array");
  DictionaryAttr dictAttr =
      builder.getDictionaryAttr(builder.getNamedAttr(strAttr, boolArrayAttr));

  SmallVector<Attribute> subAttrs;
  dictAttr.walk([&](Attribute attr) { subAttrs.push_back(attr); });
  // Note that trueAttr appears only once, identical subattributes are skipped.
  EXPECT_EQ(llvm::ArrayRef(subAttrs),
            ArrayRef<Attribute>(
                {strAttr, trueAttr, falseAttr, boolArrayAttr, dictAttr}));
}

// Test how many times we call copy-ctor when building an attribute with the
// 'get' method.
TEST(CopyCountAttr, CopyCountGet) {
  MLIRContext context;
  context.loadDialect<test::TestDialect>();

  test::CopyCount::counter = 0;
  test::CopyCount copyCount("hello");
  test::TestCopyCountAttr::get(&context, std::move(copyCount));
  int counter1 = test::CopyCount::counter;
  test::CopyCount::counter = 0;
  test::TestCopyCountAttr::get(&context, std::move(copyCount));
#ifndef NDEBUG
  // One verification enabled only in assert-mode requires two copies: one for
  // calling 'verifyInvariants' and one for calling 'verify' inside
  // 'verifyInvariants'.
  EXPECT_EQ(counter1, 2);
  EXPECT_EQ(test::CopyCount::counter, 2);
#else
  EXPECT_EQ(counter1, 0);
  EXPECT_EQ(test::CopyCount::counter, 0);
#endif
}

// Test how many times we call copy-ctor when building an attribute with the
// 'getChecked' method.
TEST(CopyCountAttr, CopyCountGetChecked) {
  MLIRContext context;
  context.loadDialect<test::TestDialect>();
  test::CopyCount::counter = 0;
  test::CopyCount copyCount("hello");
  auto loc = UnknownLoc::get(&context);
  test::TestCopyCountAttr::getChecked(loc, &context, std::move(copyCount));
  int counter1 = test::CopyCount::counter;
  test::CopyCount::counter = 0;
  test::TestCopyCountAttr::getChecked(loc, &context, std::move(copyCount));
  // The verifiers require two copies: one for calling 'verifyInvariants' and
  // one for calling 'verify' inside 'verifyInvariants'.
  EXPECT_EQ(counter1, 2);
  EXPECT_EQ(test::CopyCount::counter, 2);
}

// Test stripped printing using test dialect attribute.
TEST(CopyCountAttr, PrintStripped) {
  MLIRContext context;
  context.loadDialect<test::TestDialect>();
  // Doesn't matter which dialect attribute is used, just chose TestCopyCount
  // given proximity.
  test::CopyCount::counter = 0;
  test::CopyCount copyCount("hello");
  Attribute res = test::TestCopyCountAttr::get(&context, std::move(copyCount));

  std::string str;
  llvm::raw_string_ostream os(str);
  os << "|" << res << "|";
  res.printStripped(os << "[");
  os << "]";
  EXPECT_EQ(str, "|#test.copy_count<hello>|[copy_count<hello>]");
}

//===----------------------------------------------------------------------===//
// IntegerAttr
//===----------------------------------------------------------------------===//

TEST(IntegerAttrTest, CorrectBitWidths) {
  MLIRContext context;

  // Correct APInt width for i32.
  IntegerType i32 = IntegerType::get(&context, 32);
  IntegerAttr attr32 = IntegerAttr::get(i32, APInt(32, 42));
  EXPECT_EQ(attr32.getType(), i32);
  EXPECT_EQ(attr32.getValue().getBitWidth(), 32u);
  EXPECT_EQ(attr32.getInt(), 42);

  // Correct APInt width for index type.
  IndexType indexTy = IndexType::get(&context);
  IntegerAttr attrIdx =
      IntegerAttr::get(indexTy, APInt(IndexType::kInternalStorageBitWidth, 5));
  EXPECT_EQ(attrIdx.getType(), indexTy);
  EXPECT_EQ(attrIdx.getValue().getBitWidth(),
            (unsigned)IndexType::kInternalStorageBitWidth);
}

TEST(IntegerAttrTest, SignedOverflow) {
  MLIRContext context;
  Builder builder(&context);

  IntegerAttr attr8Neg = builder.getI8IntegerAttr(-1);
  EXPECT_EQ(attr8Neg.getInt(), -1);

  IntegerAttr attr16Neg = builder.getI16IntegerAttr(-1);
  EXPECT_EQ(attr16Neg.getInt(), -1);

  IntegerAttr attr32Neg = builder.getI32IntegerAttr(-1);
  EXPECT_EQ(attr32Neg.getInt(), -1);
}

#ifndef NDEBUG
TEST(IntegerAttrDeathTest, WrongBitWidthForIntegerType) {
  MLIRContext context;
  IntegerType i32 = IntegerType::get(&context, 32);
  // APInt(8, 1) has bit width 8, but i32 requires 32.
  EXPECT_DEATH(IntegerAttr::get(i32, APInt(8, 1)),
               "APInt bit width must match integer type width");
}

TEST(IntegerAttrDeathTest, WrongBitWidthForIndexType) {
  MLIRContext context;
  IndexType indexTy = IndexType::get(&context);
  // APInt(1, 1) has bit width 1, but index type requires 64.
  EXPECT_DEATH(
      IntegerAttr::get(indexTy, APInt(1, 1)),
      "APInt bit width must match IndexType internal storage bit width");
}
#endif // NDEBUG

//===----------------------------------------------------------------------===//
// Builder::getZeroAttr and Builder::getOneAttr
//===----------------------------------------------------------------------===//

TEST(GetZeroOneAttrTest, NestedShapedElementType) {
  MLIRContext context;
  Builder builder(&context);
  IntegerType i8 = builder.getI8Type();

  RankedTensorType tensorTy = RankedTensorType::get({2}, i8);
  EXPECT_TRUE(builder.getZeroAttr(tensorTy));
  EXPECT_TRUE(builder.getOneAttr(tensorTy));

  // A vector element type does not implement DenseElementTypeInterface, so
  // it has no DenseElementsAttr form; expect null.
  VectorType vecTy = VectorType::get({4}, i8);
  RankedTensorType nestedTy = RankedTensorType::get({2}, vecTy);
  EXPECT_FALSE(builder.getZeroAttr(nestedTy));
  EXPECT_FALSE(builder.getOneAttr(nestedTy));
}

//===----------------------------------------------------------------------===//
// DenseArrayAttr
//===----------------------------------------------------------------------===//

TEST(DenseArrayAttrTest, PrintFloatElementsExactly) {
  MLIRContext context;
  auto print = [](auto attr) {
    std::string str;
    llvm::raw_string_ostream os(str);
    attr.print(os);
    return str;
  };

  // 1.00000012 and 1234.5678 need more than 7 significant digits. 1.0e-50
  // and 1.0e+300 are out of the range of an f32.
  EXPECT_EQ(print(DenseF32ArrayAttr::get(&context, {1.00000012f})),
            "[1.00000012]");
  EXPECT_EQ(print(DenseF64ArrayAttr::get(
                &context, {1234.5678, 1.0e-50, 1.0e+300,
                           std::numeric_limits<double>::infinity()})),
            "[1234.5678, 1.000000e-50, 1.000000e+300, 0x7FF0000000000000]");
}
} // namespace
