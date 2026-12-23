//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterLayout.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace llvm;

static constexpr RegisterID Full{3}, Low{9}, Zero{11};
static constexpr RegisterBufferID A{1}, B{2};

static RegisterLayoutBuilder MakeBuilder(ByteOrder order) {
  RegisterDescriptor full{Full, "full", "", 8, eEncodingUint, eFormatHex};
  RegisterDescriptor low{Low, "low", "", 4, eEncodingUint, eFormatHex};
  low.value_registers = {Full};
  low.zero_extend_parent = Full;
  RegisterDescriptor zero{Zero, "zero", "", 8, eEncodingUint, eFormatHex};
  zero.constant_value.resize(8);
  RegisterLayoutBuilder builder(
      cantFail(RegisterSchema::Create({low, zero, full})), order);
  builder.AddBuffer(A, 8);
  builder.AddBuffer(B, 4);
  return builder;
}

static RegisterLayout MakeSplit(ByteOrder order) {
  auto builder = MakeBuilder(order);
  builder.MapBytes(Full, {B, 0, 4, 4});
  builder.MapBytes(Full, {A, 1, 4, 0});
  return cantFail(std::move(builder).Build());
}

TEST(RegisterLayoutTest, SplitRegisterAndConstant) {
  const uint8_t a[] = {0xff, 1, 2, 3, 4};
  const uint8_t b[] = {5, 6, 7, 8};
  auto layout = MakeSplit(eByteOrderBig);
  EXPECT_EQ(cantFail(layout.Read(Full, {{A, a}, {B, b}})).GetAsUInt64(),
            0x0506070801020304ULL);
  EXPECT_EQ(cantFail(layout.Read(Low, {{A, a}})).GetAsUInt32(), 0x01020304u);
  EXPECT_EQ(cantFail(layout.Read(Zero, {})).GetAsUInt64(), 0u);
  EXPECT_THAT_EXPECTED(layout.Read(Full, {{A, a}}), Failed());
  EXPECT_THAT_EXPECTED(layout.Read(Full, {{A, b}, {B, b}}), Failed());
}

TEST(RegisterLayoutTest, AliasUsesTargetOrder) {
  const uint8_t bytes[] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (auto order : {eByteOrderBig, eByteOrderLittle}) {
    auto builder = MakeBuilder(order);
    builder.Map(Full, A, 0);
    auto layout = cantFail(std::move(builder).Build());
    EXPECT_EQ(cantFail(layout.Read(Low, {{A, bytes}})).GetAsUInt32(),
              order == eByteOrderBig ? 0x05060708u : 0x04030201u);
  }
}

TEST(RegisterLayoutTest, RejectsInvalidPlacement) {
  auto outside = MakeBuilder(eByteOrderLittle);
  outside.Map(Full, A, UINT32_MAX);
  EXPECT_THAT_EXPECTED(std::move(outside).Build(), Failed());
  auto overlap = MakeBuilder(eByteOrderLittle);
  overlap.MapBytes(Full, {A, 0, 4, 0});
  overlap.MapBytes(Full, {B, 0, 4, 3});
  EXPECT_THAT_EXPECTED(std::move(overlap).Build(), Failed());
  auto repeated = MakeBuilder(eByteOrderLittle);
  repeated.MapBytes(Full, {A, 0, 4, 0});
  repeated.MapBytes(Full, {A, 2, 4, 4});
  EXPECT_THAT_EXPECTED(std::move(repeated).Build(), Failed());
  auto alias = MakeBuilder(eByteOrderLittle);
  alias.Map(Full, A, 0);
  alias.Map(Low, B, 0);
  EXPECT_THAT_EXPECTED(std::move(alias).Build(), Failed());
}

TEST(RegisterLayoutTest, ZeroExtensionChecksAllParentBuffersBeforeWriting) {
  for (auto order : {eByteOrderBig, eByteOrderLittle}) {
    auto layout = MakeSplit(order);
    uint8_t a[] = {0x99, 1, 2, 3, 4};
    uint8_t b[] = {5, 6, 7, 8};
    using Access = RegisterLayout::Access;
    EXPECT_THAT(cantFail(layout.GetRequiredBuffers(Low, Access::Read)),
                testing::ElementsAre(A));
    EXPECT_THAT(cantFail(layout.GetRequiredBuffers(Low, Access::Write)),
                testing::ElementsAre(A, B));
    RegisterValue value(uint32_t(0x12345678));
    EXPECT_THAT_ERROR(layout.Write(Low, value, {{A, a}}), Failed());
    EXPECT_EQ(a[1], 1);
    EXPECT_THAT_ERROR(layout.Write(Low, value, {{A, a}, {B, b}}), Succeeded());
    EXPECT_EQ(a[0], 0x99);
    EXPECT_EQ(cantFail(layout.Read(Full, {{A, a}, {B, b}})).GetAsUInt64(),
              0x12345678ULL);
    EXPECT_THAT_ERROR(layout.Write(Zero, value, {}), Failed());
  }
}

TEST(RegisterLayoutTest, StoringObservedBytesPreservesTheRestOfTheParent) {
  for (auto order : {eByteOrderBig, eByteOrderLittle}) {
    auto layout = MakeSplit(order);
    uint8_t a[] = {0x99, 1, 2, 3, 4};
    uint8_t b[] = {5, 6, 7, 8};
    const uint8_t low[] = {9, 10, 11, 12};
    EXPECT_THAT_ERROR(layout.StoreRegisterBytes(Low, low, {{A, a}}),
                      Succeeded());
    EXPECT_EQ(a[0], 0x99);
    EXPECT_EQ(cantFail(layout.Read(Full, {{A, a}, {B, b}})).GetAsUInt64(),
              order == eByteOrderBig ? 0x05060708090a0b0cULL
                                     : 0x080706050c0b0a09ULL);
    const uint8_t full[] = {1, 2, 3, 4, 5, 6, 7, 8};
    EXPECT_THAT_ERROR(layout.StoreRegisterBytes(Full, low, {{A, a}, {B, b}}),
                      Failed());
    EXPECT_THAT_ERROR(layout.StoreRegisterBytes(Full, full, {{A, a}}),
                      Failed());
    EXPECT_EQ(a[1], 9u);
    EXPECT_THAT_ERROR(layout.StoreRegisterBytes(Full, full, {{A, a}, {B, b}}),
                      Succeeded());
    EXPECT_EQ(cantFail(layout.Read(Full, {{A, a}, {B, b}})).GetAsUInt64(),
              order == eByteOrderBig ? 0x0102030405060708ULL
                                     : 0x0807060504030201ULL);
    EXPECT_THAT_ERROR(layout.StoreRegisterBytes(Zero, full, {}), Failed());
  }
}

TEST(RegisterLayoutTest, SplitVectorAndOverlappingXMM) {
  // YMM0 is split across the legacy XMM area and the AVX upper halves.
  RegisterDescriptor ymm{Full, "ymm0",          "",
                         32,   eEncodingVector, eFormatVectorOfUInt8};
  RegisterDescriptor xmm{Low, "xmm0",          "",
                         16,  eEncodingVector, eFormatVectorOfUInt8};
  xmm.value_registers = {Full};
  RegisterLayoutBuilder builder(cantFail(RegisterSchema::Create({xmm, ymm})),
                                eByteOrderLittle);
  builder.AddBuffer(A, 16);
  builder.AddBuffer(B, 16);
  builder.MapBytes(Full, {A, 0, 16, 0});
  builder.MapBytes(Full, {B, 0, 16, 16});
  auto layout = cantFail(std::move(builder).Build());

  uint8_t bytes[32];
  for (unsigned i = 0; i < sizeof(bytes); ++i)
    bytes[i] = i;
  RegisterValue value;
  value.SetBytes(bytes, 32, eByteOrderLittle);
  uint8_t lower[16] = {}, upper[16] = {};
  EXPECT_THAT_ERROR(layout.Write(Full, value, {{A, lower}, {B, upper}}),
                    Succeeded());
  EXPECT_EQ(lower[15], 15);
  EXPECT_EQ(upper[0], 16);
  value.SetBytes(bytes + 16, 16, eByteOrderLittle);
  EXPECT_THAT_ERROR(layout.Write(Low, value, {{A, lower}}), Succeeded());
  auto result = cantFail(layout.Read(Full, {{A, lower}, {B, upper}}));
  ASSERT_EQ(result.GetByteSize(), 32u);
  auto *data = static_cast<const uint8_t *>(result.GetBytes());
  EXPECT_TRUE(std::equal(data, data + 16, bytes + 16));
  EXPECT_TRUE(std::equal(data + 16, data + 32, bytes + 16));
}
