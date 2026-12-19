//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterLayout.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <array>

using namespace lldb_private;
using namespace llvm;

TEST(RegisterLayoutBufferTest, SelectsBuffersForLogicalValuesAndWiderWrites) {
  RegisterDescriptor parent;
  parent.id = RegisterID{90};
  parent.name = "parent";
  parent.byte_size = 8;
  auto alias = parent;
  alias.id = RegisterID{7};
  alias.name = "alias";
  alias.byte_size = 4;
  alias.value_registers = {RegisterID{90}};
  alias.zero_extend_parent = RegisterID{90};
  auto constant = parent;
  constant.id = RegisterID{200};
  constant.name = "zero";
  constant.constant_value.resize(8, 0);
  auto description = RegisterSchema::Build({alias, constant, parent});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  RegisterLayoutBuilder layout_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderLittle);
  layout_builder.AddBuffer(RegisterBufferID{3}, 8);
  layout_builder.AddBuffer(RegisterBufferID{5}, 8);
  auto whole = RegisterLocation::Split(
      {{RegisterBufferID{3}, 0, 4, 0}, {RegisterBufferID{5}, 0, 4, 4}});
  layout_builder.AddLocation(RegisterID{90}, whole);
  layout_builder.AddBuffer(RegisterBufferID{6}, 4);
  auto part = RegisterLocation::InBuffer(RegisterBufferID{6}, 0, 4);
  layout_builder.AddLocation(RegisterID{7}, part);
  auto layout = llvm::cantFail(std::move(layout_builder).Build());

  auto read =
      layout.GetRequiredBuffers(RegisterID{7}, RegisterLayout::Access::Read);
  auto write =
      layout.GetRequiredBuffers(RegisterID{7}, RegisterLayout::Access::Write);
  auto zero =
      layout.GetRequiredBuffers(RegisterID{200}, RegisterLayout::Access::Read);
  ASSERT_THAT_EXPECTED(read, Succeeded());
  ASSERT_THAT_EXPECTED(write, Succeeded());
  ASSERT_THAT_EXPECTED(zero, Succeeded());
  EXPECT_THAT(*read, testing::ElementsAre(RegisterBufferID{6}));
  EXPECT_THAT(*write,
              testing::ElementsAre(RegisterBufferID{3}, RegisterBufferID{5}));
  std::array<uint8_t, 8> low{}, high{};
  high.fill(0xff);
  MutableRegisterBuffer output[] = {{RegisterBufferID{3}, low},
                                    {RegisterBufferID{5}, high}};
  ASSERT_THAT_ERROR(
      layout.Write(RegisterID{7}, RegisterValue(uint32_t(42)), output),
      Succeeded());
  EXPECT_EQ(low[0], 42u);
  EXPECT_EQ(high[3], 0u);
  EXPECT_EQ(high[4], 0xffu);
  EXPECT_TRUE(zero->empty());
  EXPECT_THAT_EXPECTED(
      layout.GetRequiredBuffers(RegisterID{200}, RegisterLayout::Access::Write),
      Failed());
  EXPECT_THAT_EXPECTED(
      layout.GetRequiredBuffers(RegisterID{99}, RegisterLayout::Access::Read),
      Failed());
}

namespace {

llvm::Error ReadEncodedByte(llvm::ArrayRef<RegisterBuffer> buffers,
                            lldb::ByteOrder,
                            llvm::MutableArrayRef<uint8_t> value) {
  auto data = llvm::find_if(buffers, [](const auto &buffer) {
    return buffer.buffer == RegisterBufferID{1};
  });
  auto key = llvm::find_if(buffers, [](const auto &buffer) {
    return buffer.buffer == RegisterBufferID{2};
  });
  value[0] = data->bytes[1] ^ key->bytes[0];

  return llvm::Error::success();
}

llvm::Error WriteEncodedByte(llvm::ArrayRef<uint8_t> value, lldb::ByteOrder,
                             llvm::ArrayRef<MutableRegisterBuffer> buffers) {
  auto data = llvm::find_if(buffers, [](const auto &buffer) {
    return buffer.buffer == RegisterBufferID{1};
  });
  auto key = llvm::find_if(buffers, [](const auto &buffer) {
    return buffer.buffer == RegisterBufferID{2};
  });
  data->bytes[1] = value[0] ^ key->bytes[0];

  return llvm::Error::success();
}

const RegisterConversion EncodedByte{1, ReadEncodedByte, WriteEncodedByte};
const RegisterConversion OtherEncodedByte{1, ReadEncodedByte, WriteEncodedByte};

} // namespace

TEST(RegisterLayoutBufferTest,
     ConversionsDeclareDependenciesAndPreserveOtherBytes) {
  RegisterDescriptor reg;
  reg.id = RegisterID{9};
  reg.name = "encoded";
  reg.byte_size = 1;
  auto description = std::make_shared<RegisterSchema>(
      llvm::cantFail(RegisterSchema::Build({reg})));
  RegisterLayoutBuilder draft(description, lldb::eByteOrderLittle);
  draft.AddBuffer(RegisterBufferID{1}, 3);
  draft.AddBuffer(RegisterBufferID{2}, 1);
  auto location = RegisterLocation::Converted(
      EncodedByte, {{RegisterBufferID{1}, 1, 1}, {RegisterBufferID{2}, 0, 1}});
  draft.AddLocation(RegisterID{9}, location);
  auto layout_builder = draft;
  auto layout = llvm::cantFail(std::move(layout_builder).Build());
  auto required =
      layout.GetRequiredBuffers(RegisterID{9}, RegisterLayout::Access::Write);
  ASSERT_THAT_EXPECTED(required, Succeeded());
  EXPECT_THAT(*required,
              testing::ElementsAre(RegisterBufferID{1}, RegisterBufferID{2}));
  std::array<uint8_t, 3> bytes{0xaa, 0x12, 0xbb};
  std::array<uint8_t, 1> key{0xff};
  const RegisterBuffer read[] = {{RegisterBufferID{1}, bytes},
                                 {RegisterBufferID{2}, key}};

  auto value = layout.Read(RegisterID{9}, read);
  ASSERT_THAT_EXPECTED(value, Succeeded());
  EXPECT_EQ(value->GetAsUInt8(), 0xed);
  const RegisterBuffer reversed[] = {{RegisterBufferID{2}, key},
                                     {RegisterBufferID{1}, bytes}};
  auto reordered = layout.Read(RegisterID{9}, reversed);
  ASSERT_THAT_EXPECTED(reordered, Succeeded());
  EXPECT_EQ(reordered->GetAsUInt8(), 0xed);

  const MutableRegisterBuffer write[] = {{RegisterBufferID{1}, bytes},
                                         {RegisterBufferID{2}, key}};
  ASSERT_THAT_ERROR(
      layout.Write(RegisterID{9}, RegisterValue(uint8_t(0x34)), write),
      Succeeded());
  EXPECT_EQ(bytes, (std::array<uint8_t, 3>{0xaa, 0xcb, 0xbb}));
  EXPECT_EQ(key[0], 0xff);

  EXPECT_THAT_EXPECTED(
      layout.Read(RegisterID{9}, llvm::ArrayRef<RegisterBuffer>(read, 1)),
      Failed());
  const MutableRegisterBuffer truncated[] = {
      {RegisterBufferID{1}, llvm::MutableArrayRef<uint8_t>(bytes.data(), 1)},
      {RegisterBufferID{2}, key}};
  EXPECT_THAT_ERROR(
      layout.Write(RegisterID{9}, RegisterValue(uint8_t(0x56)), truncated),
      Failed());
  EXPECT_EQ(bytes[1], 0xcb);

  auto same_builder = draft;
  auto same = llvm::cantFail(std::move(same_builder).Build());
  EXPECT_TRUE(layout.HasSameStorage(same));
  location = RegisterLocation::Converted(
      OtherEncodedByte,
      {{RegisterBufferID{1}, 1, 1}, {RegisterBufferID{2}, 0, 1}});
  RegisterLayoutBuilder other_builder(description, lldb::eByteOrderLittle);
  other_builder.AddBuffer(RegisterBufferID{1}, 3);
  other_builder.AddBuffer(RegisterBufferID{2}, 1);
  other_builder.AddLocation(RegisterID{9}, location);
  auto other = llvm::cantFail(std::move(other_builder).Build());
  EXPECT_FALSE(layout.HasSameStorage(other));
}

TEST(RegisterLayoutBufferTest, RejectsInvalidConversionDefinitions) {
  RegisterDescriptor reg;
  reg.id = RegisterID{9};
  reg.name = "encoded";
  reg.byte_size = 1;
  auto description = std::make_shared<RegisterSchema>(
      llvm::cantFail(RegisterSchema::Build({reg})));
  const std::vector<RegisterByteMapping> inputs = {{RegisterBufferID{1}, 1, 1},
                                                   {RegisterBufferID{2}, 0, 1}};
  auto check = [&](RegisterLocation location) {
    RegisterLayoutBuilder draft_builder(description, lldb::eByteOrderLittle);
    draft_builder.AddBuffer(RegisterBufferID{1}, 3);
    draft_builder.AddBuffer(RegisterBufferID{2}, 1);
    draft_builder.AddLocation(RegisterID{9}, std::move(location));
    EXPECT_THAT_EXPECTED(std::move(draft_builder).Build(), Failed());
  };

  check(RegisterLocation::Converted(
      EncodedByte, {{RegisterBufferID{1}, 3, 1}, {RegisterBufferID{2}, 0, 1}}));
  check(
      RegisterLocation::Converted(EncodedByte, {{RegisterBufferID{99}, 1, 1},
                                                {RegisterBufferID{2}, 0, 1}}));
  check(
      RegisterLocation::Converted(EncodedByte, {{RegisterBufferID{1}, 1, 1, 1},
                                                {RegisterBufferID{2}, 0, 1}}));
  check(RegisterLocation::Converted(EncodedByte, {}));

  static const RegisterConversion wrong_size{2, ReadEncodedByte,
                                             WriteEncodedByte};
  check(RegisterLocation::Converted(wrong_size, inputs));
  static const RegisterConversion no_read{1, nullptr, WriteEncodedByte};
  check(RegisterLocation::Converted(no_read, inputs));
  static const RegisterConversion no_write{1, ReadEncodedByte, nullptr};
  check(RegisterLocation::Converted(no_write, inputs));
}

TEST(RegisterLayoutBufferTest,
     DerivesAliasChainsAcrossPiecesInEitherByteOrder) {
  RegisterDescriptor parent;
  parent.id = RegisterID{90};
  parent.name = "whole";
  parent.byte_size = 8;
  auto alias = parent;
  alias.id = RegisterID{7};
  alias.name = "part";
  alias.byte_size = 4;
  alias.value_registers = {RegisterID{90}};
  alias.value_byte_offset = 2;
  auto high = alias;
  high.id = RegisterID{3};
  high.name = "high";
  high.byte_size = 1;
  high.value_registers = {RegisterID{7}};
  high.value_byte_offset = 3;
  auto description = std::make_shared<RegisterSchema>(
      llvm::cantFail(RegisterSchema::Build({high, alias, parent})));

  for (auto order : {lldb::eByteOrderLittle, lldb::eByteOrderBig}) {
    RegisterLayoutBuilder draft(description, order);
    draft.AddBuffer(RegisterBufferID{1}, 4);
    draft.AddBuffer(RegisterBufferID{2}, 4);
    auto whole = RegisterLocation::Split(
        {{RegisterBufferID{1}, 0, 4, 0}, {RegisterBufferID{2}, 0, 4, 4}});
    draft.AddLocation(RegisterID{90}, whole);
    auto layout_builder = draft;
    auto layout = llvm::cantFail(std::move(layout_builder).Build());
    ASSERT_EQ(layout.Find(RegisterID{7})->GetMappings().size(), 2u);
    std::array<uint8_t, 4> first{1, 2, 3, 4}, second{5, 6, 7, 8};
    const RegisterBuffer read[] = {{RegisterBufferID{1}, first},
                                   {RegisterBufferID{2}, second}};
    auto value = layout.Read(RegisterID{7}, read);
    auto top = layout.Read(RegisterID{3}, read);
    ASSERT_THAT_EXPECTED(value, Succeeded());
    ASSERT_THAT_EXPECTED(top, Succeeded());
    EXPECT_EQ(value->GetAsUInt32(),
              order == lldb::eByteOrderLittle ? 0x06050403u : 0x03040506u);
    EXPECT_EQ(top->GetAsUInt8(), order == lldb::eByteOrderLittle ? 6u : 3u);

    const MutableRegisterBuffer write[] = {{RegisterBufferID{1}, first},
                                           {RegisterBufferID{2}, second}};
    ASSERT_THAT_ERROR(
        layout.Write(RegisterID{7}, RegisterValue(uint32_t(0xaabbccdd)), write),
        Succeeded());
    EXPECT_EQ(first[0], 1u);
    EXPECT_EQ(first[1], 2u);
    EXPECT_EQ(second[2], 7u);
    EXPECT_EQ(second[3], 8u);

    auto explicit_location = RegisterLocation::Unavailable();
    draft.AddLocation(RegisterID{7}, explicit_location);
    auto unavailable_builder = draft;
    auto unavailable = llvm::cantFail(std::move(unavailable_builder).Build());
    EXPECT_THAT_EXPECTED(unavailable.Read(RegisterID{7}, read), Failed());
    EXPECT_EQ(unavailable.Find(RegisterID{3}), nullptr);
  }
}
