//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterLayout.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <array>
#include <type_traits>

using namespace lldb_private;
using namespace llvm;

static RegisterDescriptor Register(RegisterID id, const char *name,
                                   uint32_t size = 8) {
  RegisterDescriptor reg;
  reg.id = id;
  reg.name = name;
  reg.byte_size = size;
  return reg;
}

static RegisterLocation Stored(RegisterBufferID buffer, uint64_t offset,
                               uint32_t size = 8) {
  auto result = RegisterLocation::InBuffer(buffer, offset, size);

  return result;
}

TEST(RegisterLayoutTest, PublishedLayoutRetainsSchemaAndMappings) {
  static_assert(!std::is_default_constructible_v<RegisterLayout>);
  static_assert(!std::is_default_constructible_v<RegisterLocation>);
  static_assert(!std::is_convertible_v<RegisterID, RegisterBufferID>);
  static_assert(!std::is_convertible_v<RegisterBufferID, RegisterID>);
  static_assert(!std::is_convertible_v<uint32_t, RegisterBufferID>);
  auto description = std::make_shared<RegisterSchema>(
      llvm::cantFail(RegisterSchema::Build({Register(RegisterID{42}, "pc")})));
  RegisterLayoutBuilder builder(description, lldb::eByteOrderBig);
  builder.AddBuffer(RegisterBufferID{7}, 16);
  builder.Map(RegisterID{42}, RegisterBufferID{7}, 8);
  auto layout = llvm::cantFail(std::move(builder).Build());
  EXPECT_EQ(layout.GetSchema(), description);
  EXPECT_EQ(layout.GetByteOrder(), lldb::eByteOrderBig);
  EXPECT_EQ(layout.GetBufferSize(RegisterBufferID{7}), 16u);
  ASSERT_NE(layout.Find(RegisterID{42}), nullptr);
  EXPECT_EQ(layout.Find(RegisterID{42})->GetMappings()[0].byte_offset, 8u);
}

TEST(RegisterLayoutTest, RebindingPreservesLocationsByID) {
  const RegisterID a{0xfffffffe}, b{7}, c{42};
  const RegisterBufferID buffer{18};
  const auto first = Register(a, "first");
  const auto second = Register(b, "second");
  const auto hidden = Register(c, "hidden");
  RegisterLayoutBuilder builder(
      cantFail(RegisterSchema::Create({first, second, hidden})),
      lldb::eByteOrderLittle);
  builder.AddBuffer(buffer, 16);
  builder.Map(a, buffer, 8);
  builder.Map(b, buffer, 0);
  auto layout = cantFail(std::move(builder).Build());
  auto reordered = cantFail(layout.WithSchema(
      cantFail(RegisterSchema::Create({hidden, second, first}))));
  EXPECT_TRUE(layout.HasSameStorage(reordered));
  EXPECT_EQ(reordered.Find(c), nullptr);
  ASSERT_NE(reordered.Find(a), nullptr);
  EXPECT_EQ(reordered.Find(a)->GetMappings().front().byte_offset, 8u);
  EXPECT_THAT_EXPECTED(
      layout.WithSchema(cantFail(RegisterSchema::Create({first, hidden}))),
      Failed());
}

TEST(RegisterLayoutTest, SameDescriptionDifferentLayoutsAndByteOrders) {
  auto description = RegisterSchema::Build({Register(RegisterID{42}, "pc")});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  RegisterLayoutBuilder little_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderLittle);
  RegisterLayoutBuilder big_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderBig);
  little_builder.AddBuffer(RegisterBufferID{7}, 16);
  big_builder.AddBuffer(RegisterBufferID{7}, 16);
  little_builder.AddLocation(RegisterID{42}, Stored(RegisterBufferID{7}, 0));
  big_builder.AddLocation(RegisterID{42}, Stored(RegisterBufferID{7}, 8));
  std::array<uint8_t, 16> a{}, b{};
  a.fill(0xcc);
  b.fill(0xdd);
  MutableRegisterBuffer a_data{RegisterBufferID{7}, a},
      b_data{RegisterBufferID{7}, b};
  RegisterValue value(uint64_t(0x0102030405060708));
  auto little = llvm::cantFail(std::move(little_builder).Build());

  ASSERT_THAT_ERROR(little.Write(RegisterID{42}, value, a_data), Succeeded());
  auto big = llvm::cantFail(std::move(big_builder).Build());

  ASSERT_THAT_ERROR(big.Write(RegisterID{42}, value, b_data), Succeeded());
  EXPECT_EQ(a[0], 8);
  EXPECT_EQ(a[8], 0xcc);
  EXPECT_EQ(b[0], 0xdd);
  EXPECT_EQ(b[8], 1);
  RegisterBuffer a_read{RegisterBufferID{7}, a}, b_read{RegisterBufferID{7}, b};
  auto a_value = little.Read(RegisterID{42}, a_read);
  auto b_value = big.Read(RegisterID{42}, b_read);
  ASSERT_THAT_EXPECTED(a_value, Succeeded());
  ASSERT_THAT_EXPECTED(b_value, Succeeded());
  EXPECT_EQ(a_value->GetAsUInt64(), value.GetAsUInt64());
  EXPECT_EQ(b_value->GetAsUInt64(), value.GetAsUInt64());
}

TEST(RegisterLayoutTest, CompositeConstantAndUnavailableRegisters) {
  auto description = RegisterSchema::Build(
      {Register(RegisterID{1}, "split"), Register(RegisterID{2}, "zero"),
       Register(RegisterID{3}, "missing")});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  RegisterLayoutBuilder layout_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderLittle);
  layout_builder.AddBuffer(RegisterBufferID{8}, 4);
  layout_builder.AddBuffer(RegisterBufferID{9}, 4);
  auto split = RegisterLocation::Split(
      {{RegisterBufferID{8}, 0, 4, 0}, {RegisterBufferID{9}, 0, 4, 4}});
  layout_builder.AddLocation(RegisterID{1}, split);
  auto zero = RegisterLocation::Constant(std::vector<uint8_t>(8));
  layout_builder.AddLocation(RegisterID{2}, zero);
  layout_builder.AddLocation(RegisterID{3}, RegisterLocation::Unavailable());
  std::array<uint8_t, 4> low{1, 2, 3, 4}, high{5, 6, 7, 8};
  const RegisterBuffer buffers[] = {{RegisterBufferID{8}, low},
                                    {RegisterBufferID{9}, high}};
  auto layout = llvm::cantFail(std::move(layout_builder).Build());

  auto result = layout.Read(RegisterID{1}, buffers);
  ASSERT_THAT_EXPECTED(result, Succeeded());
  EXPECT_EQ(result->GetAsUInt64(), 0x0807060504030201ULL);
  auto constant = layout.Read(RegisterID{2}, {});
  ASSERT_THAT_EXPECTED(constant, Succeeded());
  EXPECT_EQ(constant->GetAsUInt64(), 0u);
  EXPECT_THAT_EXPECTED(layout.Read(RegisterID{3}, buffers), Failed());
}

TEST(RegisterLayoutTest, RejectsTruncationWithoutPartialWrites) {
  auto description = RegisterSchema::Build({Register(RegisterID{1}, "split")});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  RegisterLayoutBuilder layout_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderLittle);
  layout_builder.AddBuffer(RegisterBufferID{0}, 4);
  layout_builder.AddBuffer(RegisterBufferID{1}, 4);
  auto split = RegisterLocation::Split(
      {{RegisterBufferID{0}, 0, 4, 0}, {RegisterBufferID{1}, 0, 4, 4}});
  layout_builder.AddLocation(RegisterID{1}, split);
  std::array<uint8_t, 4> first{9, 9, 9, 9};
  std::array<uint8_t, 3> truncated{8, 8, 8};
  const MutableRegisterBuffer buffers[] = {{RegisterBufferID{0}, first},
                                           {RegisterBufferID{1}, truncated}};
  auto layout = llvm::cantFail(std::move(layout_builder).Build());

  EXPECT_THAT_ERROR(
      layout.Write(RegisterID{1}, RegisterValue(uint64_t(0)), buffers),
      Failed());
  EXPECT_EQ(first, (std::array<uint8_t, 4>{9, 9, 9, 9}));
}

TEST(RegisterLayoutTest, RejectsOverflowAndOverlappingPieces) {
  auto description = RegisterSchema::Build({Register(RegisterID{1}, "r")});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  RegisterLayoutBuilder overflow_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderLittle);
  overflow_builder.AddBuffer(RegisterBufferID{0}, 8);
  overflow_builder.AddLocation(RegisterID{1},
                               Stored(RegisterBufferID{0}, UINT64_MAX));
  EXPECT_THAT_EXPECTED(std::move(overflow_builder).Build(), Failed());
  RegisterLayoutBuilder overlap_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderLittle);
  overlap_builder.AddBuffer(RegisterBufferID{0}, 8);
  auto mappings = RegisterLocation::Split(
      {{RegisterBufferID{0}, 0, 4, 0}, {RegisterBufferID{0}, 4, 4, 0}});
  overlap_builder.AddLocation(RegisterID{1}, mappings);
  EXPECT_THAT_EXPECTED(std::move(overlap_builder).Build(), Failed());
}

TEST(RegisterLayoutTest, ArchitectureConstantDoesNotRequireAStorageBank) {
  auto zero = Register(RegisterID{51}, "zero", 4);
  zero.constant_value = {0, 0, 0, 0};
  auto description = RegisterSchema::Build({zero});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  RegisterLayoutBuilder layout_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderBig);
  auto layout = llvm::cantFail(std::move(layout_builder).Build());

  auto value = layout.Read(RegisterID{51}, {});
  ASSERT_THAT_EXPECTED(value, Succeeded());
  EXPECT_EQ(value->GetAsUInt32(), 0u);
  EXPECT_THAT_ERROR(
      layout.Write(RegisterID{51}, RegisterValue(uint32_t(1)), {}), Failed());
}

TEST(RegisterLayoutTest, ExplicitlyZeroFilledLanesAreReadAndValidatedOnWrite) {
  auto description =
      RegisterSchema::Build({Register(RegisterID{1}, "vector", 16)});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  RegisterLayoutBuilder layout_builder(
      std::make_shared<RegisterSchema>(*description), lldb::eByteOrderLittle);
  layout_builder.AddBuffer(RegisterBufferID{3}, 8);
  auto location =
      RegisterLocation::InBuffer(RegisterBufferID{3}, 0, 8, /*zero_fill=*/true);
  layout_builder.AddLocation(RegisterID{1}, location);
  std::array<uint8_t, 8> bytes{};
  bytes[0] = 17;
  RegisterBuffer input{RegisterBufferID{3}, bytes};
  auto layout = llvm::cantFail(std::move(layout_builder).Build());

  auto value = layout.Read(RegisterID{1}, input);
  ASSERT_THAT_EXPECTED(value, Succeeded());
  EXPECT_EQ(value->GetByteSize(), 16u);
  EXPECT_EQ(static_cast<const uint8_t *>(value->GetBytes())[0], 17);
  EXPECT_EQ(static_cast<const uint8_t *>(value->GetBytes())[15], 0);
  std::array<uint8_t, 16> invalid{};
  invalid[15] = 1;
  RegisterValue write(invalid, lldb::eByteOrderLittle);
  MutableRegisterBuffer output{RegisterBufferID{3}, bytes};
  EXPECT_THAT_ERROR(layout.Write(RegisterID{1}, write, output), Failed());
  EXPECT_EQ(bytes[0], 17);
}

TEST(RegisterLayoutTest, ComparesStorageIndependentlyOfSchemaOwnership) {
  auto make = [](uint64_t offset) {
    auto description = std::make_shared<RegisterSchema>(
        cantFail(RegisterSchema::Build({Register(RegisterID{42}, "value")})));
    RegisterLayoutBuilder draft_builder(description, lldb::eByteOrderLittle);
    draft_builder.AddBuffer(RegisterBufferID{3}, 16);
    draft_builder.AddLocation(RegisterID{42},
                              Stored(RegisterBufferID{3}, offset));
    auto draft = llvm::cantFail(std::move(draft_builder).Build());
    return draft;
  };
  auto first = make(0);
  auto same = make(0);
  EXPECT_NE(first.GetSchema(), same.GetSchema());
  EXPECT_TRUE(first.HasSameStorage(same));
  EXPECT_FALSE(first.HasSameStorage(make(8)));

  auto invalid = first.WithSchema(nullptr);
  EXPECT_THAT_EXPECTED(invalid, Failed());
  EXPECT_TRUE(first.HasSameStorage(same));
}

TEST(RegisterLayoutTest, RejectsConflictingBuilderInputs) {
  static_assert(!std::is_default_constructible_v<RegisterSchema>);
  auto schema =
      cantFail(RegisterSchema::Create({Register(RegisterID{42}, "pc")}));
  RegisterLayoutBuilder empty(schema, lldb::eByteOrderLittle);
  empty.AddBuffer(RegisterBufferID{7}, 0);
  EXPECT_THAT_EXPECTED(std::move(empty).Build(), Failed());

  RegisterLayoutBuilder duplicate(schema, lldb::eByteOrderLittle);
  duplicate.AddBuffer(RegisterBufferID{7}, 8);
  duplicate.AddBuffer(RegisterBufferID{7}, 8);
  EXPECT_THAT_EXPECTED(std::move(duplicate).Build(), Failed());

  RegisterLayoutBuilder constant(schema, lldb::eByteOrderLittle);
  constant.AddLocation(RegisterID{42}, RegisterLocation::Constant({0}));
  EXPECT_THAT_EXPECTED(std::move(constant).Build(), Failed());

  RegisterLayoutBuilder conflict(schema, lldb::eByteOrderLittle);
  conflict.AddBuffer(RegisterBufferID{7}, 8);
  conflict.AddLocation(RegisterID{42}, Stored(RegisterBufferID{7}, 0));
  conflict.Map(RegisterID{42}, RegisterBufferID{7}, 0);
  EXPECT_THAT_EXPECTED(std::move(conflict).Build(), Failed());
}
