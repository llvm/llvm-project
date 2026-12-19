//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterSchema.h"
#include "lldb/Register/RegisterType.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <type_traits>

using namespace lldb_private;
using namespace lldb;
using namespace llvm;

static_assert(!std::is_convertible_v<uint32_t, RegisterID>);
static_assert(!std::is_convertible_v<RegisterID, uint32_t>);

static constexpr RegisterID PC{42}, Low{7};

static RegisterDescriptor MakePC() {
  RegisterDescriptor reg{PC, "pc", "ip", 8, eEncodingUint, eFormatHex};
  reg.numbers[eRegisterKindDWARF] = 7;
  reg.numbers[eRegisterKindEHFrame] = 4;
  return reg;
}

TEST(RegisterSchemaTest, IdentitiesAndOrder) {
  auto pc = MakePC();
  auto schema =
      cantFail(RegisterSchema::Create({pc}, {{"General", "gpr", {PC}}}));
  pc.name.clear();
  const auto *reg = schema->Find(PC);
  ASSERT_NE(reg, nullptr);
  EXPECT_EQ(reg, schema->Find("pc"));
  EXPECT_EQ(reg, schema->Find("ip"));
  EXPECT_EQ(reg, schema->FindByNumber(eRegisterKindDWARF, 7));
  EXPECT_EQ(reg, schema->FindByNumber(eRegisterKindEHFrame, 4));
  EXPECT_EQ(nullptr, schema->FindByNumber(eRegisterKindEHFrame, 7));
  EXPECT_EQ(nullptr, schema->Find(Low));
  EXPECT_EQ(schema->GetIndex(PC), 0u);
  EXPECT_EQ(schema->GetGroups().front().registers.front(), PC);
}

TEST(RegisterSchemaTest, InvalidRelationships) {
  auto pc = MakePC();
  RegisterDescriptor low{Low, "low", "", 4, eEncodingUint, eFormatHex};
  EXPECT_THAT_EXPECTED(RegisterSchema::Create({pc, pc}), Failed());
  EXPECT_THAT_EXPECTED(RegisterSchema::Create({pc}, {{"GP", "gpr", {Low}}}),
                       Failed());
  low.value_registers = {PC};
  EXPECT_THAT_EXPECTED(RegisterSchema::Create({low}), Failed());
  low.value_byte_offset = 5;
  EXPECT_THAT_EXPECTED(RegisterSchema::Create({pc, low}), Failed());
  low.value_byte_offset = 0;
  low.invalidate_registers = {PC};
  pc.invalidate_registers = {Low};
  EXPECT_THAT_EXPECTED(RegisterSchema::Create({pc, low}), Succeeded());
  pc.value_registers = {PC};
  EXPECT_THAT_EXPECTED(RegisterSchema::Create({pc, low}), Failed());
}

TEST(RegisterSchemaTest, OwnsCompositeTypes) {
  auto child = std::make_shared<RegisterTypeBuiltin>("int", eEncodingUint,
                                                     eFormatHex, 4);
  auto pc = MakePC();
  auto parent = std::make_shared<RegisterTypeVector>("pair", child.get(), 2);
  pc.type = parent.get();
  EXPECT_THAT_EXPECTED(RegisterSchema::Create({pc}, {}, {parent}), Failed());
  auto schema = cantFail(RegisterSchema::Create({pc}, {}, {child, parent}));
  child.reset();
  parent.reset();
  EXPECT_EQ(schema->Find(PC)->type->GetByteSize(), 8u);
}

TEST(RegisterSchemaTest, ResolveGenericBeforeSubregister) {
  RegisterDescriptor rsp{RegisterID{70}, "rsp",     "", 8,
                         eEncodingUint,  eFormatHex};
  RegisterDescriptor sp{RegisterID{80}, "sp", "", 2, eEncodingUint, eFormatHex};
  rsp.numbers[eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_SP;
  rsp.numbers[eRegisterKindDWARF] = sp.numbers[eRegisterKindDWARF] = 7;
  sp.value_registers = {rsp.id};
  auto schema = cantFail(RegisterSchema::Create({rsp, sp}));
  EXPECT_EQ(schema->Find("sp")->id, sp.id);
  EXPECT_EQ(schema->FindByName("sp")->id, rsp.id);
  EXPECT_EQ(schema->FindByName("RSP")->id, rsp.id);
  EXPECT_EQ(schema->FindByNumber(eRegisterKindDWARF, 7)->id, rsp.id);
  EXPECT_THAT_EXPECTED(
      RegisterSchema::Create({rsp}, {{"GP", "gp", {rsp.id, rsp.id}}}),
      Failed());
}

TEST(RegisterSchemaTest, DenseIDsMayBeInDifferentDescriptorOrders) {
  RegisterDescriptor a{RegisterID{0}, "a", "", 4, eEncodingUint, eFormatHex};
  RegisterDescriptor b{RegisterID{1}, "b", "", 4, eEncodingUint, eFormatHex};
  for (auto schema : {cantFail(RegisterSchema::Create({a, b})),
                      cantFail(RegisterSchema::Create({b, a}))}) {
    EXPECT_EQ(schema->GetRegisterAtIndex(*schema->GetIndex(a.id))->name, "a");
    EXPECT_EQ(schema->Find(b.id)->name, "b");
    EXPECT_FALSE(schema->GetIndex(RegisterID{2}));
    EXPECT_EQ(schema->Find(RegisterID::Invalid), nullptr);
  }
}

TEST(RegisterSchemaTest, DeepForwardSlices) {
  constexpr unsigned count = 16384;
  std::vector<RegisterDescriptor> registers;
  registers.reserve(count);
  for (unsigned i = 0; i < count; ++i) {
    auto &reg = registers.emplace_back(RegisterID{i}, "slice", nullptr, 1,
                                       lldb::eEncodingUint, lldb::eFormatHex);
    if (i + 1 < count)
      reg.value_registers.push_back(RegisterID{i + 1});
  }
  EXPECT_THAT_EXPECTED(RegisterSchema::Create(std::move(registers)),
                       llvm::Succeeded());
}

TEST(RegisterSchemaTest, PresentationIndicesAreIndependentOfStorage) {
  RegisterDescriptor low{Low, "low", "", 4, eEncodingUint, eFormatHex};
  auto original = cantFail(RegisterSchema::Create({MakePC(), low}));
  auto view = cantFail(original->WithUserRegisters({Low}));
  EXPECT_EQ(view.GetRegisterAtIndex(0), view.Find(PC));
  EXPECT_EQ(view.GetUserRegisterAtIndex(0), view.Find(Low));
  EXPECT_EQ(view.GetUserRegisterAtIndex(1), nullptr);
  EXPECT_EQ(view.GetRegisterAtIndex(2), nullptr);
  EXPECT_EQ(view.GetGroupAtIndex(0), nullptr);
  EXPECT_EQ(original->GetUserRegisterAtIndex(0), original->Find(PC));
  EXPECT_EQ(original->GetUserRegisterIndex(Low), 1u);
  EXPECT_EQ(view.GetUserRegisterIndex(Low), 0u);
  EXPECT_FALSE(view.GetUserRegisterIndex(PC));
  EXPECT_FALSE(view.GetUserRegisterIndex(RegisterID::Invalid));
  auto reordered = cantFail(view.WithUserRegisters({Low, PC}));
  EXPECT_EQ(reordered.GetUserRegisterIndex(PC), 1u);
  EXPECT_EQ(reordered.GetIndex(PC), 0u);
  EXPECT_THAT_EXPECTED(view.WithUserRegisters({PC, PC}), Failed());
}
