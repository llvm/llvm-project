//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterSchema.h"
#include "lldb/Register/RegisterTypeFlags.h"
#include "llvm/Support/Casting.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace llvm;

static RegisterDescriptor MakeRegister(RegisterID id, const char *name,
                                       uint32_t size = 8) {
  RegisterDescriptor reg;
  reg.id = id;
  reg.name = name;
  reg.byte_size = size;
  return reg;
}

TEST(RegisterSchemaTest, OwnsNamesAndSeparatesIDsFromIndices) {
  auto first = MakeRegister(RegisterID{42}, "pc");
  first.alt_name = "instruction_pointer";
  auto description = RegisterSchema::Build(
      {first, MakeRegister(RegisterID{9}, "sp")},
      {{"General", "gpr", {RegisterID{9}, RegisterID{42}}}});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  first.name = "changed";
  EXPECT_EQ(description->Find(RegisterID{42})->name, "pc");
  EXPECT_EQ(description->Find("instruction_pointer")->id, RegisterID{42u});
  EXPECT_EQ(description->GetGroups()[0].registers[0], RegisterID{9u});

  const RegisterID order[] = {RegisterID{9}, RegisterID{42}};
  auto selected = description->WithUserRegisters(order);
  ASSERT_THAT_EXPECTED(selected, Succeeded());
  EXPECT_EQ(selected->GetUserRegisters()[0], RegisterID{9});
  EXPECT_EQ(selected->Find(selected->GetUserRegisters()[0])->name, "sp");
  EXPECT_EQ(selected->Find(RegisterID{9})->numbers[lldb::eRegisterKindLLDB],
            LLDB_INVALID_REGNUM);
  EXPECT_EQ(selected->GetGroups()[0].registers[0], RegisterID{9u});
  EXPECT_EQ(selected->GetGroups()[0].registers[1], RegisterID{42u});
}

TEST(RegisterSchemaTest, RejectsInvalidIdentitiesAndReferences) {
  EXPECT_THAT_EXPECTED(
      RegisterSchema::Build(
          {MakeRegister(RegisterID{1}, "a"), MakeRegister(RegisterID{1}, "b")}),
      Failed());
  auto alias = MakeRegister(RegisterID{1}, "alias");
  alias.value_registers = {RegisterID{99}};
  EXPECT_THAT_EXPECTED(RegisterSchema::Build({alias}), Failed());
  EXPECT_THAT_EXPECTED(
      RegisterSchema::Build({MakeRegister(RegisterID{1}, "a")},
                            {{"gpr", "gpr", {RegisterID{99}}}}),
      Failed());
}

TEST(RegisterSchemaTest, OwnsFieldTypesAndTheirEnums) {
  auto mode = std::make_shared<RegisterTypeEnum>(
      "mode", RegisterTypeEnum::Enumerators{{0, "off"}, {1, "on"}});
  auto flags = std::make_shared<RegisterTypeFlags>(
      "control", 8,
      std::vector<RegisterTypeFlags::Field>{{"mode", 0, 1, mode.get()}});
  auto reg = MakeRegister(RegisterID{1}, "control");
  reg.type = flags.get();
  auto description = RegisterSchema::Build({reg}, {}, {mode, flags});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  mode.reset();
  flags.reset();
  auto *type =
      llvm::cast<RegisterTypeFlags>(description->Find(RegisterID{1})->type);
  EXPECT_EQ(type->GetID(), "control");
  EXPECT_EQ(type->GetFields().back().GetEnum()->GetEnumerators()[1].m_name,
            "on");
}

TEST(RegisterSchemaTest, ResolvesNumberingWithoutConfusingIDsAndIndices) {
  auto pc = MakeRegister(RegisterID{42}, "pc");
  pc.numbers[lldb::eRegisterKindDWARF] = 17;
  pc.numbers[lldb::eRegisterKindEHFrame] = 31;
  pc.numbers[lldb::eRegisterKindLLDB] = 900;
  auto sp = MakeRegister(RegisterID{9}, "sp");
  sp.numbers[lldb::eRegisterKindDWARF] = 8;
  auto description = RegisterSchema::Build({pc, sp});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  EXPECT_EQ(description->FindByNumber(lldb::eRegisterKindDWARF, 17)->id,
            RegisterID{42u});
  EXPECT_EQ(description->GetIndex(RegisterID{42}), 0u);
  EXPECT_EQ(description->GetIndex(RegisterID{9}), 1u);
  EXPECT_FALSE(description->GetIndex(RegisterID{17}));
  EXPECT_EQ(description->ConvertNumber(lldb::eRegisterKindDWARF, 17,
                                       lldb::eRegisterKindEHFrame),
            31u);
  EXPECT_EQ(description->ConvertNumber(lldb::eRegisterKindDWARF, 17,
                                       lldb::eRegisterKindLLDB),
            900u);
  EXPECT_EQ(description->ConvertNumber(lldb::eRegisterKindDWARF, 8,
                                       lldb::eRegisterKindEHFrame),
            LLDB_INVALID_REGNUM);
  EXPECT_EQ(description->FindByNumber(lldb::eRegisterKindLLDB, 42), nullptr);
  EXPECT_EQ(description->FindByNumber(lldb::eRegisterKindLLDB, 0), nullptr);
  EXPECT_EQ(description->FindByNumber(lldb::eRegisterKindGeneric,
                                      LLDB_INVALID_REGNUM),
            nullptr);
  EXPECT_EQ(description->FindByNumber(lldb::kNumRegisterKinds, 0), nullptr);
  EXPECT_EQ(description->FindByNumber(static_cast<lldb::RegisterKind>(-1), 0),
            nullptr);
}

TEST(RegisterSchemaTest, PreservesFirstExposedExternalNumber) {
  auto first = MakeRegister(RegisterID{42}, "first");
  auto alias = MakeRegister(RegisterID{9}, "alias");
  first.numbers[lldb::eRegisterKindDWARF] = 17;
  alias.numbers[lldb::eRegisterKindDWARF] = 17;
  auto description = RegisterSchema::Build({first, alias});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  EXPECT_EQ(description->FindByNumber(lldb::eRegisterKindDWARF, 17)->id,
            RegisterID{42u});
}

TEST(RegisterSchemaTest, PreservesGenericRoleAndNameLookupPolicy) {
  auto small_sp = MakeRegister(RegisterID{9}, "sp", 2);
  small_sp.alt_name = "small_stack";
  auto full_sp = MakeRegister(RegisterID{42}, "rsp");
  full_sp.numbers[lldb::eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_SP;
  auto description = RegisterSchema::Build({small_sp, full_sp});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  EXPECT_EQ(description->FindByName("SP")->id, RegisterID{42u});
  EXPECT_EQ(description->FindByName("sp", 2)->id, RegisterID{42u});
  EXPECT_EQ(description->FindByName("SMALL_STACK")->id, RegisterID{9u});
  EXPECT_EQ(description->FindByName("rsp")->id, RegisterID{42u});
  EXPECT_EQ(description->FindByName("small_stack", 1), nullptr);
  EXPECT_EQ(description->FindByName(""), nullptr);
  EXPECT_EQ(description->FindByName("missing"), nullptr);
  // Literal format construction keeps its exact-name query separate from the
  // debugger's generic-role spelling policy.
  EXPECT_EQ(description->Find("sp")->id, RegisterID{9u});
}

TEST(RegisterSchemaTest, OwnsBoundedDefinitionInputs) {
  std::string name = "low";
  std::string alternate = "low_alias";
  RegisterID values[] = {RegisterID{7}};
  RegisterID invalidates[] = {RegisterID{7}};
  RegisterDescriptor::Numbering numbers;
  numbers.fill(LLDB_INVALID_REGNUM);
  numbers[lldb::eRegisterKindLLDB] = 900;
  RegisterDescriptor low(RegisterID{42}, name, alternate.c_str(), 4,
                         lldb::eEncodingUint, lldb::eFormatHex, numbers, values,
                         invalidates);
  auto description =
      RegisterSchema::Build({low, MakeRegister(RegisterID{7}, "full")});
  ASSERT_THAT_EXPECTED(description, Succeeded());
  name = "changed";
  alternate = "changed";
  values[0] = invalidates[0] = RegisterID{999};
  EXPECT_EQ(description->FindByName("low_alias")->id, RegisterID{42u});
  EXPECT_EQ(description->Find(RegisterID{42})->value_registers,
            (std::vector<RegisterID>{RegisterID{7}}));
  EXPECT_EQ(description->Find(RegisterID{42})->invalidate_registers,
            (std::vector<RegisterID>{RegisterID{7}}));
  EXPECT_EQ(description->FindByNumber(lldb::eRegisterKindLLDB, 900)->id,
            RegisterID{42u});
}

TEST(RegisterSchemaTest, ResolvesIDsIndependentOfPresentation) {
  auto parent = MakeRegister(RegisterID{91}, "parent");
  auto alias = MakeRegister(RegisterID{7}, "alias");
  alias.byte_size = 4;
  alias.value_registers = {RegisterID{91}};
  alias.invalidate_registers = {RegisterID{91}};
  auto description = RegisterSchema::Build(
      {alias, parent}, {{"values", "v", {RegisterID{91}, RegisterID{7}}}});
  ASSERT_TRUE(bool(description));
  EXPECT_EQ(description->Find(RegisterID{7})->value_registers.front(),
            RegisterID{91u});
  EXPECT_EQ(description->GetGroups()[0].registers.front(), RegisterID{91});
  EXPECT_EQ(description->GetIndex(RegisterID{91}), 1u);
}

TEST(RegisterSchemaTest, ExpandsInvalidationIndependentOfOrder) {
  auto parent = MakeRegister(RegisterID{100}, "parent");
  auto alias = MakeRegister(RegisterID{90}, "alias");
  alias.value_registers = {RegisterID{100}};
  alias.invalidate_registers = {RegisterID{100}};
  auto sibling = MakeRegister(RegisterID{80}, "sibling");
  sibling.value_registers = {RegisterID{100}};
  sibling.invalidate_registers = {RegisterID{100}};
  auto leaf = MakeRegister(RegisterID{70}, "leaf");
  leaf.value_registers = {RegisterID{80}};
  leaf.invalidate_registers = {RegisterID{80}};
  parent.invalidate_registers = {RegisterID{90}, RegisterID{80}};
  sibling.invalidate_registers.push_back(RegisterID{70});
  auto first = RegisterSchema::Build({parent, alias, sibling, leaf});
  auto reordered = RegisterSchema::Build({leaf, sibling, alias, parent});
  ASSERT_TRUE(bool(first));
  ASSERT_TRUE(bool(reordered));
  EXPECT_THAT(first->Find(RegisterID{90})->invalidate_registers,
              testing::UnorderedElementsAre(RegisterID{70}, RegisterID{80},
                                            RegisterID{100}));
  for (const auto &reg : first->GetRegisters())
    EXPECT_EQ(reg.invalidate_registers,
              reordered->Find(reg.id)->invalidate_registers);
}

TEST(RegisterSchemaTest, RejectsUnknownAndCyclicValueReferences) {
  auto first = MakeRegister(RegisterID{42}, "first");
  first.value_registers = {RegisterID{99}};
  auto unknown = RegisterSchema::Build({first});
  ASSERT_FALSE(bool(unknown));
  llvm::consumeError(unknown.takeError());
  auto second = MakeRegister(RegisterID{99}, "second");
  second.value_registers = {RegisterID{42}};
  auto cyclic = RegisterSchema::Build({second, first});
  ASSERT_FALSE(bool(cyclic));
  EXPECT_THAT(llvm::toString(cyclic.takeError()), testing::HasSubstr("cyclic"));
}

TEST(RegisterSchemaTest, FinalizedDescriptionRetainsTypeGraph) {
  auto enumeration = std::make_shared<RegisterTypeEnum>(
      "mode", RegisterTypeEnum::Enumerators{{0, "off"}, {1, "on"}});
  auto flags = std::make_shared<RegisterTypeFlags>(
      "status", 4,
      std::vector<RegisterTypeFlags::Field>{{"mode", 0, 1, enumeration.get()}});
  std::weak_ptr<const RegisterType> enum_lifetime = enumeration;
  std::weak_ptr<const RegisterType> flags_lifetime = flags;
  {
    auto reg = MakeRegister(RegisterID{123}, "status");
    reg.type = flags.get();
    auto description = RegisterSchema::Build({reg}, {}, {enumeration, flags});
    ASSERT_TRUE(bool(description));
    enumeration.reset();
    flags.reset();
    EXPECT_FALSE(enum_lifetime.expired());
    EXPECT_FALSE(flags_lifetime.expired());
    auto *type =
        llvm::cast<RegisterTypeFlags>(description->Find(RegisterID{123})->type);
    EXPECT_EQ(type->GetFields().back().GetEnum()->GetEnumerators()[1].m_name,
              "on");
  }
  EXPECT_TRUE(enum_lifetime.expired());
  EXPECT_TRUE(flags_lifetime.expired());
}
