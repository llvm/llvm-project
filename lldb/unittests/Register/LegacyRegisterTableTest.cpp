//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/LegacyRegisterTable.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace llvm;

TEST(LegacyRegisterTableTest, GroupIndicesAndRelationshipNumbers) {
  RegisterDescriptor parent{RegisterID{91}, "parent",  "p", 8,
                            eEncodingUint,  eFormatHex};
  RegisterDescriptor child{RegisterID{12}, "child",   "", 4,
                           eEncodingUint,  eFormatHex};
  child.value_registers = {parent.id};
  parent.invalidate_registers = {child.id};
  parent.numbers[eRegisterKindLLDB] = 7;
  child.numbers[eRegisterKindLLDB] = 8;
  auto schema = cantFail(RegisterSchema::Create(
      {parent, child}, {{"Registers", "gpr", {child.id, parent.id}}}));
  auto table = cantFail(LegacyRegisterTable::Create(schema, {28, 32}));
  schema.reset();
  const auto &set = table.GetSets().front();
  EXPECT_STREQ(set.short_name, "gpr");
  ASSERT_EQ(set.num_registers, 2u);
  EXPECT_EQ(set.registers[0], 1u);
  EXPECT_EQ(set.registers[1], 0u);
  auto regs = table.GetRegisters();
  EXPECT_STREQ(regs[0].alt_name, "p");
  EXPECT_EQ(regs[1].alt_name, nullptr);
  EXPECT_EQ(regs[1].byte_offset, 32u);
  EXPECT_EQ(regs[1].value_regs[0], 7u);
  EXPECT_EQ(regs[1].value_regs[1], LLDB_INVALID_REGNUM);
  EXPECT_EQ(regs[0].invalidate_regs[0], 8u);
  EXPECT_THAT_EXPECTED(LegacyRegisterTable::Create(table.GetSchema(), {0}),
                       Failed());
}
