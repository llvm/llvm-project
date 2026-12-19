//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC32/DWARF.h"
#include "lldb/Register/PPC32/ID.h"
#include "lldb/Register/PPC32/Schema.h"
#include "lldb/Register/PPC64/DWARF.h"
#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/PPC64/Schema.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterSchema_ppcTest, StableIDsAcrossByteOrders) {
  auto big = llvm::cantFail(registers::ppc64::CreateSchema(
      {lldb::eByteOrderBig, registers::ppc64::Numbering::AIX}));
  auto little =
      llvm::cantFail(registers::ppc64::CreateSchema({lldb::eByteOrderLittle}));
  for (const auto &reg : big->GetRegisters()) {
    const auto *other = little->Find(reg.name);
    ASSERT_NE(other, nullptr);
    EXPECT_EQ(reg.id, other->id) << reg.name;
    EXPECT_EQ(reg.invalidate_registers, other->invalidate_registers);
  }
  EXPECT_EQ(big->Find("pc")->numbers[lldb::eRegisterKindLLDB], 37u);
  EXPECT_EQ(little->Find("pc")->numbers[lldb::eRegisterKindLLDB], 32u);
  EXPECT_EQ(little->Find("f0")->numbers[lldb::eRegisterKindLLDB], 38u);
  for (unsigned i = 0; i != 64; ++i) {
    std::string name = "vs" + std::to_string(i);
    ASSERT_NE(big->Find(name), nullptr);
    ASSERT_NE(little->Find(name), nullptr);
    EXPECT_EQ(big->Find(name)->byte_size, 16u);
    EXPECT_EQ(little->Find(name)->byte_size, 16u);
  }
  EXPECT_EQ(little->Find("origr3"), nullptr);
  EXPECT_EQ(little->Find("softe"), nullptr);
  EXPECT_EQ(little->Find("trap"), nullptr);
}

TEST(RegisterSchema_ppcTest, PPC32BEHas32BitGPRValues) {
  auto description = llvm::cantFail(registers::ppc32::CreateSchema());
  for (const auto &reg : description->GetRegisters())
    if (description->IsInGroup(reg.id, "gpr"))
      EXPECT_EQ(reg.byte_size, 4u);
  EXPECT_EQ(description->Find("pc")->id,
            RegisterID{registers::ppc32::id::gpr_pc});
  EXPECT_EQ(description->Find("lr")->numbers[lldb::eRegisterKindDWARF], 108u);
  EXPECT_EQ(description->Find("cr")->numbers[lldb::eRegisterKindDWARF], 64u);
}

TEST(RegisterSchema_ppcTest, ABINumbering) {
  namespace numbers = registers::ppc64::dwarf;
  EXPECT_NE(uint32_t(numbers::aix::lr), uint32_t(numbers::elf::lr));
  EXPECT_NE(uint32_t(registers::ppc32::dwarf::vrsave),
            uint32_t(numbers::elf::vrsave));
}
