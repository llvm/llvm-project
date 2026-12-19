//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/Hexagon/Schema.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterSchemaHexagon, ABIDefaults) {
  auto schema = llvm::cantFail(registers::hexagon::CreateSchema());
  EXPECT_EQ(schema->GetRegisters().size(), 84u);
  const auto *reg = schema->Find("r31");
  ASSERT_NE(reg, nullptr);
  EXPECT_EQ(reg, schema->Find("lr"));
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindGeneric],
            uint32_t{LLDB_REGNUM_GENERIC_RA});
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindDWARF], 31u);
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindEHFrame], 31u);
  EXPECT_NE(schema->Find("r00"), nullptr);
  ASSERT_NE(schema->Find("p00"), nullptr);
  EXPECT_EQ(schema->Find("p00")->encoding, lldb::eEncodingInvalid);
  ASSERT_NE(schema->Find("pc"), nullptr);
  EXPECT_EQ(schema->Find("pc")->numbers[lldb::eRegisterKindDWARF], 41u);
}
