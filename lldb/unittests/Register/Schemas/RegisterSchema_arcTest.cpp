//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARC/Schema.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterSchemaARC, ABIDefaults) {
  auto schema = llvm::cantFail(registers::arc::CreateSchema());
  EXPECT_EQ(schema->GetRegisters().size(), 64u);
  const auto *reg = schema->Find("blink");
  ASSERT_NE(reg, nullptr);
  EXPECT_EQ(reg, schema->Find("r31"));
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindGeneric],
            uint32_t{LLDB_REGNUM_GENERIC_RA});
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindDWARF], 31u);
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindEHFrame], 31u);
  EXPECT_EQ(schema->Find("r61"), nullptr);
  EXPECT_EQ(schema->Find("r62"), nullptr);
  ASSERT_NE(schema->Find("status32"), nullptr);
  EXPECT_EQ(schema->Find("status32")->numbers[lldb::eRegisterKindDWARF], 74u);
}
