//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/MIPS/Schema.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterSchemaMIPS, ABIDefaults) {
  auto o32 =
      llvm::cantFail(registers::mips::CreateSchema(registers::mips::ABI::O32));
  auto n64 =
      llvm::cantFail(registers::mips::CreateSchema(registers::mips::ABI::N64));
  ASSERT_NE(o32->Find("arg5"), nullptr);
  EXPECT_EQ(o32->Find("arg5"), o32->Find("r8"));
  EXPECT_EQ(o32->Find("arg5")->byte_size, 4u);
  EXPECT_EQ(o32->Find("arg5")->numbers[lldb::eRegisterKindGeneric],
            LLDB_INVALID_REGNUM);
  EXPECT_EQ(n64->Find("arg5"), nullptr);
  ASSERT_NE(n64->Find("r8"), nullptr);
  EXPECT_EQ(n64->Find("r8")->byte_size, 8u);
  EXPECT_EQ(n64->Find("r8")->numbers[lldb::eRegisterKindGeneric],
            uint32_t{LLDB_REGNUM_GENERIC_ARG5});
  for (const auto &schema : {o32, n64}) {
    ASSERT_NE(schema->Find("sr"), nullptr);
    EXPECT_EQ(schema->Find("sr")->byte_size, 4u);
    ASSERT_NE(schema->Find("pc"), nullptr);
    EXPECT_EQ(schema->Find("pc")->numbers[lldb::eRegisterKindDWARF], 37u);
  }
}
