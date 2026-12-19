//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/MSP430/Schema.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterSchemaMSP430, ABIDefaults) {
  auto schema = llvm::cantFail(registers::msp430::CreateSchema());
  EXPECT_EQ(schema->GetRegisters().size(), 16u);
  const auto *reg = schema->Find("fp");
  ASSERT_NE(reg, nullptr);
  EXPECT_EQ(reg, schema->Find("r4"));
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindGeneric],
            uint32_t{LLDB_REGNUM_GENERIC_FP});
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindDWARF], 4u);
  EXPECT_EQ(reg->numbers[lldb::eRegisterKindEHFrame], 4u);
  EXPECT_EQ(reg->byte_size, 2u);
}
