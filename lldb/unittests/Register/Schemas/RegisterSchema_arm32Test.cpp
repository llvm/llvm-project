//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM32/Schema.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterSchema_arm32Test, OptionalTLSPreservesRegisterIdentity) {
  auto base = llvm::cantFail(registers::arm32::CreateSchema());
  EXPECT_EQ(base->Find("tpidruro"), nullptr);
  EXPECT_EQ(base->Find("exception"), nullptr);
  EXPECT_EQ(base->Find("bvr0"), nullptr);
  auto extended = llvm::cantFail(registers::arm32::CreateSchema(true));
  ASSERT_NE(extended->Find("tpidruro"), nullptr);
  EXPECT_EQ(base->Find("pc")->id, extended->Find("pc")->id);
}
