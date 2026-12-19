//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterLayout.h"
#include "lldb/Register/S390X/Linux.h"
#include "lldb/Register/S390X/Schema.h"
#include "lldb/Utility/ArchSpec.h"
#include "gtest/gtest.h"
namespace buffer = lldb_private::registers::s390x::linux_::buffer;
using namespace lldb_private;
TEST(RegisterLayoutLinux_s390xTest, LinuxStateIsAnExplicitExtension) {
  auto cpu = llvm::cantFail(registers::s390x::CreateSchema());
  EXPECT_EQ(cpu->Find("orig_r2"), nullptr);
  EXPECT_EQ(cpu->Find("last_break"), nullptr);
  auto linux_info = llvm::cantFail(registers::s390x::linux_::CreateLayout());
  auto *orig = linux_info.GetSchema()->Find("orig_r2");
  ASSERT_NE(orig, nullptr);
  EXPECT_EQ(linux_info.Find(orig->id)->GetMappings()[0].byte_offset, 208u);
  auto *f0 = cpu->Find("f0");
  ASSERT_NE(f0, nullptr);
  EXPECT_EQ(linux_info.Find(f0->id)->GetMappings()[0].buffer, buffer::FPR);
  EXPECT_EQ(linux_info.Find(f0->id)->GetMappings()[0].byte_offset, 8u);
}
