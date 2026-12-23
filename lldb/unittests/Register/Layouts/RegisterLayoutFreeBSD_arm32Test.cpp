//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM32/Buffers.h"
#include "lldb/Register/ARM32/FreeBSD.h"
#include "lldb/Utility/ArchSpec.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterLayoutFreeBSD_arm32Test, UsesFreeBSDSaveBankOffsets) {
  ArchSpec arch("armv7-unknown-freebsd");
  auto saved = llvm::cantFail(
      registers::arm32::freebsd::CreateLayout({arch.GetByteOrder()}));
  EXPECT_EQ(saved.GetBufferSize(registers::arm32::buffer::GPR), 68u);
  auto *fpscr = saved.GetSchema()->Find("fpscr");
  ASSERT_NE(fpscr, nullptr);
  EXPECT_EQ(saved.Find(fpscr->id)->GetMappings()[0].byte_offset, 256u);
}
