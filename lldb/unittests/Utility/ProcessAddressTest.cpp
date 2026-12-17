//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/ProcessAddress.h"
#include "llvm/Support/FormatVariadic.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(ProcessAddressTest, Formatv) {
  EXPECT_EQ("0x1000", llvm::formatv("{0}", ProcessAddress(0x1000)).str());
  EXPECT_EQ("<as:0x2, 0x1000>",
            llvm::formatv("{0}", ProcessAddress(0x1000, 2)).str());
  EXPECT_EQ("<as:0x2, tid:0x1234, 0x1000>",
            llvm::formatv("{0}", ProcessAddress(0x1000, 2, 0x1234)).str());
  EXPECT_EQ(
      "<tid:0x1234, 0x1000>",
      llvm::formatv(
          "{0}", ProcessAddress(0x1000, LLDB_DEFAULT_ADDRESS_SPACE_ID, 0x1234))
          .str());
}
