//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ToolDrivers/dsymutil/Dsymutil.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Testing/Support/Error.h"
#include "llvm/Testing/Support/SupportHelpers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace llvm;

TEST(DsymutilTest, LinkAfterError) {
  LLVMInitializeX86TargetInfo();
  LLVMInitializeX86Target();
  LLVMInitializeX86TargetMC();
  LLVMInitializeX86AsmPrinter();

  unittest::TempDir Temp("dsymutil-test", true);
  SmallString<128> Bundle(Temp.path());
  sys::path::append(Bundle, "test.dSYM");
  StringRef Input = DSYMUTIL_TEST_BINARY;
  StringRef Prefix = sys::path::parent_path(sys::path::parent_path(Input));
  SmallString<128> DwarfFile(Bundle);
  sys::path::append(DwarfFile, "Contents", "Resources", "DWARF",
                    sys::path::filename(Input));
  std::string Messages;
  raw_string_ostream Diagnostics(Messages);

  // Block the output, then retry the same link in this process.
  ASSERT_FALSE(sys::fs::create_directories(DwarfFile));
  EXPECT_THAT_ERROR(
      dsymutil::linkDsymBundle(Input, Bundle, Diagnostics, Prefix), Failed());
  EXPECT_THAT(Messages, testing::HasSubstr(std::string(DwarfFile)));

  ASSERT_FALSE(sys::fs::remove(DwarfFile));
  ASSERT_THAT_ERROR(
      dsymutil::linkDsymBundle(Input, Bundle, Diagnostics, Prefix),
      Succeeded());
  EXPECT_TRUE(sys::fs::is_regular_file(DwarfFile));
}
