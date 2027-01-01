//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/ZipFile.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "llvm/ADT/StringRef.h"
#include "gtest/gtest.h"
#include <string>

using namespace lldb_private;

// Test that a file is found in a zip file that ends with a comment.
TEST(ZipFileTest, Comment) {
  // A zip file with the uncompressed file "a", which has the contents "data".
  const auto zip = llvm::StringLiteral::withInnerNUL(
      // Local file header, file name and data.
      "PK\3\4\n\0\0\0\0\0\0\0\0\0\0\0\0\0\4\0\0\0\4\0\0\0\1\0\0\0"
      "a"
      "data"
      // Central directory record and file name.
      "PK\1\2\n\0\n\0\0\0\0\0\0\0\0\0\0\0\0\0\4\0\0\0\4\0\0\0\1\0\0\0"
      "\0\0\0\0\0\0\0\0\0\0\0\0\0\0"
      "a"
      // End of central directory record, with a comment length of 7.
      "PK\5\6\0\0\0\0\1\0\1\0\x2f\0\0\0\x23\0\0\0\7\0");
  ASSERT_EQ(zip.size(), 35u + 47u + 22u);

  std::string contents = (zip + "comment").str();
  auto data_sp =
      std::make_shared<DataBufferHeap>(contents.data(), contents.size());
  lldb::offset_t file_offset = 0;
  lldb::offset_t file_size = 0;
  ASSERT_TRUE(ZipFile::Find(data_sp, "a", file_offset, file_size));
  EXPECT_EQ(file_offset, 31u);
  EXPECT_EQ(file_size, 4u);
}
