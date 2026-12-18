//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Test cases for the FileMode class.
///
//===----------------------------------------------------------------------===//

#include "src/__support/File/file_mode.h"
#include "src/__support/macros/config.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::FileMode;

static_assert(sizeof(FileMode) == 1);
static_assert(alignof(FileMode) == 1);

TEST(LlvmLibcFileModeTest, FirstCharacterMustBeAValidMode) {
  // valid append mode
  constexpr FileMode append_only("a");
  EXPECT_TRUE(append_only.is_valid());
  EXPECT_TRUE(append_only.is_append());

  // valid read mode
  constexpr FileMode read_only("r");
  EXPECT_TRUE(read_only.is_valid());
  EXPECT_TRUE(read_only.is_read());

  // valid write mode
  constexpr FileMode write_only("w");
  EXPECT_TRUE(write_only.is_valid());
  EXPECT_TRUE(write_only.is_write());

  // update set as first character => invalid
  constexpr FileMode update_mode("+");
  EXPECT_FALSE(update_mode.is_valid());
  EXPECT_FALSE(update_mode.is_update());

  // binary bit flag set as first character => invalid
  constexpr FileMode binary_mode("b");
  EXPECT_FALSE(binary_mode.is_valid());
  EXPECT_FALSE(binary_mode.is_binary_format());

  // exclusive create set as first character => invalid
  constexpr FileMode exclusive_create("x");
  EXPECT_FALSE(exclusive_create.is_valid());
  EXPECT_FALSE(exclusive_create.is_exclusive_create());

  // close-on-exec set as first character => invalid
  constexpr FileMode close_on_exec("e");
  EXPECT_FALSE(close_on_exec.is_valid());
  EXPECT_FALSE(close_on_exec.is_close_on_exec());
}

TEST(LlvmLibcFileModeTest, AllPossibleValidCombinations) {
  // This tracks all possible valid combinations

  // 1. Read: possible valid read combination modes

  // a. Read only
  constexpr FileMode readonly("r");
  EXPECT_TRUE(readonly.is_valid());
  EXPECT_TRUE(readonly.is_read());
  EXPECT_TRUE(readonly.read_allowed());
  EXPECT_FALSE(readonly.is_close_on_exec());

  // b. Read and Update mode
  constexpr FileMode read_and_update("r+");
  EXPECT_TRUE(read_and_update.is_valid());
  EXPECT_TRUE(read_and_update.is_read());
  EXPECT_TRUE(read_and_update.is_update());
  EXPECT_TRUE(read_and_update.write_allowed());
  EXPECT_TRUE(read_and_update.read_allowed());

  // c. Read Binary
  constexpr FileMode read_binary("rb");
  EXPECT_TRUE(read_binary.is_valid());
  EXPECT_TRUE(read_binary.is_read());
  EXPECT_TRUE(read_binary.is_binary_format());
  EXPECT_TRUE(read_binary.read_allowed());

  // d. Read Update Binary
  constexpr FileMode read_update_binary("r+b");
  EXPECT_TRUE(read_update_binary.is_valid());
  EXPECT_TRUE(read_update_binary.is_read());
  EXPECT_TRUE(read_update_binary.is_update());
  EXPECT_TRUE(read_update_binary.is_binary_format());
  EXPECT_TRUE(read_update_binary.write_allowed());
  EXPECT_TRUE(read_update_binary.read_allowed());

  // 2. Write: possible valid write combinations

  // a. Write only
  constexpr FileMode writeonly("w");
  EXPECT_TRUE(writeonly.is_valid());
  EXPECT_TRUE(writeonly.is_write());
  EXPECT_TRUE(writeonly.write_allowed());
  EXPECT_FALSE(writeonly.is_close_on_exec());

  // b. Write and Update mode
  constexpr FileMode write_and_update("w+");
  EXPECT_TRUE(write_and_update.is_valid());
  EXPECT_TRUE(write_and_update.is_write());
  EXPECT_TRUE(write_and_update.is_update());
  EXPECT_TRUE(write_and_update.write_allowed());
  EXPECT_TRUE(write_and_update.read_allowed());

  // c. Write Binary
  constexpr FileMode write_binary("wb");
  EXPECT_TRUE(write_binary.is_valid());
  EXPECT_TRUE(write_binary.is_write());
  EXPECT_TRUE(write_binary.is_binary_format());
  EXPECT_TRUE(write_binary.write_allowed());

  // d. Write Exclusive
  constexpr FileMode write_exclusive("wx");
  EXPECT_TRUE(write_exclusive.is_valid());
  EXPECT_TRUE(write_exclusive.is_write());
  EXPECT_TRUE(write_exclusive.is_exclusive_create());
  EXPECT_TRUE(write_exclusive.write_allowed());

  // e. Write Binary Exclusive
  constexpr FileMode write_binary_exclusive("wbx");
  EXPECT_TRUE(write_binary_exclusive.is_valid());
  EXPECT_TRUE(write_binary_exclusive.is_write());
  EXPECT_TRUE(write_binary_exclusive.is_binary_format());
  EXPECT_TRUE(write_binary_exclusive.is_exclusive_create());
  EXPECT_TRUE(write_binary_exclusive.write_allowed());

  // f. Write Binary Update
  constexpr FileMode write_binary_update("wb+");
  EXPECT_TRUE(write_binary_update.is_valid());
  EXPECT_TRUE(write_binary_update.is_write());
  EXPECT_TRUE(write_binary_update.is_binary_format());
  EXPECT_TRUE(write_binary_update.is_update());
  EXPECT_TRUE(write_binary_update.write_allowed());
  EXPECT_TRUE(write_binary_update.read_allowed());

  // g. Write Update Exclusive
  constexpr FileMode write_update_exclusive("w+x");
  EXPECT_TRUE(write_update_exclusive.is_valid());
  EXPECT_TRUE(write_update_exclusive.is_write());
  EXPECT_TRUE(write_update_exclusive.is_update());
  EXPECT_TRUE(write_update_exclusive.is_exclusive_create());
  EXPECT_TRUE(write_update_exclusive.write_allowed());
  EXPECT_TRUE(write_update_exclusive.read_allowed());

  // h. Write Update Binary Exclusive
  constexpr FileMode write_update_binary_exclusive("w+bx");
  EXPECT_TRUE(write_update_binary_exclusive.is_valid());
  EXPECT_TRUE(write_update_binary_exclusive.is_write());
  EXPECT_TRUE(write_update_binary_exclusive.is_update());
  EXPECT_TRUE(write_update_binary_exclusive.is_binary_format());
  EXPECT_TRUE(write_update_binary_exclusive.is_exclusive_create());
  EXPECT_TRUE(write_update_binary_exclusive.write_allowed());
  EXPECT_TRUE(write_update_binary_exclusive.read_allowed());

  // 3. Append: possible valid append mode combinations

  // a. Append only
  constexpr FileMode appendonly("a");
  EXPECT_TRUE(appendonly.is_valid());
  EXPECT_TRUE(appendonly.is_append());
  EXPECT_TRUE(appendonly.write_allowed());
  EXPECT_FALSE(appendonly.is_close_on_exec());

  // b. Append and Update
  constexpr FileMode append_and_update("a+");
  EXPECT_TRUE(append_and_update.is_valid());
  EXPECT_TRUE(append_and_update.is_append());
  EXPECT_TRUE(append_and_update.is_update());
  EXPECT_TRUE(append_and_update.write_allowed());
  EXPECT_TRUE(append_and_update.read_allowed());

  // c. Append Binary
  constexpr FileMode append_binary("ab");
  EXPECT_TRUE(append_binary.is_valid());
  EXPECT_TRUE(append_binary.is_append());
  EXPECT_TRUE(append_binary.is_binary_format());
  EXPECT_TRUE(append_binary.write_allowed());

  // d. Append Update Binary
  constexpr FileMode append_update_binary("a+b");
  EXPECT_TRUE(append_update_binary.is_valid());
  EXPECT_TRUE(append_update_binary.is_append());
  EXPECT_TRUE(append_update_binary.is_update());
  EXPECT_TRUE(append_update_binary.is_binary_format());
  EXPECT_TRUE(append_update_binary.write_allowed());
  EXPECT_TRUE(append_update_binary.read_allowed());
}

TEST(LlvmLibcFileModeTest, CloseOnExecCombinations) {
  // a. Read Close-on-exec
  constexpr FileMode read_close_on_exec("re");
  EXPECT_TRUE(read_close_on_exec.is_valid());
  EXPECT_TRUE(read_close_on_exec.is_read());
  EXPECT_TRUE(read_close_on_exec.is_close_on_exec());
  EXPECT_TRUE(read_close_on_exec.read_allowed());
  EXPECT_FALSE(read_close_on_exec.write_allowed());
  EXPECT_FALSE(read_close_on_exec.is_binary_format());
  EXPECT_FALSE(read_close_on_exec.is_exclusive_create());

  // b. Write Close-on-exec
  constexpr FileMode write_close_on_exec("we");
  EXPECT_TRUE(write_close_on_exec.is_valid());
  EXPECT_TRUE(write_close_on_exec.is_write());
  EXPECT_TRUE(write_close_on_exec.is_close_on_exec());
  EXPECT_TRUE(write_close_on_exec.write_allowed());
  EXPECT_FALSE(write_close_on_exec.read_allowed());

  // c. Append Close-on-exec
  constexpr FileMode append_close_on_exec("ae");
  EXPECT_TRUE(append_close_on_exec.is_valid());
  EXPECT_TRUE(append_close_on_exec.is_append());
  EXPECT_TRUE(append_close_on_exec.is_close_on_exec());
  EXPECT_TRUE(append_close_on_exec.write_allowed());
  EXPECT_FALSE(append_close_on_exec.read_allowed());

  // d. Write Close-on-exec Exclusive Update Binary
  constexpr FileMode write_all_modifiers("wex+b");
  EXPECT_TRUE(write_all_modifiers.is_valid());
  EXPECT_TRUE(write_all_modifiers.is_write());
  EXPECT_TRUE(write_all_modifiers.is_close_on_exec());
  EXPECT_TRUE(write_all_modifiers.is_exclusive_create());
  EXPECT_TRUE(write_all_modifiers.is_update());
  EXPECT_TRUE(write_all_modifiers.is_binary_format());
  EXPECT_TRUE(write_all_modifiers.read_allowed());
  EXPECT_TRUE(write_all_modifiers.write_allowed());
}

TEST(LlvmLibcFileModeTest, TextFlagIsAccepted) {
  constexpr FileMode read_text("rt");
  EXPECT_TRUE(read_text.is_valid());
  EXPECT_TRUE(read_text.is_read());
  EXPECT_TRUE(read_text.is_text_format());
  EXPECT_FALSE(read_text.is_binary_format());

  constexpr FileMode read_plain("r");
  EXPECT_FALSE(read_plain.is_text_format());
  EXPECT_FALSE(read_plain == read_text);

  constexpr FileMode write_text("wt");
  EXPECT_TRUE(write_text.is_valid());
  EXPECT_TRUE(write_text.is_write());
  EXPECT_TRUE(write_text.is_text_format());

  constexpr FileMode append_text("at");
  EXPECT_TRUE(append_text.is_valid());
  EXPECT_TRUE(append_text.is_append());
  EXPECT_TRUE(append_text.is_text_format());

  constexpr FileMode update_text("r+t");
  EXPECT_TRUE(update_text.is_valid());
  EXPECT_TRUE(update_text.is_read());
  EXPECT_TRUE(update_text.is_update());
  EXPECT_TRUE(update_text.is_text_format());
}

TEST(LlvmLibcFileModeTest, TextFlagDoesNotDependOnOrder) {
  constexpr FileMode text_then_binary("rtb");
  EXPECT_TRUE(text_then_binary.is_valid());
  EXPECT_TRUE(text_then_binary.is_binary_format());
  EXPECT_TRUE(text_then_binary.is_text_format());

  constexpr FileMode binary_then_text("rbt");
  EXPECT_TRUE(binary_then_text.is_valid());
  EXPECT_TRUE(binary_then_text.is_binary_format());
  EXPECT_TRUE(binary_then_text.is_text_format());

  constexpr FileMode text_with_cloexec("rte");
  EXPECT_TRUE(text_with_cloexec.is_valid());
  EXPECT_TRUE(text_with_cloexec.is_close_on_exec());
}

TEST(LlvmLibcFileModeTest, UnknownCharactersAreRejected) {
  constexpr FileMode unknown_last("rz");
  EXPECT_FALSE(unknown_last.is_valid());

  constexpr FileMode unknown_in_the_middle("r?b");
  EXPECT_FALSE(unknown_in_the_middle.is_valid());

  // What follows an unknown character does not make the mode valid again.
  constexpr FileMode unknown_then_binary("wzb");
  EXPECT_FALSE(unknown_then_binary.is_valid());

  constexpr FileMode unknown_then_cloexec("r?e");
  EXPECT_FALSE(unknown_then_cloexec.is_valid());
}

TEST(LlvmLibcFileModeTest, DefaultModeIsInvalid) {
  constexpr FileMode DEFAULT_MODE{};
  EXPECT_FALSE(DEFAULT_MODE.is_valid());
  EXPECT_FALSE(DEFAULT_MODE.read_allowed());
  EXPECT_FALSE(DEFAULT_MODE.write_allowed());
}

TEST(LlvmLibcFileModeTest, FirstCharacterMustBeAMainMode) {
  constexpr FileMode text_first("tr");
  EXPECT_FALSE(text_first.is_valid());

  constexpr FileMode exclusive_first("xw");
  EXPECT_FALSE(exclusive_first.is_valid());

  constexpr FileMode empty("");
  EXPECT_FALSE(empty.is_valid());
}

TEST(LlvmLibcFileModeTest, TextFlagDoesNotAddAMainMode) {
  constexpr FileMode two_main_modes("rtw");
  EXPECT_FALSE(two_main_modes.is_valid());
}

TEST(LlvmLibcFileModeTest, InvalidCombinations) {
  // 1. Read and Write as main modes
  constexpr FileMode read_and_write("rw");
  EXPECT_FALSE(read_and_write.is_valid())
      << "read and write are both main modes and there can be only "
         "one main mode";

  // 2. Read and Append as main modes
  constexpr FileMode read_and_append("ra");
  EXPECT_FALSE(read_and_append.is_valid())
      << "read and append are both main modes and there can be only "
         "one main mode";

  // 3. Write and Append as main modes
  constexpr FileMode write_and_read("wr");
  EXPECT_FALSE(write_and_read.is_valid())
      << "write and read are both main modes and there can be only "
         "one main mode";

  // 4. Write and Append as main modes
  constexpr FileMode write_and_append("wa");
  EXPECT_FALSE(write_and_append.is_valid())
      << "write and append are both main modes and there can be only "
         "one main mode";

  // 5. Append and Read as main modes
  constexpr FileMode append_and_read("ar");
  EXPECT_FALSE(append_and_read.is_valid())
      << "append and read are both main modes and there can be only "
         "one main mode";

  // 6. Read, Write and Append as main modes
  constexpr FileMode read_write_append("rwa");
  EXPECT_FALSE(read_write_append.is_valid())
      << "read, write and append are both main modes and there can be only "
         "one main mode";
}
