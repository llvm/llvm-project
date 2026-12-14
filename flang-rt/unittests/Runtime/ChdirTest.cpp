//===-- unittests/Runtime/ChdirTest.cpp -----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include "flang/Runtime/extensions.h"

#include <cerrno>
#include <string>

#ifdef _WIN32
#include <direct.h>
#include <process.h>
static int makeDir(const char *p) { return _mkdir(p); }
static int removeDir(const char *p) { return _rmdir(p); }
static int changeDir(const char *p) { return _chdir(p); }
static char *getCwd(char *buf, int size) { return _getcwd(buf, size); }
static int getPid() { return _getpid(); }
static constexpr char dirSep = '\\';
#else
#include <sys/stat.h>
#include <unistd.h>
static int makeDir(const char *p) { return mkdir(p, 0700); }
static int removeDir(const char *p) { return rmdir(p); }
static int changeDir(const char *p) { return chdir(p); }
static char *getCwd(char *buf, int size) { return getcwd(buf, size); }
static int getPid() { return getpid(); }
static constexpr char dirSep = '/';
#endif

static std::string currentDir() {
  char buf[4096];
  char *res = getCwd(buf, sizeof(buf));
  return res ? std::string(res) : std::string();
}

struct ChdirTest : testing::Test {
  std::string origDir_;
  std::string testDir_;
#ifndef _WIN32
  std::string testDirTrailingSpace_;
#endif

  void SetUp() override {
    origDir_ = currentDir();
    ASSERT_FALSE(origDir_.empty());
    testDir_ = "flang_chdir_test_" + std::to_string(getPid());
    ASSERT_EQ(makeDir(testDir_.c_str()), 0);

#ifndef _WIN32
    testDirTrailingSpace_ =
        "flang_chdir_test_" + std::to_string(getPid()) + " ";
    ASSERT_EQ(makeDir(testDirTrailingSpace_.c_str()), 0);
#endif
  }

  void TearDown() override {
    if (!origDir_.empty()) {
      (void)changeDir(origDir_.c_str());
    }
    if (!testDir_.empty()) {
      (void)removeDir(testDir_.c_str());
    }
#ifndef _WIN32
    if (!testDirTrailingSpace_.empty()) {
      (void)removeDir(testDirTrailingSpace_.c_str());
    }
#endif
  }
};

TEST_F(ChdirTest, NonNullTerminated) {
  // Ensure NameLength is honored by adding trailing garbage after the string.
  std::string buf = testDir_ + "_trailing_garbage";
  EXPECT_EQ(RTNAME(Chdir)(buf.data(), testDir_.size()), 0);
  EXPECT_EQ(currentDir(), origDir_ + dirSep + testDir_);
}

TEST_F(ChdirTest, NonExistentDirectory) {
  std::string noExist = testDir_ + "_noexist";
  EXPECT_EQ(RTNAME(Chdir)(noExist.data(), noExist.size()), ENOENT);
  EXPECT_EQ(currentDir(), origDir_);
}

TEST_F(ChdirTest, BlankPadded) {
  // fortran space-padded fixed CHARACTER string.
  std::string padded = testDir_ + "    ";
  EXPECT_EQ(RTNAME(Chdir)(padded.data(), padded.size()), 0);
  EXPECT_EQ(currentDir(), origDir_ + dirSep + testDir_);
}

TEST_F(ChdirTest, InvalidArguments) {
  EXPECT_EQ(RTNAME(Chdir)(nullptr, 0), EINVAL);
  EXPECT_EQ(RTNAME(Chdir)(testDir_.data(), -1), EINVAL);
}

#ifndef _WIN32
TEST_F(ChdirTest, TrailingSpace) {
  std::string withNul = testDirTrailingSpace_;
  withNul.push_back('\0');
  withNul += "   ";

  EXPECT_EQ(RTNAME(Chdir)(withNul.data(), withNul.size()), 0);
  EXPECT_EQ(currentDir(), origDir_ + dirSep + testDirTrailingSpace_);
}
#endif
