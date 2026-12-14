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
#include <vector>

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
  char *res{getCwd(buf, sizeof(buf))};
  return res ? std::string{res} : std::string{};
}

struct ChdirTest : testing::Test {
  std::string origDir_;
  // Scratch directory for all directories that are created in this run.
  std::string baseDir_;
  std::string testDir_;
  // Actual value returned by runtime-independent getcwd()
  std::string testDirCwd_;
#ifndef _WIN32
  std::string testDirTrailingSpace_;
  std::string testDirTrailingSpaceCwd_;
#endif
  // Track directories created by SetUp in creation order so
  // TearDown only removes directories we have created.
  std::vector<std::string> createdDirs_;

  bool createDir(const std::string &path) {
    if (makeDir(path.c_str()) != 0) {
      return false;
    }
    createdDirs_.push_back(path);
    return true;
  }

  std::string createUniqueDir() {
    const std::string prefix{testing::TempDir() + "flang_chdir_test_" +
        std::to_string(getPid()) + "_"};
    // Create a scratch directory that only we own inside the temporary
    // directory, so we do not tear down earlier run directories even with
    // the same PID.
    for (int attempt{0}; attempt < 100; ++attempt) {
      std::string path{prefix + std::to_string(attempt)};
      if (createDir(path)) {
        // Dir created (not EEXIST), pushed to createdDirs_
        return path;
      }
      if (errno != EEXIST) {
        break;
      }
    }
    return {};
  }

  // Get the actual value from runtime-independent getcwd() for a directory
  // Instead of using the path used for creation, in case there are symlinks
  // or path spelling differences.
  std::string cwdInside(const std::string &path) {
    std::string result;
    if (changeDir(path.c_str()) == 0) {
      result = currentDir();
    }
    // If failure result is empty which will fail the
    // testDirCwd_.empty() assert.
    (void)changeDir(origDir_.c_str());
    return result;
  }

  void SetUp() override {
    origDir_ = currentDir();
    ASSERT_FALSE(origDir_.empty());

    baseDir_ = createUniqueDir();
    ASSERT_FALSE(baseDir_.empty());

    testDir_ = baseDir_ + dirSep + "dir";
    ASSERT_TRUE(createDir(testDir_));
    testDirCwd_ = cwdInside(testDir_);
    ASSERT_FALSE(testDirCwd_.empty());

#ifndef _WIN32
    testDirTrailingSpace_ = testDir_ + " ";
    ASSERT_TRUE(createDir(testDirTrailingSpace_));
    testDirTrailingSpaceCwd_ = cwdInside(testDirTrailingSpace_);
    ASSERT_FALSE(testDirTrailingSpaceCwd_.empty());
#endif

    ASSERT_EQ(currentDir(), origDir_);
  }

  void TearDown() override {
    if (!origDir_.empty()) {
      (void)changeDir(origDir_.c_str());
    }

    for (auto it{createdDirs_.rbegin()}; it != createdDirs_.rend(); ++it) {
      (void)removeDir(it->c_str());
    }
  }
};

TEST_F(ChdirTest, NonNullTerminated) {
  // Ensure nameLength is honored by adding trailing garbage after the string.
  std::string buf{testDir_ + "_trailing_garbage"};
  EXPECT_EQ(RTNAME(Chdir)(buf.data(), testDir_.size(), __FILE__, __LINE__), 0);
  EXPECT_EQ(currentDir(), testDirCwd_);
}

TEST_F(ChdirTest, NonExistentDirectory) {
  std::string noExist{baseDir_ + dirSep + "noexist"};
  EXPECT_EQ(RTNAME(Chdir)(noExist.data(), noExist.size(), __FILE__, __LINE__),
      ENOENT);
  EXPECT_EQ(currentDir(), origDir_);
}

TEST_F(ChdirTest, BlankPadded) {
  // Fortran space-padded fixed-length CHARACTER value.
  std::string padded{testDir_ + "    "};
  EXPECT_EQ(RTNAME(Chdir)(padded.data(), padded.size(), __FILE__, __LINE__), 0);
  EXPECT_EQ(currentDir(), testDirCwd_);
}

TEST_F(ChdirTest, InvalidArguments) {
  EXPECT_EQ(RTNAME(Chdir)(nullptr, 0, __FILE__, __LINE__), EINVAL);
  EXPECT_EQ(RTNAME(Chdir)(testDir_.data(), -1, __FILE__, __LINE__), EINVAL);
  EXPECT_EQ(currentDir(), origDir_);
}

#ifndef _WIN32
TEST_F(ChdirTest, TrailingSpace) {
  // Chdir into directory with trailing space in name, manually NUL-terminated
  std::string withNul{testDirTrailingSpace_};
  withNul.push_back('\0');
  // Also test that trailing space after the NUL is trimmed.
  withNul += "   ";

  EXPECT_EQ(
      RTNAME(Chdir)(withNul.data(), withNul.size(), __FILE__, __LINE__), 0);
  EXPECT_EQ(currentDir(), testDirTrailingSpaceCwd_);
}
#endif
