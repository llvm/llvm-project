//===- InstrumentationTest.cpp - Instrumentation utility tests ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Utils/Instrumentation.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(Instrumentation, GetPathRelativeToCompilationDirPosix) {
  auto Rel = [](StringRef Path, StringRef Dir) {
    return getPathRelativeToCompilationDir(Path, Dir, sys::path::Style::posix);
  };

  EXPECT_EQ("b/c.c", Rel("/a/b/c.c", "/a"));
  EXPECT_EQ("b/c.c", Rel("/a/b/c.c", "/a/"));
  EXPECT_EQ("b/c.c", Rel("/a/x/../b/./c.c", "/a"));
  EXPECT_EQ("b/c.c", Rel("/a/b/c.c", "/a/./x/.."));
  EXPECT_EQ("b.c", Rel("/../a/b.c", "/a"));
  EXPECT_EQ("/ab/c.c", Rel("/ab/c.c", "/a"));
  EXPECT_EQ("/a/b.c", Rel("/a/b.c", "/A"));
  EXPECT_EQ("/x/c.c", Rel("/x/c.c", "/a"));
  EXPECT_EQ("a/b/c.c", Rel("a/b/c.c", "/a"));
  EXPECT_EQ("/a/b/c.c", Rel("/a/b/c.c", ""));
  EXPECT_EQ("/a/b/c.c", Rel("/a/b/c.c", "a"));
  EXPECT_EQ("/a/b/c.c", Rel("/a/b/c.c", "."));
  EXPECT_EQ("a/b.c", Rel("/a/b.c", "/"));

  // The directory itself is unchanged.
  EXPECT_EQ("/a", Rel("/a", "/a"));
  EXPECT_EQ("/a/", Rel("/a/", "/a"));
  EXPECT_EQ("/", Rel("/", "/"));

  // "//foo" is a network root, not a directory under "/".
  EXPECT_EQ("//foo/bar.c", Rel("//foo/bar.c", "/"));
  EXPECT_EQ("bar.c", Rel("//foo/bar.c", "//foo/"));
}

TEST(Instrumentation, GetPathRelativeToCompilationDirWindows) {
  auto Rel = [](StringRef Path, StringRef Dir) {
    return getPathRelativeToCompilationDir(Path, Dir,
                                           sys::path::Style::windows_backslash);
  };

  EXPECT_EQ("b\\c.c", Rel("C:\\a\\b\\c.c", "C:\\a"));
  EXPECT_EQ("b\\c.c", Rel("C:\\a\\x\\..\\b\\c.c", "C:\\a\\.\\"));
  EXPECT_EQ("D:\\a\\c.c", Rel("D:\\a\\c.c", "C:\\a"));
  EXPECT_EQ("a\\c.c", Rel("C:\\a\\c.c", "C:\\"));
  EXPECT_EQ("C:\\", Rel("C:\\", "C:\\"));
  EXPECT_EQ("x.c", Rel("\\\\server\\share\\x.c", "\\\\server\\share"));

  // Case and separator style don't matter.
  EXPECT_EQ("b\\c.c", Rel("c:/A/b/c.c", "C:\\a\\"));

  // A drive-relative directory never matches.
  EXPECT_EQ("C:\\a\\c.c", Rel("C:\\a\\c.c", "C:"));

  // windows_slash writes '/' in the result.
  EXPECT_EQ("b/c.c",
            getPathRelativeToCompilationDir("C:\\a\\b\\c.c", "C:\\a",
                                            sys::path::Style::windows_slash));
}

} // namespace
