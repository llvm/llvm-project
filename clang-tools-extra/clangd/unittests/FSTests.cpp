//===-- FSTests.cpp - File system related tests -----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FS.h"
#include "TestFS.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace clang {
namespace clangd {
namespace {

TEST(FSTests, PreambleStatusCache) {
  llvm::StringMap<std::string> Files;
  Files["x"] = "";
  Files["y"] = "";
  Files["main"] = "";
  auto FS = buildTestFS(Files);

  PreambleFileStatusCache StatCache(testPath("main"));
  auto ProduceFS = StatCache.getProducingFS(FS);
  EXPECT_TRUE(ProduceFS->openFileForRead("x"));
  EXPECT_TRUE(ProduceFS->status("y"));
  EXPECT_TRUE(ProduceFS->status("main"));

  EXPECT_TRUE(StatCache.lookup(*FS, testPath("x")).has_value());
  EXPECT_TRUE(StatCache.lookup(*FS, testPath("y")).has_value());
  EXPECT_TRUE(StatCache.lookup(*FS, "x").has_value());
  EXPECT_TRUE(StatCache.lookup(*FS, "y").has_value());
  // Main file is not cached.
  EXPECT_FALSE(StatCache.lookup(*FS, testPath("main")).has_value());
  EXPECT_FALSE(StatCache.lookup(*FS, "main").has_value());

  llvm::vfs::Status S("fake", llvm::sys::fs::UniqueID(123, 456),
                      std::chrono::system_clock::now(), 0, 0, 1024,
                      llvm::sys::fs::file_type::regular_file,
                      llvm::sys::fs::all_all);
  StatCache.update(*FS, S, "real");
  auto ConsumeFS = StatCache.getConsumingFS(FS);
  EXPECT_FALSE(ConsumeFS->status(testPath("fake")));
  auto Cached = ConsumeFS->status(testPath("real"));
  EXPECT_TRUE(Cached);
  EXPECT_EQ(Cached->getName(), testPath("real"));
  EXPECT_EQ(Cached->getUniqueID(), S.getUniqueID());

  // real and temp/../real should hit the same cache entry.
  // However, the Status returned reflects the actual path requested.
  auto CachedDotDot = ConsumeFS->status(testPath("temp/../real"));
  EXPECT_TRUE(CachedDotDot);
  EXPECT_EQ(CachedDotDot->getName(), testPath("temp/../real"));
  EXPECT_EQ(CachedDotDot->getUniqueID(), S.getUniqueID());

  // Relative paths should also hit the cache (e.g. under
  // -fpch-base-dir-is-cwd) while preserving the requested name.
  auto CachedRel = ConsumeFS->status("real");
  EXPECT_TRUE(CachedRel);
  EXPECT_EQ(CachedRel->getName(), "real");
  EXPECT_EQ(CachedRel->getUniqueID(), S.getUniqueID());

  auto CachedRelDotDot = ConsumeFS->status("temp/../real");
  EXPECT_TRUE(CachedRelDotDot);
  EXPECT_EQ(CachedRelDotDot->getName(), "temp/../real");
  EXPECT_EQ(CachedRelDotDot->getUniqueID(), S.getUniqueID());

  // Relative lookups resolve against the consuming VFS's working directory.
  auto SubFS = buildTestFS(Files);
  ASSERT_FALSE(SubFS->setCurrentWorkingDirectory(testPath("sub")));
  auto SubConsumeFS = StatCache.getConsumingFS(SubFS);
  EXPECT_FALSE(SubConsumeFS->status("real"));
  auto CachedFromSub = SubConsumeFS->status("../real");
  EXPECT_TRUE(CachedFromSub);
  EXPECT_EQ(CachedFromSub->getName(), "../real");
  EXPECT_EQ(CachedFromSub->getUniqueID(), S.getUniqueID());
}

} // namespace
} // namespace clangd
} // namespace clang
