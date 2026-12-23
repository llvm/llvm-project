//===-- DataFileCacheTest.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/DataFileCache.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Host/FileSystem.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#endif

using namespace lldb_private;
using namespace std::chrono;

namespace {
class DataFileCacheTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_FALSE(
        llvm::sys::fs::createUniqueDirectory("lldb-data-file-cache", m_dir));
  }
  void TearDown() override { llvm::sys::fs::remove_directories(m_dir); }

  std::string GetCacheFilePath(llvm::StringRef key) {
    llvm::SmallString<128> path(m_dir);
    llvm::sys::path::append(path, "llvmcache-" + key);
    return std::string(path);
  }

  static system_clock::time_point GetAccessTime(const std::string &path) {
    llvm::sys::fs::file_status status;
    if (llvm::sys::fs::status(path, status))
      return {};
    return time_point_cast<system_clock::duration>(
        status.getLastAccessedTime());
  }

  /// Make \a path look last used \a age ago, keeping its modification time.
  static void SetAge(const std::string &path, seconds age) {
    llvm::sys::fs::file_status status;
    ASSERT_FALSE(llvm::sys::fs::status(path, status));
    ASSERT_FALSE(llvm::sys::fs::setLastAccessAndModificationTime(
        path, system_clock::now() - age, status.getLastModificationTime()));
  }

  SubsystemRAII<FileSystem> m_subsystems;
  llvm::SmallString<128> m_dir;
};
} // namespace

// Test that MapOrReadCachedData() marks a file used if it wasn't used for a
// day, or for half the expiration time if that is shorter.  Only that case can
// be tested on a real file, and even it can pass for the wrong reason: Linux's
// relatime updates the access time when a file is read or mapped and its
// access time is older than its change time, which SetAge() just set to now.
TEST_F(DataFileCacheTest, MapOrReadCachedDataMarksTheFileUsed) {
  const std::vector<uint8_t> data = {1, 2, 3, 4};
  for (seconds expiration : {seconds(hours(7 * 24)), seconds(hours(1))}) {
    llvm::CachePruningPolicy policy;
    policy.Expiration = expiration;
    DataFileCache cache(m_dir, policy);
    const std::string key = "key-" + std::to_string(expiration.count());
    ASSERT_TRUE(cache.SetCachedData(key, data));
    const std::string path = GetCacheFilePath(key);
    const seconds interval = std::min<seconds>(hours(24), expiration / 2);

    SetAge(path, interval * 2);
    llvm::sys::fs::file_status status_before;
    ASSERT_FALSE(llvm::sys::fs::status(path, status_before));
    const system_clock::time_point before = system_clock::now();
    std::shared_ptr<const llvm::MemoryBuffer> buffer =
        cache.MapOrReadCachedData(key);
    ASSERT_TRUE(buffer) << expiration.count();
    EXPECT_EQ(buffer->getBufferSize(), data.size());
    EXPECT_GE(GetAccessTime(path), before - seconds(2)) << expiration.count();
    // Pruning by age goes by the access time, so only that is changed.
    llvm::sys::fs::file_status status_after;
    ASSERT_FALSE(llvm::sys::fs::status(path, status_after));
    EXPECT_EQ(status_after.getLastModificationTime(),
              status_before.getLastModificationTime())
        << expiration.count();
  }

  DataFileCache cache(m_dir, llvm::CachePruningPolicy());
  EXPECT_FALSE(cache.MapOrReadCachedData("no-such-key"));
  EXPECT_FALSE(llvm::sys::fs::exists(GetCacheFilePath("no-such-key")));
}

// The access time rule, with explicit times: the file systems' own access time
// updates (relatime, or mapping a file) can hide whether MapOrReadCachedData()
// marked a file used.
TEST(DataFileCacheMarkUsedTest, Interval) {
  llvm::CachePruningPolicy policy;
  policy.Expiration = hours(7 * 24);
  EXPECT_EQ(DataFileCache::GetMarkUsedInterval(policy), seconds(hours(24)));
  policy.Expiration = hours(40);
  EXPECT_EQ(DataFileCache::GetMarkUsedInterval(policy), seconds(hours(20)));
  policy.Expiration = hours(1);
  EXPECT_EQ(DataFileCache::GetMarkUsedInterval(policy), seconds(minutes(30)));
  policy.Expiration = seconds(1);
  EXPECT_EQ(DataFileCache::GetMarkUsedInterval(policy), seconds(0));
  // No expiration: only the day.
  policy.Expiration = seconds(0);
  EXPECT_EQ(DataFileCache::GetMarkUsedInterval(policy), seconds(hours(24)));
}

TEST(DataFileCacheMarkUsedTest, ShouldMarkUsed) {
  const system_clock::time_point now = system_clock::now();
  const seconds interval = hours(1);
  // Used more recently than the interval: leave it alone.
  EXPECT_FALSE(DataFileCache::ShouldMarkUsed(now, now, interval));
  EXPECT_FALSE(DataFileCache::ShouldMarkUsed(now, now - interval + seconds(1),
                                             interval));
  // Not used for the interval or longer.
  EXPECT_TRUE(DataFileCache::ShouldMarkUsed(now, now - interval, interval));
  EXPECT_TRUE(
      DataFileCache::ShouldMarkUsed(now, now - hours(30 * 24), interval));
  // A time in the future, from a clock that was set back.
  EXPECT_FALSE(DataFileCache::ShouldMarkUsed(now, now + hours(1), interval));
  // A zero interval, for an expiration of a second or less, always marks a
  // file used.
  EXPECT_TRUE(DataFileCache::ShouldMarkUsed(now, now, seconds(0)));
}

// An empty cache file would keep its key from ever being cached, as
// SetCachedData() never replaces a file, so MapOrReadCachedData() removes it.
TEST_F(DataFileCacheTest, MapOrReadCachedDataRemovesAnEmptyFile) {
  DataFileCache cache(m_dir, llvm::CachePruningPolicy());
  const std::string path = GetCacheFilePath("empty");
  {
    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec);
    ASSERT_FALSE(ec);
  }
  ASSERT_TRUE(llvm::sys::fs::exists(path));
  EXPECT_FALSE(cache.MapOrReadCachedData("empty"));
  EXPECT_FALSE(llvm::sys::fs::exists(path));
  EXPECT_TRUE(cache.SetCachedData("empty", std::vector<uint8_t>{1, 2, 3}));
  EXPECT_TRUE(cache.MapOrReadCachedData("empty"));
}

// A file that can't be read is kept: the failure might be temporary.  Taking
// away the file's permissions makes the open fail, so this doesn't reach the
// path for a file that opens but can't be mapped or read.
TEST_F(DataFileCacheTest, MapOrReadCachedDataKeepsAFileItCantRead) {
#ifdef _WIN32
  GTEST_SKIP() << "no way to make a file unreadable";
#else
  DataFileCache cache(m_dir, llvm::CachePruningPolicy());
  ASSERT_TRUE(cache.SetCachedData("secret", std::vector<uint8_t>{1, 2, 3}));
  const std::string path = GetCacheFilePath("secret");
  llvm::scope_exit restore([&] {
    llvm::sys::fs::setPermissions(path, llvm::sys::fs::owner_read |
                                            llvm::sys::fs::owner_write);
  });
  ASSERT_FALSE(llvm::sys::fs::setPermissions(path, llvm::sys::fs::no_perms));
  int fd = -1;
  if (!llvm::sys::fs::openFileForRead(path, fd)) {
    llvm::sys::Process::SafelyCloseFileDescriptor(fd);
    GTEST_SKIP() << "the file can be read anyway, as root";
  }
  EXPECT_FALSE(cache.MapOrReadCachedData("secret"));
  EXPECT_TRUE(llvm::sys::fs::exists(path));
  EXPECT_TRUE(cache.HasCachedData("secret"));
  ASSERT_FALSE(llvm::sys::fs::setPermissions(
      path, llvm::sys::fs::owner_read | llvm::sys::fs::owner_write));
  EXPECT_TRUE(cache.MapOrReadCachedData("secret"));
#endif
}

// MapOrReadCachedData() maps a file, except that on systems whose pages are at
// least kLargePageSize, it reads a file smaller than kSmallFileSize into the
// heap: a mapping takes whole pages.  Either way the data is the file's, and
// aligned to 8 bytes, which a Bloom filter needs to use its bits in place.  On
// a host with smaller pages, only mapping is tested.
TEST_F(DataFileCacheTest, MapOrReadCachedDataReadsSmallFilesOnLargePages) {
  DataFileCache cache(m_dir, llvm::CachePruningPolicy());
  const bool large_pages = llvm::sys::Process::getPageSizeEstimate() >=
                           DataFileCache::kLargePageSize;
  const size_t small = DataFileCache::kSmallFileSize;
  for (size_t size : {size_t(1), small - 1, small, 3 * small}) {
    SCOPED_TRACE(size);
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i)
      data[i] = uint8_t(i * 7 + 1);
    const std::string key = "key-" + std::to_string(size);
    ASSERT_TRUE(cache.SetCachedData(key, data));
    std::shared_ptr<const llvm::MemoryBuffer> buffer =
        cache.MapOrReadCachedData(key);
    ASSERT_TRUE(buffer);
    EXPECT_EQ(llvm::ArrayRef<uint8_t>(
                  reinterpret_cast<const uint8_t *>(buffer->getBufferStart()),
                  buffer->getBufferSize()),
              llvm::ArrayRef<uint8_t>(data));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer->getBufferStart()) % 8, 0u);
    EXPECT_EQ(buffer->getBufferKind(),
              large_pages && size < small
                  ? llvm::MemoryBuffer::MemoryBuffer_Malloc
                  : llvm::MemoryBuffer::MemoryBuffer_MMap);
  }
}

// Test that a write that fails, as when the disk is full or a quota is
// exceeded, makes SetCachedData() fail and leave nothing behind.  The
// raw_fd_ostream that llvm::localCache() writes to calls
// reportFatalUsageError() when it is destroyed with an error nobody cleared,
// which would end lldb on a full disk.  The file size limit makes writes fail
// the same way, once the SIGXFSZ that goes with it is ignored.
TEST_F(DataFileCacheTest, SetCachedDataSurvivesAWriteError) {
#ifdef _WIN32
  GTEST_SKIP() << "no file size limit to make a write fail";
#else
  DataFileCache cache(m_dir, llvm::CachePruningPolicy());
  const std::vector<uint8_t> data(1 << 20, 0x5a);

  rlimit saved_limit;
  ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &saved_limit), 0);
  struct sigaction ignore = {};
  ignore.sa_handler = SIG_IGN;
  struct sigaction saved_action;
  ASSERT_EQ(sigaction(SIGXFSZ, &ignore, &saved_action), 0);
  rlimit limit = saved_limit;
  limit.rlim_cur = 4096;
  ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &limit), 0);
  const bool saved = cache.SetCachedData("too-big", data);
  ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &saved_limit), 0);
  ASSERT_EQ(sigaction(SIGXFSZ, &saved_action, nullptr), 0);

  EXPECT_FALSE(saved);
  EXPECT_FALSE(cache.HasCachedData("too-big"));
  // Not even the temporary file that was being written, which
  // llvm::localCache() names lldb-module-XXXXXX.tmp.o, without the key.
  std::error_code ec;
  for (llvm::sys::fs::directory_iterator it(m_dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    const llvm::StringRef name = llvm::sys::path::filename(it->path());
    EXPECT_FALSE(name.contains("too-big")) << it->path();
    EXPECT_FALSE(name.ends_with(".tmp.o")) << it->path();
  }

  // The cache still works.
  EXPECT_TRUE(cache.SetCachedData("small", std::vector<uint8_t>{1, 2, 3}));
  EXPECT_TRUE(cache.HasCachedData("small"));
#endif
}
