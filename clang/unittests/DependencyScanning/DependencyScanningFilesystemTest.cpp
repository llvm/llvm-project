//===- DependencyScanningFilesystemTest.cpp -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/DependencyScanning/DependencyScanningFilesystem.h"
#include "clang/DependencyScanning/DependencyScanningService.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Testing/Support/SupportHelpers.h"
#include "gtest/gtest.h"
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace clang::dependencies;

namespace {

/// Releases all waiting threads simultaneously so that the worker logic can
/// be observed under maximal concurrency rather than a thread-spawn cascade.
struct StartBarrier {
  std::mutex M;
  std::condition_variable CV;
  bool Released = false;

  void wait() {
    std::unique_lock<std::mutex> Lock(M);
    CV.wait(Lock, [&] { return Released; });
  }

  void release() {
    {
      std::lock_guard<std::mutex> Lock(M);
      Released = true;
    }
    CV.notify_all();
  }
};

/// Build \p NumWorkers DependencyScanningWorkerFilesystems sharing \p Service
/// and \p FS, fan out one thread per worker waiting on a common barrier, then
/// release the barrier and join. Returns each worker's result (initialized to
/// \p Default for slots a thread did not write to).
template <typename R, typename Fn>
std::vector<R>
runConcurrentWorkers(DependencyScanningService &Service,
                     llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> FS,
                     unsigned NumWorkers, R Default, Fn &&PerWorker) {
  std::vector<std::unique_ptr<DependencyScanningWorkerFilesystem>> Workers;
  Workers.reserve(NumWorkers);
  for (unsigned I = 0; I < NumWorkers; ++I)
    Workers.push_back(
        std::make_unique<DependencyScanningWorkerFilesystem>(Service, FS));

  StartBarrier Barrier;
  std::vector<R> Results(NumWorkers, std::move(Default));
  std::vector<std::thread> Threads;
  Threads.reserve(NumWorkers);
  for (unsigned I = 0; I < NumWorkers; ++I) {
    Threads.emplace_back([&, I] {
      Barrier.wait();
      Results[I] = PerWorker(*Workers[I], I);
    });
  }
  Barrier.release();
  for (auto &T : Threads)
    T.join();
  return Results;
}

} // namespace

TEST(DependencyScanningFilesystem, OpenFileAndGetBufferRepeatedly) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS->setCurrentWorkingDirectory("/");
  InMemoryFS->addFile("/foo", 0, llvm::MemoryBuffer::getMemBuffer("content"));

  DependencyScanningService Service({});
  DependencyScanningWorkerFilesystem DepFS(Service, InMemoryFS);

  auto FileOrErr1 = DepFS.openFileForRead("foo");
  auto FileOrErr2 = DepFS.openFileForRead("foo");
  ASSERT_EQ(FileOrErr1.getError(), std::error_code{});
  ASSERT_EQ(FileOrErr1.getError(), std::error_code{});
  std::unique_ptr<llvm::vfs::File> File1 = std::move(*FileOrErr1);
  std::unique_ptr<llvm::vfs::File> File2 = std::move(*FileOrErr2);
  ASSERT_NE(File1, nullptr);
  ASSERT_NE(File2, nullptr);
  auto BufOrErr11 = File1->getBuffer("buf11");
  auto BufOrErr12 = File1->getBuffer("buf12");
  auto BufOrErr21 = File1->getBuffer("buf21");
  ASSERT_EQ(BufOrErr11.getError(), std::error_code{});
  ASSERT_EQ(BufOrErr12.getError(), std::error_code{});
  ASSERT_EQ(BufOrErr21.getError(), std::error_code{});
  std::unique_ptr<llvm::MemoryBuffer> Buf11 = std::move(*BufOrErr11);
  std::unique_ptr<llvm::MemoryBuffer> Buf12 = std::move(*BufOrErr12);
  std::unique_ptr<llvm::MemoryBuffer> Buf21 = std::move(*BufOrErr21);
  ASSERT_NE(Buf11, nullptr);
  ASSERT_NE(Buf12, nullptr);
  ASSERT_NE(Buf21, nullptr);
  ASSERT_EQ(Buf11->getBuffer().data(), Buf12->getBuffer().data());
  ASSERT_EQ(Buf11->getBuffer().data(), Buf21->getBuffer().data());
  EXPECT_EQ(Buf11->getBuffer(), "content");
}

TEST(DependencyScanningWorkerFilesystem, CacheStatusFailures) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();

  auto InstrumentingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(InMemoryFS);

  DependencyScanningServiceOptions Opts;
  Opts.CacheNegativeStats = true;
  DependencyScanningService Service(std::move(Opts));
  DependencyScanningWorkerFilesystem DepFS(Service, InstrumentingFS);
  DependencyScanningWorkerFilesystem DepFS2(Service, InstrumentingFS);

  DepFS.status("/foo.c");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 1u);

  DepFS.status("/foo.c");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 1u); // Cached, no increase.

  DepFS.status("/bar.c");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u);

  DepFS2.status("/foo.c");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u); // Shared cache.
}

TEST(DependencyScanningFilesystem, CacheGetRealPath) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS->setCurrentWorkingDirectory("/");
  InMemoryFS->addFile("/foo", 0, llvm::MemoryBuffer::getMemBuffer(""));
  InMemoryFS->addFile("/bar", 0, llvm::MemoryBuffer::getMemBuffer(""));

  auto InstrumentingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(InMemoryFS);

  DependencyScanningService Service({});
  DependencyScanningWorkerFilesystem DepFS(Service, InstrumentingFS);
  DependencyScanningWorkerFilesystem DepFS2(Service, InstrumentingFS);

  {
    llvm::SmallString<128> Result;
    DepFS.getRealPath("/foo", Result);
    EXPECT_EQ(InstrumentingFS->NumGetRealPathCalls, 1u);
  }

  {
    llvm::SmallString<128> Result;
    DepFS.getRealPath("/foo", Result);
    EXPECT_EQ(InstrumentingFS->NumGetRealPathCalls, 1u); // Cached, no increase.
  }

  {
    llvm::SmallString<128> Result;
    DepFS.getRealPath("/bar", Result);
    EXPECT_EQ(InstrumentingFS->NumGetRealPathCalls, 2u);
  }

  {
    llvm::SmallString<128> Result;
    DepFS2.getRealPath("/foo", Result);
    EXPECT_EQ(InstrumentingFS->NumGetRealPathCalls, 2u); // Shared cache.
  }
}

TEST(DependencyScanningFilesystem, RealPathAndStatusInvariants) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS->setCurrentWorkingDirectory("/");
  InMemoryFS->addFile("/foo.c", 0, llvm::MemoryBuffer::getMemBuffer(""));
  InMemoryFS->addFile("/bar.c", 0, llvm::MemoryBuffer::getMemBuffer(""));

  DependencyScanningService Service({});
  DependencyScanningWorkerFilesystem DepFS(Service, InMemoryFS);

  // Success.
  {
    DepFS.status("/foo.c");

    llvm::SmallString<128> Result;
    DepFS.getRealPath("/foo.c", Result);
  }
  {
    llvm::SmallString<128> Result;
    DepFS.getRealPath("/bar.c", Result);

    DepFS.status("/bar.c");
  }

  // Failure.
  {
    DepFS.status("/foo.m");

    llvm::SmallString<128> Result;
    DepFS.getRealPath("/foo.m", Result);
  }
  {
    llvm::SmallString<128> Result;
    DepFS.getRealPath("/bar.m", Result);

    DepFS.status("/bar.m");
  }

  // Failure without caching.
  {
    DepFS.status("/foo");

    llvm::SmallString<128> Result;
    DepFS.getRealPath("/foo", Result);
  }
  {
    llvm::SmallString<128> Result;
    DepFS.getRealPath("/bar", Result);

    DepFS.status("/bar");
  }
}

TEST(DependencyScanningFilesystem, CacheStatOnExists) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  auto InstrumentingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(InMemoryFS);
  InMemoryFS->setCurrentWorkingDirectory("/");
  InMemoryFS->addFile("/foo", 0, llvm::MemoryBuffer::getMemBuffer(""));
  InMemoryFS->addFile("/bar", 0, llvm::MemoryBuffer::getMemBuffer(""));
  DependencyScanningService Service({});
  DependencyScanningWorkerFilesystem DepFS(Service, InstrumentingFS);

  DepFS.status("/foo");
  DepFS.status("/foo");
  DepFS.status("/bar");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u);

  DepFS.exists("/foo");
  DepFS.exists("/bar");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u);
  EXPECT_EQ(InstrumentingFS->NumExistsCalls, 0u);
}

TEST(DependencyScanningFilesystem, CacheStatFailures) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS->setCurrentWorkingDirectory("/");
  InMemoryFS->addFile("/dir/present.h", 0,
                      llvm::MemoryBuffer::getMemBuffer(""));

  auto InstrumentingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(InMemoryFS);

  DependencyScanningServiceOptions Opts;
  Opts.CacheNegativeStats = true;
  DependencyScanningService Service(std::move(Opts));
  DependencyScanningWorkerFilesystem DepFS(Service, InstrumentingFS);

  DepFS.status("/dir");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 1u);
  DepFS.status("/dir");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 1u);

  DepFS.status("/dir/present.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u);
  DepFS.status("/dir/present.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u);

  DepFS.status("/dir/missing.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 3u);
  DepFS.status("/dir/missing.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 3u);
}

TEST(DependencyScanningFilesystem, NoNegativeCache) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS->setCurrentWorkingDirectory("/");
  InMemoryFS->addFile("/dir/present.h", 0,
                      llvm::MemoryBuffer::getMemBuffer(""));

  auto InstrumentingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(InMemoryFS);

  DependencyScanningServiceOptions Opts;
  Opts.CacheNegativeStats = false;
  DependencyScanningService Service(std::move(Opts));
  DependencyScanningWorkerFilesystem DepFS(Service, InstrumentingFS);

  DepFS.status("/dir");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 1u);
  DepFS.status("/dir");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 1u);

  DepFS.status("/dir/present.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u);
  DepFS.status("/dir/present.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 2u);

  DepFS.status("/dir/missing.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 3u);
  DepFS.status("/dir/missing.h");
  EXPECT_EQ(InstrumentingFS->NumStatusCalls, 4u);
}

TEST(DependencyScanningFilesystem, DiagnoseStaleStatFailures) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS->setCurrentWorkingDirectory("/");

  DependencyScanningServiceOptions Opts;
  Opts.CacheNegativeStats = true;
  DependencyScanningService Service(std::move(Opts));
  DependencyScanningWorkerFilesystem DepFS(Service, InMemoryFS);

  bool Path1Exists = DepFS.exists("/path1.suffix");
  ASSERT_EQ(Path1Exists, false);

  // Adding a file that has been stat-ed,
  InMemoryFS->addFile("/path1.suffix", 0, llvm::MemoryBuffer::getMemBuffer(""));
  Path1Exists = DepFS.exists("/path1.suffix");
  // Due to caching in SharedCache, path1 should not exist in
  // DepFS's eyes.
  ASSERT_EQ(Path1Exists, false);

  auto InvalidEntries =
      Service.getSharedCache().getOutOfDateEntries(*InMemoryFS);

  EXPECT_EQ(InvalidEntries.size(), 1u);
  ASSERT_STREQ("/path1.suffix", InvalidEntries[0].Path);
}

TEST(DependencyScanningFilesystem, DiagnoseCachedFileSizeChange) {
  auto InMemoryFS1 = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  auto InMemoryFS2 = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS1->setCurrentWorkingDirectory("/");
  InMemoryFS2->setCurrentWorkingDirectory("/");

  DependencyScanningServiceOptions Opts;
  Opts.CacheNegativeStats = true;
  DependencyScanningService Service(std::move(Opts));
  DependencyScanningWorkerFilesystem DepFS(Service, InMemoryFS1);

  InMemoryFS1->addFile("/path1.suffix", 0,
                       llvm::MemoryBuffer::getMemBuffer(""));
  bool Path1Exists = DepFS.exists("/path1.suffix");
  ASSERT_EQ(Path1Exists, true);

  // Add a file to a new FS that has the same path but different content.
  InMemoryFS2->addFile("/path1.suffix", 1,
                       llvm::MemoryBuffer::getMemBuffer("        "));

  // Check against the new file system. InMemoryFS2 could be the underlying
  // physical system in the real world.
  auto InvalidEntries =
      Service.getSharedCache().getOutOfDateEntries(*InMemoryFS2);

  ASSERT_EQ(InvalidEntries.size(), 1u);
  ASSERT_STREQ("/path1.suffix", InvalidEntries[0].Path);
  auto SizeInfo = std::get_if<
      DependencyScanningFilesystemSharedCache::OutOfDateEntry::SizeChangedInfo>(
      &InvalidEntries[0].Info);
  ASSERT_TRUE(SizeInfo);
  ASSERT_EQ(SizeInfo->CachedSize, 0u);
  ASSERT_EQ(SizeInfo->ActualSize, 8u);
}

namespace {
/// Reports a stale size from status of both paths and opened files, as if the
/// file changed between the stat and the read.
class StaleSizeFS : public llvm::vfs::ProxyFileSystem {
  static llvm::ErrorOr<llvm::vfs::Status>
  makeStale(llvm::ErrorOr<llvm::vfs::Status> Stat) {
    if (!Stat || Stat->isDirectory())
      return Stat;
    return llvm::vfs::Status::copyWithNewSize(*Stat, Stat->getSize() + 42);
  }

  class StaleSizeFile : public llvm::vfs::File {
    std::unique_ptr<llvm::vfs::File> F;

  public:
    StaleSizeFile(std::unique_ptr<llvm::vfs::File> F) : F(std::move(F)) {}
    llvm::ErrorOr<llvm::vfs::Status> status() override {
      return makeStale(F->status());
    }
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
    getBuffer(const llvm::Twine &Name, int64_t FileSize,
              bool RequiresNullTerminator, bool IsVolatile) override {
      return F->getBuffer(Name, FileSize, RequiresNullTerminator, IsVolatile);
    }
    std::error_code close() override { return F->close(); }
  };

public:
  using ProxyFileSystem::ProxyFileSystem;
  llvm::ErrorOr<llvm::vfs::Status> status(const llvm::Twine &Path) override {
    return makeStale(ProxyFileSystem::status(Path));
  }
  llvm::ErrorOr<std::unique_ptr<llvm::vfs::File>>
  openFileForRead(const llvm::Twine &Path) override {
    auto F = ProxyFileSystem::openFileForRead(Path);
    if (!F)
      return F;
    return std::make_unique<StaleSizeFile>(std::move(*F));
  }
};
} // namespace

TEST(DependencyScanningFilesystem, StatusSizeMatchesContents) {
  auto InMemoryFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  InMemoryFS->setCurrentWorkingDirectory("/");
  InMemoryFS->addFile("/foo", 0, llvm::MemoryBuffer::getMemBuffer("content"));
  auto FS = llvm::makeIntrusiveRefCnt<StaleSizeFS>(InMemoryFS);

  DependencyScanningService Service({});
  DependencyScanningWorkerFilesystem DepFS(Service, FS);

  auto Stat = DepFS.status("/foo");
  ASSERT_TRUE(Stat);
  EXPECT_EQ(Stat->getSize(), 7u);

  auto File = DepFS.openFileForRead("/foo");
  ASSERT_TRUE(File);
  auto FileStat = (*File)->status();
  ASSERT_TRUE(FileStat);
  EXPECT_EQ(FileStat->getSize(), 7u);
}

TEST(DependencyScanningFilesystem, DoNotDiagnoseDirSizeChange) {
  llvm::SmallString<128> Dir;
  ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory("tmp", Dir));

  llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> FS =
      llvm::vfs::createPhysicalFileSystem();

  DependencyScanningService Service({});
  DependencyScanningWorkerFilesystem DepFS(Service, FS);

  // Trigger the file system cache.
  ASSERT_EQ(DepFS.exists(Dir), true);

  // Add a file to the FS to change its size.
  // It seems that directory sizes reported are not meaningful,
  // and should not be used to check for size changes.
  // This test is setup only to trigger a size change so that we
  // know we are excluding directories from reporting.
  llvm::SmallString<128> FilePath = Dir;
  llvm::sys::path::append(FilePath, "file.h");
  {
    std::error_code EC;
    llvm::raw_fd_ostream TempFile(FilePath, EC);
    ASSERT_FALSE(EC);
  }

  // We do not report directory size changes.
  auto InvalidEntries = Service.getSharedCache().getOutOfDateEntries(*FS);
  EXPECT_EQ(InvalidEntries.size(), 0u);
}

TEST(DependencyScanningWorkerFilesystem, ConcurrentSameFilenameDeduplicates) {
  llvm::unittest::TempDir TmpDir("dswf-same-filename", /*Unique=*/true);
  llvm::unittest::TempFile TmpFile(TmpDir.path("foo.c"), /*Suffix=*/"",
                                   /*Contents=*/"hello");

  auto TracingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::AtomicTracingFileSystem>(
          llvm::vfs::getRealFileSystem());
  DependencyScanningService Service({});

  constexpr unsigned NumWorkers = 16;
  auto Results =
      runConcurrentWorkers<llvm::ErrorOr<const CachedFileSystemEntry &>>(
          Service, TracingFS, NumWorkers, std::error_code{},
          [&](DependencyScanningWorkerFilesystem &W, unsigned) {
            return W.getOrCreateFileSystemEntry(TmpFile.path());
          });

  EXPECT_EQ(TracingFS->NumStatusCalls.load(), 1u);
  EXPECT_EQ(TracingFS->NumOpenFileForReadCalls.load(), 1u);

  // All workers must have observed the same underlying entry.
  ASSERT_TRUE(Results[0]);
  llvm::sys::fs::UniqueID FirstUID = Results[0]->getUniqueID();
  const char *FirstContents = Results[0]->getOriginalContents().data();
  for (unsigned I = 0; I < NumWorkers; ++I) {
    ASSERT_TRUE(Results[I]) << "worker " << I << " failed";
    EXPECT_EQ(Results[I]->getUniqueID(), FirstUID);
    EXPECT_EQ(Results[I]->getOriginalContents().data(), FirstContents);
  }
}

// On Windows, llvm::sys::fs::UniqueID is computed from a hashed canonical
// path, so two hard-linked filenames produce different UniqueIDs and the
// premise of this test does not hold.
#ifndef _WIN32
TEST(DependencyScanningWorkerFilesystem,
     ConcurrentSameUIDDifferentFilenamesDeduplicatesOpen) {
  // Use a real on-disk file plus a hard link so the two filenames share a
  // UniqueID, exercising the per-UID slot.
  llvm::unittest::TempDir TmpDir("dswf-same-uid", /*Unique=*/true);
  llvm::SmallString<128> RealPath = TmpDir.path("real.c");
  llvm::SmallString<128> AliasPath = TmpDir.path("alias.c");
  llvm::unittest::TempFile TmpFile(RealPath, /*Suffix=*/"", /*Contents=*/"hi");
  llvm::unittest::TempLink TmpLink(RealPath, AliasPath);

  auto TracingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::AtomicTracingFileSystem>(
          llvm::vfs::getRealFileSystem());
  DependencyScanningService Service({});

  constexpr unsigned NumWorkers = 16;
  auto Results =
      runConcurrentWorkers<llvm::ErrorOr<const CachedFileSystemEntry &>>(
          Service, TracingFS, NumWorkers, std::error_code{},
          [&](DependencyScanningWorkerFilesystem &W, unsigned I) {
            llvm::StringRef Path = (I % 2 == 0) ? llvm::StringRef(RealPath)
                                                : llvm::StringRef(AliasPath);
            return W.getOrCreateFileSystemEntry(Path);
          });

  // Each filename's slot dedupes its own stats; with two filenames we expect
  // at most two stats. The UID slot then collapses the actual reads.
  EXPECT_LE(TracingFS->NumStatusCalls.load(), 2u);
  EXPECT_EQ(TracingFS->NumOpenFileForReadCalls.load(), 1u);

  ASSERT_TRUE(Results[0]);
  llvm::sys::fs::UniqueID FirstUID = Results[0]->getUniqueID();
  for (unsigned I = 0; I < NumWorkers; ++I) {
    ASSERT_TRUE(Results[I]) << "worker " << I << " failed";
    EXPECT_EQ(Results[I]->getUniqueID(), FirstUID);
  }
}
#endif // !_WIN32

TEST(DependencyScanningWorkerFilesystem, ConcurrentNegativeStatDeduplicates) {
  // Construct a path inside a temporary directory but never create the
  // file, so concurrent stat() calls land on the negative-stat path through
  // the real filesystem.
  llvm::unittest::TempDir TmpDir("dswf-negative", /*Unique=*/true);
  llvm::SmallString<128> MissingPath = TmpDir.path("missing.h");

  auto TracingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::AtomicTracingFileSystem>(
          llvm::vfs::getRealFileSystem());
  // The dedup under test only applies when negative stats are cached; enable
  // caching and use a path whose extension is eligible for it.
  DependencyScanningServiceOptions Opts;
  Opts.CacheNegativeStats = true;
  DependencyScanningService Service(std::move(Opts));

  constexpr unsigned NumWorkers = 16;
  auto Results = runConcurrentWorkers<llvm::ErrorOr<llvm::vfs::Status>>(
      Service, TracingFS, NumWorkers, std::error_code{},
      [&](DependencyScanningWorkerFilesystem &W, unsigned) {
        return W.status(MissingPath);
      });

  EXPECT_EQ(TracingFS->NumStatusCalls.load(), 1u);
  EXPECT_EQ(TracingFS->NumOpenFileForReadCalls.load(), 0u);

  // Every worker observed the same negative result.
  ASSERT_FALSE(Results[0]);
  std::error_code FirstError = Results[0].getError();
  for (unsigned I = 0; I < NumWorkers; ++I) {
    ASSERT_FALSE(Results[I]) << "worker " << I << " unexpectedly succeeded";
    EXPECT_EQ(Results[I].getError(), FirstError);
  }
}

TEST(DependencyScanningWorkerFilesystem,
     ConcurrentUncachedNegativeStatIsSharedButNotPersisted) {
  // Same as above, but with negative-stat caching disabled. Concurrent queries
  // that overlap the producer's in-flight stat still adopt its negative
  // result (sharing an answer for overlapping queries is not "caching"), so no
  // worker opens the missing file. Because the result is not persisted, a
  // later, separate query must re-run the stat.
  llvm::unittest::TempDir TmpDir("dswf-uncached-negative", /*Unique=*/true);
  llvm::SmallString<128> MissingPath = TmpDir.path("missing.h");

  auto TracingFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::AtomicTracingFileSystem>(
          llvm::vfs::getRealFileSystem());
  DependencyScanningServiceOptions Opts;
  Opts.CacheNegativeStats = false;
  DependencyScanningService Service(std::move(Opts));

  constexpr unsigned NumWorkers = 16;
  auto Results = runConcurrentWorkers<llvm::ErrorOr<llvm::vfs::Status>>(
      Service, TracingFS, NumWorkers, std::error_code{},
      [&](DependencyScanningWorkerFilesystem &W, unsigned) {
        return W.status(MissingPath);
      });

  // A negative stat never opens the file, regardless of how many workers
  // produced versus adopted. Producers are bounded by the worker count;
  // adopters add none. With caching off the result is not persisted, so the
  // count is not pinned to one, but it can never exceed one stat per worker.
  EXPECT_EQ(TracingFS->NumOpenFileForReadCalls.load(), 0u);
  unsigned StatsAfterBurst = TracingFS->NumStatusCalls.load();
  EXPECT_GE(StatsAfterBurst, 1u);
  EXPECT_LE(StatsAfterBurst, NumWorkers);

  // Every worker observed the same negative result.
  ASSERT_FALSE(Results[0]);
  std::error_code FirstError = Results[0].getError();
  for (unsigned I = 0; I < NumWorkers; ++I) {
    ASSERT_FALSE(Results[I]) << "worker " << I << " unexpectedly succeeded";
    EXPECT_EQ(Results[I].getError(), FirstError);
  }

  // The uncached negative was shared, not cached: a later, separate query
  // re-runs the stat rather than adopting a persisted miss.
  DependencyScanningWorkerFilesystem PostWorker(Service, TracingFS);
  EXPECT_FALSE(PostWorker.status(MissingPath));
  EXPECT_EQ(TracingFS->NumStatusCalls.load(), StatsAfterBurst + 1);
}

TEST(DependencyScanningWorkerFilesystem, LocalFS) {
  auto GlobalFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  GlobalFS->setCurrentWorkingDirectory("/");
  GlobalFS->addFile("/glob.c", 0, llvm::MemoryBuffer::getMemBuffer(""));

  DependencyScanningServiceOptions Opts;
  DependencyScanningService Service(std::move(Opts));

  {
    auto InstrGlobalFS =
        llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(GlobalFS);
    auto LocalFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
    LocalFS->setCurrentWorkingDirectory("/");
    LocalFS->addFile("/loc1.c", 0, llvm::MemoryBuffer::getMemBuffer(""));
    auto InstrLocalFS =
        llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(LocalFS);

    DependencyScanningWorkerFilesystem DepFS(Service, InstrGlobalFS,
                                             InstrLocalFS);

    DepFS.status("/glob.c");
    EXPECT_EQ(InstrGlobalFS->NumStatusCalls, 1u);

    DepFS.status("/glob.c");
    EXPECT_EQ(InstrGlobalFS->NumStatusCalls, 1u); // Cached, no increase.

    // LocalFS got a stat call for "/glob.c".
    EXPECT_EQ(InstrLocalFS->NumStatusCalls, 1u);

    auto Stat = DepFS.status("/loc1.c");
    ASSERT_TRUE(Stat);
    EXPECT_EQ(InstrLocalFS->NumStatusCalls, 2u);

    DepFS.status("/loc1.c");
    EXPECT_EQ(InstrLocalFS->NumStatusCalls, 2u); // Cached, no increase.
  }

  {
    auto InstrGlobalFS =
        llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(GlobalFS);
    auto LocalFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
    LocalFS->setCurrentWorkingDirectory("/");
    auto InstrLocalFS =
        llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(LocalFS);

    DependencyScanningWorkerFilesystem DepFS(Service, InstrGlobalFS,
                                             InstrLocalFS);

    DepFS.status("/glob.c");
    EXPECT_EQ(InstrGlobalFS->NumStatusCalls, 0u); // Cached, no increase.

    // LocalFS got a stat call for "/glob.c".
    EXPECT_EQ(InstrLocalFS->NumStatusCalls, 1u);

    auto Stat = DepFS.status("/loc1.c");
    ASSERT_FALSE(Stat);
    EXPECT_EQ(InstrLocalFS->NumStatusCalls, 2u); // not using global cache.
  }
}

namespace {
/// Returns real paths prefixed with "/local-real", to tell them apart from real
/// paths returned by other filesystems.
class LocalRealPathFileSystem : public llvm::vfs::ProxyFileSystem {
public:
  using ProxyFileSystem::ProxyFileSystem;

  std::error_code getRealPath(const llvm::Twine &Path,
                              llvm::SmallVectorImpl<char> &Output) override {
    llvm::SmallString<128> RealPath;
    if (std::error_code EC = ProxyFileSystem::getRealPath(Path, RealPath))
      return EC;
    llvm::StringRef Prefix = "/local-real";
    Output.assign(Prefix.begin(), Prefix.end());
    Output.append(RealPath.begin(), RealPath.end());
    return {};
  }
};
} // namespace

TEST(DependencyScanningWorkerFilesystem, LocalFSRealPath) {
  auto GlobalFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  GlobalFS->setCurrentWorkingDirectory("/");
  GlobalFS->addFile("/both.c", 0, llvm::MemoryBuffer::getMemBuffer(""));
  GlobalFS->addFile("/glob.c", 0, llvm::MemoryBuffer::getMemBuffer(""));

  auto LocalInMemoryFS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  LocalInMemoryFS->setCurrentWorkingDirectory("/");
  LocalInMemoryFS->addFile("/both.c", 0, llvm::MemoryBuffer::getMemBuffer(""));
  LocalInMemoryFS->addFile("/loc.c", 0, llvm::MemoryBuffer::getMemBuffer(""));
  auto LocalFS =
      llvm::makeIntrusiveRefCnt<LocalRealPathFileSystem>(LocalInMemoryFS);

  DependencyScanningServiceOptions Opts;
  DependencyScanningService Service(std::move(Opts));

  auto GetRealPath = [](DependencyScanningWorkerFilesystem &DepFS,
                        llvm::StringRef Path) -> std::string {
    llvm::SmallString<128> Result;
    if (DepFS.getRealPath(Path, Result))
      return "<error>";
    // InMemoryFileSystem returns real paths with native separators.
    return llvm::sys::path::convert_to_slash(Result);
  };

  // Populate the shared cache for "/glob.c" from a worker without LocalFS.
  {
    DependencyScanningWorkerFilesystem DepFS(Service, GlobalFS);
    EXPECT_EQ(GetRealPath(DepFS, "/glob.c"), "/glob.c");
  }

  // LocalFS takes precedence over the global FS, like for status().
  {
    DependencyScanningWorkerFilesystem DepFS(Service, GlobalFS, LocalFS);
    EXPECT_EQ(GetRealPath(DepFS, "/loc.c"), "/local-real/loc.c");
    EXPECT_EQ(GetRealPath(DepFS, "/both.c"), "/local-real/both.c");
    EXPECT_EQ(GetRealPath(DepFS, "/glob.c"), "/glob.c");
  }

  // Real paths from LocalFS don't leak to other workers via the shared cache.
  {
    DependencyScanningWorkerFilesystem DepFS(Service, GlobalFS);
    EXPECT_EQ(GetRealPath(DepFS, "/loc.c"), "/loc.c");
    EXPECT_EQ(GetRealPath(DepFS, "/both.c"), "/both.c");
  }
}

TEST(DependencyScanningWorkerFilesystem, LocalFSDirectoryIteration) {
  auto GlobalFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  GlobalFS->setCurrentWorkingDirectory("/");
  GlobalFS->addFile("/dir/both", 0, llvm::MemoryBuffer::getMemBuffer(""));
  GlobalFS->addFile("/dir/glob.c", 0, llvm::MemoryBuffer::getMemBuffer(""));

  auto LocalFS = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  LocalFS->setCurrentWorkingDirectory("/");
  LocalFS->addFile("/dir/both/loc.c", 0, llvm::MemoryBuffer::getMemBuffer(""));

  DependencyScanningServiceOptions Opts;
  DependencyScanningService Service(std::move(Opts));
  DependencyScanningWorkerFilesystem DepFS(Service, GlobalFS, LocalFS);

  // "/dir/both" is a directory in LocalFS, which takes precedence.
  auto Stat = DepFS.status("/dir/both");
  ASSERT_TRUE(Stat);
  EXPECT_TRUE(Stat->isDirectory());

  // Directory iteration is consistent with status().
  std::error_code EC;
  llvm::StringMap<llvm::sys::fs::file_type> Entries;
  for (llvm::vfs::directory_iterator It = DepFS.dir_begin("/dir", EC), End;
       !EC && It != End; It.increment(EC))
    Entries[llvm::sys::path::filename(It->path())] = It->type();
  ASSERT_FALSE(EC);
  EXPECT_EQ(Entries.size(), 2u);
  EXPECT_EQ(Entries.lookup("both"), llvm::sys::fs::file_type::directory_file);
  EXPECT_EQ(Entries.lookup("glob.c"), llvm::sys::fs::file_type::regular_file);
}
