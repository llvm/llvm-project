#include "clang/DependencyScanning/InProcessModuleCache.h"

#include "clang/Basic/AtomicLineLogger.h"
#include "clang/Driver/CreateInvocationFromArgs.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Serialization/InMemoryModuleCache.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/AdvisoryLock.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Testing/Support/Error.h"

#include "gtest/gtest.h"

#include <chrono>
#include <functional>
#include <thread>

using namespace clang;
using namespace clang::dependencies;

namespace {
llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
readPCM(ModuleCache &Cache, StringRef Path, off_t &Size, time_t &ModTime) {
  PCMVersion UnusedVersion;
  return Cache.read(Path, Size, ModTime, UnusedVersion);
}
} // namespace

TEST(InProcessModuleCache, ReadWriteInvalidation) {
  ModuleCacheEntries Entries;
  AtomicLineLogger Logger;
  std::shared_ptr<ModuleCache> ModCache =
      makeInProcessModuleCache(Entries, Logger);

  int FD;
  llvm::SmallString<256> Path;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("M", "pcm", FD, Path));

  {
    llvm::raw_fd_ostream OS(FD, /*shouldClose=*/true);
    OS << "original\n";
  }

  off_t Size;
  time_t ModTime;
  std::unique_ptr<llvm::MemoryBuffer> Buf;
  ASSERT_THAT_ERROR(readPCM(*ModCache, Path, Size, ModTime).moveInto(Buf),
                    llvm::Succeeded());
  EXPECT_EQ(Buf->getBuffer(), "original\n");

  auto NewBuf = llvm::MemoryBuffer::getMemBufferCopy("modified\n", Path);
  ASSERT_EQ(ModCache->write(Path, std::move(NewBuf), Size, ModTime).getError(),
            std::error_code{});

  // Writing a new buffer should not invalidate the previously-read buffer.
  EXPECT_EQ(Buf->getBuffer(), "original\n");
}

TEST(InProcessModuleCache, ReadReadInvalidation) {
  ModuleCacheEntries Entries;
  AtomicLineLogger Logger;
  std::shared_ptr<ModuleCache> ModCache =
      makeInProcessModuleCache(Entries, Logger);

  int FD;
  llvm::SmallString<256> Path;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("M", "pcm", FD, Path));

  {
    llvm::raw_fd_ostream OS(FD, /*shouldClose=*/true);
    OS << "original\n";
  }

  off_t Size1;
  time_t ModTime1;
  std::unique_ptr<llvm::MemoryBuffer> Buf1;
  ASSERT_THAT_ERROR(readPCM(*ModCache, Path, Size1, ModTime1).moveInto(Buf1),
                    llvm::Succeeded());
  EXPECT_EQ(Buf1->getBuffer(), "original\n");

  off_t Size2;
  time_t ModTime2;
  std::unique_ptr<llvm::MemoryBuffer> Buf2;
  ASSERT_THAT_ERROR(readPCM(*ModCache, Path, Size2, ModTime2).moveInto(Buf2),
                    llvm::Succeeded());
  EXPECT_EQ(Buf2->getBuffer(), "original\n");

  // Subsequent reads should not invalidate previous reads.
  EXPECT_EQ(Buf1->getBuffer(), "original\n");
  // All read buffers should point to the same memory.
  EXPECT_EQ(Buf1->getBuffer().begin(), Buf2->getBuffer().begin());
  EXPECT_EQ(Buf1->getBuffer().end(), Buf2->getBuffer().end());
}

TEST(InProcessModuleCache, WriteReturnsSharedBuffer) {
  ModuleCacheEntries Entries;
  AtomicLineLogger Logger;
  std::shared_ptr<ModuleCache> ModCache =
      makeInProcessModuleCache(Entries, Logger);

  llvm::SmallString<256> Path;
  llvm::sys::fs::createUniquePath("M-%%%%%%.pcm", Path, /*MakeAbsolute=*/true);

  auto Given = llvm::MemoryBuffer::getMemBuffer("contents\n", Path);
  const char *GivenBufStart = Given->getBufferStart();

  off_t Size;
  time_t ModTime;
  auto WrittenOrErr = ModCache->write(Path, std::move(Given), Size, ModTime);
  ASSERT_EQ(WrittenOrErr.getError(), std::error_code{});
  auto Written = std::move(*WrittenOrErr);
  ASSERT_TRUE(Written);
  EXPECT_EQ(Written->getBuffer(), "contents\n");
  // Written buffers share the memory of the given buffer.
  EXPECT_EQ(Written->getBufferStart(), GivenBufStart);

  // Read buffers share the memory of the written buffer.
  std::unique_ptr<llvm::MemoryBuffer> Read;
  ASSERT_THAT_ERROR(readPCM(*ModCache, Path, Size, ModTime).moveInto(Read),
                    llvm::Succeeded());
  EXPECT_EQ(Read->getBufferStart(), Written->getBufferStart());

  // Repeatedly-read buffers share the memory of the buffer written first.
  auto RewrittenOrErr = ModCache->write(
      Path, llvm::MemoryBuffer::getMemBufferCopy("contents\n", Path), Size,
      ModTime);
  ASSERT_EQ(RewrittenOrErr.getError(), std::error_code{});
  ASSERT_TRUE(*RewrittenOrErr);
  EXPECT_EQ((*RewrittenOrErr)->getBufferStart(), Written->getBufferStart());
}

TEST(InProcessModuleCache, FlushInBackground) {
  AtomicLineLogger Logger;
  ModuleCacheEntries Entries;
  Entries.startBackgroundFlushing(Logger);
  std::shared_ptr<ModuleCache> ModCache =
      makeInProcessModuleCache(Entries, Logger);

  llvm::SmallString<256> Dir;
  ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory("cache", Dir));
  llvm::SmallString<256> Path(Dir);
  llvm::sys::path::append(Path, "M.pcm");

  // Large enough for the buffer to be memory-mapped when read back.
  std::string Contents(1024 * 1024, 'm');
  off_t Size;
  time_t WrittenModTime;
  auto WrittenOrErr = ModCache->write(
      Path, llvm::MemoryBuffer::getMemBufferCopy(Contents, Path), Size,
      WrittenModTime);
  ASSERT_EQ(WrittenOrErr.getError(), std::error_code{});
  std::unique_ptr<llvm::MemoryBuffer> Written = std::move(*WrittenOrErr);

  // Nothing guarantees the background thread gets scheduled before we stop it,
  // and stopping leaves unflushed PCMs behind. Wait until it swaps in the
  // memory-mapped buffer, which happens after the PCM appears on disk.
  auto IsFlushed = [&] {
    off_t ReadSize;
    time_t ReadModTime;
    auto Read = readPCM(*ModCache, Path, ReadSize, ReadModTime);
    if (!Read) {
      llvm::consumeError(Read.takeError());
      return false;
    }
    return (*Read)->getBufferKind() == llvm::MemoryBuffer::MemoryBuffer_MMap;
  };
  auto Deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!IsFlushed() && std::chrono::steady_clock::now() < Deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

  Entries.stopBackgroundFlushing();

  // The PCM got written to disk without an explicit flush.
  EXPECT_TRUE(llvm::sys::fs::exists(Path));

  // Flushing should not invalidate the previously-returned buffer.
  EXPECT_EQ(Written->getBuffer(), Contents);

  // The flushed PCM is now memory-mapped from disk, with the same metadata.
  time_t ModTime;
  std::unique_ptr<llvm::MemoryBuffer> Read;
  ASSERT_THAT_ERROR(readPCM(*ModCache, Path, Size, ModTime).moveInto(Read),
                    llvm::Succeeded());
  EXPECT_EQ(Read->getBuffer(), Contents);
  EXPECT_EQ(Read->getBufferKind(), llvm::MemoryBuffer::MemoryBuffer_MMap);
  EXPECT_EQ(Size, off_t(Contents.size()));
  EXPECT_EQ(ModTime, WrittenModTime);

  // Writing the same contents again keeps the PCM flushed.
  ASSERT_EQ(ModCache
                ->write(Path,
                        llvm::MemoryBuffer::getMemBufferCopy(Contents, Path),
                        Size, ModTime)
                .getError(),
            std::error_code{});
  EXPECT_EQ(ModTime, WrittenModTime);

  llvm::sys::fs::remove_directories(Dir);
}

TEST(InProcessModuleCache, HasNewerPCM) {
  llvm::SmallString<256> Dir;
  ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory("cache", Dir));
  llvm::scope_exit CleanupDir([&] { llvm::sys::fs::remove_directories(Dir); });

  // Same-sized replacement (S_Read -> S_Written) must still advance version.
  {
    AtomicLineLogger Logger;
    ModuleCacheEntries Entries;
    std::shared_ptr<ModuleCache> ModCache =
        makeInProcessModuleCache(Entries, Logger);

    llvm::SmallString<256> Path(Dir);
    llvm::sys::path::append(Path, "SameSize.pcm");
    EXPECT_FALSE(ModCache->hasNewerPCM(Path, nullptr));

    {
      std::error_code EC;
      llvm::raw_fd_ostream OS(Path, EC);
      ASSERT_FALSE(EC);
      OS << "original\n";
    }

    off_t Size;
    time_t ModTime;
    PCMVersion V1;
    std::unique_ptr<llvm::MemoryBuffer> Buf1;
    ASSERT_THAT_ERROR(ModCache->read(Path, Size, ModTime, V1).moveInto(Buf1),
                      llvm::Succeeded());
    EXPECT_TRUE(ModCache->hasNewerPCM(Path, nullptr));
    EXPECT_FALSE(ModCache->hasNewerPCM(Path, &V1));

    ASSERT_EQ(
        ModCache
            ->write(Path,
                    llvm::MemoryBuffer::getMemBufferCopy("modified\n", Path),
                    Size, ModTime)
            .getError(),
        std::error_code{});
    EXPECT_TRUE(ModCache->hasNewerPCM(Path, &V1));

    PCMVersion V2;
    std::unique_ptr<llvm::MemoryBuffer> Buf2;
    ASSERT_THAT_ERROR(ModCache->read(Path, Size, ModTime, V2).moveInto(Buf2),
                      llvm::Succeeded());
    EXPECT_NE(V1, V2);
    EXPECT_FALSE(ModCache->hasNewerPCM(Path, &V2));
  }

  // Background flushing (S_Written -> S_Flushed) must not bump the version.
  {
    AtomicLineLogger Logger;
    ModuleCacheEntries Entries;
    Entries.startBackgroundFlushing(Logger);
    llvm::scope_exit StopFlushing([&] { Entries.stopBackgroundFlushing(); });
    std::shared_ptr<ModuleCache> ModCache =
        makeInProcessModuleCache(Entries, Logger);

    llvm::SmallString<256> Path(Dir);
    llvm::sys::path::append(Path, "Flushed.pcm");
    std::string Contents(1024 * 1024, 'u');
    off_t Size;
    time_t ModTime;
    ASSERT_EQ(ModCache
                  ->write(Path,
                          llvm::MemoryBuffer::getMemBufferCopy(Contents, Path),
                          Size, ModTime)
                  .getError(),
              std::error_code{});

    PCMVersion VWritten;
    std::unique_ptr<llvm::MemoryBuffer> Buf;
    ASSERT_THAT_ERROR(
        ModCache->read(Path, Size, ModTime, VWritten).moveInto(Buf),
        llvm::Succeeded());
    EXPECT_FALSE(ModCache->hasNewerPCM(Path, &VWritten));

    auto IsFlushed = [&] {
      off_t ReadSize;
      time_t ReadModTime;
      auto Read = readPCM(*ModCache, Path, ReadSize, ReadModTime);
      if (!Read) {
        llvm::consumeError(Read.takeError());
        return false;
      }
      return (*Read)->getBufferKind() == llvm::MemoryBuffer::MemoryBuffer_MMap;
    };
    auto Deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!IsFlushed() && std::chrono::steady_clock::now() < Deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_TRUE(IsFlushed());

    EXPECT_FALSE(ModCache->hasNewerPCM(Path, &VWritten));
  }
}

namespace {
class CountingInProcessCache : public ModuleCache {
  class ContendedLock : public llvm::AdvisoryLock {
    std::function<void()> Action;

  public:
    explicit ContendedLock(std::function<void()> Action)
        : Action(std::move(Action)) {}
    llvm::Expected<bool> tryLock() override { return false; }
    llvm::WaitForUnlockResult waitForUnlockFor(std::chrono::seconds) override {
      Action();
      return llvm::WaitForUnlockResult::Success;
    }
    std::error_code unsafeUnlock() override { return {}; }
  };

  std::shared_ptr<ModuleCache> Underlying;
  std::function<void()> OnFirstLock;
  bool Contended;

public:
  unsigned NumWrites = 0;

  CountingInProcessCache(std::shared_ptr<ModuleCache> Cache,
                         std::function<void()> OnFirstLock, bool Contended)
      : ModuleCache(Cache->getLogger()), Underlying(std::move(Cache)),
        OnFirstLock(std::move(OnFirstLock)), Contended(Contended) {}

  std::unique_ptr<llvm::AdvisoryLock> getLock(StringRef Path) override {
    if (OnFirstLock) {
      auto Action = std::exchange(OnFirstLock, nullptr);
      if (Contended)
        return std::make_unique<ContendedLock>(std::move(Action));
      Action();
    }
    return Underlying->getLock(Path);
  }
  std::time_t getModuleTimestamp(StringRef Path) override {
    return Underlying->getModuleTimestamp(Path);
  }
  void updateModuleTimestamp(StringRef Path) override {
    Underlying->updateModuleTimestamp(Path);
  }
  void maybePrune(StringRef Path, time_t Interval, time_t After) override {
    Underlying->maybePrune(Path, Interval, After);
  }
  InMemoryModuleCache &getInMemoryModuleCache() override {
    return Underlying->getInMemoryModuleCache();
  }
  const InMemoryModuleCache &getInMemoryModuleCache() const override {
    return Underlying->getInMemoryModuleCache();
  }
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  write(StringRef Path, std::unique_ptr<llvm::MemoryBuffer> Buffer, off_t &Size,
        time_t &ModTime) override {
    ++NumWrites;
    return Underlying->write(Path, std::move(Buffer), Size, ModTime);
  }
  llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
  read(StringRef Path, off_t &Size, time_t &ModTime,
       PCMVersion &Version) override {
    return Underlying->read(Path, Size, ModTime, Version);
  }
  bool hasNewerPCM(StringRef Path,
                   const PCMVersion *PreviousVersion) const override {
    return Underlying->hasNewerPCM(Path, PreviousVersion);
  }
};
} // namespace

TEST(InProcessModuleCache, ReuseOutOfDateModulesAcrossInstances) {
  llvm::SmallString<256> TestDir;
  ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory("inproc-reuse", TestDir));
  llvm::scope_exit Cleanup([&] { llvm::sys::fs::remove_directories(TestDir); });

  llvm::SmallString<256> CacheDir(TestDir);
  llvm::sys::path::append(CacheDir, "mcp");
  ASSERT_FALSE(llvm::sys::fs::create_directories(CacheDir));

  auto WriteFile = [&](StringRef RelPath, StringRef Contents) {
    llvm::SmallString<256> Abs(TestDir);
    llvm::sys::path::append(Abs, RelPath);
    std::error_code EC;
    llvm::raw_fd_ostream OS(Abs, EC);
    ASSERT_FALSE(EC);
    OS << Contents;
  };

  WriteFile("use_leaf.m", "@import Leaf;");
  WriteFile("use_top.m", "@import Top;");
  WriteFile("module.modulemap", R"cpp(
      module Top { header "top.h" }
      module Leaf { header "leaf.h" }
  )cpp");
  WriteFile("top.h", "@import Leaf;");
  WriteFile("leaf.h", "");

  llvm::SmallString<256> MCPArg("-fmodules-cache-path=");
  MCPArg.append(CacheDir);

  auto Compile = [&](const char *File, std::shared_ptr<ModuleCache> Cache) {
    CreateInvocationOptions CIOpts;
    CIOpts.VFS = llvm::vfs::createPhysicalFileSystem();
    DiagnosticOptions DiagOpts;
    IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
        CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
    CIOpts.Diags = Diags;

    const char *Args[] = {"clang",
                          "-fmodules",
                          "-I.",
                          MCPArg.c_str(),
                          "-working-directory",
                          TestDir.c_str(),
                          File};
    std::shared_ptr<CompilerInvocation> Invocation =
        createInvocation(Args, CIOpts);
    ASSERT_TRUE(Invocation);
    Invocation->getFrontendOpts().DisableFree = false;
    CompilerInstance Instance(std::move(Invocation),
                              std::make_shared<PCHContainerOperations>(),
                              std::move(Cache));
    Instance.setVirtualFileSystem(CIOpts.VFS);
    Instance.setDiagnostics(Diags);
    SyntaxOnlyAction Action;
    EXPECT_TRUE(Instance.ExecuteAction(Action));
    EXPECT_FALSE(Diags->hasErrorOccurred());
  };

  // Populate stale PCMs on disk from an earlier session.
  Compile("use_top.m", createCrossProcessModuleCache());

  // Contended rebuild through shared InProcessModuleCache entries.
  WriteFile("leaf.h", "void f(void);");
  {
    AtomicLineLogger Logger;
    ModuleCacheEntries Entries;
    auto Cache = std::make_shared<CountingInProcessCache>(
        makeInProcessModuleCache(Entries, Logger),
        [&] {
          Compile("use_top.m", makeInProcessModuleCache(Entries, Logger));
        },
        /*Contended=*/true);
    Compile("use_top.m", Cache);
    EXPECT_EQ(Cache->NumWrites, 0u);
  }

  // Uncontended sibling-module fan-out through shared InProcessModuleCache.
  WriteFile("leaf.h", "void f(void); void g(void);");
  {
    AtomicLineLogger Logger;
    ModuleCacheEntries Entries;
    auto Cache = std::make_shared<CountingInProcessCache>(
        makeInProcessModuleCache(Entries, Logger),
        [&] {
          Compile("use_leaf.m", makeInProcessModuleCache(Entries, Logger));
        },
        /*Contended=*/false);
    Compile("use_top.m", Cache);
    EXPECT_EQ(Cache->NumWrites, 1u);
  }
}
