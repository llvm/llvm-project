//===- InProcessModuleCache.cpp - Implicit Module Cache ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/DependencyScanning/InProcessModuleCache.h"

#include "clang/Basic/AtomicLineLogger.h"
#include "clang/Serialization/InMemoryModuleCache.h"
#include "clang/Serialization/ModuleCache.h"
#include "llvm/Support/AdvisoryLock.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/IOSandbox.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"

using namespace clang;
using namespace dependencies;

void ModuleCacheEntries::addInvalidatedPath(StringRef Path) {
#ifndef NDEBUG
  SmallString<256> Canonical(Path);
  assert(llvm::sys::path::is_absolute(Path) &&
         !llvm::sys::path::remove_dots(Canonical, /*remove_dot_dot=*/true) &&
         "invalidated paths must be spelled like ModuleDeps::DirectoryDeps");
#endif
  {
    std::lock_guard<std::mutex> Lock(InvalidatedPathsMutex);
    InvalidatedPaths.insert(Path);
  }
  AnyInvalidatedPaths.store(true, std::memory_order_release);
}

std::optional<bool>
ModuleCacheEntries::isDirectoryInvalidated(StringRef Directory) const {
  if (!ValidateAgainstInvalidatedPaths)
    return std::nullopt;
  if (!AnyInvalidatedPaths.load(std::memory_order_acquire))
    return false;
  std::lock_guard<std::mutex> Lock(InvalidatedPathsMutex);
  return InvalidatedPaths.contains(Directory);
}

ModuleCacheEntries::~ModuleCacheEntries() {
  assert(!Flusher.joinable() && "Concurrent flushing was not stopped");
}

void ModuleCacheEntries::scheduleFlush(ModuleCacheMapEntry &MapEntry) {
  // We're not flushing at all, nothing to schedule.
  if (!Flusher.joinable())
    return;

  {
    std::lock_guard<std::mutex> Lock(FlushMutex);
    FlushEntries.push_back(&MapEntry);
  }
  FlushCondVar.notify_one();
}

void ModuleCacheEntries::startBackgroundFlushing(AtomicLineLogger &Logger) {
  assert(!Flusher.joinable() && "Already started concurrent flushing");
  Flusher = std::thread([this, &Logger] {
    std::unique_lock<std::mutex> PendingLock(FlushMutex);
    while (true) {
      FlushCondVar.wait(PendingLock,
                        [&] { return StopFlushing || !FlushEntries.empty(); });
      // Leave the remaining entries to flushLeftovers().
      if (StopFlushing)
        return;
      ModuleCacheMapEntry &MapEntry = *FlushEntries.front();
      FlushEntries.pop_front();
      PendingLock.unlock();
      flushEntry(MapEntry.getKey(), *MapEntry.second, Logger,
                 /*ReadBack=*/true);
      PendingLock.lock();
    }
  });
}

void ModuleCacheEntries::stopBackgroundFlushing() {
  assert(Flusher.joinable() && "Never started concurrent flushing");
  {
    std::lock_guard<std::mutex> Lock(FlushMutex);
    StopFlushing = true;
  }
  FlushCondVar.notify_one();
  Flusher.join();
}

void ModuleCacheEntries::flushLeftovers(AtomicLineLogger &Logger) {
  assert(!Flusher.joinable() && "Flushing leftovers concurrently");
  for (auto &[Name, Entry] : llvm::make_pointee_range(FlushEntries))
    flushEntry(Name, *Entry, Logger, /*ReadBack=*/false);
}

void ModuleCacheEntries::flushEntry(StringRef Path, ModuleCacheEntry &Entry,
                                    AtomicLineLogger &Logger, bool ReadBack) {
  // This is a compiler-internal output, let's bypass the sandbox.
  auto BypassSandbox = llvm::sys::sandbox::scopedDisable();

  std::shared_ptr<const llvm::MemoryBuffer> InMemoryBuffer;
  {
    std::lock_guard<std::mutex> Lock(Entry.Mutex);
    if (Entry.State != ModuleCacheEntry::S_Written)
      return;
    InMemoryBuffer = Entry.Buffer;
  }

  off_t Size;
  time_t ModTime;
  auto Written = writeImpl(Path, *InMemoryBuffer, Size, ModTime, ReadBack);
  if (!Written) {
    // Best-effort: keep the buffer in memory and let flush() try again.
    Logger.log() << "pcm_flush_failed: " << Path;
    return;
  }
  Logger.log() << "pcm_flush: " << Path;

  std::lock_guard<std::mutex> Lock(Entry.Mutex);
  // Note: We keep Entry.ModTime, since that's what readers have already seen.
  Entry.Buffer = std::move(*Written);
  Entry.State = ModuleCacheEntry::S_Flushed;
}

namespace {
/// A buffer that keeps the contents of a \c ModuleCacheEntry alive.
class SharedMemoryBuffer : public llvm::MemoryBuffer {
  std::shared_ptr<const llvm::MemoryBuffer> Underlying;

public:
  SharedMemoryBuffer(std::shared_ptr<const llvm::MemoryBuffer> Underlying)
      : Underlying(std::move(Underlying)) {
    init(this->Underlying->getBufferStart(), this->Underlying->getBufferEnd(),
         /*RequiresNullTerminator=*/false);
  }

  StringRef getBufferIdentifier() const override {
    return Underlying->getBufferIdentifier();
  }

  BufferKind getBufferKind() const override {
    return Underlying->getBufferKind();
  }
};

class ReaderWriterLock : public llvm::AdvisoryLock {
  ModuleCacheEntry &Entry;
  std::optional<unsigned> OwnedGeneration;

public:
  ReaderWriterLock(ModuleCacheEntry &Entry) : Entry(Entry) {}

  Expected<bool> tryLock() override {
    std::lock_guard<std::mutex> Lock(Entry.Mutex);
    if (Entry.Locked)
      return false;
    Entry.Locked = true;
    OwnedGeneration = Entry.Generation;
    return true;
  }

  llvm::WaitForUnlockResult
  waitForUnlockFor(std::chrono::seconds MaxSeconds) override {
    assert(!OwnedGeneration);
    std::unique_lock<std::mutex> Lock(Entry.Mutex);
    unsigned CurrentGeneration = Entry.Generation;
    bool Success = Entry.CondVar.wait_for(Lock, MaxSeconds, [&] {
      // We check not only Locked, but also Generation to break the wait in case
      // of unsafeUnlock() and successful tryLock().
      return !Entry.Locked || Entry.Generation != CurrentGeneration;
    });
    return Success ? llvm::WaitForUnlockResult::Success
                   : llvm::WaitForUnlockResult::Timeout;
  }

  std::error_code unsafeUnlock() override {
    {
      std::lock_guard<std::mutex> Lock(Entry.Mutex);
      Entry.Generation += 1;
      Entry.Locked = false;
    }
    Entry.CondVar.notify_all();
    return {};
  }

  ~ReaderWriterLock() override {
    if (OwnedGeneration) {
      {
        std::lock_guard<std::mutex> Lock(Entry.Mutex);
        // Avoid stomping over the state managed by someone else after
        // unsafeUnlock() and successful tryLock().
        if (*OwnedGeneration == Entry.Generation)
          Entry.Locked = false;
      }
      Entry.CondVar.notify_all();
    }
  }
};

class InProcessModuleCache : public ModuleCache {
  ModuleCacheEntries &Entries;

  // TODO: If we changed the InMemoryModuleCache API and relied on strict
  // context hash, we could probably create more efficient thread-safe
  // implementation of the InMemoryModuleCache such that it doesn't need to be
  // recreated for each translation unit.
  InMemoryModuleCache InMemory;

  ModuleCacheMapEntry &getOrCreateMapEntry(StringRef Filename) {
    std::lock_guard<std::mutex> Lock(Entries.Mutex);
    auto &MapEntry = *Entries.Map.try_emplace(Filename).first;
    if (!MapEntry.second)
      MapEntry.second = std::make_unique<ModuleCacheEntry>();
    return MapEntry;
  }

  ModuleCacheEntry &getOrCreateEntry(StringRef Filename) {
    return *getOrCreateMapEntry(Filename).second;
  }

public:
  InProcessModuleCache(ModuleCacheEntries &Entries, AtomicLineLogger &Logger)
      : ModuleCache(Logger), Entries(Entries), InMemory(Logger) {}

  std::unique_ptr<llvm::AdvisoryLock> getLock(StringRef Filename) override {
    auto &Entry = getOrCreateEntry(Filename);
    return std::make_unique<ReaderWriterLock>(Entry);
  }

  std::time_t getModuleTimestamp(StringRef Filename) override {
    auto &Timestamp = getOrCreateEntry(Filename).Timestamp;

    Logger.log() << "timestamp_read: " << Filename;
    return Timestamp.load();
  }

  void updateModuleTimestamp(StringRef Filename) override {
    // Note: This essentially replaces FS contention with mutex contention.
    auto &Timestamp = getOrCreateEntry(Filename).Timestamp;

    Logger.log() << "timestamp_write: " << Filename;

    // Module validation timestamps are never persisted or shared with other
    // processes, so instead of the current time, they're set to one second
    // past the build session. This makes the "is newer than" comparison in
    // ASTReader succeed even when a PCM gets validated within the same second
    // the build session started. This prevents redundant input file validation.
    Timestamp.store(Entries.BuildSessionTimestamp + 1);
  }

  std::optional<bool> isDirectoryInvalidated(StringRef Directory) override {
    return Entries.isDirectoryInvalidated(Directory);
  }

  void maybePrune(StringRef Path, time_t PruneInterval,
                  time_t PruneAfter) override {
    // FIXME: This only needs to be ran once per build, not in every
    // compilation. Call it once per service.
    maybePruneImpl(Path, PruneInterval, PruneAfter);
  }

  InMemoryModuleCache &getInMemoryModuleCache() override { return InMemory; }
  const InMemoryModuleCache &getInMemoryModuleCache() const override {
    return InMemory;
  }

  // InProcessModuleCache::write() never overwrites an S_Written/S_Flushed
  // entry with different contents, and flushing preserves contents, so S_Read
  // vs {S_Written, S_Flushed} uniquely identifies the entry revision without
  // touching Entry.Buffer (which flushLeftovers may clear when ReadBack=false).
  static PCMVersion makePCMVersion(const ModuleCacheEntry &Entry) {
    assert(Entry.State != ModuleCacheEntry::S_Unknown);
    uint64_t Rev = Entry.State == ModuleCacheEntry::S_Read ? 1 : 2;
    return PCMVersion{llvm::sys::fs::UniqueID(0, Rev), 0, 0};
  }

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  write(StringRef Path, std::unique_ptr<llvm::MemoryBuffer> Buffer, off_t &Size,
        time_t &ModTime) override {
    ModuleCacheMapEntry &MapEntry = getOrCreateMapEntry(Path);
    ModuleCacheEntry &Entry = *MapEntry.second;
    std::lock_guard<std::mutex> Lock(Entry.Mutex);
    Logger.log() << "pcm_write: " << Path;
    if (Entry.State == ModuleCacheEntry::S_Written ||
        Entry.State == ModuleCacheEntry::S_Flushed) {
      assert(Entry.Buffer && "Wrote PCM with no contents");
      assert(Entry.Buffer->getBuffer() == Buffer->getBuffer() &&
             "Wrote the same PCM with different contents");
      Size = Entry.Buffer->getBufferSize();
      ModTime = Entry.ModTime;
      return std::make_unique<SharedMemoryBuffer>(Entry.Buffer);
    }
    // Readers of the previous buffer (if any) keep it alive on their own.
    Entry.Buffer = std::move(Buffer);
    Entry.ModTime = llvm::sys::toTimeT(std::chrono::system_clock::now());
    Entry.State = ModuleCacheEntry::S_Written;
    Entries.scheduleFlush(MapEntry);
    Size = Entry.Buffer->getBufferSize();
    ModTime = Entry.ModTime;
    return std::make_unique<SharedMemoryBuffer>(Entry.Buffer);
  }

  Expected<std::unique_ptr<llvm::MemoryBuffer>>
  read(StringRef FileName, off_t &Size, time_t &ModTime,
       PCMVersion &Version) override {
    Logger.log() << "pcm_read_disk: " << FileName;
    ModuleCacheEntry &Entry = getOrCreateEntry(FileName);
    std::lock_guard<std::mutex> Lock(Entry.Mutex);
    if (Entry.State == ModuleCacheEntry::S_Unknown) {
      // This is a compiler-internal input/output, let's bypass the sandbox.
      auto BypassSandbox = llvm::sys::sandbox::scopedDisable();
      off_t ReadSize;
      time_t ReadModTime;
      auto ReadBuffer = readImpl(FileName, ReadSize, ReadModTime);
      if (!ReadBuffer)
        return ReadBuffer.takeError();
      Entry.Buffer = std::move(*ReadBuffer);
      Entry.ModTime = ReadModTime;
      Entry.State = ModuleCacheEntry::S_Read;
    }
    Size = Entry.Buffer->getBufferSize();
    ModTime = Entry.ModTime;
    Version = makePCMVersion(Entry);
    return std::make_unique<SharedMemoryBuffer>(Entry.Buffer);
  }

  bool hasNewerPCM(StringRef FileName,
                   const PCMVersion *PreviousVersion) const override {
    ModuleCacheEntry *Entry = nullptr;
    {
      std::lock_guard<std::mutex> Lock(Entries.Mutex);
      auto It = Entries.Map.find(FileName);
      if (It == Entries.Map.end())
        return false;
      Entry = It->second.get();
    }
    std::lock_guard<std::mutex> Lock(Entry->Mutex);
    if (Entry->State == ModuleCacheEntry::S_Unknown)
      return false;
    return !PreviousVersion || makePCMVersion(*Entry) != *PreviousVersion;
  }
};
} // namespace

std::shared_ptr<ModuleCache>
dependencies::makeInProcessModuleCache(ModuleCacheEntries &Entries,
                                       AtomicLineLogger &Logger) {
  return std::make_shared<InProcessModuleCache>(Entries, Logger);
}
