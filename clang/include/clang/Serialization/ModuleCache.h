//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_SERIALIZATION_MODULECACHE_H
#define LLVM_CLANG_SERIALIZATION_MODULECACHE_H

#include "clang/Basic/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/FileSystem/UniqueID.h"

#include <ctime>
#include <memory>
#include <optional>
#include <sys/types.h>
#include <system_error>

namespace llvm {
class AdvisoryLock;
class MemoryBuffer;
class MemoryBufferRef;
} // namespace llvm

namespace clang {
class AtomicLineLogger;
class InMemoryModuleCache;
struct PCMVersion;

/// The address of an instance of this class represents the identity of a module
/// cache directory.
class ModuleCacheDirectory {};

/// The module cache used for compiling modules implicitly. This centralizes the
/// operations the compiler might want to perform on the cache.
class ModuleCache {
  /// Mapping from a path to the module cache directory identity.
  llvm::StringMap<const ModuleCacheDirectory *> ByPath;

  /// Mapping from the filesystem entity to the module cache directory identity.
  llvm::DenseMap<llvm::sys::fs::UniqueID, std::unique_ptr<ModuleCacheDirectory>>
      ByUID;

protected:
  /// A logger to record timestamp read/write and file read/write.
  AtomicLineLogger &Logger;

public:
  explicit ModuleCache(AtomicLineLogger &Logger) : Logger(Logger) {}

  /// Returns an opaque pointer representing the module cache directory. This
  /// returns the same pointer regardless of the path spelling, as long as it
  /// resolves to the same file system entity. This also resolves links in the
  /// path. This may return nullptr if the module cache does not exist.
  virtual const ModuleCacheDirectory *getDirectoryPtr(StringRef Path);

  /// Returns lock for the given module file. The lock is initially unlocked.
  virtual std::unique_ptr<llvm::AdvisoryLock>
  getLock(StringRef ModuleFilename) = 0;

  // TODO: Abstract away timestamps with isUpToDate() and markUpToDate().
  // TODO: Consider exposing a "validation lock" API to prevent multiple clients
  // concurrently noticing an out-of-date module file and validating its inputs.

  /// Returns the timestamp denoting the last time inputs of the module file
  /// were validated.
  virtual std::time_t getModuleTimestamp(StringRef ModuleFilename) = 0;

  /// Updates the timestamp denoting the last time inputs of the module file
  /// were validated.
  virtual void updateModuleTimestamp(StringRef ModuleFilename) = 0;

  /// Whether the build system reported that \p Directory changed before the
  /// build session started, or std::nullopt if this cache can't tell and the
  /// file system has to be checked instead.
  virtual std::optional<bool> isDirectoryInvalidated(StringRef Directory) {
    return std::nullopt;
  }

  /// Prune module files that haven't been accessed in a long time.
  virtual void maybePrune(StringRef Path, time_t PruneInterval,
                          time_t PruneAfter) = 0;

  /// Returns this process's view of the module cache.
  virtual InMemoryModuleCache &getInMemoryModuleCache() = 0;
  virtual const InMemoryModuleCache &getInMemoryModuleCache() const = 0;

  /// Write the PCM contents to the given path in the module cache. Takes
  /// ownership of \p Buffer, so that it can be freed as soon as possible.
  ///
  /// Returns a buffer with the written contents, which readers in this process
  /// should use instead of their own copy.
  virtual llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  write(StringRef Path, std::unique_ptr<llvm::MemoryBuffer> Buffer, off_t &Size,
        time_t &ModTime) = 0;

  /// Read the PCM at \p FileName from the cache, populating \p Size,
  /// \p ModTime, and \p Version from the revision read.
  virtual Expected<std::unique_ptr<llvm::MemoryBuffer>>
  read(StringRef FileName, off_t &Size, time_t &ModTime,
       PCMVersion &Version) = 0;

  /// Return true if the cache already knows about a PCM at \p FileName whose
  /// revision differs from \p PreviousVersion (or any PCM if \p PreviousVersion
  /// is nullptr), without reading its contents. Cross-process caches stat the
  /// filesystem; in-process caches inspect in-memory entries without disk I/O.
  virtual bool hasNewerPCM(StringRef FileName,
                           const PCMVersion *PreviousVersion) const = 0;

  virtual ~ModuleCache() = default;

  AtomicLineLogger &getLogger() { return Logger; }
};

/// Creates new \c ModuleCache backed by a file system directory that may be
/// operated on by multiple processes. This instance must be used across all
/// \c CompilerInstance instances participating in building modules for single
/// translation unit in order to share the same \c InMemoryModuleCache.
std::shared_ptr<ModuleCache> createCrossProcessModuleCache();

/// Shared implementation of `ModuleCache::maybePrune()`.
///
/// If \p OnPrune is non-empty, it is invoked once per file or directory that
/// is successfully removed from the cache. The path passed to \p OnPrune is
/// absolute.
void maybePruneImpl(StringRef Path, time_t PruneInterval, time_t PruneAfter,
                    bool PruneTopLevel = false,
                    llvm::function_ref<void(StringRef)> OnPrune = {});

/// Shared implementation of `ModuleCache::write()`.
///
/// If \p ReadBack is true, returns the contents of the written file, read back
/// from the same file descriptor (and therefore immune to concurrent
/// replacement of the file at \p Path). Otherwise, returns nullptr on success.
llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
writeImpl(StringRef Path, llvm::MemoryBufferRef Buffer, off_t &Size,
          time_t &ModTime, bool ReadBack);

/// Shared implementation of `ModuleCache::read()`.
Expected<std::unique_ptr<llvm::MemoryBuffer>>
readImpl(StringRef FileName, off_t &Size, time_t &ModTime,
         PCMVersion *Version = nullptr);
} // namespace clang

#endif
