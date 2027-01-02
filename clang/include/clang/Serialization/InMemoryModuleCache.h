//===- InMemoryModuleCache.h - In-memory cache for modules ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_SERIALIZATION_INMEMORYMODULECACHE_H
#define LLVM_CLANG_SERIALIZATION_INMEMORYMODULECACHE_H

#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FileSystem/UniqueID.h"
#include "llvm/Support/MemoryBuffer.h"
#include <cstdint>
#include <memory>
#include <optional>

namespace clang {
class AtomicLineLogger;

/// Best-effort revision token for a PCM stored in a \c ModuleCache.
///
/// Used by \c InMemoryModuleCache to distinguish a previously rejected PCM from
/// a newer revision written by another process or thread without re-reading
/// unchanged files. Captures more than \c (Size, time_t) because fast rebuilds
/// within the same second can produce equal-sized files. On filesystems with
/// synthetic UniqueIDs or coarse mtimes, an equal-size rewrite can
/// conservatively compare equal and fall back to rebuilding.
struct PCMVersion {
  llvm::sys::fs::UniqueID UID{0, 0};
  uint64_t Size = 0;
  int64_t ModTimeNsec = 0;

  friend bool operator==(const PCMVersion &LHS, const PCMVersion &RHS) {
    return LHS.UID == RHS.UID && LHS.Size == RHS.Size &&
           LHS.ModTimeNsec == RHS.ModTimeNsec;
  }
  friend bool operator!=(const PCMVersion &LHS, const PCMVersion &RHS) {
    return !(LHS == RHS);
  }
};

/// In-memory cache for modules.
///
/// This is a cache for modules for use across a compilation, sharing state
/// between the CompilerInstances in a modules build. It must be shared by each
/// CompilerInstance, ASTReader, ASTWriter, and ModuleManager that are
/// coordinating.
///
/// Critically, it ensures that a single process has a consistent view of each
/// implicitly-built PCM. This is used by \a CompilerInstance when building PCMs
/// to ensure that each \a ModuleManager sees the same files.
class InMemoryModuleCache : public llvm::RefCountedBase<InMemoryModuleCache> {
  struct PCM {
    /// The contents of the PCM as produced by \c ASTWriter.
    std::unique_ptr<llvm::MemoryBuffer> Buffer;

    /// The size of this PCM. This may be different from the size of \c Buffer
    /// when it's wrapped in an object file.
    off_t Size = 0;

    /// The modification time of this PCM.
    time_t ModTime = 0;

    /// The cache revision of this PCM, if read from a \c ModuleCache. Preserved
    /// when dropped to \c ToBuild so callers can detect when a newer revision
    /// appears in the cache.
    std::optional<PCMVersion> Version;

    /// Track whether this PCM is known to be good (either built or
    /// successfully imported by a CompilerInstance/ASTReader using this
    /// cache).
    bool IsFinal = false;
  };

  /// Cache of buffers.
  llvm::StringMap<PCM> PCMs;

  AtomicLineLogger &Logger;

public:
  explicit InMemoryModuleCache(AtomicLineLogger &Logger) : Logger(Logger) {}

  /// There are four states for a PCM.  It monotonically increases toward Final,
  /// except that a dropped \c ToBuild PCM can be replaced with a newer revision
  /// via \c addPCM() (returning to \c Tentative).
  ///
  ///  1. Unknown: the PCM has neither been read from disk nor built.
  ///  2. Tentative: the PCM has been read from disk but not yet imported or
  ///     built.  It might work.
  ///  3. ToBuild: the PCM read from disk did not work but a new one has not
  ///     been built yet.
  ///  4. Final: indicating that the current PCM was either built in this
  ///     process or has been successfully imported.
  enum State { Unknown, Tentative, ToBuild, Final };

  /// Get the state of the PCM.
  State getPCMState(llvm::StringRef Filename) const;

  /// Store the PCM under the Filename.
  ///
  /// \pre state is Unknown or ToBuild.
  /// \post state is Tentative.
  /// \return a reference to the buffer as a convenience.
  llvm::MemoryBuffer &addPCM(llvm::StringRef Filename,
                             std::unique_ptr<llvm::MemoryBuffer> Buffer,
                             off_t Size, time_t ModTime,
                             std::optional<PCMVersion> Version = std::nullopt);

  /// Store a just-built PCM under the Filename.
  ///
  /// \pre state is Unknown or ToBuild.
  /// \pre state is not Tentative.
  /// \return a reference to the buffer as a convenience.
  llvm::MemoryBuffer &addBuiltPCM(llvm::StringRef Filename,
                                  std::unique_ptr<llvm::MemoryBuffer> Buffer,
                                  off_t Size, time_t ModTime);

  /// Try to remove a buffer from the cache.  No effect if state is Final.
  ///
  /// \pre state is Tentative/Final.
  /// \post Tentative => ToBuild or Final => Final.
  /// \return false on success, i.e. if Tentative => ToBuild.
  bool tryToDropPCM(llvm::StringRef Filename);

  /// Return the recorded cache revision of \p Filename, or nullptr if unknown
  /// or no revision was recorded.
  const PCMVersion *getPCMVersion(llvm::StringRef Filename) const;

  /// Mark a PCM as final.
  ///
  /// \pre state is Tentative or Final.
  /// \post state is Final.
  void finalizePCM(llvm::StringRef Filename);

  /// Get a pointer to the PCM if it exists and set \c Size and \c ModTime to
  /// its on-disk size and modification time. Otherwise, return nullptr and
  /// don't change \c Size and \c ModTime.
  llvm::MemoryBuffer *lookupPCM(llvm::StringRef Filename, off_t &Size,
                                time_t &ModTime) const;

  /// Check whether the PCM is final and has been shown to work.
  ///
  /// \return true iff state is Final.
  bool isPCMFinal(llvm::StringRef Filename) const;

  /// Check whether the PCM is waiting to be built.
  ///
  /// \return true iff state is ToBuild.
  bool shouldBuildPCM(llvm::StringRef Filename) const;
};

} // end namespace clang

#endif // LLVM_CLANG_SERIALIZATION_INMEMORYMODULECACHE_H
