//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_DEPENDENCYSCANNING_DEPENDENCYSCANNINGSERVICE_H
#define LLVM_CLANG_DEPENDENCYSCANNING_DEPENDENCYSCANNINGSERVICE_H

#include "clang/Basic/AtomicLineLogger.h"
#include "clang/DependencyScanning/DependencyScanningFilesystem.h"
#include "clang/DependencyScanning/InProcessModuleCache.h"
#include "clang/DependencyScanning/ModuleDepsCache.h"
#include "llvm/ADT/BitmaskEnum.h"
#include <atomic>
#include <cassert>

namespace clang {
namespace dependencies {

/// The mode in which the dependency scanner will operate to find the
/// dependencies.
enum class ScanningMode {
  /// This mode is used to compute the dependencies by running the preprocessor
  /// over the source files.
  CanonicalPreprocessing,

  /// This mode is used to compute the dependencies by running the preprocessor
  /// with special kind of lexing after scanning header and source files to get
  /// the minimum necessary preprocessor directives for evaluating includes.
  DependencyDirectivesScan,
};

#define DSS_LAST_BITMASK_ENUM(Id)                                              \
  LLVM_MARK_AS_BITMASK_ENUM(Id), All = llvm::NextPowerOf2(Id) - 1

enum class ScanningOptimizations {
  None = 0,

  /// Remove unused header search paths including header maps.
  HeaderSearch = 1,

  /// Remove warnings from system modules.
  SystemWarnings = (1 << 1),

  /// Remove unused -ivfsoverlay arguments.
  VFS = (1 << 2),

  /// Canonicalize -D and -U options.
  Macros = (1 << 3),

  /// Ignore the compiler's working directory if it is safe.
  IgnoreCWD = (1 << 4),

  DSS_LAST_BITMASK_ENUM(IgnoreCWD),

  // The build system needs to be aware that the current working
  // directory is ignored. Without a good way of notifying the build
  // system, it is less risky to default to off.
  Default = All & (~IgnoreCWD)
};

#undef DSS_LAST_BITMASK_ENUM

bool shouldCacheNegativeStatsDefault();

/// \return true if failed stats for files with this name should be cached,
///         false otherwise.
bool shouldCacheNegativeStatsForPath(StringRef Path);

/// The configuration knobs for the dependency scanning service.
struct DependencyScanningServiceOptions {
  DependencyScanningServiceOptions();

  /// The function invoked to create each worker's VFS. This function and the
  /// VFS itself must be thread-safe whenever using multiple workers
  /// concurrently or whenever \c AsyncScanModules is true.
  std::function<IntrusiveRefCntPtr<llvm::vfs::FileSystem>()>
      MakeVFS; // = [] { return llvm::vfs::createPhysicalFileSystem(); }
  /// Whether to use optimized dependency directive scan or full preprocessing.
  ScanningMode Mode = ScanningMode::DependencyDirectivesScan;
  /// How to optimize resulting explicit module command lines.
  ScanningOptimizations OptimizeArgs = ScanningOptimizations::Default;
  /// Whether the scanner should emit warnings.
  bool EmitWarnings = true;
  /// Whether to make reported file paths absolute.
  bool ReportAbsolutePaths = true;
  /// Whether to report modules visible from modules that are imported directly.
  bool ReportVisibleModules = false;
  /// Whether the resulting command lines should load explicit PCMs eagerly.
  bool EagerLoadModules = false;
  /// Whether to trace VFS accesses during the scan.
  bool TraceVFS = false;
  /// Whether to scan modules asynchronously.
  bool AsyncScanModules = false;
  /// The build session timestamp for validate-once-per-build-session logic.
  std::time_t BuildSessionTimestamp; // = std::chrono::system_clock::now();
  /// Whether to automatically flush the module cache from memory to disk. PCMs
  /// get flushed on a background thread as soon as they're built.
  bool FlushModuleCache = true;
  /// Whether the caching VFS should cache missing filesystem entries.
  bool CacheNegativeStats = shouldCacheNegativeStatsDefault();
  /// Whether scanning modules validate their directory deps against paths
  /// reported via \c DependencyScanningService::addInvalidatedPath instead of
  /// the filesystem.
  bool ValidateAgainstInvalidatedPaths = false;
  /// The path to a log file, which logs timing of actions performed by
  /// the dependency scanner.
  std::string LogPath;
  /// Whether translation units whose compiler invocations only differ in
  /// per-TU paths share what the scanner learns about their modular
  /// dependencies. See \c InvocationModuleDeps for the requirements.
  bool ShareModuleDeps = false;
};

/// The dependency scanning service contains shared configuration and state that
/// is used by the individual dependency scanning workers.
class DependencyScanningService {
public:
  explicit DependencyScanningService(DependencyScanningServiceOptions Opts)
      : Opts(std::move(Opts)), Logger(this->Opts.LogPath),
        ModDepsCache(PeakNumWorkers) {
    ModCacheEntries.ValidateAgainstInvalidatedPaths =
        this->Opts.ValidateAgainstInvalidatedPaths;
    ModCacheEntries.BuildSessionTimestamp = this->Opts.BuildSessionTimestamp;
    if (this->Opts.FlushModuleCache)
      ModCacheEntries.startBackgroundFlushing(Logger);
  }

  ~DependencyScanningService() {
    if (Opts.FlushModuleCache) {
      ModCacheEntries.stopBackgroundFlushing();
      // TODO: Consider allowing clients to skip this to terminate ASAP.
      ModCacheEntries.flushLeftovers(Logger);
    }
  }

  const DependencyScanningServiceOptions &getOpts() const { return Opts; }

  DependencyScanningFilesystemSharedCache &getSharedCache() {
    return SharedCache;
  }

  ModuleCacheEntries &getModuleCacheEntries() { return ModCacheEntries; }

  /// Add a path that changed since the previous scan, so that cached scanning
  /// modules depending on it are rebuilt. Requires
  /// \c ValidateAgainstInvalidatedPaths.
  ///
  /// Only directories are currently checked. \p Path is compared textually
  /// against \c ModuleDeps::DirectoryDeps, so it must be spelled the same way:
  /// absolute, with dots removed, and without resolving symlinks. It is never
  /// accessed on disk. Modules built since \c BuildSessionTimestamp are
  /// considered up to date with it.
  void addInvalidatedPath(StringRef Path) {
    assert(Opts.ValidateAgainstInvalidatedPaths &&
           "invalidated paths are only checked when validating against them");
    ModCacheEntries.addInvalidatedPath(Path);
  }

  AtomicLineLogger &getLogger() { return Logger; }

  /// The cache of modular dependencies shared between translation units. Only
  /// used with \c ShareModuleDeps.
  ModuleDepsCache &getModuleDepsCache() { return ModDepsCache; }

  /// Called by each worker when it is created.
  void registerWorker() {
    unsigned NewNumWorkers =
        NumWorkers.fetch_add(1, std::memory_order_relaxed) + 1;
    unsigned Peak = PeakNumWorkers.load(std::memory_order_relaxed);
    while (Peak < NewNumWorkers &&
           !PeakNumWorkers.compare_exchange_weak(Peak, NewNumWorkers,
                                                 std::memory_order_relaxed))
      ;
  }

  /// Called by each worker when it is destroyed.
  void unregisterWorker() {
    [[maybe_unused]] unsigned OldNumWorkers =
        NumWorkers.fetch_sub(1, std::memory_order_relaxed);
    assert(OldNumWorkers > 0 && "Unbalanced worker registration");
  }

private:
  /// The options customizing dependency scanning behavior.
  DependencyScanningServiceOptions Opts;
  /// The global file system cache.
  DependencyScanningFilesystemSharedCache SharedCache;
  /// The global module cache entries.
  ModuleCacheEntries ModCacheEntries;
  /// The logger of dependency scanning actions.
  AtomicLineLogger Logger;
  /// The number of workers that currently exist.
  std::atomic<unsigned> NumWorkers = 0;
  /// The highest value \c NumWorkers ever had.
  std::atomic<unsigned> PeakNumWorkers = 0;
  /// The global cache of modular dependencies. Must be declared after
  /// \c PeakNumWorkers, which it refers to.
  ModuleDepsCache ModDepsCache;
};

} // end namespace dependencies
} // end namespace clang

#endif // LLVM_CLANG_DEPENDENCYSCANNING_DEPENDENCYSCANNINGSERVICE_H
