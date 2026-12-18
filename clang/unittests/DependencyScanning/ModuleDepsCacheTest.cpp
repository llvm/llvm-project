//===- ModuleDepsCacheTest.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/DependencyScanning/ModuleDepsCache.h"
#include "clang/DependencyScanning/DependencyScanningService.h"
#include "clang/DependencyScanning/DependencyScanningWorker.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/TextDiagnosticBuffer.h"
#include "llvm/Support/VirtualFileSystem.h"

#include "gtest/gtest.h"

#include <atomic>

using namespace clang;
using namespace clang::dependencies;

namespace {
/// How many idle invocations \c ModuleDepsCache keeps around for each worker
/// (see \c ModuleDepsCache::pruneInvocations()).
constexpr unsigned PerWorker = 2;

/// Returns an invocation that is unique to the target with \p Index.
CompilerInvocation makeInvocation(unsigned Index) {
  DiagnosticOptions DiagOpts;
  IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
      CompilerInstance::createDiagnostics(*llvm::vfs::getRealFileSystem(),
                                          DiagOpts, new TextDiagnosticBuffer());
  std::string Define = "-DTARGET=" + std::to_string(Index);
  const char *Args[] = {"-x", "c", Define.c_str()};
  CompilerInvocation CI;
  bool Success = CompilerInvocation::CreateFromArgs(CI, Args, *Diags);
  EXPECT_TRUE(Success);
  return CI;
}

std::shared_ptr<InvocationModuleDeps> getDeps(ModuleDepsCache &Cache,
                                              unsigned Index) {
  return Cache.getOrCreate(makeInvocation(Index), "/cwd");
}
} // namespace

TEST(ModuleDepsCache, SameInvocationSameDeps) {
  std::atomic<unsigned> PeakNumWorkers = 1;
  ModuleDepsCache Cache(PeakNumWorkers);
  auto A = getDeps(Cache, 0);
  EXPECT_EQ(A, getDeps(Cache, 0));
  EXPECT_NE(A, getDeps(Cache, 1));
  EXPECT_NE(A, Cache.getOrCreate(makeInvocation(0), "/other-cwd"));
}

TEST(ModuleDepsCache, PrunesLeastRecentlyUsedIdleInvocations) {
  std::atomic<unsigned> PeakNumWorkers = 1;
  ModuleDepsCache Cache(PeakNumWorkers);

  // Weak pointers don't count as holding the invocation, but tell if it's
  // gone.
  std::vector<std::weak_ptr<InvocationModuleDeps>> Invocations;
  for (unsigned I = 0; I != PerWorker; ++I)
    Invocations.push_back(getDeps(Cache, I));
  EXPECT_EQ(Cache.getNumInvocations(), PerWorker);
  for (const auto &G : Invocations)
    EXPECT_FALSE(G.expired());

  // Using invocation 0 again makes invocation 1 the least recently used one, so
  // that's what gets pruned when a new invocation gets created.
  getDeps(Cache, 0);
  Invocations.push_back(getDeps(Cache, PerWorker));
  EXPECT_EQ(Cache.getNumInvocations(), PerWorker);
  EXPECT_FALSE(Invocations[0].expired());
  EXPECT_TRUE(Invocations[1].expired());
  EXPECT_FALSE(Invocations[PerWorker].expired());

  // Using an existing invocation never prunes.
  for (unsigned I = 0; I != 2 * PerWorker; ++I)
    getDeps(Cache, 0);
  EXPECT_EQ(Cache.getNumInvocations(), PerWorker);
}

TEST(ModuleDepsCache, NeverPrunesHeldInvocations) {
  std::atomic<unsigned> PeakNumWorkers = 1;
  ModuleDepsCache Cache(PeakNumWorkers);

  std::vector<std::shared_ptr<InvocationModuleDeps>> Held;
  for (unsigned I = 0; I != 3 * PerWorker; ++I)
    Held.push_back(getDeps(Cache, I));
  EXPECT_EQ(Cache.getNumInvocations(), 3 * PerWorker);
  for (unsigned I = 0; I != 3 * PerWorker; ++I)
    EXPECT_EQ(Held[I], getDeps(Cache, I));

  // Once released, the excess gets pruned with the next new invocation.
  Held.clear();
  getDeps(Cache, 3 * PerWorker).reset();
  EXPECT_EQ(Cache.getNumInvocations(), PerWorker);
}

TEST(ModuleDepsCache, ScalesWithPeakNumberOfWorkers) {
  std::atomic<unsigned> PeakNumWorkers = 1;
  ModuleDepsCache Cache(PeakNumWorkers);
  PeakNumWorkers = 4;
  for (unsigned I = 0; I != 5 * PerWorker; ++I)
    getDeps(Cache, I).reset();
  EXPECT_EQ(Cache.getNumInvocations(), 4 * PerWorker);
}

TEST(ModuleDepsCache, NoWorkers) {
  std::atomic<unsigned> PeakNumWorkers = 0;
  ModuleDepsCache Cache(PeakNumWorkers);
  for (unsigned I = 0; I != 2 * PerWorker; ++I)
    getDeps(Cache, I).reset();
  EXPECT_EQ(Cache.getNumInvocations(), PerWorker);
}

TEST(ModuleDepsCache, ServiceTracksPeakNumberOfWorkers) {
  DependencyScanningServiceOptions Opts;
  Opts.FlushModuleCache = false;
  DependencyScanningService Service(std::move(Opts));
  ModuleDepsCache &Cache = Service.getModuleDepsCache();

  {
    std::vector<std::unique_ptr<DependencyScanningWorker>> Workers;
    for (unsigned I = 0; I != 4; ++I)
      Workers.push_back(std::make_unique<DependencyScanningWorker>(Service));
  }

  // The workers were destroyed (e.g. between builds) and only one is created
  // again. The cache still keeps as many invocations as the peak allows.
  DependencyScanningWorker Worker(Service);
  for (unsigned I = 0; I != 5 * PerWorker; ++I)
    getDeps(Cache, I).reset();
  EXPECT_EQ(Cache.getNumInvocations(), 4 * PerWorker);
}
