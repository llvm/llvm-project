//===- unittests/Serialization/ModuleCacheTest.cpp - CI tests -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Serialization/ModuleCache.h"
#include "clang/Basic/AllDiagnostics.h"
#include "clang/Basic/FileManager.h"
#include "clang/Driver/CreateInvocationFromArgs.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Frontend/Utils.h"
#include "clang/Lex/HeaderSearch.h"
#include "clang/Serialization/InMemoryModuleCache.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/AdvisoryLock.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include "gtest/gtest.h"

#include <functional>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#endif

using namespace llvm;
using namespace clang;

namespace {

class ModuleCacheTest : public ::testing::Test {
  void SetUp() override {
    ASSERT_FALSE(sys::fs::createUniqueDirectory("modulecache-test", TestDir));

    ModuleCachePath = SmallString<256>(TestDir);
    sys::path::append(ModuleCachePath, ModuleCacheDir);
    ASSERT_FALSE(sys::fs::create_directories(ModuleCachePath));
  }

  void TearDown() override { sys::fs::remove_directories(TestDir); }

public:
  SmallString<256> TestDir;
  SmallString<256> ModuleCachePath;
  static constexpr StringRef ModuleCacheDir = "mcp";

  void addFile(StringRef Path, StringRef Contents) {
    ASSERT_FALSE(sys::path::is_absolute(Path));

    SmallString<256> AbsPath(TestDir);
    sys::path::append(AbsPath, Path);

    std::error_code EC;
    ASSERT_FALSE(
        sys::fs::create_directories(llvm::sys::path::parent_path(AbsPath)));
    llvm::raw_fd_ostream OS(AbsPath, EC);
    ASSERT_FALSE(EC);
    OS << Contents;
  }

  // Checks that no temporary files were left behind in the module cache.
  void expectNoTemporaryFiles() {
    std::error_code EC;
    for (sys::fs::recursive_directory_iterator I(ModuleCachePath, EC), E;
         I != E && !EC; I.increment(EC))
      EXPECT_NE(sys::path::extension(I->path()), ".tmp") << I->path();
    EXPECT_FALSE(EC);
  }

  void addDuplicateFrameworks() {
    addFile("test.m", R"cpp(
        @import Top;
    )cpp");

    addFile("frameworks/Top.framework/Headers/top.h", R"cpp(
        @import M;
    )cpp");
    addFile("frameworks/Top.framework/Modules/module.modulemap", R"cpp(
        framework module Top [system] {
          header "top.h"
          export *
        }
    )cpp");

    addFile("frameworks/M.framework/Headers/m.h", R"cpp(
        void foo();
    )cpp");
    addFile("frameworks/M.framework/Modules/module.modulemap", R"cpp(
        framework module M [system] {
          header "m.h"
          export *
        }
    )cpp");

    addFile("frameworks2/M.framework/Headers/m.h", R"cpp(
        void foo();
    )cpp");
    addFile("frameworks2/M.framework/Modules/module.modulemap", R"cpp(
        framework module M [system] {
          header "m.h"
          export *
        }
    )cpp");
  }

  std::unique_ptr<CompilerInvocation>
  createInvocationAndEnableFree(ArrayRef<const char *> Args,
                                CreateInvocationOptions Opts) {
    std::unique_ptr<CompilerInvocation> Invocation =
        createInvocation(Args, Opts);
    if (Invocation)
      Invocation->getFrontendOpts().DisableFree = false;

    return Invocation;
  }
};

TEST_F(ModuleCacheTest, CachedModuleNewPath) {
  addDuplicateFrameworks();

  SmallString<256> MCPArg("-fmodules-cache-path=");
  MCPArg.append(ModuleCachePath);
  CreateInvocationOptions CIOpts;
  CIOpts.VFS = llvm::vfs::createPhysicalFileSystem();
  DiagnosticOptions DiagOpts;
  IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
      CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
  CIOpts.Diags = Diags;

  // First run should pass with no errors
  const char *Args[] = {"clang",        "-fmodules",          "-Fframeworks",
                        MCPArg.c_str(), "-working-directory", TestDir.c_str(),
                        "test.m"};
  std::shared_ptr<CompilerInvocation> Invocation =
      createInvocationAndEnableFree(Args, CIOpts);
  ASSERT_TRUE(Invocation);
  CompilerInstance Instance(std::move(Invocation));
  Instance.setVirtualFileSystem(CIOpts.VFS);
  Instance.setDiagnostics(Diags);
  SyntaxOnlyAction Action;
  ASSERT_TRUE(Instance.ExecuteAction(Action));
  ASSERT_FALSE(Diags->hasErrorOccurred());

  // Now add `frameworks2` to the search path. `Top.pcm` will have a reference
  // to the `M` from `frameworks`, but a search will find the `M` from
  // `frameworks2` - causing a mismatch and it to be considered out of date.
  //
  // Normally this would be fine - `M` and the modules it depends on would be
  // rebuilt. However, since we have a shared module cache and thus an already
  // finalized `Top`, recompiling `Top` will cause the existing module to be
  // removed from the cache, causing possible crashed if it is ever used.
  //
  // Make sure that an error occurs instead.
  const char *Args2[] = {"clang",         "-fmodules",    "-Fframeworks2",
                         "-Fframeworks",  MCPArg.c_str(), "-working-directory",
                         TestDir.c_str(), "test.m"};
  std::shared_ptr<CompilerInvocation> Invocation2 =
      createInvocationAndEnableFree(Args2, CIOpts);
  ASSERT_TRUE(Invocation2);
  CompilerInstance Instance2(std::move(Invocation2),
                             Instance.getPCHContainerOperations(),
                             Instance.getModuleCachePtr());
  Instance2.setVirtualFileSystem(CIOpts.VFS);
  Instance2.setDiagnostics(Diags);
  SyntaxOnlyAction Action2;
  ASSERT_FALSE(Instance2.ExecuteAction(Action2));
  ASSERT_TRUE(Diags->hasErrorOccurred());
}

TEST_F(ModuleCacheTest, CachedModuleNewPathAllowErrors) {
  addDuplicateFrameworks();

  SmallString<256> MCPArg("-fmodules-cache-path=");
  MCPArg.append(ModuleCachePath);
  CreateInvocationOptions CIOpts;
  CIOpts.VFS = llvm::vfs::createPhysicalFileSystem();
  DiagnosticOptions DiagOpts;
  IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
      CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
  CIOpts.Diags = Diags;

  // First run should pass with no errors
  const char *Args[] = {"clang",        "-fmodules",          "-Fframeworks",
                        MCPArg.c_str(), "-working-directory", TestDir.c_str(),
                        "test.m"};
  std::shared_ptr<CompilerInvocation> Invocation =
      createInvocationAndEnableFree(Args, CIOpts);
  ASSERT_TRUE(Invocation);
  CompilerInstance Instance(std::move(Invocation));
  Instance.setVirtualFileSystem(CIOpts.VFS);
  Instance.setDiagnostics(Diags);
  SyntaxOnlyAction Action;
  ASSERT_TRUE(Instance.ExecuteAction(Action));
  ASSERT_FALSE(Diags->hasErrorOccurred());

  // Same as `CachedModuleNewPath` but while allowing errors. This is a hard
  // failure where the module wasn't created, so it should still fail.
  const char *Args2[] = {
      "clang",         "-fmodules",    "-Fframeworks2",
      "-Fframeworks",  MCPArg.c_str(), "-working-directory",
      TestDir.c_str(), "-Xclang",      "-fallow-pcm-with-compiler-errors",
      "test.m"};
  std::shared_ptr<CompilerInvocation> Invocation2 =
      createInvocationAndEnableFree(Args2, CIOpts);
  ASSERT_TRUE(Invocation2);
  CompilerInstance Instance2(std::move(Invocation2),
                             Instance.getPCHContainerOperations(),
                             Instance.getModuleCachePtr());
  Instance2.setVirtualFileSystem(CIOpts.VFS);
  Instance2.setDiagnostics(Diags);
  SyntaxOnlyAction Action2;
  ASSERT_FALSE(Instance2.ExecuteAction(Action2));
  ASSERT_TRUE(Diags->hasErrorOccurred());
}

struct CapturedDiag {
  unsigned ID;
  std::string Message;
};

class CapturedDiagConsumer : public DiagnosticConsumer {
  std::vector<CapturedDiag> &Diags;

public:
  CapturedDiagConsumer(std::vector<CapturedDiag> &D) : Diags(D) {}
  void HandleDiagnostic(DiagnosticsEngine::Level Level,
                        const Diagnostic &Info) override {
    DiagnosticConsumer::HandleDiagnostic(Level, Info);
    SmallString<128> Msg;
    Info.FormatDiagnostic(Msg);
    Diags.push_back({Info.getID(), std::string(Msg)});
  }
};

TEST_F(ModuleCacheTest, RebuildFinalizedModuleAfterInputChange) {
  addFile("test.m", R"cpp(
          @import M;
      )cpp");
  addFile("frameworks/M.framework/Headers/m.h", R"cpp(
          void foo(void);
      )cpp");
  addFile("frameworks/M.framework/Modules/module.modulemap", R"cpp(
          framework module M [system] {
            header "m.h"
            export *
          }
      )cpp");

  SmallString<256> MCPArg("-fmodules-cache-path=");
  MCPArg.append(ModuleCachePath);
  CreateInvocationOptions CIOpts;
  CIOpts.VFS = llvm::vfs::createPhysicalFileSystem();
  DiagnosticOptions DiagOpts;
  IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
      CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
  CIOpts.Diags = Diags;

  const char *Args[] = {"clang",        "-fmodules",          "-Fframeworks",
                        MCPArg.c_str(), "-working-directory", TestDir.c_str(),
                        "test.m"};

  // Run 1: builds, loads, and finalizes M in the shared in-memory cache.
  std::shared_ptr<CompilerInvocation> Invocation =
      createInvocationAndEnableFree(Args, CIOpts);
  ASSERT_TRUE(Invocation);
  CompilerInstance Instance(std::move(Invocation));
  Instance.setVirtualFileSystem(CIOpts.VFS);
  Instance.setDiagnostics(Diags);
  SyntaxOnlyAction Action;
  ASSERT_TRUE(Instance.ExecuteAction(Action));
  ASSERT_FALSE(Diags->hasErrorOccurred());

  // Grow m.h so its recorded size no longer matches, marking M out of date on
  // the next load. Because M is finalized in the shared cache, it can be
  // neither dropped nor rebuilt.
  addFile("frameworks/M.framework/Headers/m.h", R"cpp(
          void foo(void);
          void bar(void);
          void baz(void);
      )cpp");

  std::vector<CapturedDiag> Captured;
  Diags->setClient(new CapturedDiagConsumer(Captured),
                   /*ShouldOwnClient=*/true);

  // Run 2 shares the module cache (and thus the finalized M).
  std::shared_ptr<CompilerInvocation> Invocation2 =
      createInvocationAndEnableFree(Args, CIOpts);
  ASSERT_TRUE(Invocation2);
  CompilerInstance Instance2(std::move(Invocation2),
                             Instance.getPCHContainerOperations(),
                             Instance.getModuleCachePtr());
  Instance2.setVirtualFileSystem(CIOpts.VFS);
  Instance2.setDiagnostics(Diags);
  SyntaxOnlyAction Action2;
  ASSERT_FALSE(Instance2.ExecuteAction(Action2));
  ASSERT_TRUE(Diags->hasErrorOccurred());

  ASSERT_EQ(Captured.size(), 4u);
  EXPECT_EQ(Captured[0].ID, (unsigned)diag::err_fe_ast_file_modified);
  EXPECT_NE(Captured[0].Message.find("m.h"), std::string::npos);
  EXPECT_EQ(Captured[1].ID, (unsigned)diag::note_fe_ast_file_modified);
  EXPECT_EQ(Captured[2].ID,
            (unsigned)diag::note_fe_ast_file_modified_finalized);
  EXPECT_NE(Captured[2].Message.find("'M'"), std::string::npos);
  EXPECT_EQ(Captured[3].ID,
            (unsigned)diag::note_ast_file_input_files_validation_status);
}

/// A cross-process module cache wrapper that runs a one-shot hook on the first
/// lock acquisition—simulating either lock contention (\p WaitResult !=
/// nullopt, running \p OnFirstLock during waitForUnlockFor and returning
/// *WaitResult) or a pre-lock race (\p WaitResult == nullopt, running
/// \p OnFirstLock right before an uncontended tryLock succeeds).
class InterceptingModuleCache : public ModuleCache {
  class ContendedLock : public AdvisoryLock {
    std::function<void()> Action;
    WaitForUnlockResult Result;

  public:
    ContendedLock(std::function<void()> Action, WaitForUnlockResult Result)
        : Action(std::move(Action)), Result(Result) {}
    Expected<bool> tryLock() override { return false; }
    WaitForUnlockResult waitForUnlockFor(std::chrono::seconds) override {
      Action();
      return Result;
    }
    std::error_code unsafeUnlock() override { return {}; }
  };

  std::shared_ptr<ModuleCache> Underlying;
  std::function<void()> OnFirstLock;
  std::optional<WaitForUnlockResult> WaitResult;

public:
  unsigned NumWrites = 0;
  unsigned NumReads = 0;

  InterceptingModuleCache(
      std::shared_ptr<ModuleCache> Cache, std::function<void()> OnFirstLock,
      std::optional<WaitForUnlockResult> WaitResult = std::nullopt)
      : ModuleCache(Cache->getLogger()), Underlying(std::move(Cache)),
        OnFirstLock(std::move(OnFirstLock)), WaitResult(WaitResult) {}

  std::unique_ptr<AdvisoryLock> getLock(StringRef Path) override {
    if (OnFirstLock) {
      auto Action = std::exchange(OnFirstLock, nullptr);
      if (WaitResult)
        return std::make_unique<ContendedLock>(std::move(Action), *WaitResult);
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
  ErrorOr<std::unique_ptr<MemoryBuffer>>
  write(StringRef Path, std::unique_ptr<MemoryBuffer> Buffer, off_t &Size,
        time_t &ModTime) override {
    ++NumWrites;
    return Underlying->write(Path, std::move(Buffer), Size, ModTime);
  }
  Expected<std::unique_ptr<MemoryBuffer>> read(StringRef Path, off_t &Size,
                                               time_t &ModTime,
                                               PCMVersion &Version) override {
    ++NumReads;
    return Underlying->read(Path, Size, ModTime, Version);
  }
  bool hasNewerPCM(StringRef Path,
                   const PCMVersion *PreviousVersion) const override {
    return Underlying->hasNewerPCM(Path, PreviousVersion);
  }
};

// Test contended lock waiters: reusing rebuilt PCMs, skipping re-reads of
// unchanged PCMs when the lock owner fails, handling error PCMs without
// poisoning DiagnosticsEngine, OwnerDied recovery, and validate-once sessions.
TEST_F(ModuleCacheTest, WaitForRebuildOfOutOfDateModules) {
  addFile("test.m", "@import Top;");
  addFile("module.modulemap", R"cpp(
      module Top { header "top.h" }
      module Leaf { header "leaf.h" }
  )cpp");
  addFile("top.h", "@import Leaf;");
  addFile("leaf.h", "int fixed_header;");

  SmallString<256> MCPArg("-fmodules-cache-path=");
  MCPArg.append(ModuleCachePath);

  auto Compile = [&](std::shared_ptr<ModuleCache> Cache,
                     bool AllowErrors = false,
                     std::vector<CapturedDiag> *Captured = nullptr,
                     ArrayRef<const char *> ExtraArgs = {}) -> bool {
    CreateInvocationOptions CIOpts;
    CIOpts.VFS = llvm::vfs::createPhysicalFileSystem();
    DiagnosticOptions DiagOpts;
    IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
        CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
    if (Captured)
      Diags->setClient(new CapturedDiagConsumer(*Captured),
                       /*ShouldOwnClient=*/true);
    CIOpts.Diags = Diags;

    SmallVector<const char *, 12> Args = {
        "clang",        "-fmodules",          "-I.",
        MCPArg.c_str(), "-working-directory", TestDir.c_str()};
    Args.append(ExtraArgs.begin(), ExtraArgs.end());
    Args.push_back("test.m");
    std::shared_ptr<CompilerInvocation> Invocation =
        createInvocationAndEnableFree(Args, CIOpts);
    EXPECT_TRUE(Invocation);
    if (!Invocation)
      return false;
    Invocation->getFrontendOpts().AllowPCMWithCompilerErrors = AllowErrors;
    CompilerInstance Instance(std::move(Invocation),
                              std::make_shared<PCHContainerOperations>(),
                              std::move(Cache));
    Instance.setVirtualFileSystem(CIOpts.VFS);
    Instance.setDiagnostics(Diags);
    SyntaxOnlyAction Action;
    EXPECT_TRUE(Instance.ExecuteAction(Action) || Captured);
    return !Diags->hasErrorOccurred();
  };

  // Cold miss with AllowPCMWithCompilerErrors=true: another builder publishes
  // broken PCMs for a different header snapshot, then leaf.h is restored to its
  // original contents (matching the size already cached by module-map parsing)
  // before our under-lock retry runs. The error PCM must be rejected as out of
  // date before ReadControlBlock() sets permanent error flags on Diags.
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(), [&] {
          addFile("leaf.h", "int broken = ;");
          std::vector<CapturedDiag> Ignored;
          EXPECT_FALSE(Compile(createCrossProcessModuleCache(),
                               /*AllowErrors=*/true, &Ignored));
          addFile("leaf.h", "int fixed_header;");
        });
    EXPECT_TRUE(Compile(Cache, /*AllowErrors=*/true));
    EXPECT_EQ(Cache->NumWrites, 2u);
  }

  // Both modules are out of date, and the lock owner rebuilds them.
  addFile("leaf.h", "int fixed_header; void f(void);");
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(),
        [&] { EXPECT_TRUE(Compile(createCrossProcessModuleCache())); },
        WaitForUnlockResult::Success);
    EXPECT_TRUE(Compile(Cache));
    EXPECT_EQ(Cache->NumWrites, 0u);
  }

  // Validate-once-per-build-session: waiter reuses rebuilt PCMs cleanly.
  addFile("leaf.h", "int fixed_header; void f(void); void v(void);");
  {
    const char *SessionArgs[] = {"-fmodules-validate-once-per-build-session",
                                 "-fbuild-session-timestamp=1"};
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(),
        [&] {
          EXPECT_TRUE(Compile(createCrossProcessModuleCache(), false, nullptr,
                              SessionArgs));
        },
        WaitForUnlockResult::Success);
    EXPECT_TRUE(Compile(Cache, false, nullptr, SessionArgs));
    EXPECT_EQ(Cache->NumWrites, 0u);
  }

  // OwnerDied after rebuilding: retry acquires the lock and reuses the rebuilt
  // PCMs via double-checked locking.
  addFile("leaf.h", "int fixed_header; void f(void); void v(void); void d();");
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(),
        [&] { EXPECT_TRUE(Compile(createCrossProcessModuleCache())); },
        WaitForUnlockResult::OwnerDied);
    EXPECT_TRUE(Compile(Cache));
    EXPECT_EQ(Cache->NumWrites, 0u);
  }

  // The lock owner fails without writing new PCMs: we should not re-read the
  // unchanged stale PCMs before rebuilding them ourselves.
  addFile("leaf.h",
          "int fixed_header; void f(void); void v(void); void d(); void g();");
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(), [] {}, WaitForUnlockResult::Success);
    EXPECT_TRUE(Compile(Cache));
    EXPECT_EQ(Cache->NumWrites, 2u);
    EXPECT_EQ(Cache->NumReads, 2u);
  }

  // The lock owner writes new PCMs with compiler errors while we disallow error
  // PCMs: we must treat them as out of date and re-attempt compilation (failing
  // with err_module_not_built, not err_ast_file_with_compiler_errors).
  addFile("leaf.h", "int broken_again = ;");
  {
    std::vector<CapturedDiag> Captured;
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(),
        [&] {
          std::vector<CapturedDiag> Ignored;
          EXPECT_FALSE(Compile(createCrossProcessModuleCache(),
                               /*AllowErrors=*/true, &Ignored));
        },
        WaitForUnlockResult::Success);
    EXPECT_FALSE(Compile(Cache, /*AllowErrors=*/false, &Captured));
    EXPECT_EQ(Cache->NumWrites, 0u);
    bool SawNotBuilt = false;
    bool SawFileWithErrors = false;
    for (const CapturedDiag &D : Captured) {
      if (D.ID == (unsigned)diag::err_module_not_built)
        SawNotBuilt = true;
      if (D.ID == (unsigned)diag::err_ast_file_with_compiler_errors)
        SawFileWithErrors = true;
    }
    EXPECT_TRUE(SawNotBuilt);
    EXPECT_FALSE(SawFileWithErrors);
  }
}

// Test uncontended races: sibling modules sharing a rebuilt leaf,
// single-module TOCTOU on cold and incremental caches, and under-lock retry
// falling back to compileModuleImpl when the newer PCM is still out of date.
TEST_F(ModuleCacheTest, ReuseModulesRebuiltWithoutLockContention) {
  addFile("use_leaf.m", "@import Leaf;");
  addFile("use_top.m", "@import Top;");
  addFile("module.modulemap", R"cpp(
      module Top { header "top.h" }
      module Leaf { header "leaf.h" }
  )cpp");
  addFile("top.h", "@import Leaf;");
  addFile("leaf.h", "");

  SmallString<256> MCPArg("-fmodules-cache-path=");
  MCPArg.append(ModuleCachePath);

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
        createInvocationAndEnableFree(Args, CIOpts);
    ASSERT_TRUE(Invocation);
    CompilerInstance Instance(std::move(Invocation),
                              std::make_shared<PCHContainerOperations>(),
                              std::move(Cache));
    Instance.setVirtualFileSystem(CIOpts.VFS);
    Instance.setDiagnostics(Diags);
    SyntaxOnlyAction Action;
    EXPECT_TRUE(Instance.ExecuteAction(Action));
    EXPECT_FALSE(Diags->hasErrorOccurred());
  };

  // Cold cache TOCTOU: another process builds Top+Leaf before we acquire the
  // uncontended lock on Top.
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(),
        [&] { Compile("use_top.m", createCrossProcessModuleCache()); });
    Compile("use_top.m", Cache);
    EXPECT_EQ(Cache->NumWrites, 0u);
  }

  // Sibling-module fan-out: Leaf becomes stale, we drop Top+Leaf and acquire
  // Top's lock uncontended, while another process already rebuilt Leaf. We
  // must rebuild only Top and reuse Leaf.
  addFile("leaf.h", "void f(void);");
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(),
        [&] { Compile("use_leaf.m", createCrossProcessModuleCache()); });
    Compile("use_top.m", Cache);
    EXPECT_EQ(Cache->NumWrites, 1u);
  }

  // Incremental single-module TOCTOU: another process rebuilds Top+Leaf after
  // our initial ReadAST dropped them, before we acquire Top's lock uncontended.
  addFile("leaf.h", "void f(void); void g(void);");
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(),
        [&] { Compile("use_top.m", createCrossProcessModuleCache()); });
    Compile("use_top.m", Cache);
    EXPECT_EQ(Cache->NumWrites, 0u);
  }

  // Under-lock retry where a newer Top.pcm on disk is itself out of date (e.g.
  // replaced with a copy of the stale PCM giving a fresh inode, while Leaf was
  // already rebuilt with a new signature): Top's under-lock retry must drop
  // Top back to ToBuild (without poisoning Leaf on signature mismatch) and fall
  // through cleanly to compileModuleImpl without tripping addBuiltPCM asserts.
  std::string StaleTopPath;
  std::string StaleTopBytes;
  {
    std::error_code EC;
    for (sys::fs::recursive_directory_iterator It(ModuleCachePath, EC), End;
         It != End && !EC; It.increment(EC)) {
      if (sys::path::filename(It->path()).starts_with("Top-") &&
          sys::path::extension(It->path()) == ".pcm") {
        StaleTopPath = It->path();
        auto Buf = MemoryBuffer::getFile(StaleTopPath);
        ASSERT_TRUE(static_cast<bool>(Buf));
        StaleTopBytes = (*Buf)->getBuffer().str();
        break;
      }
    }
    ASSERT_FALSE(StaleTopPath.empty());
  }
  addFile("leaf.h", "void f(void); void g(void); void h(void);");
  {
    auto Cache = std::make_shared<InterceptingModuleCache>(
        createCrossProcessModuleCache(), [&] {
          // Rebuild Leaf to a fresh revision/signature, and replace Top.pcm
          // with a fresh file (new inode) holding the stale Top contents.
          Compile("use_leaf.m", createCrossProcessModuleCache());
          off_t Size = 0;
          time_t ModTime = 0;
          ASSERT_FALSE(writeImpl(StaleTopPath,
                                 MemoryBufferRef(StaleTopBytes, StaleTopPath),
                                 Size, ModTime, /*ReadBack=*/false)
                           .getError());
        });
    Compile("use_top.m", Cache);
    EXPECT_EQ(Cache->NumWrites, 1u);
  }
}

// Test that even for a small file not mmapped, the access time is still updated
// upon read. Accurate atime is necessary for clang's pruning logic.
#ifndef _WIN32
TEST_F(ModuleCacheTest, ReadRefreshesAccessTime) {
  SmallString<256> RelPath(ModuleCacheDir);
  sys::path::append(RelPath, "Small.pcm");
  addFile(RelPath, "not really a module file");
  SmallString<256> Path(TestDir);
  sys::path::append(Path, RelPath);

  using namespace std::chrono;
  sys::TimePoint<> Now = time_point_cast<seconds>(system_clock::now());
  sys::TimePoint<> OldModTime = Now - hours(24 * 10);
  sys::TimePoint<> OldAccessTime = Now - hours(2);
  ASSERT_FALSE(sys::fs::setLastAccessAndModificationTime(Path, OldAccessTime,
                                                         OldModTime));

  off_t Size;
  time_t ModTime;
  Expected<std::unique_ptr<MemoryBuffer>> Buf = readImpl(Path, Size, ModTime);
  ASSERT_TRUE(static_cast<bool>(Buf));
  EXPECT_EQ(Size, 24);
  EXPECT_EQ(ModTime, sys::toTimeT(OldModTime));

  sys::fs::file_status Status;
  ASSERT_FALSE(sys::fs::status(Path, Status));
  EXPECT_GE(Status.getLastAccessedTime(), Now);
  EXPECT_EQ(Status.getLastModificationTime(), OldModTime);
}
#endif

// Test that the reported size covers the entire written contents, even if the
// stream hasn't flushed them to the file on its own.
TEST_F(ModuleCacheTest, WriteReportsFullSize) {
  SmallString<256> Path(ModuleCachePath);
  sys::path::append(Path, "M.pcm");

  StringRef Contents = "contents\n";
  off_t Size;
  time_t ModTime;
  ASSERT_EQ(writeImpl(Path, MemoryBufferRef(Contents, Path), Size, ModTime,
                      /*ReadBack=*/false)
                .getError(),
            std::error_code{});
  EXPECT_EQ(Size, off_t(Contents.size()));
}

// Test that the buffer returned from write() is memory-mapped to the written
// file (for files large enough to be mmapped).
TEST_F(ModuleCacheTest, WriteReturnsMappedBuffer) {
  SmallString<256> Path(ModuleCachePath);
  sys::path::append(Path, "M.pcm");

  std::string Contents(1024 * 1024, 'x');
  auto Given = MemoryBuffer::getMemBuffer(Contents, Path);
  ASSERT_NE(Given->getBufferKind(), MemoryBuffer::MemoryBuffer_MMap);

  off_t Size;
  time_t ModTime;
  std::shared_ptr<ModuleCache> ModCache = createCrossProcessModuleCache();
  auto WrittenOrErr = ModCache->write(Path, std::move(Given), Size, ModTime);
  ASSERT_EQ(WrittenOrErr.getError(), std::error_code{});
  auto Written = std::move(*WrittenOrErr);
  ASSERT_TRUE(Written);
  // Written buffer refers to the mmaped file contents.
  EXPECT_EQ(Written->getBufferKind(), MemoryBuffer::MemoryBuffer_MMap);
  EXPECT_EQ(Written->getBuffer(), Contents);
}

#ifndef _WIN32
static std::error_code writeError(StringRef Path, StringRef Contents,
                                  bool ReadBack = true) {
  off_t Size;
  time_t ModTime;
  return writeImpl(Path, MemoryBufferRef(Contents, Path), Size, ModTime,
                   ReadBack)
      .getError();
}

// Test that failing to create the temporary file for a reason other than a
// missing parent directory is reported.
TEST_F(ModuleCacheTest, WriteErrorCreateTempFile) {
  // The parent "directory" is a regular file.
  SmallString<256> RelPath(ModuleCacheDir);
  sys::path::append(RelPath, "file");
  addFile(RelPath, "");
  SmallString<256> Path(TestDir);
  sys::path::append(Path, RelPath, "M.pcm");

  EXPECT_EQ(writeError(Path, "contents"), std::errc::not_a_directory);
}

// Test that failing to create the missing parent directory is reported.
TEST_F(ModuleCacheTest, WriteErrorCreateDirectories) {
  // Creating the temporary file in "dangling/sub" fails because "sub" doesn't
  // exist. Creating "dangling/sub" then fails, because "dangling" is a dangling
  // symlink and it's not possible to create a directory inside of it.
  SmallString<256> Dangling(ModuleCachePath);
  sys::path::append(Dangling, "dangling");
  ASSERT_FALSE(sys::fs::create_link("does-not-exist", Dangling));
  SmallString<256> Path(Dangling);
  sys::path::append(Path, "sub", "M.pcm");

  EXPECT_EQ(writeError(Path, "contents"), std::errc::no_such_file_or_directory);
}

// Test that failing to create the temporary file after creating the missing
// parent directory is reported.
TEST_F(ModuleCacheTest, WriteErrorCreateTempFileAfterCreateDirectories) {
  // Creating the temporary file in "dangling" fails because it's a dangling
  // symlink. Creating the directory "dangling" then succeeds, because it
  // already exists (as a symlink), but creating the temporary file again fails.
  SmallString<256> Dangling(ModuleCachePath);
  sys::path::append(Dangling, "dangling");
  ASSERT_FALSE(sys::fs::create_link("does-not-exist", Dangling));
  SmallString<256> Path(Dangling);
  sys::path::append(Path, "M.pcm");

  EXPECT_EQ(writeError(Path, "contents"), std::errc::no_such_file_or_directory);
}

// Test that failing to write the contents is reported instead of crashing in
// the destructor of the stream, and that the temporary file is removed.
TEST_F(ModuleCacheTest, WriteErrorWrite) {
  SmallString<256> Path(ModuleCachePath);
  sys::path::append(Path, "M.pcm");

  // Limit the file size, making writes past the limit fail with EFBIG instead
  // of delivering SIGXFSZ.
  struct rlimit OldLimit;
  ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &OldLimit), 0);
  struct rlimit NewLimit = OldLimit;
  NewLimit.rlim_cur = 1024;
  auto *OldHandler = std::signal(SIGXFSZ, SIG_IGN);
  ASSERT_NE(OldHandler, SIG_ERR);
  ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &NewLimit), 0);
  llvm::scope_exit Restore([&] {
    setrlimit(RLIMIT_FSIZE, &OldLimit);
    std::signal(SIGXFSZ, OldHandler);
  });

  std::string Contents(1024 * 1024, 'x');
  EXPECT_EQ(writeError(Path, Contents, /*ReadBack=*/true),
            std::errc::file_too_large);
  EXPECT_EQ(writeError(Path, Contents, /*ReadBack=*/false),
            std::errc::file_too_large);
  EXPECT_FALSE(sys::fs::exists(Path));
  expectNoTemporaryFiles();
}

// Test that failing to rename the temporary file to the final path is
// reported, and that the temporary file is removed.
TEST_F(ModuleCacheTest, WriteErrorRename) {
  // The final path is a non-empty directory.
  SmallString<256> RelPath(ModuleCacheDir);
  sys::path::append(RelPath, "M.pcm", "file");
  addFile(RelPath, "");
  SmallString<256> Path(ModuleCachePath);
  sys::path::append(Path, "M.pcm");

  EXPECT_EQ(writeError(Path, "contents"), std::errc::is_a_directory);
  expectNoTemporaryFiles();
}
#endif

} // anonymous namespace
