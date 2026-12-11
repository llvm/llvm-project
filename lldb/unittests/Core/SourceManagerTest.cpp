//===-- SourceManagerTest.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/SourceManager.h"
#include "Plugins/Platform/MacOSX/PlatformMacOSX.h"
#include "Plugins/Platform/MacOSX/PlatformRemoteMacOSX.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/SupportFile.h"
#include "gtest/gtest.h"

#include "TestingSupport/MockTildeExpressionResolver.h"

using namespace lldb;
using namespace lldb_private;

class SourceFileCache : public ::testing::Test {
public:
  void SetUp() override {
    FileSystem::Initialize(std::unique_ptr<TildeExpressionResolver>(
        new MockTildeExpressionResolver("Jonas", "/jonas")));
  }
  void TearDown() override { FileSystem::Terminate(); }
};

TEST_F(SourceFileCache, FindSourceFileFound) {
  SourceManager::SourceFileCache cache;

  // Insert: foo
  FileSpec foo_file_spec("foo");
  auto foo_file_sp = std::make_shared<SourceManager::File>(
      std::make_shared<SupportFile>(foo_file_spec), lldb::DebuggerSP());
  cache.AddSourceFile(foo_file_spec, foo_file_sp);

  // Query: foo, expect found.
  FileSpec another_foo_file_spec("foo");
  ASSERT_EQ(cache.FindSourceFile(another_foo_file_spec), foo_file_sp);
}

TEST_F(SourceFileCache, FindSourceFileNotFound) {
  SourceManager::SourceFileCache cache;

  // Insert: foo
  FileSpec foo_file_spec("foo");
  auto foo_file_sp = std::make_shared<SourceManager::File>(
      std::make_shared<SupportFile>(foo_file_spec), lldb::DebuggerSP());
  cache.AddSourceFile(foo_file_spec, foo_file_sp);

  // Query: bar, expect not found.
  FileSpec bar_file_spec("bar");
  ASSERT_EQ(cache.FindSourceFile(bar_file_spec), nullptr);
}

TEST_F(SourceFileCache, FindSourceFileByUnresolvedPath) {
  SourceManager::SourceFileCache cache;

  FileSpec foo_file_spec("~/foo");

  // Mimic the resolution in SourceManager::GetFile.
  FileSpec resolved_foo_file_spec = foo_file_spec;
  FileSystem::Instance().Resolve(resolved_foo_file_spec);

  // Create the file with the resolved file spec.
  auto foo_file_sp = std::make_shared<SourceManager::File>(
      std::make_shared<SupportFile>(resolved_foo_file_spec),
      lldb::DebuggerSP());

  // Cache the result with the unresolved file spec.
  cache.AddSourceFile(foo_file_spec, foo_file_sp);

  // Query the unresolved path.
  EXPECT_EQ(cache.FindSourceFile(FileSpec("~/foo")), foo_file_sp);

  // Query the resolved path.
  EXPECT_EQ(cache.FindSourceFile(FileSpec("/jonas/foo")), foo_file_sp);
}

namespace {
class SourceManagerFileTest : public ::testing::Test {
public:
  void SetUp() override {
    FileSystem::Initialize();
    HostInfo::Initialize();
    PlatformMacOSX::Initialize();
    std::call_once(TestUtilities::g_debugger_initialize_flag,
                   []() { Debugger::Initialize(nullptr); });
    ArchSpec arch("x86_64-apple-macosx-");
    Platform::SetHostPlatform(
        PlatformRemoteMacOSX::CreateInstance(true, &arch));
  }
  void TearDown() override {
    PlatformMacOSX::Terminate();
    HostInfo::Terminate();
    FileSystem::Terminate();
  }
};
} // namespace

TEST_F(SourceManagerFileTest, MissingFileWithModuleListLocked) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  ArchSpec arch("x86_64-apple-macosx-");
  TargetSP target_sp;
  PlatformSP platform_sp;
  debugger_sp->GetTargetList().CreateTarget(
      *debugger_sp, "", arch, eLoadDependentsNo, platform_sp, target_sp);
  ASSERT_TRUE(target_sp);

  {
    // A file that isn't on disk is looked up in the target's modules. That
    // locks the module list mutex, which the caller may already hold.
    std::lock_guard<std::recursive_mutex> guard(
        target_sp->GetImages().GetMutex());
    SourceManager::File file(
        std::make_shared<SupportFile>(FileSpec("/nonexistent/file.c")),
        target_sp);
    EXPECT_EQ(file.GetTimestamp(), llvm::sys::TimePoint<>());
  }

  Debugger::Destroy(debugger_sp);
}
