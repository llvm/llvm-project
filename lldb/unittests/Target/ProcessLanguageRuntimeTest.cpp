//===-- ProcessLanguageRuntimeTest.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/LanguageRuntime.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb;

namespace {
/// How many times a language runtime plugin was asked for an Objective-C
/// runtime. The test plugin never provides one.
int g_objc_searches = 0;

LanguageRuntime *CreateNoLanguageRuntime(Process *process,
                                         LanguageType language) {
  if (language == eLanguageTypeObjC)
    ++g_objc_searches;
  return nullptr;
}

/// A process whose stop ID the test can advance.
class TestProcess : public Process {
public:
  TestProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {}

  static ProcessSP CreateInstance(TargetSP target_sp, ListenerSP listener_sp,
                                  const FileSpec *crash_file,
                                  bool can_connect) {
    return std::make_shared<TestProcess>(target_sp, listener_sp);
  }

  bool CanDebug(TargetSP target, bool plugin_specified_by_name) override {
    return true;
  }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                      size_t size, Status &error) override {
    return 0;
  }
  bool DoUpdateThreadList(ThreadList &old_thread_list,
                          ThreadList &new_thread_list) override {
    return false;
  }
  llvm::StringRef GetPluginName() override { return "test-process"; }

  void BumpStopID() { m_mod_id.BumpStopID(); }
};

class ProcessLanguageRuntimeTest : public ::testing::Test {
public:
  void SetUp() override {
    FileSystem::Initialize();
    HostInfo::Initialize();
    std::call_once(TestUtilities::g_debugger_initialize_flag,
                   []() { Debugger::Initialize(nullptr); });
    platform_linux::PlatformLinux::Initialize();
    PluginManager::RegisterPlugin("test-process", "",
                                  TestProcess::CreateInstance);
    PluginManager::RegisterPlugin("test-no-language-runtime", "",
                                  CreateNoLanguageRuntime);
    g_objc_searches = 0;

    ArchSpec arch("x86_64-pc-linux");
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &arch));
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
    PlatformSP platform_sp;
    m_debugger_sp->GetTargetList().CreateTarget(
        *m_debugger_sp, "", arch, eLoadDependentsNo, platform_sp, m_target_sp);
    ASSERT_TRUE(m_target_sp);
    m_process_sp = std::static_pointer_cast<TestProcess>(
        m_target_sp->CreateProcess(/*listener*/ nullptr, "test-process",
                                   /*crash_file*/ nullptr,
                                   /*can_connect*/ false));
    ASSERT_TRUE(m_process_sp);
  }

  void TearDown() override {
    m_process_sp.reset();
    m_target_sp.reset();
    if (m_debugger_sp)
      Debugger::Destroy(m_debugger_sp);
    PluginManager::UnregisterPlugin(CreateNoLanguageRuntime);
    PluginManager::UnregisterPlugin(TestProcess::CreateInstance);
    platform_linux::PlatformLinux::Terminate();
    HostInfo::Terminate();
    FileSystem::Terminate();
  }

protected:
  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
  std::shared_ptr<TestProcess> m_process_sp;
};
} // namespace

TEST_F(ProcessLanguageRuntimeTest, MissingRuntimeIsCachedUntilModulesLoad) {
  // A runtime that isn't there is searched for once, not on every call.
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(g_objc_searches, 1);

  // Loaded modules can bring the runtime, so the next call searches again.
  ModuleList modules;
  m_target_sp->ModulesDidLoad(modules);
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(g_objc_searches, 2);
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(g_objc_searches, 2);
}

TEST_F(ProcessLanguageRuntimeTest,
       MissingRuntimeIsSearchedAgainAfterSectionLoad) {
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(g_objc_searches, 1);

  // A later stop with no sections loaded keeps the cached answer.
  m_process_sp->BumpStopID();
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(g_objc_searches, 1);

  // Loading a section at that stop makes the next call search again.
  ModuleSP module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec("/test/libtest.so")));
  SectionSP section_sp = std::make_shared<Section>(
      module_sp, /*obj_file*/ nullptr, /*sect_id*/ 1, ".text", eSectionTypeCode,
      /*file_vm_addr*/ 0x1000, /*vm_size*/ 0x100, /*file_offset*/ 0,
      /*file_size*/ 0x100, /*log2align*/ 0, /*flags*/ 0);
  ASSERT_TRUE(m_target_sp->SetSectionLoadAddress(section_sp, 0x401000));
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(g_objc_searches, 2);
  EXPECT_EQ(m_process_sp->GetLanguageRuntime(eLanguageTypeObjC), nullptr);
  EXPECT_EQ(g_objc_searches, 2);
}
