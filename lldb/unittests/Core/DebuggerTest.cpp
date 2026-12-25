//===-- DebuggerTest.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/Debugger.h"
#include "Plugins/Platform/MacOSX/PlatformMacOSX.h"
#include "Plugins/Platform/MacOSX/PlatformRemoteMacOSX.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/IOHandler.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/ExecutionContext.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetGroup.h"
#include "lldb/Target/TargetGroupList.h"
#include "lldb/Utility/Event.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <atomic>
#include <chrono>
#include <future>
#include <mutex>

using namespace lldb;
using namespace lldb_private;

namespace {
class DebuggerTest : public ::testing::Test {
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

TEST_F(DebuggerTest, TestSettings) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();

  EXPECT_TRUE(debugger_sp->SetUseColor(true));
  EXPECT_TRUE(debugger_sp->GetUseColor());

  FormatEntity::Entry format("foo");
  EXPECT_TRUE(debugger_sp->SetStatuslineFormat(format));
  EXPECT_EQ(debugger_sp->GetStatuslineFormat().string, "foo");

  Debugger::Destroy(debugger_sp);
}

TEST_F(DebuggerTest,
       SelectedExecutionContextUsesDummyTargetWhenNoTargetSelected) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();

  // No targets have been added, so no target is selected.
  ASSERT_EQ(debugger_sp->GetTargetList().GetSelectedTarget().get(), nullptr);

  Target &dummy_target = debugger_sp->GetDummyTarget();

  {
    ExecutionContextRef exe_ctx_ref =
        debugger_sp->GetSelectedExecutionContextRef(
            /*adopt_dummy_target=*/true);
    EXPECT_EQ(exe_ctx_ref.GetTargetSP().get(), &dummy_target);

    ExecutionContext exe_ctx =
        debugger_sp->GetSelectedExecutionContext(/*adopt_dummy_target=*/true);
    EXPECT_EQ(exe_ctx.GetTargetPtr(), &dummy_target);
  }

  {
    ExecutionContextRef exe_ctx_ref =
        debugger_sp->GetSelectedExecutionContextRef(
            /*adopt_dummy_target=*/false);
    EXPECT_EQ(exe_ctx_ref.GetTargetSP().get(), nullptr);

    ExecutionContext exe_ctx =
        debugger_sp->GetSelectedExecutionContext(/*adopt_dummy_target=*/false);
    EXPECT_EQ(exe_ctx.GetTargetPtr(), nullptr);
  }

  Debugger::Destroy(debugger_sp);
}

TEST_F(DebuggerTest, DebuggerIterable) {
  DebuggerSP debugger_a = Debugger::CreateInstance();
  DebuggerSP debugger_b = Debugger::CreateInstance();

  Debugger::DebuggerList debuggers;
  for (const DebuggerSP &debugger_sp : Debugger::Debuggers())
    debuggers.push_back(debugger_sp);

  EXPECT_TRUE(llvm::is_contained(debuggers, debugger_a));
  EXPECT_TRUE(llvm::is_contained(debuggers, debugger_b));

  // This would deadlock/crash if the debugger list mutex was still held.
  EXPECT_EQ(Debugger::GetNumDebuggers(), debuggers.size());

  Debugger::Destroy(debugger_a);
  Debugger::Destroy(debugger_b);
}

TEST_F(DebuggerTest, AcceleratorStopPopsCPUProcessIOHandler) {
  class FakeIOHandler : public IOHandler {
  public:
    FakeIOHandler(Debugger &debugger, std::promise<void> &cancelled)
        : IOHandler(debugger, IOHandler::Type::ProcessIO),
          m_cancelled(cancelled) {}
    void Run() override {}
    void Cancel() override {
      if (!m_did_cancel.exchange(true))
        m_cancelled.set_value();
    }
    bool Interrupt() override { return false; }
    void GotEOF() override {}

  private:
    std::promise<void> &m_cancelled;
    std::atomic<bool> m_did_cancel{false};
  };

  class FakeProcess : public Process {
  public:
    FakeProcess(TargetSP target_sp, ListenerSP listener_sp)
        : Process(std::move(target_sp), std::move(listener_sp)) {}
    bool CanDebug(TargetSP, bool) override { return true; }
    Status DoDestroy() override { return {}; }
    void RefreshStateAfterStop() override {}
    bool IsAlive() override { return true; }
    size_t DoReadMemory(const ProcessAddress &, void *, size_t,
                        Status &) override {
      return 0;
    }
    bool DoUpdateThreadList(ThreadList &, ThreadList &) override {
      return false;
    }
    llvm::StringRef GetPluginName() override { return "fake"; }
    void SetInputReader(IOHandlerSP reader_sp) {
      std::lock_guard<std::mutex> guard(m_process_input_reader_mutex);
      m_process_input_reader = std::move(reader_sp);
    }
    using Process::PushProcessIOHandler;
  };

  struct TargetHack : public Target {
    void SetProcess(ProcessSP process) { m_process_sp = std::move(process); }
  };

  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  ArchSpec arch("x86_64-apple-macosx-");
  PlatformSP platform_sp;
  TargetSP cpu_target_sp;
  TargetSP accel_target_sp;
  ASSERT_TRUE(debugger_sp->GetTargetList()
                  .CreateTarget(*debugger_sp, "", arch, eLoadDependentsNo,
                                platform_sp, cpu_target_sp)
                  .Success());
  ASSERT_TRUE(debugger_sp->GetTargetList()
                  .CreateTarget(*debugger_sp, "", arch, eLoadDependentsNo,
                                platform_sp, accel_target_sp)
                  .Success());
  debugger_sp->GetTargetList().SetSelectedTarget(cpu_target_sp);

  auto group_sp = debugger_sp->GetTargetGroupList()
                      .CreateTargetGroup<TargetGroupCPUAndAccelerators>(
                          "CPU and accelerator targets");
  ASSERT_TRUE(group_sp);
  ASSERT_THAT_ERROR(group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());
  ASSERT_THAT_ERROR(
      group_sp->AddTarget(accel_target_sp, TargetGroup::Role::Accelerator),
      llvm::Succeeded());

  ListenerSP listener_sp = debugger_sp->GetListener();
  auto cpu_process_sp =
      std::make_shared<FakeProcess>(cpu_target_sp, listener_sp);
  auto accel_process_sp =
      std::make_shared<FakeProcess>(accel_target_sp, listener_sp);
  static_cast<TargetHack *>(cpu_target_sp.get())->SetProcess(cpu_process_sp);
  static_cast<TargetHack *>(accel_target_sp.get())
      ->SetProcess(accel_process_sp);

  std::promise<void> cancelled_promise;
  std::future<void> cancelled_future = cancelled_promise.get_future();
  auto cpu_io_handler_sp =
      std::make_shared<FakeIOHandler>(*debugger_sp, cancelled_promise);
  cpu_process_sp->SetInputReader(cpu_io_handler_sp);
  ASSERT_TRUE(cpu_process_sp->PushProcessIOHandler());
  ASSERT_TRUE(debugger_sp->IsTopIOHandler(cpu_io_handler_sp));

  ASSERT_TRUE(debugger_sp->StartEventHandlerThread());
  EventSP stop_event_sp = std::make_shared<Event>(
      Process::eBroadcastBitStateChanged,
      new Process::ProcessEventData(accel_process_sp, eStateStopped));
  accel_process_sp->BroadcastEvent(stop_event_sp);

  EXPECT_EQ(cancelled_future.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  debugger_sp->StopEventHandlerThread();
  EXPECT_FALSE(debugger_sp->IsTopIOHandler(cpu_io_handler_sp));

  Debugger::Destroy(debugger_sp);
}
