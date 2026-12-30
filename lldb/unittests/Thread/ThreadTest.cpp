//===-- ThreadTest.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/Thread.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include <map>
#include <thread>
#ifdef _WIN32
#include "lldb/Host/windows/HostThreadWindows.h"
#include "lldb/Host/windows/windows.h"

#include "Plugins/Platform/Windows/PlatformWindows.h"
#include "Plugins/Process/Windows/Common/LocalDebugDelegate.h"
#include "Plugins/Process/Windows/Common/ProcessWindows.h"
#include "Plugins/Process/Windows/Common/TargetThreadWindows.h"
#endif
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Host/HostThread.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/StackFrame.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/ThreadList.h"
#include "lldb/Target/ThreadPlanBase.h"
#include "lldb/Utility/ArchSpec.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb;

namespace {

#ifdef _WIN32
using SetThreadDescriptionFunctionPtr =
    HRESULT(WINAPI *)(HANDLE hThread, PCWSTR lpThreadDescription);

static SetThreadDescriptionFunctionPtr SetThreadName;
#endif

class ThreadTest : public ::testing::Test {
public:
  void SetUp() override {
    FileSystem::Initialize();
    HostInfo::Initialize();
#ifdef _WIN32
    HMODULE hModule = ::LoadLibraryW(L"Kernel32.dll");
    if (hModule) {
      SetThreadName = reinterpret_cast<SetThreadDescriptionFunctionPtr>(
          (void *)::GetProcAddress(hModule, "SetThreadDescription"));
    }
    PlatformWindows::Initialize();
#endif
    platform_linux::PlatformLinux::Initialize();
  }
  void TearDown() override {
#ifdef _WIN32
    PlatformWindows::Terminate();
#endif
    platform_linux::PlatformLinux::Terminate();
    HostInfo::Terminate();
    FileSystem::Terminate();
  }
};

class DummyProcess : public Process {
public:
  DummyProcess(lldb::TargetSP target_sp, lldb::ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {}

  bool CanDebug(lldb::TargetSP target, bool plugin_specified_by_name) override {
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
  llvm::StringRef GetPluginName() override { return "Dummy"; }

  ProcessModID &GetModIDNonConstRef() { return m_mod_id; }
};

class DummyThread : public Thread {
public:
  using Thread::Thread;

  ~DummyThread() override { DestroyThread(); }

  void RefreshStateAfterStop() override {}

  lldb::RegisterContextSP GetRegisterContext() override { return nullptr; }

  lldb::RegisterContextSP
  CreateRegisterContextForFrame(StackFrame *frame) override {
    return nullptr;
  }

  bool CalculateStopInfo() override { return false; }

  bool IsStillAtLastBreakpointHit() override { return true; }

  using Thread::PushPlan;

  lldb::addr_t GetStoppedAtUnexpectedBP() const {
    return m_stopped_at_unexecuted_bp.GetValue();
  }
};

class DummyThreadPlan : public ThreadPlanBase {
public:
  DummyThreadPlan(Thread &thread) : ThreadPlanBase(thread) {}
  ~DummyThreadPlan() override = default;
};
} // namespace

TargetSP CreateTarget(DebuggerSP &debugger_sp, ArchSpec &arch) {
  PlatformSP platform_sp;
  TargetSP target_sp;
  debugger_sp->GetTargetList().CreateTarget(
      *debugger_sp, "", arch, eLoadDependentsNo, platform_sp, target_sp);

  return target_sp;
}

#ifdef _WIN32
std::shared_ptr<TargetThreadWindows>
CreateWindowsThread(const ProcessWindowsSP &process_sp, std::thread &t) {
  HostThread host_thread((lldb::thread_t)t.native_handle());
  ThreadSP thread_sp =
      std::make_shared<TargetThreadWindows>(*process_sp.get(), host_thread);
  return std::static_pointer_cast<TargetThreadWindows>(thread_sp);
}

TEST_F(ThreadTest, GetThreadDescription) {
  if (!SetThreadName)
    return;

  ArchSpec arch(HostInfo::GetArchitecture());
  Platform::SetHostPlatform(PlatformWindows::CreateInstance(true, &arch));

  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(debugger_sp, arch);
  ASSERT_TRUE(target_sp);

  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  auto process_sp = std::static_pointer_cast<ProcessWindows>(
      ProcessWindows::CreateInstance(target_sp, listener_sp, nullptr, false));
  ASSERT_TRUE(process_sp);

  std::thread t([]() {});
  auto thread_sp = CreateWindowsThread(process_sp, t);
  DWORD tid = thread_sp->GetHostThread().GetNativeThread().GetThreadId();
  HANDLE hThread = ::OpenThread(THREAD_SET_LIMITED_INFORMATION, FALSE, tid);
  ASSERT_TRUE(hThread);

  SetThreadName(hThread, L"thread name");
  ::CloseHandle(hThread);
  ASSERT_STREQ(thread_sp->GetName(), "thread name");

  t.join();
}
#endif

TEST_F(ThreadTest, SetStopInfo) {
  ArchSpec arch("powerpc64-pc-linux");

  Platform::SetHostPlatform(
      platform_linux::PlatformLinux::CreateInstance(true, &arch));

  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(debugger_sp, arch);
  ASSERT_TRUE(target_sp);

  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp = std::make_shared<DummyProcess>(target_sp, listener_sp);
  ASSERT_TRUE(process_sp);

  DummyProcess *process = static_cast<DummyProcess *>(process_sp.get());

  ThreadSP thread_sp = std::make_shared<DummyThread>(*process_sp.get(), 0);
  ASSERT_TRUE(thread_sp);

  StopInfoSP stopinfo_sp =
      StopInfo::CreateStopReasonWithBreakpointSiteID(*thread_sp.get(), 0);
  ASSERT_TRUE(stopinfo_sp->IsValid() == true);

  /*
   Should make stopinfo valid.
   */
  process->GetModIDNonConstRef().BumpStopID();
  ASSERT_TRUE(stopinfo_sp->IsValid() == false);

  thread_sp->SetStopInfo(stopinfo_sp);
  ASSERT_TRUE(stopinfo_sp->IsValid() == true);
}

TEST_F(ThreadTest, GetPrivateStopInfo) {
  ArchSpec arch("powerpc64-pc-linux");

  Platform::SetHostPlatform(
      platform_linux::PlatformLinux::CreateInstance(true, &arch));

  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(debugger_sp, arch);
  ASSERT_TRUE(target_sp);

  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp = std::make_shared<DummyProcess>(target_sp, listener_sp);
  ASSERT_TRUE(process_sp);

  DummyProcess *process = static_cast<DummyProcess *>(process_sp.get());

  ThreadSP thread_sp = std::make_shared<DummyThread>(*process_sp.get(), 0);
  ASSERT_TRUE(thread_sp);

  StopInfoSP stopinfo_sp =
      StopInfo::CreateStopReasonWithBreakpointSiteID(*thread_sp.get(), 0);
  ASSERT_TRUE(stopinfo_sp);

  thread_sp->SetStopInfo(stopinfo_sp);

  /*
   Should make stopinfo valid if thread is at last breakpoint hit.
   */
  process->GetModIDNonConstRef().BumpStopID();
  ASSERT_TRUE(stopinfo_sp->IsValid() == false);
  StopInfoSP new_stopinfo_sp = thread_sp->GetPrivateStopInfo();
  ASSERT_TRUE(new_stopinfo_sp && stopinfo_sp->IsValid() == true);
}

TEST_F(ThreadTest, ShouldResume) {
  ArchSpec arch("x86_64-pc-linux");

  Platform::SetHostPlatform(
      platform_linux::PlatformLinux::CreateInstance(true, &arch));

  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(debugger_sp, arch);
  ASSERT_TRUE(target_sp);

  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp = std::make_shared<DummyProcess>(target_sp, listener_sp);
  ASSERT_TRUE(process_sp);

  auto thread_sp = std::make_shared<DummyThread>(*process_sp.get(), 0);
  ASSERT_TRUE(thread_sp);

  thread_sp->PushPlan(std::make_shared<DummyThreadPlan>(*thread_sp));
  ASSERT_TRUE(thread_sp->GetCurrentPlan());

  const lldb::addr_t unexpected_bp_addr = 0x1234;

  // If a thread is resumed with 'eStateRunning' or 'eStateStepping', it should
  // clear the address of an unexpected breakpoint.
  thread_sp->SetThreadStoppedAtUnexecutedBP(unexpected_bp_addr);
  EXPECT_TRUE(thread_sp->ShouldResume(eStateRunning));
  EXPECT_EQ(LLDB_INVALID_ADDRESS, thread_sp->GetStoppedAtUnexpectedBP());

  thread_sp->SetThreadStoppedAtUnexecutedBP(unexpected_bp_addr);
  EXPECT_TRUE(thread_sp->ShouldResume(eStateStepping));
  EXPECT_EQ(LLDB_INVALID_ADDRESS, thread_sp->GetStoppedAtUnexpectedBP());

  // If a thread is resumed with 'eStateSuspended', the address of an unexpected
  // breakpoint should be preserved.
  thread_sp->SetThreadStoppedAtUnexecutedBP(unexpected_bp_addr);
  EXPECT_TRUE(thread_sp->ShouldResume(eStateSuspended));
  EXPECT_EQ(unexpected_bp_addr, thread_sp->GetStoppedAtUnexpectedBP());
}

namespace {
/// A dummy process that the ThreadList tests create threads and lists for.
struct ThreadListTestProcess {
  DebuggerSP debugger_sp;
  TargetSP target_sp;
  ProcessSP process_sp;

  /// Creates the debugger, target and process; leaves process_sp empty if any
  /// of them can't be created.
  ThreadListTestProcess() {
    ArchSpec arch("x86_64-pc-linux");
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &arch));
    debugger_sp = Debugger::CreateInstance();
    if (debugger_sp)
      target_sp = CreateTarget(debugger_sp, arch);
    if (target_sp)
      process_sp = std::make_shared<DummyProcess>(
          target_sp, Listener::MakeListener("dummy"));
  }

  /// Creates a thread of the dummy process with the ID \a tid.
  ThreadSP MakeThread(lldb::tid_t tid) {
    return std::make_shared<DummyThread>(*process_sp, tid);
  }
};
} // namespace

TEST_F(ThreadTest, ThreadListFindThreadByIDAfterChanges) {
  ThreadListTestProcess test;
  ASSERT_TRUE(test.process_sp);
  ThreadList list(*test.process_sp);

  // Created first, so it has the lowest index ID.
  ThreadSP early = test.MakeThread(99);
  std::vector<ThreadSP> threads;
  for (lldb::tid_t tid = 1; tid <= 10; ++tid) {
    threads.push_back(test.MakeThread(tid));
    list.AddThread(threads.back());
  }
  // Look a thread up, so that the list has an index before it changes.
  ASSERT_EQ(list.FindThreadByID(10, false), threads[9]);

  // Removing a thread moves the threads after it.
  EXPECT_EQ(list.RemoveThreadByID(5, false), threads[4]);
  EXPECT_EQ(list.FindThreadByID(5, false), nullptr);
  for (lldb::tid_t tid : {1, 4, 6, 10})
    EXPECT_EQ(list.FindThreadByID(tid, false), threads[tid - 1]);

  // Inserting a thread moves the threads after it too.
  ThreadSP inserted = test.MakeThread(42);
  list.InsertThread(inserted, 0);
  EXPECT_EQ(list.FindThreadByID(42, false), inserted);
  for (lldb::tid_t tid : {1, 4, 6, 10})
    EXPECT_EQ(list.FindThreadByID(tid, false), threads[tid - 1]);

  // A new thread can reuse the ID of a thread that went away.
  ThreadSP reused = test.MakeThread(5);
  list.AddThread(reused);
  EXPECT_EQ(list.FindThreadByID(5, false), reused);

  // Adding a thread in index ID order can put it anywhere in the list.
  list.AddThreadSortedByIndexID(early);
  EXPECT_EQ(list.GetThreadAtIndex(0, false), early);
  EXPECT_EQ(list.FindThreadByID(99, false), early);
  EXPECT_EQ(list.FindThreadByID(42, false), inserted);
  EXPECT_EQ(list.FindThreadByID(10, false), threads[9]);

  // Adding through a ThreadCollection reference calls the same functions.
  ThreadSP added = test.MakeThread(77);
  ThreadCollection &collection = list;
  collection.InsertThread(added, 0);
  EXPECT_EQ(list.FindThreadByID(77, false), added);
  EXPECT_EQ(list.FindThreadByID(99, false), early);

  // Removing by protocol ID moves the threads after it too.
  EXPECT_EQ(list.RemoveThreadByProtocolID(1, false), threads[0]);
  EXPECT_EQ(list.FindThreadByID(1, false), nullptr);
  EXPECT_EQ(list.FindThreadByID(42, false), inserted);
  EXPECT_EQ(list.FindThreadByID(10, false), threads[9]);

  // Copies have their own index.
  ThreadList copy(list);
  EXPECT_EQ(copy.FindThreadByID(42, false), inserted);
  EXPECT_EQ(copy.RemoveThreadByID(42, false), inserted);
  EXPECT_EQ(copy.FindThreadByID(42, false), nullptr);
  EXPECT_EQ(list.FindThreadByID(42, false), inserted);
  copy = list;
  EXPECT_EQ(copy.FindThreadByID(42, false), inserted);

  // Update swaps the threads of the two lists.
  ThreadList new_list(*test.process_sp);
  ThreadSP new_thread = test.MakeThread(500);
  new_list.AddThread(new_thread);
  list.Update(new_list);
  EXPECT_EQ(list.FindThreadByID(500, false), new_thread);
  EXPECT_EQ(list.FindThreadByID(42, false), nullptr);
  EXPECT_EQ(new_list.FindThreadByID(42, false), inserted);
  EXPECT_EQ(new_list.FindThreadByID(500, false), nullptr);

  list.Clear();
  EXPECT_EQ(list.FindThreadByID(500, false), nullptr);
}

TEST_F(ThreadTest, ThreadListFindThreadByIDDuplicateIDs) {
  ThreadListTestProcess test;
  ASSERT_TRUE(test.process_sp);
  ThreadList list(*test.process_sp);

  // Two threads with the same ID: the first one is found, before and after the
  // index is built.
  ThreadSP first = test.MakeThread(7);
  ThreadSP second = test.MakeThread(7);
  ThreadSP other = test.MakeThread(8);
  list.AddThread(first);
  list.AddThread(second);
  list.AddThread(other);
  EXPECT_EQ(list.FindThreadByID(7, false), first);
  EXPECT_EQ(list.FindThreadByID(8, false), other);
  EXPECT_EQ(list.FindThreadByID(7, false), first);
}

namespace {
/// A thread backed by another thread, as the threads of an OS plugin are.
class DummyBackedThread : public DummyThread {
public:
  using DummyThread::DummyThread;

  bool SetBackingThread(const ThreadSP &thread_sp) override {
    m_backing_thread = thread_sp;
    return true;
  }

  ThreadSP GetBackingThread() const override { return m_backing_thread; }

private:
  ThreadSP m_backing_thread;
};
} // namespace

TEST_F(ThreadTest, ThreadListUpdateDestroysThreadsThatAreGone) {
  ThreadListTestProcess test;
  ASSERT_TRUE(test.process_sp);
  ThreadList list(*test.process_sp);

  std::map<lldb::tid_t, ThreadSP> old_threads;
  for (lldb::tid_t tid = 1; tid <= 5; ++tid) {
    old_threads[tid] = test.MakeThread(tid);
    list.AddThread(old_threads[tid]);
  }

  // The new list has old thread 1 itself, a new thread with the ID of old
  // thread 4, and a new thread that old thread 3 backs. It has neither the ID
  // of old thread 2 nor that of old thread 5.
  ThreadList new_list(*test.process_sp);
  new_list.AddThread(old_threads[1]);
  new_list.AddThread(test.MakeThread(4));
  auto backed = std::make_shared<DummyBackedThread>(*test.process_sp, 100);
  backed->SetBackingThread(old_threads[3]);
  new_list.AddThread(backed);

  // Update replaces the list's threads with the new ones. It destroys old
  // threads 2 and 5, whose IDs the new list doesn't have, and keeps the others.
  list.Update(new_list);
  EXPECT_EQ(list.GetSize(false), 3u);
  EXPECT_TRUE(old_threads[1]->IsValid());
  EXPECT_FALSE(old_threads[2]->IsValid());
  EXPECT_TRUE(old_threads[3]->IsValid());
  EXPECT_TRUE(old_threads[4]->IsValid());
  EXPECT_FALSE(old_threads[5]->IsValid());
}

// Test that the pc of a frame keeps its address space, in the frame's StackID
// and in the section the frame resolves it to.
TEST_F(ThreadTest, FramePCInAnAddressSpace) {
  ArchSpec arch("x86_64-pc-linux");

  Platform::SetHostPlatform(
      platform_linux::PlatformLinux::CreateInstance(true, &arch));

  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(debugger_sp, arch);
  ASSERT_TRUE(target_sp);

  ListenerSP listener_sp(Listener::MakeListener("dummy"));
  ProcessSP process_sp = std::make_shared<DummyProcess>(target_sp, listener_sp);
  ThreadSP thread_sp = std::make_shared<DummyThread>(*process_sp.get(), 0);

  // The same address is loaded in the default address space and in another.
  const lldb::addr_space_t addr_space = 1;
  ModuleSP module_sp = std::make_shared<Module>(ModuleSpec());
  SectionSP default_section_sp = std::make_shared<Section>(
      module_sp, /*obj_file=*/nullptr, /*sect_id=*/1, "default",
      eSectionTypeCode, /*file_vm_addr=*/0, /*vm_size=*/0x1000,
      /*file_offset=*/0, /*file_size=*/0x1000, /*log2align=*/0, /*flags=*/0);
  SectionSP other_section_sp = std::make_shared<Section>(
      module_sp, /*obj_file=*/nullptr, /*sect_id=*/2, "other", eSectionTypeCode,
      /*file_vm_addr=*/0x1000, /*vm_size=*/0x1000,
      /*file_offset=*/0, /*file_size=*/0x1000, /*log2align=*/0, /*flags=*/0);
  target_sp->SetSectionLoadAddress(default_section_sp, 0x1000);
  target_sp->SetSectionLoadAddress(other_section_sp,
                                   ProcessAddress(0x1000, addr_space));

  auto make_frame = [&](const ProcessAddress &pc) {
    return std::make_shared<StackFrame>(
        thread_sp, /*frame_idx=*/0, /*concrete_frame_idx=*/0, /*cfa=*/0x2000,
        /*cfa_is_valid=*/true, pc, StackFrame::Kind::Regular,
        /*artificial=*/false, /*behaves_like_zeroth_frame=*/true,
        /*sc_ptr=*/nullptr);
  };

  const ProcessAddress pc(0x1010, addr_space);
  StackFrameSP frame_sp = make_frame(pc);
  EXPECT_EQ(frame_sp->GetStackID().GetPC(), pc);
  EXPECT_EQ(frame_sp->GetFrameCodeAddress().GetSection(), other_section_sp);

  // The same pc in the default address space is another frame, in other code.
  StackFrameSP default_frame_sp = make_frame(pc.GetValue());
  EXPECT_EQ(default_frame_sp->GetStackID().GetPC(), ProcessAddress(0x1010));
  EXPECT_EQ(default_frame_sp->GetFrameCodeAddress().GetSection(),
            default_section_sp);
  EXPECT_NE(frame_sp->GetStackID(), default_frame_sp->GetStackID());
}
