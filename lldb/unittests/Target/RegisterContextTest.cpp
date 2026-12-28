//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/RegisterContext.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/Listener.h"
#include "lldb/Utility/RegisterValue.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <memory>
#include <mutex>

using namespace lldb;
using namespace lldb_private;

namespace {
enum : uint32_t { reg_ra, reg_pc, reg_npc, num_regs };

#define DEFINE_REG(name)                                                       \
  {                                                                            \
      #name,                                                                   \
      nullptr,                                                                 \
      8,                                                                       \
      reg_##name * 8,                                                          \
      eEncodingUint,                                                           \
      eFormatHex,                                                              \
      {LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,          \
       LLDB_INVALID_REGNUM, reg_##name},                                       \
      nullptr,                                                                 \
      nullptr,                                                                 \
      nullptr,                                                                 \
  }

const RegisterInfo g_reg_infos[] = {DEFINE_REG(ra), DEFINE_REG(pc),
                                    DEFINE_REG(npc)};
const uint32_t g_reg_nums[] = {reg_ra, reg_pc, reg_npc};
const RegisterSet g_reg_set = {"General Purpose Registers", "gpr", num_regs,
                               g_reg_nums};

class TestProcess : public Process {
public:
  TestProcess(TargetSP target, ListenerSP listener)
      : Process(target, listener) {}

  bool CanDebug(TargetSP, bool) override { return true; }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  size_t DoReadMemory(const ProcessAddress &, void *, size_t,
                      Status &) override {
    return 0;
  }
  bool DoUpdateThreadList(ThreadList &, ThreadList &) override { return false; }
  llvm::StringRef GetPluginName() override { return "register-context-test"; }
};

class TestThread : public Thread {
public:
  using Thread::Thread;
  ~TestThread() override { DestroyThread(); }
  void RefreshStateAfterStop() override {}
  RegisterContextSP GetRegisterContext() override { return reg_ctx; }
  RegisterContextSP CreateRegisterContextForFrame(StackFrame *) override {
    return reg_ctx;
  }
  bool CalculateStopInfo() override { return false; }

  RegisterContextSP reg_ctx;
};

class TestRegisterContext : public RegisterContext {
public:
  using RegisterContext::RegisterContext;
  void InvalidateAllRegisters() override {}
  size_t GetRegisterCount() override { return num_regs; }
  const RegisterInfo *GetRegisterInfoAtIndex(size_t reg) override {
    return reg < num_regs ? &g_reg_infos[reg] : nullptr;
  }
  size_t GetRegisterSetCount() override { return 1; }
  const RegisterSet *GetRegisterSet(size_t set) override {
    return set == 0 ? &g_reg_set : nullptr;
  }
};

// The registers of frame 0. Like on SPARC, a new pc also sets the npc.
class FrameZeroRegisterContext : public TestRegisterContext {
public:
  using TestRegisterContext::TestRegisterContext;
  bool ReadRegister(const RegisterInfo *reg_info,
                    RegisterValue &value) override {
    value.SetUInt64(regs[reg_info->kinds[eRegisterKindLLDB]]);
    return true;
  }
  bool WriteRegister(const RegisterInfo *reg_info,
                     const RegisterValue &value) override {
    const uint32_t reg = reg_info->kinds[eRegisterKindLLDB];
    regs[reg] = value.GetAsUInt64();
    if (reg == reg_pc)
      regs[reg_npc] = regs[reg_pc] + 4;
    return true;
  }

  uint64_t regs[num_regs] = {};
};

// The registers of the caller of frame 0. Its pc comes from the ra of frame 0,
// and its npc is not known.
class CallerRegisterContext : public TestRegisterContext {
public:
  CallerRegisterContext(Thread &thread, FrameZeroRegisterContext &frame_zero,
                        uint64_t ra)
      : TestRegisterContext(thread, 1), m_frame_zero(frame_zero), m_ra(ra) {}
  bool ReadRegister(const RegisterInfo *reg_info,
                    RegisterValue &value) override {
    switch (reg_info->kinds[eRegisterKindLLDB]) {
    case reg_ra:
      value.SetUInt64(m_ra);
      return true;
    case reg_pc:
      value.SetUInt64(m_frame_zero.regs[reg_ra]);
      return true;
    default:
      return false;
    }
  }
  bool WriteRegister(const RegisterInfo *, const RegisterValue &) override {
    return false;
  }

private:
  FrameZeroRegisterContext &m_frame_zero;
  uint64_t m_ra;
};

class RegisterContextTest : public testing::Test {
  SubsystemRAII<FileSystem, HostInfo> subsystems;

protected:
  void SetUp() override {
    std::call_once(TestUtilities::g_debugger_initialize_flag,
                   [] { Debugger::Initialize(nullptr); });
    ArchSpec arch("x86_64-pc-linux");
    PlatformSP platform =
        platform_linux::PlatformLinux::CreateInstance(true, &arch);
    ASSERT_TRUE(platform);
    Platform::SetHostPlatform(platform);
    debugger = Debugger::CreateInstance();
    ASSERT_TRUE(debugger);
    TargetSP target;
    ASSERT_TRUE(debugger->GetTargetList()
                    .CreateTarget(*debugger, "", arch, eLoadDependentsNo,
                                  platform, target)
                    .Success());
    process = std::make_shared<TestProcess>(
        target, Listener::MakeListener("register-context-test"));
  }

  void TearDown() override {
    process.reset();
    if (debugger)
      Debugger::Destroy(debugger);
  }

  DebuggerSP debugger;
  ProcessSP process;
};
} // namespace

// Returning from a frame copies the registers of its caller to frame 0. The
// writes must not change the values that are still to be copied.
TEST_F(RegisterContextTest, CopyFromCaller) {
  auto thread = std::make_shared<TestThread>(*process, 1);
  auto frame_zero = std::make_shared<FrameZeroRegisterContext>(*thread, 0);
  thread->reg_ctx = frame_zero;
  frame_zero->regs[reg_ra] = 0x1000;
  frame_zero->regs[reg_pc] = 0x2000;
  frame_zero->regs[reg_npc] = 0x2004;
  auto caller =
      std::make_shared<CallerRegisterContext>(*thread, *frame_zero, 0x3000);

  ASSERT_TRUE(frame_zero->CopyFromRegisterContext(caller));
  EXPECT_EQ(frame_zero->regs[reg_ra], 0x3000u);
  EXPECT_EQ(frame_zero->regs[reg_pc], 0x1000u);
  EXPECT_EQ(frame_zero->regs[reg_npc], 0x1004u);
}
