//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ThreadOpenBSDKernelCore.h"

#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Unwind.h"
#include "lldb/Utility/Log.h"

#include "ProcessOpenBSDKernelCore.h"

using namespace lldb;
using namespace lldb_private;

ThreadOpenBSDKernelCore::ThreadOpenBSDKernelCore(Process &process,
                                                 lldb::tid_t tid,
                                                 lldb::addr_t pcb,
                                                 std::string thread_name,
                                                 bool savectx)
    : Thread(process, tid), m_thread_name(std::move(thread_name)), m_pcb(pcb),
      m_savectx(savectx) {}

ThreadOpenBSDKernelCore::~ThreadOpenBSDKernelCore() {}

void ThreadOpenBSDKernelCore::RefreshStateAfterStop() {}

lldb::RegisterContextSP ThreadOpenBSDKernelCore::GetRegisterContext() {
  if (!m_reg_context_sp)
    m_reg_context_sp = CreateRegisterContextForFrame(nullptr);
  return m_reg_context_sp;
}

lldb::RegisterContextSP
ThreadOpenBSDKernelCore::CreateRegisterContextForFrame(StackFrame *frame) {
  RegisterContextSP reg_ctx_sp;
  uint32_t concrete_frame_idx = 0;

  if (frame)
    concrete_frame_idx = frame->GetConcreteFrameIndex();

  if (concrete_frame_idx == 0) {
    if (m_thread_reg_ctx_sp)
      return m_thread_reg_ctx_sp;

    ProcessOpenBSDKernelCore *process =
        static_cast<ProcessOpenBSDKernelCore *>(GetProcess().get());
    ArchSpec arch = process->GetTarget().GetArchitecture();

    switch (arch.GetMachine()) {
    default:
      assert(false &&
             "Unsupported architecture passed to ThreadOpenBSDKernelCore");
      break;
    }

    reg_ctx_sp = m_thread_reg_ctx_sp;
  } else {
    reg_ctx_sp = GetUnwinder().CreateRegisterContextForFrame(frame);
  }
  return reg_ctx_sp;
}

std::optional<lldb::addr_t> ThreadOpenBSDKernelCore::ReadSavedStackPointer(
    ProcessOpenBSDKernelCore &process, lldb::addr_t pcb_addr) {
  switch (process.GetTarget().GetArchitecture().GetMachine()) {
  default:
    return std::nullopt;
  }
}

bool ThreadOpenBSDKernelCore::CalculateStopInfo() {
  if (m_crash_reason.empty())
    return false;

  // Give the crashed thread a stop reason so that it is selected.
  SetStopInfo(
      StopInfo::CreateStopReasonWithException(*this, m_crash_reason.c_str()));
  return true;
}
