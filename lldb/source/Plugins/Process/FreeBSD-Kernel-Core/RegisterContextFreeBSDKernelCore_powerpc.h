//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_FREEBSDKERNEL_REGISTERCONTEXTFREEBSDKERNELCORE_POWERPC_H
#define LLDB_SOURCE_PLUGINS_PROCESS_FREEBSDKERNEL_REGISTERCONTEXTFREEBSDKERNELCORE_POWERPC_H

#include "lldb/Target/ThreadRegisterContext.h"

class RegisterContextFreeBSDKernelCore_powerpc final
    : public lldb_private::ThreadRegisterContext {
public:
  RegisterContextFreeBSDKernelCore_powerpc(lldb_private::Thread &thread,
                                           const lldb_private::ArchSpec &arch,
                                           lldb::addr_t pcb_addr,
                                           lldb::addr_t kernel_thread_addr);

  llvm::Expected<lldb_private::RegisterValue>
  ReadRegister(lldb_private::RegisterID id) override;

  llvm::Error WriteRegister(lldb_private::RegisterID,
                            const lldb_private::RegisterValue &) override {
    return llvm::createStringError("cannot write registers in a kernel core");
  }

private:
  lldb::addr_t m_pcb_addr;
  lldb::addr_t m_kernel_thread_addr;
};

#endif // LLDB_SOURCE_PLUGINS_PROCESS_FREEBSDKERNEL_REGISTERCONTEXTFREEBSDKERNELCORE_POWERPC_H
