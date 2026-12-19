//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterContextFreeBSDKernelCore_powerpc.h"
#include "PowerPCPCB.h"
#include "lldb/Register/PPC32/Schema.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Thread.h"
#include "llvm/Support/Endian.h"

#if defined(__FreeBSD__) && defined(__powerpc__)
#include <machine/pcb.h>
static_assert(offsetof(pcb, pcb_context) == 0);
static_assert(offsetof(pcb, pcb_cr) == 20 * sizeof(register_t));
static_assert(offsetof(pcb, pcb_sp) == 21 * sizeof(register_t));
static_assert(offsetof(pcb, pcb_toc) == 22 * sizeof(register_t));
static_assert(offsetof(pcb, pcb_lr) == 23 * sizeof(register_t));
#endif

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::freebsd_kernel;

static RegisterLayout CreateLayout(const ArchSpec &arch) {
  auto schema =
      arch.GetMachine() == llvm::Triple::ppc
          ? llvm::cantFail(registers::ppc32::CreateSchema(
                registers::ppc32::Registers::GeneralPurpose))
          : llvm::cantFail(registers::ppc64::CreateSchema(
                {arch.GetByteOrder(), registers::ppc64::Numbering::ELF,
                 registers::ppc64::VectorState::None,
                 registers::ppc64::Presentation::PPC64}));
  return llvm::cantFail(CreatePowerPCPCBLayout(schema, arch.GetByteOrder()));
}

RegisterContextFreeBSDKernelCore_powerpc::
    RegisterContextFreeBSDKernelCore_powerpc(Thread &thread,
                                             const ArchSpec &arch,
                                             addr_t pcb_addr,
                                             addr_t kernel_thread_addr)
    : ThreadRegisterContext(thread, 0, CreateLayout(arch)),
      m_pcb_addr(pcb_addr), m_kernel_thread_addr(kernel_thread_addr) {}

llvm::Expected<RegisterValue>
RegisterContextFreeBSDKernelCore_powerpc::ReadRegister(RegisterID id) {
  const auto &layout = GetLayout();
  auto buffers = layout.GetRequiredBuffers(id, RegisterLayout::Access::Read);
  if (!buffers)
    return buffers.takeError();

  if (llvm::is_contained(*buffers, CurrentThread)) {
    if (m_kernel_thread_addr == LLDB_INVALID_ADDRESS)
      return llvm::createStringError("missing kernel thread address");
    uint8_t bytes[8];
    if (layout.GetByteOrder() == eByteOrderLittle)
      llvm::support::endian::write64le(bytes, m_kernel_thread_addr);
    else
      llvm::support::endian::write64be(bytes, m_kernel_thread_addr);
    return layout.Read(id, {{CurrentThread, bytes}});
  }

  auto process = m_thread.GetProcess();
  if (!process || m_pcb_addr == LLDB_INVALID_ADDRESS)
    return llvm::createStringError("missing PowerPC PCB");
  uint8_t bytes[PCBWords * 8];
  const size_t size = layout.GetBufferSize(PCB);
  Status error;
  if (process->ReadMemory(m_pcb_addr, bytes, size, error) != size)
    return llvm::createStringError("incomplete PowerPC PCB");
  return layout.Read(id, {{PCB, {bytes, size}}});
}
