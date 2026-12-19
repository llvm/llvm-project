//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc__)

#include "NativeRegisterContextFreeBSD_ppc32be.h"
#include "NativeProcessFreeBSD.h"
#include "NativeThreadFreeBSD.h"
#include "lldb/Register/PPC32/FreeBSD.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "llvm/ADT/STLExtras.h"
#include <array>
#include <cstring>

// clang-format off
#include <sys/param.h>
#include <sys/ptrace.h>
#include <sys/types.h>
// clang-format on

using namespace lldb;
namespace buffer = lldb_private::registers::ppc32::freebsd::buffer;
using namespace lldb_private;
using namespace lldb_private::process_freebsd;

static_assert(sizeof(reg) == 37 * sizeof(reg::lr));
static_assert(offsetof(reg, pc) == 36 * sizeof(reg::lr));
static_assert(sizeof(fpreg) == 33 * sizeof(uint64_t));
static_assert(offsetof(fpreg, fpscr) == 32 * sizeof(uint64_t));

#if !defined(__powerpc64__)
NativeRegisterContextFreeBSD *
NativeRegisterContextFreeBSD::CreateHostNativeRegisterContextFreeBSD(
    const ArchSpec &arch, NativeThreadFreeBSD &thread) {
  assert(arch.GetMachine() == llvm::Triple::ppc);
  return new NativeRegisterContextFreeBSD_ppc32be(arch, thread);
}
#endif

NativeRegisterContextFreeBSD_ppc32be::NativeRegisterContextFreeBSD_ppc32be(
    const ArchSpec &arch, NativeThreadFreeBSD &thread)
    : NativeRegisterContext(
          thread, arch,
          llvm::cantFail(registers::ppc32::freebsd::CreateLayout(
              {arch.GetByteOrder(), sizeof(reg::lr),
               registers::ppc32::freebsd::Presentation::Native}))) {}

std::array<MutableRegisterBuffer, 2>
NativeRegisterContextFreeBSD_ppc32be::GetRegisterBuffers() {
  return {
      {{buffer::GPR, {reinterpret_cast<uint8_t *>(&m_gpr), sizeof(m_gpr)}},
       {buffer::FPR, {reinterpret_cast<uint8_t *>(&m_fpr), sizeof(m_fpr)}}}};
}

Status NativeRegisterContextFreeBSD_ppc32be::Transfer(RegisterBufferID set_id,
                                                      bool write) {
  switch (set_id) {
  case buffer::GPR:
    return NativeProcessFreeBSD::PtraceWrapper(write ? PT_SETREGS : PT_GETREGS,
                                               m_thread.GetID(), &m_gpr);
  case buffer::FPR:
    return NativeProcessFreeBSD::PtraceWrapper(
        write ? PT_SETFPREGS : PT_GETFPREGS, m_thread.GetID(), &m_fpr);
  default:
    return Status::FromErrorString("unsupported PowerPC register set");
  }
}

llvm::Expected<RegisterValue>
NativeRegisterContextFreeBSD_ppc32be::ReadRegister(RegisterID id) {
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Read);
  if (!required)
    return required.takeError();
  for (auto set_id : *required)
    if (Status error = Transfer(set_id, false); error.Fail())
      return error.ToError();
  auto buffers = GetRegisterBuffers();
  return ReadMappedRegister(
      id, {{buffer::GPR, buffers[0].bytes}, {buffer::FPR, buffers[1].bytes}});
}

llvm::Error NativeRegisterContextFreeBSD_ppc32be::WriteRegister(
    RegisterID id, const RegisterValue &value) {
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Write);
  if (!required)
    return required.takeError();
  for (auto set_id : *required)
    if (Status error = Transfer(set_id, false); error.Fail())
      return error.ToError();
  if (auto error = WriteMappedRegister(id, value, GetRegisterBuffers()))
    return error;
  for (auto set_id : *required)
    if (Status error = Transfer(set_id, true); error.Fail())
      return error.ToError();
  return llvm::Error::success();
}

Status NativeRegisterContextFreeBSD_ppc32be::ReadAllRegisterValues(
    WritableDataBufferSP &data) {
  auto image =
      std::make_shared<DataBufferHeap>(sizeof(m_gpr) + sizeof(m_fpr), 0);
  auto *dst = image->GetBytes();
  for (auto [set_id, bytes] : GetRegisterBuffers()) {
    if (Status error = Transfer(set_id, false); error.Fail())
      return error;
    std::memcpy(dst, bytes.data(), bytes.size());
    dst += bytes.size();
  }
  data = std::move(image);
  return Status();
}

Status NativeRegisterContextFreeBSD_ppc32be::WriteAllRegisterValues(
    const DataBufferSP &data) {
  if (!data || data->GetByteSize() != sizeof(m_gpr) + sizeof(m_fpr))
    return Status::FromErrorString("invalid PowerPC register checkpoint");
  const auto *src = data->GetBytes();
  for (auto [set_id, bytes] : GetRegisterBuffers()) {
    std::memcpy(bytes.data(), src, bytes.size());
    src += bytes.size();
    if (Status error = Transfer(set_id, true); error.Fail())
      return error;
  }
  return Status();
}

#endif // defined(__powerpc__)
