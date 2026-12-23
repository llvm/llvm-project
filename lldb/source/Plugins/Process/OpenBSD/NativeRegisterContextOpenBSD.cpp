//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "NativeRegisterContextOpenBSD.h"
#include "lldb/Register/X86/XState.h"
#include "lldb/Register/UnixBuffers.h"
#include "lldb/Register/ARM64/Buffers.h"
#include "lldb/Utility/DataBufferHeap.h"
#include <sys/ptrace.h>
#include <sys/types.h>
#if defined(__x86_64__)
#include <cpuid.h>
#include <machine/specialreg.h>
#endif

namespace buffer = lldb_private::registers::unix_buffers;
using namespace lldb_private;
using namespace lldb_private::process_openbsd;

NativeRegisterContextOpenBSD::NativeRegisterContextOpenBSD(
    NativeThreadProtocol &thread, const ArchSpec &arch, RegisterLayout layout,
    size_t gp_size, size_t fp_size)
    : NativeRegisterContext(thread, arch, std::move(layout)), m_gp(gp_size),
      m_fp(fp_size) {
#if defined(__x86_64__) && defined(PT_GETXSTATE_INFO)
  struct ptrace_xstate_info info{};
  if (NativeProcessOpenBSD::PtraceWrapper(PT_GETXSTATE_INFO, thread.GetID(),
                                          &info, sizeof(info))
          .Fail() ||
      !(info.xsave_mask & XFEATURE_AVX))
    return;
  uint32_t eax, ecx, edx;
  if (__get_cpuid_count(0x0D, 2, &eax, &m_ymm_offset, &ecx, &edx) &&
      m_ymm_offset >= fp_size && m_ymm_offset <= info.xsave_len &&
      GetBufferSize(registers::x86::buffer::YMMHigh) <=
          info.xsave_len - m_ymm_offset)
    m_xsave.resize(info.xsave_len);
#endif
}

llvm::Error NativeRegisterContextOpenBSD::Transfer(RegisterBufferID set_id,
                                                   bool write) {
  auto transfer = [&](int request, void *bytes, size_t size = 0) {
    return NativeProcessOpenBSD::PtraceWrapper(request, m_thread.GetID(), bytes,
                                               size)
        .ToError();
  };
  switch (set_id) {
  case buffer::GPR:
    return transfer(write ? PT_SETREGS : PT_GETREGS, m_gp.data());
  case buffer::FPR:
#ifdef __i386__
    return transfer(write ? PT_SETXMMREGS : PT_GETXMMREGS, m_fp.data());
#else
    return transfer(write ? PT_SETFPREGS : PT_GETFPREGS, m_fp.data());
#endif
#if defined(__x86_64__) && defined(PT_GETXSTATE) && defined(PT_SETXSTATE)
  case registers::x86::buffer::YMMHigh:
    if (!m_xsave.empty())
      return transfer(write ? PT_SETXSTATE : PT_GETXSTATE, m_xsave.data(),
                      m_xsave.size());
    break;
#endif
#ifdef __aarch64__
  case registers::arm64::buffer::PAC:
    if (write)
      return llvm::createStringError("the PAC mask registers are read-only");
    return transfer(PT_PACMASK, m_pac, sizeof(m_pac));
#endif
  default:
    break;
  }
  return llvm::createStringError("register set is unavailable");
}

llvm::Expected<std::vector<MutableRegisterBuffer>>
NativeRegisterContextOpenBSD::Fetch(RegisterID id,
                                    RegisterLayout::Access access) {
  auto required = GetLayout().GetRequiredBuffers(id, access);
  if (!required)
    return required.takeError();
  // XSAVE includes the low XMM halves. Read and commit both halves together.
  if (llvm::is_contained(*required, registers::x86::buffer::YMMHigh)) {
    if (auto error = Transfer(registers::x86::buffer::YMMHigh, false))
      return std::move(error);
    llvm::MutableArrayRef<uint8_t> state(m_xsave);
    return std::vector<MutableRegisterBuffer>{
        {buffer::FPR, state.take_front(m_fp.size())},
        {registers::x86::buffer::YMMHigh, state.drop_front(m_ymm_offset)}};
  }
  std::vector<MutableRegisterBuffer> result;
  for (auto set_id : *required) {
    if (auto error = Transfer(set_id, false))
      return std::move(error);
    if (set_id == buffer::GPR)
      result.push_back({buffer::GPR, m_gp});
    else if (set_id == buffer::FPR)
      result.push_back({buffer::FPR, m_fp});
    else
      result.push_back({registers::arm64::buffer::PAC,
                        {reinterpret_cast<uint8_t *>(m_pac), sizeof(m_pac)}});
  }
  return result;
}

llvm::Expected<RegisterValue>
NativeRegisterContextOpenBSD::ReadRegister(RegisterID id) {
  auto saved = Fetch(id, RegisterLayout::Access::Read);
  if (!saved)
    return saved.takeError();
  std::vector<RegisterBuffer> views;
  for (auto set_id : *saved)
    views.push_back({set_id.buffer, set_id.bytes});
  return GetLayout().Read(id, views);
}

llvm::Error
NativeRegisterContextOpenBSD::WriteRegister(RegisterID id,
                                            const RegisterValue &value) {
  // Writes to the architectural zero register have no effect.
  if (auto *reg = GetSchema()->Find(id); reg && !reg->constant_value.empty())
    return llvm::Error::success();
  auto saved = Fetch(id, RegisterLayout::Access::Write);
  if (!saved)
    return saved.takeError();
  if (auto error = GetLayout().Write(id, value, *saved))
    return error;
  if (llvm::any_of(*saved, [](auto b) {
        return b.buffer == registers::x86::buffer::YMMHigh;
      }))
    return Transfer(registers::x86::buffer::YMMHigh, true);
  for (auto set_id : *saved)
    if (auto error = Transfer(set_id.buffer, true))
      return error;
  return llvm::Error::success();
}

Status NativeRegisterContextOpenBSD::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data) {
  for (auto set_id : {buffer::GPR, buffer::FPR})
    if (auto error = Transfer(set_id, false))
      return Status::FromError(std::move(error));
  data = std::make_shared<DataBufferHeap>(m_gp.size() + m_fp.size(), 0);
  auto *dst = std::copy(m_gp.begin(), m_gp.end(), data->GetBytes());
  std::copy(m_fp.begin(), m_fp.end(), dst);
  return Status();
}

Status NativeRegisterContextOpenBSD::WriteAllRegisterValues(
    const lldb::DataBufferSP &data) {
  if (!data || !data->GetBytes() ||
      data->GetByteSize() != m_gp.size() + m_fp.size())
    return Status::FromErrorString("invalid OpenBSD register image");
  std::copy_n(data->GetBytes(), m_gp.size(), m_gp.begin());
  std::copy_n(data->GetBytes() + m_gp.size(), m_fp.size(), m_fp.begin());
  for (auto set_id : {buffer::GPR, buffer::FPR})
    if (auto error = Transfer(set_id, true))
      return Status::FromError(std::move(error));
  return Status();
}
