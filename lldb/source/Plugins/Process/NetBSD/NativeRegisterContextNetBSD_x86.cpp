//===-- NativeRegisterContextNetBSD_x86.cpp -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__i386__) || defined(__x86_64__)

#include "NativeRegisterContextNetBSD_x86.h"
#include "lldb/Register/X86/XState.h"
#include "lldb/Register/X86_64/ID.h"
#include "lldb/Utility/ArchSpec.h"
#include <set>

#include "lldb/Register/X86_32/ID.h"

#include "lldb/Host/HostInfo.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Status.h"

#include "lldb/Register/X86_32/NetBSD.h"
#include "lldb/Register/X86_64/NetBSD.h"

// clang-format off
#include <sys/types.h>
#include <sys/ptrace.h>
#include <sys/sysctl.h>
#include <sys/uio.h>
#include <x86/cpu.h>
#include <x86/cpu_extended_state.h>
#include <x86/specialreg.h>
#include <elf.h>
#include <err.h>
#include <cstdint>
#include <cstdlib>
#include <optional>
// clang-format on

using namespace lldb_private;
using FXSAVE = registers::x86::FXSAVE;
using namespace lldb_private::process_netbsd;

#define REG_CONTEXT_SIZE (GetBufferSize(registers::x86::buffer::GPR))

NativeRegisterContextNetBSD *
NativeRegisterContextNetBSD::CreateHostNativeRegisterContextNetBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  return new NativeRegisterContextNetBSD_x86(target_arch, native_thread);
}

// NativeRegisterContextNetBSD_x86 members.

static RegisterLayout CreateRegisterLayout(const ArchSpec &target_arch) {
  const bool host32 = HostInfo::GetArchitecture().GetAddressByteSize() == 4;
  if (target_arch.GetMachine() == llvm::Triple::x86) {
    registers::x86_32::netbsd::Config config;
    if (!host32)
      config.mode = registers::x86::GPRMode::Compat64;
    config.presentation = registers::x86::Presentation::Native;
    return llvm::cantFail(registers::x86_32::netbsd::CreateLayout(config));
  }
  assert(!host32 && target_arch.GetMachine() == llvm::Triple::x86_64 &&
         "unsupported native x86 target");
  registers::x86_64::netbsd::Config config;
  config.presentation = registers::x86::Presentation::Native;
  return llvm::cantFail(registers::x86_64::netbsd::CreateLayout(config));
}

NativeRegisterContextNetBSD_x86::NativeRegisterContextNetBSD_x86(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread)
    : NativeRegisterContext(native_thread, target_arch,
                            CreateRegisterLayout(target_arch)) {
  assert(m_gpr.size() == GetBufferSize(registers::x86::buffer::GPR));
}

std::optional<NativeRegisterContextNetBSD_x86::RegSetKind>
NativeRegisterContextNetBSD_x86::GetSetForNativeRegNum(uint32_t reg_num) const {
  switch (GetTargetArchitecture().GetMachine()) {
  case llvm::Triple::x86:
    if (reg_num >= registers::x86_32::id::k_first_gpr &&
        reg_num <= registers::x86_32::id::k_last_gpr)
      return GPRegSet;
    if (reg_num >= registers::x86_32::id::k_first_fpr &&
        reg_num <= registers::x86_32::id::k_last_fpr)
      return FPRegSet;
    if (reg_num >= registers::x86_32::id::k_first_avx &&
        reg_num <= registers::x86_32::id::k_last_avx)
      return YMMRegSet;
    if (reg_num >= registers::x86_32::id::k_first_mpxr &&
        reg_num <= registers::x86_32::id::k_last_mpxr)
      return std::nullopt; // MPXR
    if (reg_num >= registers::x86_32::id::k_first_mpxc &&
        reg_num <= registers::x86_32::id::k_last_mpxc)
      return std::nullopt; // MPXC
    if (reg_num >= registers::x86_32::id::k_first_dbr &&
        reg_num <= registers::x86_32::id::k_last_dbr)
      return DBRegSet; // DBR
    break;
  case llvm::Triple::x86_64:
    if (reg_num >= registers::x86_64::id::k_first_gpr &&
        reg_num <= registers::x86_64::id::k_last_gpr)
      return GPRegSet;
    if (reg_num >= registers::x86_64::id::k_first_fpr &&
        reg_num <= registers::x86_64::id::k_last_fpr)
      return FPRegSet;
    if (reg_num >= registers::x86_64::id::k_first_avx &&
        reg_num <= registers::x86_64::id::k_last_avx)
      return YMMRegSet;
    if (reg_num >= registers::x86_64::id::k_first_mpxr &&
        reg_num <= registers::x86_64::id::k_last_mpxr)
      return std::nullopt; // MPXR
    if (reg_num >= registers::x86_64::id::k_first_mpxc &&
        reg_num <= registers::x86_64::id::k_last_mpxc)
      return std::nullopt; // MPXC
    if (reg_num >= registers::x86_64::id::k_first_dbr &&
        reg_num <= registers::x86_64::id::k_last_dbr)
      return DBRegSet; // DBR
    break;
  default:
    llvm_unreachable("Unhandled target architecture.");
  }

  llvm_unreachable("Register does not belong to any register set");
}

Status NativeRegisterContextNetBSD_x86::ReadRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return DoRegisterSet(PT_GETREGS, m_gpr.data());
  case DBRegSet:
    return DoRegisterSet(PT_GETDBREGS, m_dbr.data());
  case FPRegSet:
  case YMMRegSet:
  case MPXRegSet: {
    struct iovec iov = {m_xstate.data(), m_xstate.size()};
    Status ret = DoRegisterSet(PT_GETXSTATE, &iov);
    assert(reinterpret_cast<xstate *>(m_xstate.data())->xs_rfbm & XCR0_X87);
    return ret;
  }
  }
  llvm_unreachable("NativeRegisterContextNetBSD_x86::ReadRegisterSet");
}

Status NativeRegisterContextNetBSD_x86::WriteRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return DoRegisterSet(PT_SETREGS, m_gpr.data());
  case DBRegSet:
    return DoRegisterSet(PT_SETDBREGS, m_dbr.data());
  case FPRegSet:
  case YMMRegSet:
  case MPXRegSet: {
    struct iovec iov = {&m_xstate, sizeof(m_xstate)};
    return DoRegisterSet(PT_SETXSTATE, &iov);
  }
  }
  llvm_unreachable("NativeRegisterContextNetBSD_x86::WriteRegisterSet");
}

llvm::Expected<RegisterValue>
NativeRegisterContextNetBSD_x86::ReadRegister(RegisterID id) {
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  const uint32_t reg = descriptor->numbers[lldb::eRegisterKindLLDB];
  auto set = GetSetForNativeRegNum(reg);
  if (!set)
    return Status::FromErrorString("unsupported register set").ToError();

  Status status = ReadRegisterSet(*set);
  if (status.Fail())
    return status.ToError();

  const bool ymm = *set == YMMRegSet;
  const uint32_t first_ymm =
      GetTargetArchitecture().GetMachine() == llvm::Triple::x86
          ? registers::x86_32::id::ymm0
          : registers::x86_64::id::ymm0;
  auto split = ymm ? GetYMMSplitReg(first_ymm) : std::nullopt;
  if (ymm && !split)
    return Status::FromErrorString("AVX state is unavailable").ToError();

  uint8_t *fp = m_xstate.data() + offsetof(xstate, xs_fxsave);
  auto value = ReadMappedRegister(
      descriptor->id,
      {{registers::x86::buffer::GPR, m_gpr},
       {registers::x86::buffer::FPR, {fp, sizeof(FXSAVE)}},
       {registers::x86::buffer::Debug, m_dbr},
       {registers::x86::buffer::YMMHigh,
        {split ? static_cast<const uint8_t *>(split->ymm_hi) : nullptr,
         split ? 256u : 0u}}});

  return value;
}

llvm::Error
NativeRegisterContextNetBSD_x86::WriteRegister(RegisterID id,
                                               const RegisterValue &reg_value) {
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  const uint32_t reg = descriptor->numbers[lldb::eRegisterKindLLDB];
  auto set = GetSetForNativeRegNum(reg);
  if (!set)
    return Status::FromErrorString("unsupported register set").ToError();

  Status status = ReadRegisterSet(*set);
  if (status.Fail())
    return status.ToError();

  const bool ymm = *set == YMMRegSet;
  const uint32_t first_ymm =
      GetTargetArchitecture().GetMachine() == llvm::Triple::x86
          ? registers::x86_32::id::ymm0
          : registers::x86_64::id::ymm0;
  auto split = ymm ? GetYMMSplitReg(first_ymm) : std::nullopt;
  if (ymm && !split)
    return Status::FromErrorString("AVX state is unavailable").ToError();

  uint8_t *fp = m_xstate.data() + offsetof(xstate, xs_fxsave);
  if (auto error = WriteMappedRegister(
          descriptor->id, reg_value,
          {{registers::x86::buffer::GPR, m_gpr},
           {registers::x86::buffer::FPR, {fp, sizeof(FXSAVE)}},
           {registers::x86::buffer::Debug, m_dbr},
           {registers::x86::buffer::YMMHigh,
            {split ? static_cast<uint8_t *>(split->ymm_hi) : nullptr,
             split ? 256u : 0u}}}))
    return error;

  if (*set == FPRegSet || ymm) {
    uint64_t bits = XCR0_X87 | XCR0_SSE;
    if (ymm)
      bits |= XCR0_YMM_Hi128;

    reinterpret_cast<xstate *>(m_xstate.data())->xs_xstate_bv |= bits;
  }

  return WriteRegisterSet(*set).ToError();
}

Status NativeRegisterContextNetBSD_x86::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error;

  data_sp.reset(new DataBufferHeap(REG_CONTEXT_SIZE, 0));
  error = ReadRegisterSet(GPRegSet);
  if (error.Fail())
    return error;

  uint8_t *dst = data_sp->GetBytes();
  ::memcpy(dst, m_gpr.data(), GetBufferSize(registers::x86::buffer::GPR));
  dst += GetBufferSize(registers::x86::buffer::GPR);

  return error;
}

Status NativeRegisterContextNetBSD_x86::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  Status error;

  if (!data_sp) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextNetBSD_x86::%s invalid data_sp provided",
        __FUNCTION__);
    return error;
  }

  if (data_sp->GetByteSize() != REG_CONTEXT_SIZE) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextNetBSD_x86::%s data_sp contained mismatched "
        "data size, expected %zu, actual %" PRIu64,
        __FUNCTION__, REG_CONTEXT_SIZE, data_sp->GetByteSize());
    return error;
  }

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextNetBSD_x86::%s "
        "DataBuffer::GetBytes() returned a null "
        "pointer",
        __FUNCTION__);
    return error;
  }

  ::memcpy(m_gpr.data(), src, GetBufferSize(registers::x86::buffer::GPR));

  error = WriteRegisterSet(GPRegSet);
  if (error.Fail())
    return error;

  src += GetBufferSize(registers::x86::buffer::GPR);

  return error;
}

llvm::Error NativeRegisterContextNetBSD_x86::CopyHardwareWatchpointsFrom(
    NativeRegisterContextNetBSD &source) {
  auto &r_source = static_cast<NativeRegisterContextNetBSD_x86 &>(source);
  // NB: This implicitly reads the whole dbreg set.
  auto dr7 = r_source.ReadRegister(r_source.GetDR(7));
  if (!dr7)
    return dr7.takeError();

  // Copy dbregs only if any watchpoints were set.
  if ((dr7->GetAsUInt64() & 0xFF) == 0)
    return llvm::Error::success();

  m_dbr = r_source.m_dbr;

  return WriteRegisterSet(DBRegSet).ToError();
}

std::optional<NativeRegisterContextNetBSD_x86::YMMSplitPtr>
NativeRegisterContextNetBSD_x86::GetYMMSplitReg(uint32_t reg) {
  auto xst = reinterpret_cast<xstate *>(m_xstate.data());
  if (!(xst->xs_rfbm & XCR0_SSE) || !(xst->xs_rfbm & XCR0_YMM_Hi128))
    return std::nullopt;

  uint32_t reg_index;
  switch (GetTargetArchitecture().GetMachine()) {
  case llvm::Triple::x86:
    reg_index = reg - registers::x86_32::id::ymm0;
    break;
  case llvm::Triple::x86_64:
    reg_index = reg - registers::x86_64::id::ymm0;
    break;
  default:
    llvm_unreachable("Unhandled target architecture.");
  }

  return YMMSplitPtr{&xst->xs_fxsave.fx_xmm[reg_index],
                     &xst->xs_ymm_hi128.xs_ymm[reg_index]};
}

#endif // defined(__i386__) || defined(__x86_64__)
