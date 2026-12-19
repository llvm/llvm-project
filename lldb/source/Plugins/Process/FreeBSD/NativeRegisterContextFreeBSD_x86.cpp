//===-- NativeRegisterContextFreeBSD_x86.cpp ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__i386__) || defined(__x86_64__)

#include "NativeRegisterContextFreeBSD_x86.h"
#include "lldb/Register/X86/XState.h"
#include "lldb/Register/X86_64/ID.h"
#include "lldb/Utility/ArchSpec.h"
#include <set>

#include "lldb/Register/X86_32/ID.h"

// clang-format off
#include <x86/fpu.h>
#include <x86/specialreg.h>
#include <cpuid.h>
// clang-format on

#include "lldb/Host/HostInfo.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Status.h"

#include "NativeProcessFreeBSD.h"
#include "lldb/Register/X86_32/FreeBSD.h"
#include "lldb/Register/X86_64/FreeBSD.h"
#include <optional>

using namespace lldb_private;
using FXSAVE = registers::x86::FXSAVE;
using namespace lldb_private::process_freebsd;

#define REG_CONTEXT_SIZE (GetBufferSize(registers::x86::buffer::GPR))

NativeRegisterContextFreeBSD *
NativeRegisterContextFreeBSD::CreateHostNativeRegisterContextFreeBSD(
    const ArchSpec &target_arch, NativeThreadFreeBSD &native_thread) {
  return new NativeRegisterContextFreeBSD_x86(target_arch, native_thread);
}

// NativeRegisterContextFreeBSD_x86 members.

static RegisterLayout CreateRegisterLayout(const ArchSpec &target_arch) {
  const bool host32 = HostInfo::GetArchitecture().GetAddressByteSize() == 4;
  if (target_arch.GetMachine() == llvm::Triple::x86) {
    registers::x86_32::freebsd::Config config;
    if (!host32)
      config.mode = registers::x86::GPRMode::Compat64;
    config.presentation = registers::x86::Presentation::Native;
    return llvm::cantFail(registers::x86_32::freebsd::CreateLayout(config));
  }
  assert(!host32 && target_arch.GetMachine() == llvm::Triple::x86_64 &&
         "unsupported native x86 target");
  registers::x86_64::freebsd::Config config;
  config.presentation = registers::x86::Presentation::Native;
  return llvm::cantFail(registers::x86_64::freebsd::CreateLayout(config));
}

NativeRegisterContextFreeBSD_x86::NativeRegisterContextFreeBSD_x86(
    const ArchSpec &target_arch, NativeThreadFreeBSD &native_thread)
    : NativeRegisterContext(native_thread, target_arch,
                            CreateRegisterLayout(target_arch)) {
  assert(m_gpr.size() == GetBufferSize(registers::x86::buffer::GPR));
}

std::optional<NativeRegisterContextFreeBSD_x86::RegSetKind>
NativeRegisterContextFreeBSD_x86::GetSetForNativeRegNum(
    uint32_t reg_num) const {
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

Status NativeRegisterContextFreeBSD_x86::ReadRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETREGS, m_thread.GetID(),
                                               m_gpr.data());
  case FPRegSet:
#if defined(__x86_64__)
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETFPREGS, m_thread.GetID(),
                                               m_fpr.data());
#else
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETXMMREGS, m_thread.GetID(),
                                               m_fpr.data());
#endif
  case DBRegSet:
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETDBREGS, m_thread.GetID(),
                                               m_dbr.data());
  case YMMRegSet:
  case MPXRegSet: {
    struct ptrace_xstate_info info;
    Status ret = NativeProcessFreeBSD::PtraceWrapper(
        PT_GETXSTATE_INFO, GetProcessPid(), &info, sizeof(info));
    if (!ret.Success())
      return ret;

    assert(info.xsave_mask & XFEATURE_ENABLED_X87);
    assert(info.xsave_mask & XFEATURE_ENABLED_SSE);

    m_xsave_offsets[YMMRegSet] = LLDB_INVALID_XSAVE_OFFSET;
    if (info.xsave_mask & XFEATURE_ENABLED_YMM_HI128) {
      uint32_t eax, ecx, edx;
      __get_cpuid_count(0x0D, 2, &eax, &m_xsave_offsets[YMMRegSet], &ecx, &edx);
    }

    m_xsave.resize(info.xsave_len);
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETXSTATE, GetProcessPid(),
                                               m_xsave.data(), m_xsave.size());
  }
  }
  llvm_unreachable("NativeRegisterContextFreeBSD_x86::ReadRegisterSet");
}

Status NativeRegisterContextFreeBSD_x86::WriteRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETREGS, m_thread.GetID(),
                                               m_gpr.data());
  case FPRegSet:
#if defined(__x86_64__)
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETFPREGS, m_thread.GetID(),
                                               m_fpr.data());
#else
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETXMMREGS, m_thread.GetID(),
                                               m_fpr.data());
#endif
  case DBRegSet:
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETDBREGS, m_thread.GetID(),
                                               m_dbr.data());
  case YMMRegSet:
  case MPXRegSet:
    // ReadRegisterSet() must always be called before WriteRegisterSet().
    assert(m_xsave.size() > 0);
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETXSTATE, GetProcessPid(),
                                               m_xsave.data(), m_xsave.size());
  }
  llvm_unreachable("NativeRegisterContextFreeBSD_x86::WriteRegisterSet");
}

llvm::Expected<RegisterValue>
NativeRegisterContextFreeBSD_x86::ReadRegister(RegisterID id) {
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

  uint8_t *fp = ymm ? m_xsave.data() : m_fpr.data();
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

llvm::Error NativeRegisterContextFreeBSD_x86::WriteRegister(
    RegisterID id, const RegisterValue &reg_value) {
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

  uint8_t *fp = ymm ? m_xsave.data() : m_fpr.data();
  if (auto error = WriteMappedRegister(
          descriptor->id, reg_value,
          {{registers::x86::buffer::GPR, m_gpr},
           {registers::x86::buffer::FPR, {fp, sizeof(FXSAVE)}},
           {registers::x86::buffer::Debug, m_dbr},
           {registers::x86::buffer::YMMHigh,
            {split ? static_cast<uint8_t *>(split->ymm_hi) : nullptr,
             split ? 256u : 0u}}}))
    return error;

  return WriteRegisterSet(*set).ToError();
}

Status NativeRegisterContextFreeBSD_x86::ReadAllRegisterValues(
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

Status NativeRegisterContextFreeBSD_x86::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  Status error;

  if (!data_sp) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextFreeBSD_x86::%s invalid data_sp provided",
        __FUNCTION__);
    return error;
  }

  if (data_sp->GetByteSize() != REG_CONTEXT_SIZE) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextFreeBSD_x86::%s data_sp contained mismatched "
        "data size, expected %zu, actual %" PRIu64,
        __FUNCTION__, REG_CONTEXT_SIZE, data_sp->GetByteSize());
    return error;
  }

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextFreeBSD_x86::%s "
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

llvm::Error NativeRegisterContextFreeBSD_x86::CopyHardwareWatchpointsFrom(
    NativeRegisterContextFreeBSD &source) {
  auto &r_source = static_cast<NativeRegisterContextFreeBSD_x86 &>(source);
  // NB: This implicitly reads the whole dbreg set.
  auto dr7 = r_source.ReadRegister(r_source.GetRegisterByName("dr7")->id);
  if (!dr7)
    return dr7.takeError();

  // Copy dbregs only if any watchpoints were set.
  if ((dr7->GetAsUInt64() & 0xFF) == 0)
    return llvm::Error::success();

  m_dbr = r_source.m_dbr;

  return WriteRegisterSet(DBRegSet).ToError();
}

std::optional<NativeRegisterContextFreeBSD_x86::YMMSplitPtr>
NativeRegisterContextFreeBSD_x86::GetYMMSplitReg(uint32_t reg) {
  uint32_t offset = m_xsave_offsets[YMMRegSet];
  if (offset == LLDB_INVALID_XSAVE_OFFSET)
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

  auto *fpreg = reinterpret_cast<struct savexmm_ymm *>(m_xsave.data());
  auto *ymmreg = reinterpret_cast<struct ymmacc *>(m_xsave.data() + offset);

  return YMMSplitPtr{&fpreg->sv_xmm[reg_index], &ymmreg[reg_index]};
}

#endif // defined(__i386__) || defined(__x86_64__)
