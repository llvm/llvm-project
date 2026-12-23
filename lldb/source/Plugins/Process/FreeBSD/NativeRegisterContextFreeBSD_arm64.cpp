//===-- NativeRegisterContextFreeBSD_arm64.cpp ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__aarch64__)

#include "NativeRegisterContextFreeBSD_arm64.h"
#include "lldb/Register/ARM64/FreeBSD.h"

#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Status.h"

#include "Plugins/Process/FreeBSD/NativeProcessFreeBSD.h"
#include "Plugins/Process/POSIX/ProcessPOSIXLog.h"
#include "Plugins/Process/Utility/AuxVector.h"

// clang-format off
#include <sys/param.h>
#include <sys/ptrace.h>
#include <sys/types.h>
// clang-format on

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_freebsd;

static_assert(offsetof(reg, spsr) == 33 * 8);
static_assert(offsetof(fpreg, fp_sr) == 32 * 16);

NativeRegisterContextFreeBSD *
NativeRegisterContextFreeBSD::CreateHostNativeRegisterContextFreeBSD(
    const ArchSpec &target_arch, NativeThreadFreeBSD &native_thread) {
  return new NativeRegisterContextFreeBSD_arm64(target_arch, native_thread);
}

NativeRegisterContextFreeBSD_arm64::NativeRegisterContextFreeBSD_arm64(
    const ArchSpec &target_arch, NativeThreadFreeBSD &native_thread)
    : NativeRegisterContext(
          native_thread, target_arch,
          llvm::cantFail(registers::arm64::freebsd::CreateLayout(
              {target_arch.GetByteOrder(),
               native_thread.GetProcess()
                   .GetAuxValue(AuxVector::AUXV_FREEBSD_AT_HWCAP)
                   .value_or(0),
               native_thread.GetProcess()
                   .GetAuxValue(AuxVector::AUXV_AT_HWCAP2)
                   .value_or(0)}))),
      m_read_dbreg(false) {}

Status
NativeRegisterContextFreeBSD_arm64::ReadRegisterSet(RegisterBufferID set) {
  switch (set) {
  case registers::arm64::freebsd::buffer::GPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETREGS, m_thread.GetID(),
                                               &m_gpr);
  case registers::arm64::freebsd::buffer::FPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  return Status::FromErrorString("unsupported register buffer");
}

Status
NativeRegisterContextFreeBSD_arm64::WriteRegisterSet(RegisterBufferID set) {
  switch (set) {
  case registers::arm64::freebsd::buffer::GPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETREGS, m_thread.GetID(),
                                               &m_gpr);
  case registers::arm64::freebsd::buffer::FPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  return Status::FromErrorString("unsupported register buffer");
}

llvm::Expected<RegisterValue>
NativeRegisterContextFreeBSD_arm64::ReadRegister(RegisterID id) {
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  auto required = GetLayout().GetRequiredBuffers(descriptor->id,
                                                 RegisterLayout::Access::Read);
  if (!required)
    return required.takeError();

  for (RegisterBufferID buffer : *required) {
    if (Status status = ReadRegisterSet(buffer); status.Fail())
      return status.ToError();
  }

  auto value = ReadMappedRegister(
      descriptor->id,
      {{registers::arm64::freebsd::buffer::GPR,
        {reinterpret_cast<const uint8_t *>(&m_gpr), sizeof(m_gpr)}},
       {registers::arm64::freebsd::buffer::FPR,
        {reinterpret_cast<const uint8_t *>(&m_fpr), sizeof(m_fpr)}}});

  return value;
}

llvm::Error NativeRegisterContextFreeBSD_arm64::WriteRegister(
    RegisterID id, const RegisterValue &reg_value) {
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  auto required = GetLayout().GetRequiredBuffers(descriptor->id,
                                                 RegisterLayout::Access::Write);
  if (!required)
    return required.takeError();

  for (RegisterBufferID buffer : *required) {
    if (Status status = ReadRegisterSet(buffer); status.Fail())
      return status.ToError();
  }

  if (auto error = WriteMappedRegister(
          descriptor->id, reg_value,
          {{registers::arm64::freebsd::buffer::GPR,
            {reinterpret_cast<uint8_t *>(&m_gpr), sizeof(m_gpr)}},
           {registers::arm64::freebsd::buffer::FPR,
            {reinterpret_cast<uint8_t *>(&m_fpr), sizeof(m_fpr)}}}))
    return error;

  for (RegisterBufferID buffer : *required) {
    if (Status status = WriteRegisterSet(buffer); status.Fail())
      return status.ToError();
  }

  return llvm::Error::success();
}

Status NativeRegisterContextFreeBSD_arm64::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error = ReadRegisterSet(registers::arm64::freebsd::buffer::GPR);
  if (error.Fail())
    return error;

  error = ReadRegisterSet(registers::arm64::freebsd::buffer::FPR);
  if (error.Fail())
    return error;

  data_sp = std::make_shared<DataBufferHeap>(sizeof(m_gpr) + sizeof(m_fpr), 0);
  std::memcpy(data_sp->GetBytes(), &m_gpr, sizeof(m_gpr));
  std::memcpy(data_sp->GetBytes() + sizeof(m_gpr), &m_fpr, sizeof(m_fpr));

  return Status();
}

Status NativeRegisterContextFreeBSD_arm64::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  if (!data_sp || data_sp->GetByteSize() != sizeof(m_gpr) + sizeof(m_fpr))
    return Status::FromErrorString("invalid private register checkpoint");

  std::memcpy(&m_gpr, data_sp->GetBytes(), sizeof(m_gpr));
  std::memcpy(&m_fpr, data_sp->GetBytes() + sizeof(m_gpr), sizeof(m_fpr));

  Status error = WriteRegisterSet(registers::arm64::freebsd::buffer::GPR);
  if (error.Fail())
    return error;

  return WriteRegisterSet(registers::arm64::freebsd::buffer::FPR);
}

llvm::Error NativeRegisterContextFreeBSD_arm64::CopyHardwareWatchpointsFrom(
    NativeRegisterContextFreeBSD &source) {
  auto &r_source = static_cast<NativeRegisterContextFreeBSD_arm64 &>(source);
  llvm::Error error = r_source.ReadHardwareDebugInfo();
  if (error)
    return error;

  m_dbreg = r_source.m_dbreg;
  m_hbp_regs = r_source.m_hbp_regs;
  m_hwp_regs = r_source.m_hwp_regs;
  m_max_hbp_supported = r_source.m_max_hbp_supported;
  m_max_hwp_supported = r_source.m_max_hwp_supported;
  m_read_dbreg = true;

  // on FreeBSD this writes both breakpoints and watchpoints
  return WriteHardwareDebugRegs(eDREGTypeWATCH);
}

llvm::Error NativeRegisterContextFreeBSD_arm64::ReadHardwareDebugInfo() {
  Log *log = GetLog(POSIXLog::Registers);

  // we're fully stateful, so no need to reread control registers ever
  if (m_read_dbreg)
    return llvm::Error::success();

  Status res = NativeProcessFreeBSD::PtraceWrapper(PT_GETDBREGS,
                                                   m_thread.GetID(), &m_dbreg);
  if (res.Fail())
    return res.ToError();

  LLDB_LOG(log, "m_dbreg read: debug_ver={0}, nbkpts={1}, nwtpts={2}",
           m_dbreg.db_debug_ver, m_dbreg.db_nbkpts, m_dbreg.db_nwtpts);
  m_max_hbp_supported = m_dbreg.db_nbkpts;
  m_max_hwp_supported = m_dbreg.db_nwtpts;
  assert(m_max_hbp_supported <= m_hbp_regs.size());
  assert(m_max_hwp_supported <= m_hwp_regs.size());

  m_read_dbreg = true;
  return llvm::Error::success();
}

llvm::Error
NativeRegisterContextFreeBSD_arm64::WriteHardwareDebugRegs(DREGType) {
  assert(m_read_dbreg && "dbregs must be read before writing them back");

  // copy data from m_*_regs to m_dbreg before writing it back
  for (uint32_t i = 0; i < m_max_hbp_supported; i++) {
    m_dbreg.db_breakregs[i].dbr_addr = m_hbp_regs[i].address;
    m_dbreg.db_breakregs[i].dbr_ctrl = m_hbp_regs[i].control;
  }
  for (uint32_t i = 0; i < m_max_hwp_supported; i++) {
    m_dbreg.db_watchregs[i].dbw_addr = m_hwp_regs[i].address;
    m_dbreg.db_watchregs[i].dbw_ctrl = m_hwp_regs[i].control;
  }

  return NativeProcessFreeBSD::PtraceWrapper(PT_SETDBREGS, m_thread.GetID(),
                                             &m_dbreg)
      .ToError();
}

#endif // defined (__aarch64__)
