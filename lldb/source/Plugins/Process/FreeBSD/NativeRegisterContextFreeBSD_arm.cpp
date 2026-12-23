//===-- NativeRegisterContextFreeBSD_arm.cpp ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__arm__)

#include "NativeRegisterContextFreeBSD_arm.h"
#include "lldb/Register/ARM32/FreeBSD.h"

#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Status.h"

#include "Plugins/Process/FreeBSD/NativeProcessFreeBSD.h"

// clang-format off
#include <sys/param.h>
#include <sys/ptrace.h>
#include <sys/types.h>
// clang-format on

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_freebsd;

static_assert(sizeof(reg) == registers::arm32::freebsd::GPRSize);
static_assert(offsetof(vfp_state, fpscr) == 32 * 8);

NativeRegisterContextFreeBSD *
NativeRegisterContextFreeBSD::CreateHostNativeRegisterContextFreeBSD(
    const ArchSpec &target_arch, NativeThreadFreeBSD &native_thread) {
  return new NativeRegisterContextFreeBSD_arm(target_arch, native_thread);
}

NativeRegisterContextFreeBSD_arm::NativeRegisterContextFreeBSD_arm(
    const ArchSpec &target_arch, NativeThreadFreeBSD &native_thread)
    : NativeRegisterContext(
          native_thread, target_arch,
          llvm::cantFail(registers::arm32::freebsd::CreateLayout(
              {target_arch.GetByteOrder()}))) {}

Status NativeRegisterContextFreeBSD_arm::ReadRegisterSet(RegisterBufferID set) {
  switch (set) {
  case registers::arm32::freebsd::buffer::GPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETREGS, m_thread.GetID(),
                                               &m_gpr);
  case registers::arm32::freebsd::buffer::FPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_GETVFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  return Status::FromErrorString("unsupported register buffer");
}

Status
NativeRegisterContextFreeBSD_arm::WriteRegisterSet(RegisterBufferID set) {
  switch (set) {
  case registers::arm32::freebsd::buffer::GPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETREGS, m_thread.GetID(),
                                               &m_gpr);
  case registers::arm32::freebsd::buffer::FPR:
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETVFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  return Status::FromErrorString("unsupported register buffer");
}

llvm::Expected<RegisterValue>
NativeRegisterContextFreeBSD_arm::ReadRegister(RegisterID id) {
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
      {{registers::arm32::freebsd::buffer::GPR,
        {reinterpret_cast<const uint8_t *>(&m_gpr), sizeof(m_gpr)}},
       {registers::arm32::freebsd::buffer::FPR,
        {reinterpret_cast<const uint8_t *>(&m_fpr), sizeof(m_fpr)}}});

  return value;
}

llvm::Error NativeRegisterContextFreeBSD_arm::WriteRegister(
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
          {{registers::arm32::freebsd::buffer::GPR,
            {reinterpret_cast<uint8_t *>(&m_gpr), sizeof(m_gpr)}},
           {registers::arm32::freebsd::buffer::FPR,
            {reinterpret_cast<uint8_t *>(&m_fpr), sizeof(m_fpr)}}}))
    return error;

  for (RegisterBufferID buffer : *required) {
    if (Status status = WriteRegisterSet(buffer); status.Fail())
      return status.ToError();
  }

  return llvm::Error::success();
}

Status NativeRegisterContextFreeBSD_arm::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error = ReadRegisterSet(registers::arm32::freebsd::buffer::GPR);
  if (error.Fail())
    return error;

  error = ReadRegisterSet(registers::arm32::freebsd::buffer::FPR);
  if (error.Fail())
    return error;

  data_sp = std::make_shared<DataBufferHeap>(sizeof(m_gpr) + sizeof(m_fpr), 0);
  std::memcpy(data_sp->GetBytes(), &m_gpr, sizeof(m_gpr));
  std::memcpy(data_sp->GetBytes() + sizeof(m_gpr), &m_fpr, sizeof(m_fpr));

  return Status();
}

Status NativeRegisterContextFreeBSD_arm::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  if (!data_sp || data_sp->GetByteSize() != sizeof(m_gpr) + sizeof(m_fpr))
    return Status::FromErrorString("invalid private register checkpoint");

  std::memcpy(&m_gpr, data_sp->GetBytes(), sizeof(m_gpr));
  std::memcpy(&m_fpr, data_sp->GetBytes() + sizeof(m_gpr), sizeof(m_fpr));

  Status error = WriteRegisterSet(registers::arm32::freebsd::buffer::GPR);
  if (error.Fail())
    return error;

  return WriteRegisterSet(registers::arm32::freebsd::buffer::FPR);
}

llvm::Error NativeRegisterContextFreeBSD_arm::CopyHardwareWatchpointsFrom(
    NativeRegisterContextFreeBSD &source) {
  return llvm::Error::success();
}

#endif // defined (__arm__)
