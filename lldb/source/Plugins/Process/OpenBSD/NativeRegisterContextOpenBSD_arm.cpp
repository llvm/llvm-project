//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__arm__)

#include "NativeRegisterContextOpenBSD_arm.h"

#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/Status.h"
#include "llvm/Support/ErrorHandling.h"

#include "Plugins/Process/OpenBSD/NativeProcessOpenBSD.h"
#include "Register/Common/RegisterInfo_arm.h"

// clang-format off
#include <sys/types.h>
#include <sys/ptrace.h>
// clang-format on

#include <cinttypes>
#include <cstddef>
#include <cstring>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_openbsd;

// The registers are accessed by their RegisterInfo byte_offset, which is only
// correct if OpenBSD's structures match LLDB's.
static_assert(sizeof(struct reg) == sizeof(RegisterInfo_arm::GPR));
static_assert(offsetof(struct reg, r) == offsetof(RegisterInfo_arm::GPR, r));
static_assert(offsetof(struct reg, r_sp) ==
              offsetof(RegisterInfo_arm::GPR, r[13]));
static_assert(offsetof(struct reg, r_lr) ==
              offsetof(RegisterInfo_arm::GPR, r[14]));
static_assert(offsetof(struct reg, r_pc) ==
              offsetof(RegisterInfo_arm::GPR, r[15]));
static_assert(offsetof(struct reg, r_cpsr) ==
              offsetof(RegisterInfo_arm::GPR, cpsr));
static_assert(sizeof(struct fpreg) == sizeof(RegisterInfo_arm::FPU));
static_assert(offsetof(struct fpreg, fp_reg) ==
              offsetof(RegisterInfo_arm::FPU, floats));
static_assert(offsetof(struct fpreg, fp_scr) ==
              offsetof(RegisterInfo_arm::FPU, fpscr));

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  return std::make_unique<NativeRegisterContextOpenBSD_arm>(target_arch,
                                                            native_thread);
}

NativeRegisterContextOpenBSD_arm::NativeRegisterContextOpenBSD_arm(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread)
    : NativeRegisterContextOpenBSD(native_thread,
                                   new RegisterInfo_arm(target_arch)),
      m_reg_data() {}

RegisterInfo_arm &NativeRegisterContextOpenBSD_arm::GetRegisterInfo() const {
  return static_cast<RegisterInfo_arm &>(*m_register_info_interface_up);
}

uint32_t NativeRegisterContextOpenBSD_arm::GetRegisterSetCount() const {
  return GetRegisterInfo().GetRegisterSetCount();
}

const RegisterSet *
NativeRegisterContextOpenBSD_arm::GetRegisterSet(uint32_t set_index) const {
  return GetRegisterInfo().GetRegisterSet(set_index);
}

uint32_t NativeRegisterContextOpenBSD_arm::GetUserRegisterCount() const {
  uint32_t count = 0;
  for (uint32_t set_index = 0; set_index < GetRegisterSetCount(); ++set_index)
    count += GetRegisterSet(set_index)->num_registers;
  return count;
}

Status NativeRegisterContextOpenBSD_arm::ReadRegisterSet(uint32_t set) {
  switch (set) {
  case RegisterInfo_arm::GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETREGS, m_thread.GetID(),
                                               m_reg_data.data());
  case RegisterInfo_arm::FPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(
        PT_GETFPREGS, m_thread.GetID(),
        m_reg_data.data() + sizeof(RegisterInfo_arm::GPR));
  }

  return Status::FromErrorStringWithFormat("unrecognized register set %u", set);
}

Status NativeRegisterContextOpenBSD_arm::WriteRegisterSet(uint32_t set) {
  switch (set) {
  case RegisterInfo_arm::GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETREGS, m_thread.GetID(),
                                               m_reg_data.data());
  case RegisterInfo_arm::FPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(
        PT_SETFPREGS, m_thread.GetID(),
        m_reg_data.data() + sizeof(RegisterInfo_arm::GPR));
  }

  return Status::FromErrorStringWithFormat("unrecognized register set %u", set);
}

Status
NativeRegisterContextOpenBSD_arm::ReadRegister(const RegisterInfo *reg_info,
                                               RegisterValue &reg_value) {
  if (!reg_info)
    return Status::FromErrorString("reg_info NULL");

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg == LLDB_INVALID_REGNUM)
    return Status::FromErrorStringWithFormat(
        "no lldb regnum for %s",
        reg_info->name ? reg_info->name : "<unknown register>");

  uint32_t set = GetRegisterInfo().GetRegisterSetFromRegisterIndex(reg);
  Status error = ReadRegisterSet(set);
  if (error.Fail())
    return error;

  assert(reg_info->byte_offset + reg_info->byte_size <= m_reg_data.size());
  reg_value.SetBytes(m_reg_data.data() + reg_info->byte_offset,
                     reg_info->byte_size, endian::InlHostByteOrder());
  return error;
}

Status NativeRegisterContextOpenBSD_arm::WriteRegister(
    const RegisterInfo *reg_info, const RegisterValue &reg_value) {
  if (!reg_info)
    return Status::FromErrorString("reg_info NULL");

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg == LLDB_INVALID_REGNUM)
    return Status::FromErrorStringWithFormat(
        "no lldb regnum for %s",
        reg_info->name ? reg_info->name : "<unknown register>");

  uint32_t set = GetRegisterInfo().GetRegisterSetFromRegisterIndex(reg);
  Status error = ReadRegisterSet(set);
  if (error.Fail())
    return error;

  if (reg_value.GetByteSize() != reg_info->byte_size)
    return Status::FromErrorStringWithFormat(
        "value for register \"%s\" has the wrong size, expected %" PRIu32
        ", actual %" PRIu32,
        reg_info->name, reg_info->byte_size, reg_value.GetByteSize());

  assert(reg_info->byte_offset + reg_info->byte_size <= m_reg_data.size());
  ::memcpy(m_reg_data.data() + reg_info->byte_offset, reg_value.GetBytes(),
           reg_info->byte_size);

  return WriteRegisterSet(set);
}

Status NativeRegisterContextOpenBSD_arm::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error = ReadRegisterSet(RegisterInfo_arm::GPRegSet);
  if (error.Fail())
    return error;

  error = ReadRegisterSet(RegisterInfo_arm::FPRegSet);
  if (error.Fail())
    return error;

  data_sp.reset(new DataBufferHeap(m_reg_data.size(), 0));
  uint8_t *dst = data_sp->GetBytes();
  ::memcpy(dst, m_reg_data.data(), m_reg_data.size());

  return error;
}

Status NativeRegisterContextOpenBSD_arm::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  if (!data_sp)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_arm::%s invalid data_sp provided",
        __FUNCTION__);

  if (data_sp->GetByteSize() != m_reg_data.size())
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_arm::%s data_sp contained mismatched "
        "data size, expected %zu, actual %" PRIu64,
        __FUNCTION__, m_reg_data.size(), data_sp->GetByteSize());

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_arm::%s "
        "DataBuffer::GetBytes() returned a null pointer",
        __FUNCTION__);

  ::memcpy(m_reg_data.data(), src, m_reg_data.size());

  Status error = WriteRegisterSet(RegisterInfo_arm::GPRegSet);
  if (error.Fail())
    return error;

  return WriteRegisterSet(RegisterInfo_arm::FPRegSet);
}

#endif // defined(__arm__)
