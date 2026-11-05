//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc__) && !defined(__powerpc64__)

#include "NativeRegisterContextOpenBSD_powerpc.h"

#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/Status.h"
#include "llvm/Support/ErrorHandling.h"

#include "Plugins/Process/OpenBSD/NativeProcessOpenBSD.h"
#include "Register/Common/RegisterInfo_ppc64.h"
#include "lldb/Register/PPC64/ID.h"

// clang-format off
#include <sys/types.h>
#include <sys/ptrace.h>
// clang-format on

#include <cinttypes>
#include <cstring>

using namespace lldb;
namespace reg_ids = lldb_private::registers::ppc64::id;

using namespace lldb_private;
using namespace lldb_private::process_openbsd;

static const uint32_t g_gpr_regnums_ppc[] = {
    reg_ids::gpr_r0,    reg_ids::gpr_r1,  reg_ids::gpr_r2,  reg_ids::gpr_r3,
    reg_ids::gpr_r4,    reg_ids::gpr_r5,  reg_ids::gpr_r6,  reg_ids::gpr_r7,
    reg_ids::gpr_r8,    reg_ids::gpr_r9,  reg_ids::gpr_r10, reg_ids::gpr_r11,
    reg_ids::gpr_r12,   reg_ids::gpr_r13, reg_ids::gpr_r14, reg_ids::gpr_r15,
    reg_ids::gpr_r16,   reg_ids::gpr_r17, reg_ids::gpr_r18, reg_ids::gpr_r19,
    reg_ids::gpr_r20,   reg_ids::gpr_r21, reg_ids::gpr_r22, reg_ids::gpr_r23,
    reg_ids::gpr_r24,   reg_ids::gpr_r25, reg_ids::gpr_r26, reg_ids::gpr_r27,
    reg_ids::gpr_r28,   reg_ids::gpr_r29, reg_ids::gpr_r30, reg_ids::gpr_r31,
    reg_ids::gpr_cr,    reg_ids::gpr_msr, reg_ids::gpr_xer, reg_ids::gpr_lr,
    reg_ids::gpr_ctr,   reg_ids::gpr_pc,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

static const uint32_t g_fpr_regnums_ppc[] = {
    reg_ids::fpr_f0,    reg_ids::fpr_f1,  reg_ids::fpr_f2,  reg_ids::fpr_f3,
    reg_ids::fpr_f4,    reg_ids::fpr_f5,  reg_ids::fpr_f6,  reg_ids::fpr_f7,
    reg_ids::fpr_f8,    reg_ids::fpr_f9,  reg_ids::fpr_f10, reg_ids::fpr_f11,
    reg_ids::fpr_f12,   reg_ids::fpr_f13, reg_ids::fpr_f14, reg_ids::fpr_f15,
    reg_ids::fpr_f16,   reg_ids::fpr_f17, reg_ids::fpr_f18, reg_ids::fpr_f19,
    reg_ids::fpr_f20,   reg_ids::fpr_f21, reg_ids::fpr_f22, reg_ids::fpr_f23,
    reg_ids::fpr_f24,   reg_ids::fpr_f25, reg_ids::fpr_f26, reg_ids::fpr_f27,
    reg_ids::fpr_f28,   reg_ids::fpr_f29, reg_ids::fpr_f30, reg_ids::fpr_f31,
    reg_ids::fpr_fpscr,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

// OpenBSD/powerpc has no ptrace(2) request for the AltiVec registers, so only
// the GPRs and FP registers are provided. They come first in the register
// numbering, so the AltiVec and VSX register infos, which follow, are left
// out by GetUserRegisterCount().
static constexpr int k_num_register_sets = 2;

static const RegisterSet g_reg_sets_ppc[k_num_register_sets] = {
    {"General Purpose Registers", "gpr", reg_ids::k_num_gpr_registers,
     g_gpr_regnums_ppc},
    {"Floating Point Registers", "fpr", reg_ids::k_num_fpr_registers,
     g_fpr_regnums_ppc},
};

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  return std::make_unique<NativeRegisterContextOpenBSD_powerpc>(target_arch,
                                                                native_thread);
}

NativeRegisterContextOpenBSD_powerpc::NativeRegisterContextOpenBSD_powerpc(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread)
    : NativeRegisterContextOpenBSD(native_thread,
                                   new RegisterInfo_ppc64(target_arch)),
      m_gpr(), m_fpr() {}

uint32_t NativeRegisterContextOpenBSD_powerpc::GetRegisterSetCount() const {
  return k_num_register_sets;
}

const RegisterSet *
NativeRegisterContextOpenBSD_powerpc::GetRegisterSet(uint32_t set_index) const {
  if (set_index < k_num_register_sets)
    return &g_reg_sets_ppc[set_index];

  return nullptr;
}

uint32_t NativeRegisterContextOpenBSD_powerpc::GetUserRegisterCount() const {
  uint32_t count = 0;
  for (uint32_t set_index = 0; set_index < k_num_register_sets; ++set_index)
    count += g_reg_sets_ppc[set_index].num_registers;
  return count;
}

std::optional<NativeRegisterContextOpenBSD_powerpc::RegSetKind>
NativeRegisterContextOpenBSD_powerpc::GetSetForNativeRegNum(
    uint32_t reg_num) const {
  if (reg_num >= reg_ids::k_first_gpr && reg_num <= reg_ids::k_last_gpr)
    return GPRegSet;

  if (reg_num >= reg_ids::k_first_fpr && reg_num <= reg_ids::k_last_fpr)
    return FPRegSet;

  return std::nullopt;
}

Status NativeRegisterContextOpenBSD_powerpc::ReadRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETREGS, m_thread.GetID(),
                                               &m_gpr);
  case FPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  llvm_unreachable("NativeRegisterContextOpenBSD_powerpc::ReadRegisterSet");
}

Status NativeRegisterContextOpenBSD_powerpc::WriteRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETREGS, m_thread.GetID(),
                                               &m_gpr);
  case FPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  llvm_unreachable("NativeRegisterContextOpenBSD_powerpc::WriteRegisterSet");
}

// Returns where a register is kept in struct reg or struct fpreg, or nullptr
// if it is not kept there in the form the register infos give it.
uint8_t *
NativeRegisterContextOpenBSD_powerpc::GetRegisterData(uint32_t reg_num) {
  if (reg_num >= reg_ids::gpr_r0 && reg_num <= reg_ids::gpr_r31)
    return reinterpret_cast<uint8_t *>(&m_gpr.gpr[reg_num - reg_ids::gpr_r0]);

  // struct reg also has the FP registers, but they are taken from struct
  // fpreg, which has fpscr as well.
  if (reg_num >= reg_ids::fpr_f0 && reg_num <= reg_ids::fpr_f31)
    return reinterpret_cast<uint8_t *>(&m_fpr.fpr[reg_num - reg_ids::fpr_f0]);

  // fpscr is 32 bits in struct fpreg but 64 bits in the register infos, so
  // ReadRegister() and WriteRegister() convert it instead of copying it.
  if (reg_num == reg_ids::fpr_fpscr)
    return nullptr;

  switch (reg_num) {
  case reg_ids::gpr_cr:
    return reinterpret_cast<uint8_t *>(&m_gpr.cnd);
  case reg_ids::gpr_msr:
    return reinterpret_cast<uint8_t *>(&m_gpr.ps);
  case reg_ids::gpr_xer:
    return reinterpret_cast<uint8_t *>(&m_gpr.xer);
  case reg_ids::gpr_lr:
    return reinterpret_cast<uint8_t *>(&m_gpr.lr);
  case reg_ids::gpr_ctr:
    return reinterpret_cast<uint8_t *>(&m_gpr.cnt);
  case reg_ids::gpr_pc:
    return reinterpret_cast<uint8_t *>(&m_gpr.pc);
  }

  return nullptr;
}

Status
NativeRegisterContextOpenBSD_powerpc::ReadRegister(const RegisterInfo *reg_info,
                                                   RegisterValue &reg_value) {
  if (!reg_info)
    return Status::FromErrorString("reg_info NULL");

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg == LLDB_INVALID_REGNUM)
    return Status::FromErrorStringWithFormat(
        "no lldb regnum for %s",
        reg_info->name ? reg_info->name : "<unknown register>");

  std::optional<RegSetKind> set = GetSetForNativeRegNum(reg);
  uint8_t *data = GetRegisterData(reg);
  if (!set || (!data && reg != reg_ids::fpr_fpscr))
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is not in any register set", reg_info->name);

  Status error = ReadRegisterSet(*set);
  if (error.Fail())
    return error;

  // fpscr is 32 bits in struct fpreg.
  if (reg == reg_ids::fpr_fpscr) {
    reg_value.SetUInt64(m_fpr.fpscr);
    return error;
  }

  reg_value.SetBytes(data, reg_info->byte_size, endian::InlHostByteOrder());
  return error;
}

Status NativeRegisterContextOpenBSD_powerpc::WriteRegister(
    const RegisterInfo *reg_info, const RegisterValue &reg_value) {
  if (!reg_info)
    return Status::FromErrorString("reg_info NULL");

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg == LLDB_INVALID_REGNUM)
    return Status::FromErrorStringWithFormat(
        "no lldb regnum for %s",
        reg_info->name ? reg_info->name : "<unknown register>");

  std::optional<RegSetKind> set = GetSetForNativeRegNum(reg);
  uint8_t *data = GetRegisterData(reg);
  if (!set || (!data && reg != reg_ids::fpr_fpscr))
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is not in any register set", reg_info->name);

  Status error = ReadRegisterSet(*set);
  if (error.Fail())
    return error;

  if (reg == reg_ids::fpr_fpscr) {
    m_fpr.fpscr = reg_value.GetAsUInt64();
    return WriteRegisterSet(*set);
  }

  if (reg_value.GetByteSize() != reg_info->byte_size)
    return Status::FromErrorStringWithFormat(
        "value for register \"%s\" has the wrong size, expected %" PRIu32
        ", actual %" PRIu32,
        reg_info->name, reg_info->byte_size, reg_value.GetByteSize());

  ::memcpy(data, reg_value.GetBytes(), reg_info->byte_size);

  return WriteRegisterSet(*set);
}

Status NativeRegisterContextOpenBSD_powerpc::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error = ReadRegisterSet(GPRegSet);
  if (error.Fail())
    return error;

  error = ReadRegisterSet(FPRegSet);
  if (error.Fail())
    return error;

  data_sp.reset(new DataBufferHeap(sizeof(m_gpr) + sizeof(m_fpr), 0));
  uint8_t *dst = data_sp->GetBytes();
  ::memcpy(dst, &m_gpr, sizeof(m_gpr));
  ::memcpy(dst + sizeof(m_gpr), &m_fpr, sizeof(m_fpr));

  return error;
}

Status NativeRegisterContextOpenBSD_powerpc::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  if (!data_sp)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_powerpc::%s invalid data_sp provided",
        __FUNCTION__);

  const size_t size = sizeof(m_gpr) + sizeof(m_fpr);
  if (data_sp->GetByteSize() != size)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_powerpc::%s data_sp contained "
        "mismatched data size, expected %zu, actual %" PRIu64,
        __FUNCTION__, size, data_sp->GetByteSize());

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_powerpc::%s "
        "DataBuffer::GetBytes() returned a null pointer",
        __FUNCTION__);

  ::memcpy(&m_gpr, src, sizeof(m_gpr));
  ::memcpy(&m_fpr, src + sizeof(m_gpr), sizeof(m_fpr));

  // struct reg has its own copy of the FP registers, and PT_SETREGS writes
  // them as well. ReadAllRegisterValues() saved both copies at the same time,
  // so they hold the same values.
  Status error = WriteRegisterSet(GPRegSet);
  if (error.Fail())
    return error;

  return WriteRegisterSet(FPRegSet);
}

#endif // defined(__powerpc__) && !defined(__powerpc64__)
