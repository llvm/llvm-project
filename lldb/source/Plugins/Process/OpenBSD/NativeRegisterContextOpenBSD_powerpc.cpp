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
#include "Register/Arch/lldb-ppc64-register-enums.h"
#include "Register/Common/RegisterInfo_ppc64.h"

// clang-format off
#include <sys/types.h>
#include <sys/ptrace.h>
// clang-format on

#include <cinttypes>
#include <cstring>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_openbsd;

static const uint32_t g_gpr_regnums_ppc[] = {
    gpr_r0_ppc64,       gpr_r1_ppc64,  gpr_r2_ppc64,  gpr_r3_ppc64,
    gpr_r4_ppc64,       gpr_r5_ppc64,  gpr_r6_ppc64,  gpr_r7_ppc64,
    gpr_r8_ppc64,       gpr_r9_ppc64,  gpr_r10_ppc64, gpr_r11_ppc64,
    gpr_r12_ppc64,      gpr_r13_ppc64, gpr_r14_ppc64, gpr_r15_ppc64,
    gpr_r16_ppc64,      gpr_r17_ppc64, gpr_r18_ppc64, gpr_r19_ppc64,
    gpr_r20_ppc64,      gpr_r21_ppc64, gpr_r22_ppc64, gpr_r23_ppc64,
    gpr_r24_ppc64,      gpr_r25_ppc64, gpr_r26_ppc64, gpr_r27_ppc64,
    gpr_r28_ppc64,      gpr_r29_ppc64, gpr_r30_ppc64, gpr_r31_ppc64,
    gpr_cr_ppc64,       gpr_msr_ppc64, gpr_xer_ppc64, gpr_lr_ppc64,
    gpr_ctr_ppc64,      gpr_pc_ppc64,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

static const uint32_t g_fpr_regnums_ppc[] = {
    fpr_f0_ppc64,       fpr_f1_ppc64,  fpr_f2_ppc64,  fpr_f3_ppc64,
    fpr_f4_ppc64,       fpr_f5_ppc64,  fpr_f6_ppc64,  fpr_f7_ppc64,
    fpr_f8_ppc64,       fpr_f9_ppc64,  fpr_f10_ppc64, fpr_f11_ppc64,
    fpr_f12_ppc64,      fpr_f13_ppc64, fpr_f14_ppc64, fpr_f15_ppc64,
    fpr_f16_ppc64,      fpr_f17_ppc64, fpr_f18_ppc64, fpr_f19_ppc64,
    fpr_f20_ppc64,      fpr_f21_ppc64, fpr_f22_ppc64, fpr_f23_ppc64,
    fpr_f24_ppc64,      fpr_f25_ppc64, fpr_f26_ppc64, fpr_f27_ppc64,
    fpr_f28_ppc64,      fpr_f29_ppc64, fpr_f30_ppc64, fpr_f31_ppc64,
    fpr_fpscr_ppc64,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

// OpenBSD/powerpc has no ptrace(2) request for the AltiVec registers, so only
// the GPRs and FP registers are provided. They come first in the register
// numbering, so the AltiVec and VSX register infos, which follow, are left
// out by GetUserRegisterCount().
static constexpr int k_num_register_sets = 2;

static const RegisterSet g_reg_sets_ppc[k_num_register_sets] = {
    {"General Purpose Registers", "gpr", k_num_gpr_registers_ppc64,
     g_gpr_regnums_ppc},
    {"Floating Point Registers", "fpr", k_num_fpr_registers_ppc64,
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
  if (reg_num >= k_first_gpr_ppc64 && reg_num <= k_last_gpr_ppc64)
    return GPRegSet;

  if (reg_num >= k_first_fpr_ppc64 && reg_num <= k_last_fpr_ppc64)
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
  if (reg_num >= gpr_r0_ppc64 && reg_num <= gpr_r31_ppc64)
    return reinterpret_cast<uint8_t *>(&m_gpr.gpr[reg_num - gpr_r0_ppc64]);

  // struct reg also has the FP registers, but they are taken from struct
  // fpreg, which has fpscr as well.
  if (reg_num >= fpr_f0_ppc64 && reg_num <= fpr_f31_ppc64)
    return reinterpret_cast<uint8_t *>(&m_fpr.fpr[reg_num - fpr_f0_ppc64]);

  // fpscr is 32 bits in struct fpreg but 64 bits in the register infos, so
  // ReadRegister() and WriteRegister() convert it instead of copying it.
  if (reg_num == fpr_fpscr_ppc64)
    return nullptr;

  switch (reg_num) {
  case gpr_cr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.cnd);
  case gpr_msr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.ps);
  case gpr_xer_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.xer);
  case gpr_lr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.lr);
  case gpr_ctr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.cnt);
  case gpr_pc_ppc64:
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
  if (!set || (!data && reg != fpr_fpscr_ppc64))
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is not in any register set", reg_info->name);

  Status error = ReadRegisterSet(*set);
  if (error.Fail())
    return error;

  // fpscr is 32 bits in struct fpreg.
  if (reg == fpr_fpscr_ppc64) {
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
  if (!set || (!data && reg != fpr_fpscr_ppc64))
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is not in any register set", reg_info->name);

  Status error = ReadRegisterSet(*set);
  if (error.Fail())
    return error;

  if (reg == fpr_fpscr_ppc64) {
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
