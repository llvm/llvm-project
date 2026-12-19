//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc64__)

#include "NativeRegisterContextOpenBSD_powerpc64.h"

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

static const uint32_t g_gpr_regnums_ppc64[] = {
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

static const uint32_t g_fpr_regnums_ppc64[] = {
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

static const uint32_t g_vmx_regnums_ppc64[] = {
    vmx_vr0_ppc64,      vmx_vr1_ppc64,    vmx_vr2_ppc64,  vmx_vr3_ppc64,
    vmx_vr4_ppc64,      vmx_vr5_ppc64,    vmx_vr6_ppc64,  vmx_vr7_ppc64,
    vmx_vr8_ppc64,      vmx_vr9_ppc64,    vmx_vr10_ppc64, vmx_vr11_ppc64,
    vmx_vr12_ppc64,     vmx_vr13_ppc64,   vmx_vr14_ppc64, vmx_vr15_ppc64,
    vmx_vr16_ppc64,     vmx_vr17_ppc64,   vmx_vr18_ppc64, vmx_vr19_ppc64,
    vmx_vr20_ppc64,     vmx_vr21_ppc64,   vmx_vr22_ppc64, vmx_vr23_ppc64,
    vmx_vr24_ppc64,     vmx_vr25_ppc64,   vmx_vr26_ppc64, vmx_vr27_ppc64,
    vmx_vr28_ppc64,     vmx_vr29_ppc64,   vmx_vr30_ppc64, vmx_vr31_ppc64,
    vmx_vscr_ppc64,     vmx_vrsave_ppc64,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

static const uint32_t g_vsx_regnums_ppc64[] = {
    vsx_vs0_ppc64,      vsx_vs1_ppc64,  vsx_vs2_ppc64,  vsx_vs3_ppc64,
    vsx_vs4_ppc64,      vsx_vs5_ppc64,  vsx_vs6_ppc64,  vsx_vs7_ppc64,
    vsx_vs8_ppc64,      vsx_vs9_ppc64,  vsx_vs10_ppc64, vsx_vs11_ppc64,
    vsx_vs12_ppc64,     vsx_vs13_ppc64, vsx_vs14_ppc64, vsx_vs15_ppc64,
    vsx_vs16_ppc64,     vsx_vs17_ppc64, vsx_vs18_ppc64, vsx_vs19_ppc64,
    vsx_vs20_ppc64,     vsx_vs21_ppc64, vsx_vs22_ppc64, vsx_vs23_ppc64,
    vsx_vs24_ppc64,     vsx_vs25_ppc64, vsx_vs26_ppc64, vsx_vs27_ppc64,
    vsx_vs28_ppc64,     vsx_vs29_ppc64, vsx_vs30_ppc64, vsx_vs31_ppc64,
    vsx_vs32_ppc64,     vsx_vs33_ppc64, vsx_vs34_ppc64, vsx_vs35_ppc64,
    vsx_vs36_ppc64,     vsx_vs37_ppc64, vsx_vs38_ppc64, vsx_vs39_ppc64,
    vsx_vs40_ppc64,     vsx_vs41_ppc64, vsx_vs42_ppc64, vsx_vs43_ppc64,
    vsx_vs44_ppc64,     vsx_vs45_ppc64, vsx_vs46_ppc64, vsx_vs47_ppc64,
    vsx_vs48_ppc64,     vsx_vs49_ppc64, vsx_vs50_ppc64, vsx_vs51_ppc64,
    vsx_vs52_ppc64,     vsx_vs53_ppc64, vsx_vs54_ppc64, vsx_vs55_ppc64,
    vsx_vs56_ppc64,     vsx_vs57_ppc64, vsx_vs58_ppc64, vsx_vs59_ppc64,
    vsx_vs60_ppc64,     vsx_vs61_ppc64, vsx_vs62_ppc64, vsx_vs63_ppc64,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

// Number of register sets provided by this context.
static constexpr int k_num_register_sets = 4;

static const RegisterSet g_reg_sets_ppc64[k_num_register_sets] = {
    {"General Purpose Registers", "gpr", k_num_gpr_registers_ppc64,
     g_gpr_regnums_ppc64},
    {"Floating Point Registers", "fpr", k_num_fpr_registers_ppc64,
     g_fpr_regnums_ppc64},
    {"AltiVec/VMX Registers", "vmx", k_num_vmx_registers_ppc64,
     g_vmx_regnums_ppc64},
    {"VSX Registers", "vsx", k_num_vsx_registers_ppc64, g_vsx_regnums_ppc64},
};

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  return std::make_unique<NativeRegisterContextOpenBSD_powerpc64>(
      target_arch, native_thread);
}

NativeRegisterContextOpenBSD_powerpc64::NativeRegisterContextOpenBSD_powerpc64(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread)
    : NativeRegisterContextOpenBSD(native_thread,
                                   new RegisterInfo_ppc64(target_arch)),
      m_gpr(), m_fpr() {}

uint32_t NativeRegisterContextOpenBSD_powerpc64::GetRegisterSetCount() const {
  return k_num_register_sets;
}

const RegisterSet *NativeRegisterContextOpenBSD_powerpc64::GetRegisterSet(
    uint32_t set_index) const {
  if (set_index < k_num_register_sets)
    return &g_reg_sets_ppc64[set_index];

  return nullptr;
}

uint32_t NativeRegisterContextOpenBSD_powerpc64::GetUserRegisterCount() const {
  uint32_t count = 0;
  for (uint32_t set_index = 0; set_index < k_num_register_sets; ++set_index)
    count += g_reg_sets_ppc64[set_index].num_registers;
  return count;
}

std::optional<NativeRegisterContextOpenBSD_powerpc64::RegSetKind>
NativeRegisterContextOpenBSD_powerpc64::GetSetForNativeRegNum(
    uint32_t reg_num) const {
  if (reg_num >= k_first_gpr_ppc64 && reg_num <= k_last_gpr_ppc64)
    return GPRegSet;

  // The FP, AltiVec and VSX registers all come from struct fpreg.
  if (reg_num >= k_first_fpr_ppc64 && reg_num <= k_last_vsx_ppc64)
    return FPRegSet;

  return std::nullopt;
}

Status NativeRegisterContextOpenBSD_powerpc64::ReadRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETREGS, m_thread.GetID(),
                                               &m_gpr);
  case FPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  llvm_unreachable("NativeRegisterContextOpenBSD_powerpc64::ReadRegisterSet");
}

Status
NativeRegisterContextOpenBSD_powerpc64::WriteRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETREGS, m_thread.GetID(),
                                               &m_gpr);
  case FPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETFPREGS, m_thread.GetID(),
                                               &m_fpr);
  }
  llvm_unreachable("NativeRegisterContextOpenBSD_powerpc64::WriteRegisterSet");
}

// Returns where a register is kept in struct reg or struct fpreg.
uint8_t *
NativeRegisterContextOpenBSD_powerpc64::GetRegisterData(uint32_t reg_num) {
  if (reg_num >= gpr_r0_ppc64 && reg_num <= gpr_r31_ppc64)
    return reinterpret_cast<uint8_t *>(&m_gpr.r_reg[reg_num - gpr_r0_ppc64]);

  switch (reg_num) {
  case gpr_cr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_cr);
  case gpr_msr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_ps);
  case gpr_xer_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_xer);
  case gpr_lr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_lr);
  case gpr_ctr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_ctr);
  case gpr_pc_ppc64:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_pc);
  case fpr_fpscr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_fpscr);
  // vscr and vrsave are 32 bits, the low half of fp_vscr and fp_vrsave,
  // which is their second word as OpenBSD/powerpc64 is big-endian.
  case vmx_vscr_ppc64:
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_vscr) + sizeof(uint32_t);
  case vmx_vrsave_ppc64:
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_vrsave) + sizeof(uint32_t);
  }

  // f0 to f31 are the first doubleword of vs0 to vs31.
  if (reg_num >= fpr_f0_ppc64 && reg_num <= fpr_f31_ppc64)
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_vsx[reg_num - fpr_f0_ppc64]);

  // vr0 to vr31 are vs32 to vs63.
  if (reg_num >= vmx_vr0_ppc64 && reg_num <= vmx_vr31_ppc64)
    return reinterpret_cast<uint8_t *>(
        &m_fpr.fp_vsx[32 + reg_num - vmx_vr0_ppc64]);

  if (reg_num >= vsx_vs0_ppc64 && reg_num <= vsx_vs63_ppc64)
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_vsx[reg_num - vsx_vs0_ppc64]);

  return nullptr;
}

Status NativeRegisterContextOpenBSD_powerpc64::ReadRegister(
    const RegisterInfo *reg_info, RegisterValue &reg_value) {
  if (!reg_info)
    return Status::FromErrorString("reg_info NULL");

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg == LLDB_INVALID_REGNUM)
    return Status::FromErrorStringWithFormat(
        "no lldb regnum for %s",
        reg_info->name ? reg_info->name : "<unknown register>");

  std::optional<RegSetKind> set = GetSetForNativeRegNum(reg);
  uint8_t *data = GetRegisterData(reg);
  if (!set || !data)
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is not in any register set", reg_info->name);

  Status error = ReadRegisterSet(*set);
  if (error.Fail())
    return error;

  reg_value.SetBytes(data, reg_info->byte_size, endian::InlHostByteOrder());
  return error;
}

Status NativeRegisterContextOpenBSD_powerpc64::WriteRegister(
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
  if (!set || !data)
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is not in any register set", reg_info->name);

  Status error = ReadRegisterSet(*set);
  if (error.Fail())
    return error;

  if (reg_value.GetByteSize() != reg_info->byte_size)
    return Status::FromErrorStringWithFormat(
        "value for register \"%s\" has the wrong size, expected %" PRIu32
        ", actual %" PRIu32,
        reg_info->name, reg_info->byte_size, reg_value.GetByteSize());

  ::memcpy(data, reg_value.GetBytes(), reg_info->byte_size);

  // The kernel only accepts the msr as it is, apart from the FP, AltiVec and
  // VSX enable bits, and returns EINVAL otherwise.
  return WriteRegisterSet(*set);
}

Status NativeRegisterContextOpenBSD_powerpc64::ReadAllRegisterValues(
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

Status NativeRegisterContextOpenBSD_powerpc64::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  if (!data_sp)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_powerpc64::%s invalid data_sp provided",
        __FUNCTION__);

  const size_t size = sizeof(m_gpr) + sizeof(m_fpr);
  if (data_sp->GetByteSize() != size)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_powerpc64::%s data_sp contained "
        "mismatched data size, expected %zu, actual %" PRIu64,
        __FUNCTION__, size, data_sp->GetByteSize());

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_powerpc64::%s "
        "DataBuffer::GetBytes() returned a null pointer",
        __FUNCTION__);

  ::memcpy(&m_gpr, src, sizeof(m_gpr));
  ::memcpy(&m_fpr, src + sizeof(m_gpr), sizeof(m_fpr));

  Status error = WriteRegisterSet(GPRegSet);
  if (error.Fail())
    return error;

  return WriteRegisterSet(FPRegSet);
}

#endif // defined(__powerpc64__)
