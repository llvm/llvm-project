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

static const uint32_t g_gpr_regnums_ppc64[] = {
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

static const uint32_t g_fpr_regnums_ppc64[] = {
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

static const uint32_t g_vmx_regnums_ppc64[] = {
    reg_ids::vmx_vr0,    reg_ids::vmx_vr1,  reg_ids::vmx_vr2,
    reg_ids::vmx_vr3,    reg_ids::vmx_vr4,  reg_ids::vmx_vr5,
    reg_ids::vmx_vr6,    reg_ids::vmx_vr7,  reg_ids::vmx_vr8,
    reg_ids::vmx_vr9,    reg_ids::vmx_vr10, reg_ids::vmx_vr11,
    reg_ids::vmx_vr12,   reg_ids::vmx_vr13, reg_ids::vmx_vr14,
    reg_ids::vmx_vr15,   reg_ids::vmx_vr16, reg_ids::vmx_vr17,
    reg_ids::vmx_vr18,   reg_ids::vmx_vr19, reg_ids::vmx_vr20,
    reg_ids::vmx_vr21,   reg_ids::vmx_vr22, reg_ids::vmx_vr23,
    reg_ids::vmx_vr24,   reg_ids::vmx_vr25, reg_ids::vmx_vr26,
    reg_ids::vmx_vr27,   reg_ids::vmx_vr28, reg_ids::vmx_vr29,
    reg_ids::vmx_vr30,   reg_ids::vmx_vr31, reg_ids::vmx_vscr,
    reg_ids::vmx_vrsave,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

static const uint32_t g_vsx_regnums_ppc64[] = {
    reg_ids::vsx_vs0,   reg_ids::vsx_vs1,  reg_ids::vsx_vs2,  reg_ids::vsx_vs3,
    reg_ids::vsx_vs4,   reg_ids::vsx_vs5,  reg_ids::vsx_vs6,  reg_ids::vsx_vs7,
    reg_ids::vsx_vs8,   reg_ids::vsx_vs9,  reg_ids::vsx_vs10, reg_ids::vsx_vs11,
    reg_ids::vsx_vs12,  reg_ids::vsx_vs13, reg_ids::vsx_vs14, reg_ids::vsx_vs15,
    reg_ids::vsx_vs16,  reg_ids::vsx_vs17, reg_ids::vsx_vs18, reg_ids::vsx_vs19,
    reg_ids::vsx_vs20,  reg_ids::vsx_vs21, reg_ids::vsx_vs22, reg_ids::vsx_vs23,
    reg_ids::vsx_vs24,  reg_ids::vsx_vs25, reg_ids::vsx_vs26, reg_ids::vsx_vs27,
    reg_ids::vsx_vs28,  reg_ids::vsx_vs29, reg_ids::vsx_vs30, reg_ids::vsx_vs31,
    reg_ids::vsx_vs32,  reg_ids::vsx_vs33, reg_ids::vsx_vs34, reg_ids::vsx_vs35,
    reg_ids::vsx_vs36,  reg_ids::vsx_vs37, reg_ids::vsx_vs38, reg_ids::vsx_vs39,
    reg_ids::vsx_vs40,  reg_ids::vsx_vs41, reg_ids::vsx_vs42, reg_ids::vsx_vs43,
    reg_ids::vsx_vs44,  reg_ids::vsx_vs45, reg_ids::vsx_vs46, reg_ids::vsx_vs47,
    reg_ids::vsx_vs48,  reg_ids::vsx_vs49, reg_ids::vsx_vs50, reg_ids::vsx_vs51,
    reg_ids::vsx_vs52,  reg_ids::vsx_vs53, reg_ids::vsx_vs54, reg_ids::vsx_vs55,
    reg_ids::vsx_vs56,  reg_ids::vsx_vs57, reg_ids::vsx_vs58, reg_ids::vsx_vs59,
    reg_ids::vsx_vs60,  reg_ids::vsx_vs61, reg_ids::vsx_vs62, reg_ids::vsx_vs63,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

// Number of register sets provided by this context.
static constexpr int k_num_register_sets = 4;

static const RegisterSet g_reg_sets_ppc64[k_num_register_sets] = {
    {"General Purpose Registers", "gpr", reg_ids::k_num_gpr_registers,
     g_gpr_regnums_ppc64},
    {"Floating Point Registers", "fpr", reg_ids::k_num_fpr_registers,
     g_fpr_regnums_ppc64},
    {"AltiVec/VMX Registers", "vmx", reg_ids::k_num_vmx_registers,
     g_vmx_regnums_ppc64},
    {"VSX Registers", "vsx", reg_ids::k_num_vsx_registers, g_vsx_regnums_ppc64},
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
  if (reg_num >= reg_ids::k_first_gpr && reg_num <= reg_ids::k_last_gpr)
    return GPRegSet;

  // The FP, AltiVec and VSX registers all come from struct fpreg.
  if (reg_num >= reg_ids::k_first_fpr && reg_num <= reg_ids::k_last_vsx)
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
  if (reg_num >= reg_ids::gpr_r0 && reg_num <= reg_ids::gpr_r31)
    return reinterpret_cast<uint8_t *>(&m_gpr.r_reg[reg_num - reg_ids::gpr_r0]);

  switch (reg_num) {
  case reg_ids::gpr_cr:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_cr);
  case reg_ids::gpr_msr:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_ps);
  case reg_ids::gpr_xer:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_xer);
  case reg_ids::gpr_lr:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_lr);
  case reg_ids::gpr_ctr:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_ctr);
  case reg_ids::gpr_pc:
    return reinterpret_cast<uint8_t *>(&m_gpr.r_pc);
  case reg_ids::fpr_fpscr:
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_fpscr);
  // vscr and vrsave are 32 bits, the low half of fp_vscr and fp_vrsave,
  // which is their second word as OpenBSD/powerpc64 is big-endian.
  case reg_ids::vmx_vscr:
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_vscr) + sizeof(uint32_t);
  case reg_ids::vmx_vrsave:
    return reinterpret_cast<uint8_t *>(&m_fpr.fp_vrsave) + sizeof(uint32_t);
  }

  // f0 to f31 are the first doubleword of vs0 to vs31.
  if (reg_num >= reg_ids::fpr_f0 && reg_num <= reg_ids::fpr_f31)
    return reinterpret_cast<uint8_t *>(
        &m_fpr.fp_vsx[reg_num - reg_ids::fpr_f0]);

  // vr0 to vr31 are vs32 to vs63.
  if (reg_num >= reg_ids::vmx_vr0 && reg_num <= reg_ids::vmx_vr31)
    return reinterpret_cast<uint8_t *>(
        &m_fpr.fp_vsx[32 + reg_num - reg_ids::vmx_vr0]);

  if (reg_num >= reg_ids::vsx_vs0 && reg_num <= reg_ids::vsx_vs63)
    return reinterpret_cast<uint8_t *>(
        &m_fpr.fp_vsx[reg_num - reg_ids::vsx_vs0]);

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
