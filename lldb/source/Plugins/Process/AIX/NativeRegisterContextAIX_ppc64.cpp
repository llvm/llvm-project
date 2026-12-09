//===-- NativeRegisterContextAIX_ppc64.cpp ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// This implementation is related to the OpenPOWER ABI for Power Architecture
// 64-bit ELF V2 ABI

#if defined(__powerpc64__)

#include "NativeRegisterContextAIX_ppc64.h"
#include "NativeThreadAIX.h"
#include "Register/Common/RegisterInfo_ppc64.h"
#include "lldb/Utility/RegisterValue.h"

#include "lldb/Host/common/NativeProcessProtocol.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/RegisterValue.h"
#include "lldb/Utility/Status.h"

#include "Plugins/Process/AIX/NativeProcessAIX.h"
#include "Plugins/Process/Linux/Procfs.h"
#include "Plugins/Process/POSIX/ProcessPOSIXLog.h"
#include "Register/Common/RegisterInfo_ppc64.h"

// System includes - They have to be included after framework includes because
// they define some macros which collide with variable names in other modules
#include <sys/socket.h>
#include <sys/reg.h>
#include <sys/ptrace.h>
#include <sys/ldr.h>

#define REG_CONTEXT_SIZE                                                       \
  (GetGPRSize() + GetFPRSize() + sizeof(m_vmx_ppc64) + sizeof(m_vsx_ppc64))
using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_aix;

static const uint32_t g_gpr_regnums_ppc64[] = {
    gpr_r0_ppc64,   gpr_r1_ppc64,  gpr_r2_ppc64,     gpr_r3_ppc64,
    gpr_r4_ppc64,   gpr_r5_ppc64,  gpr_r6_ppc64,     gpr_r7_ppc64,
    gpr_r8_ppc64,   gpr_r9_ppc64,  gpr_r10_ppc64,    gpr_r11_ppc64,
    gpr_r12_ppc64,  gpr_r13_ppc64, gpr_r14_ppc64,    gpr_r15_ppc64,
    gpr_r16_ppc64,  gpr_r17_ppc64, gpr_r18_ppc64,    gpr_r19_ppc64,
    gpr_r20_ppc64,  gpr_r21_ppc64, gpr_r22_ppc64,    gpr_r23_ppc64,
    gpr_r24_ppc64,  gpr_r25_ppc64, gpr_r26_ppc64,    gpr_r27_ppc64,
    gpr_r28_ppc64,  gpr_r29_ppc64, gpr_r30_ppc64,    gpr_r31_ppc64,
    gpr_cr_ppc64,   gpr_msr_ppc64, gpr_xer_ppc64,    gpr_lr_ppc64,
    gpr_ctr_ppc64,  gpr_pc_ppc64, 
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

static const uint32_t g_fpr_regnums_ppc64[] = {
    fpr_f0_ppc64,    fpr_f1_ppc64,  fpr_f2_ppc64,  fpr_f3_ppc64,
    fpr_f4_ppc64,    fpr_f5_ppc64,  fpr_f6_ppc64,  fpr_f7_ppc64,
    fpr_f8_ppc64,    fpr_f9_ppc64,  fpr_f10_ppc64, fpr_f11_ppc64,
    fpr_f12_ppc64,   fpr_f13_ppc64, fpr_f14_ppc64, fpr_f15_ppc64,
    fpr_f16_ppc64,   fpr_f17_ppc64, fpr_f18_ppc64, fpr_f19_ppc64,
    fpr_f20_ppc64,   fpr_f21_ppc64, fpr_f22_ppc64, fpr_f23_ppc64,
    fpr_f24_ppc64,   fpr_f25_ppc64, fpr_f26_ppc64, fpr_f27_ppc64,
    fpr_f28_ppc64,   fpr_f29_ppc64, fpr_f30_ppc64, fpr_f31_ppc64,
    fpr_fpscr_ppc64,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

static const uint32_t g_vmx_regnums_ppc64[] = {
    vmx_vr0_ppc64,  vmx_vr1_ppc64,    vmx_vr2_ppc64,  vmx_vr3_ppc64,
    vmx_vr4_ppc64,  vmx_vr5_ppc64,    vmx_vr6_ppc64,  vmx_vr7_ppc64,
    vmx_vr8_ppc64,  vmx_vr9_ppc64,    vmx_vr10_ppc64, vmx_vr11_ppc64,
    vmx_vr12_ppc64, vmx_vr13_ppc64,   vmx_vr14_ppc64, vmx_vr15_ppc64,
    vmx_vr16_ppc64, vmx_vr17_ppc64,   vmx_vr18_ppc64, vmx_vr19_ppc64,
    vmx_vr20_ppc64, vmx_vr21_ppc64,   vmx_vr22_ppc64, vmx_vr23_ppc64,
    vmx_vr24_ppc64, vmx_vr25_ppc64,   vmx_vr26_ppc64, vmx_vr27_ppc64,
    vmx_vr28_ppc64, vmx_vr29_ppc64,   vmx_vr30_ppc64, vmx_vr31_ppc64,
    vmx_vscr_ppc64, vmx_vrsave_ppc64,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};

static const uint32_t g_vsx_regnums_ppc64[] = {
    vsx_vs0_ppc64,  vsx_vs1_ppc64,  vsx_vs2_ppc64,  vsx_vs3_ppc64,
    vsx_vs4_ppc64,  vsx_vs5_ppc64,  vsx_vs6_ppc64,  vsx_vs7_ppc64,
    vsx_vs8_ppc64,  vsx_vs9_ppc64,  vsx_vs10_ppc64, vsx_vs11_ppc64,
    vsx_vs12_ppc64, vsx_vs13_ppc64, vsx_vs14_ppc64, vsx_vs15_ppc64,
    vsx_vs16_ppc64, vsx_vs17_ppc64, vsx_vs18_ppc64, vsx_vs19_ppc64,
    vsx_vs20_ppc64, vsx_vs21_ppc64, vsx_vs22_ppc64, vsx_vs23_ppc64,
    vsx_vs24_ppc64, vsx_vs25_ppc64, vsx_vs26_ppc64, vsx_vs27_ppc64,
    vsx_vs28_ppc64, vsx_vs29_ppc64, vsx_vs30_ppc64, vsx_vs31_ppc64,
    vsx_vs32_ppc64, vsx_vs33_ppc64, vsx_vs34_ppc64, vsx_vs35_ppc64,
    vsx_vs36_ppc64, vsx_vs37_ppc64, vsx_vs38_ppc64, vsx_vs39_ppc64,
    vsx_vs40_ppc64, vsx_vs41_ppc64, vsx_vs42_ppc64, vsx_vs43_ppc64,
    vsx_vs44_ppc64, vsx_vs45_ppc64, vsx_vs46_ppc64, vsx_vs47_ppc64,
    vsx_vs48_ppc64, vsx_vs49_ppc64, vsx_vs50_ppc64, vsx_vs51_ppc64,
    vsx_vs52_ppc64, vsx_vs53_ppc64, vsx_vs54_ppc64, vsx_vs55_ppc64,
    vsx_vs56_ppc64, vsx_vs57_ppc64, vsx_vs58_ppc64, vsx_vs59_ppc64,
    vsx_vs60_ppc64, vsx_vs61_ppc64, vsx_vs62_ppc64, vsx_vs63_ppc64,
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
    {"VSX Registers", "vsx", k_num_vsx_registers_ppc64,
     g_vsx_regnums_ppc64},
};

std::unique_ptr<NativeRegisterContextAIX>
NativeRegisterContextAIX::CreateHostNativeRegisterContextAIX(
    const ArchSpec &target_arch, NativeThreadAIX &native_thread) {
  switch (target_arch.GetMachine()) {
  case llvm::Triple::ppc:
  case llvm::Triple::ppc64:
    return std::make_unique<NativeRegisterContextAIX_ppc64>(target_arch,
                                                                 native_thread);
  default:
    llvm_unreachable("have no register context for architecture");
  }
}

NativeRegisterContextAIX_ppc64::NativeRegisterContextAIX_ppc64(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread)
    : NativeRegisterContextRegisterInfo(native_thread,
                                        new RegisterInfo_ppc64(target_arch)),
      NativeRegisterContextAIX(native_thread) {
  switch (target_arch.GetMachine()) {
      case llvm::Triple::ppc:
          m_gpr = &m_gpr_storage.gpr32;
          break;
      case llvm::Triple::ppc64:
          m_gpr = &m_gpr_storage.gpr64;
          break;
      default:
          llvm_unreachable("Unhandled target architecture.");
  }
  ::memset(&m_fpr_ppc64, 0, sizeof(m_fpr_ppc64));
  ::memset(&m_vmx_ppc64, 0, sizeof(m_vmx_ppc64));
  ::memset(&m_vsx_ppc64, 0, sizeof(m_vsx_ppc64));
  ::memset(&m_hwp_regs, 0, sizeof(m_hwp_regs));

  m_max_hwp_supported = 0;
  m_max_hbp_supported = 0;
  m_refresh_hwdebug_info = true;
}

uint32_t NativeRegisterContextAIX_ppc64::GetRegisterSetCount() const {
  return k_num_register_sets;
}

const RegisterSet *
NativeRegisterContextAIX_ppc64::GetRegisterSet(uint32_t set_index) const {
  if (set_index < k_num_register_sets)
    return &g_reg_sets_ppc64[set_index];

  return nullptr;
}

uint32_t NativeRegisterContextAIX_ppc64::GetUserRegisterCount() const {
  uint32_t count = 0;
  for (uint32_t set_index = 0; set_index < k_num_register_sets; ++set_index)
    count += g_reg_sets_ppc64[set_index].num_registers;
  return count;
}

Status NativeRegisterContextAIX_ppc64::ReadRegister(
    const RegisterInfo *reg_info, RegisterValue &reg_value) {
  Status error;

  if (!reg_info) {
    error.FromErrorString("reg_info NULL");
    return error;
  }

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];

  if (IsFPR(reg)) {
    error = ReadFPR();
    if (error.Fail())
      return error;

    // Get pointer to m_fpr_ppc64 variable and set the data from it.
    uint32_t fpr_offset = CalculateFprOffset(reg_info);
    assert(fpr_offset < sizeof m_fpr_ppc64);
    uint8_t *src = (uint8_t *)&m_fpr_ppc64 + fpr_offset;
    reg_value.SetFromMemoryData(*reg_info, src, reg_info->byte_size,
                                eByteOrderBig, error);
  } else if (IsVSX(reg)) {
    uint32_t vsx_offset = CalculateVsxOffset(reg_info);
    assert(vsx_offset < sizeof(m_vsx_ppc64));

    if (vsx_offset < sizeof(m_vsx_ppc64) / 2) {
      error = ReadVSX();
      if (error.Fail())
        return error;

      error = ReadFPR();
      if (error.Fail())
        return error;

      uint64_t value[2];
      uint8_t *dst, *src;
      dst = (uint8_t *)&value;
      src = (uint8_t *)&m_vsx_ppc64 + vsx_offset / 2;
      ::memcpy(dst, src, 8);
      dst += 8;
      src = (uint8_t *)&m_fpr_ppc64 + vsx_offset / 2;
      ::memcpy(dst, src, 8);
      reg_value.SetFromMemoryData(*reg_info, &value, reg_info->byte_size,
                                  eByteOrderBig, error);
    } else {
      error = ReadVMX();
      if (error.Fail())
        return error;

      // Get pointer to m_vmx_ppc64 variable and set the data from it.
      uint32_t vmx_offset = vsx_offset - sizeof(m_vsx_ppc64) / 2;
      uint8_t *src = (uint8_t *)&m_vmx_ppc64 + vmx_offset;
      reg_value.SetFromMemoryData(*reg_info, src, reg_info->byte_size,
                                  eByteOrderBig, error);
    }
  } else if (IsVMX(reg)) {
    error = ReadVMX();
    if (error.Fail())
      return error;

    // Get pointer to m_vmx_ppc64 variable and set the data from it.
    uint32_t vmx_offset = CalculateVmxOffset(reg_info);
    assert(vmx_offset < sizeof m_vmx_ppc64);
    uint8_t *src = (uint8_t *)&m_vmx_ppc64 + vmx_offset;
    reg_value.SetFromMemoryData(*reg_info, src, reg_info->byte_size,
                                eByteOrderBig, error);
  } else if (IsGPR(reg)) {
    error = ReadGPR();
    if (error.Fail())
      return error;

    const uint8_t *src = reinterpret_cast<const uint8_t *>(GetGPRBuffer()) + reg_info->byte_offset;
    reg_value.SetFromMemoryData(*reg_info, src, reg_info->byte_size,
                                eByteOrderBig, error);
  } else {
    return Status("failed - register wasn't recognized to be a GPR, FPR, VSX "
                  "or VMX, read strategy unknown");
  }

  return error;
}

Status NativeRegisterContextAIX_ppc64::WriteRegister(
    const RegisterInfo *reg_info, const RegisterValue &reg_value) {
  Status error;
  if (!reg_info)
    return Status("reg_info NULL");

  const uint32_t reg_index = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg_index == LLDB_INVALID_REGNUM)
    return Status::FromErrorStringWithFormat("no lldb regnum for %s", reg_info && reg_info->name
                                               ? reg_info->name
                                               : "<unknown register>");

  if (IsGPR(reg_index)) {
    error = ReadGPR();
    if (error.Fail())
      return error;

    uint8_t *dst = reinterpret_cast< uint8_t *>(GetGPRBuffer()) + reg_info->byte_offset;
    ::memcpy(dst, reg_value.GetBytes(), reg_value.GetByteSize());

    error = WriteGPR();
    if (error.Fail())
      return error;

    return Status();
  }

  if (IsFPR(reg_index)) {
    error = ReadFPR();
    if (error.Fail())
      return error;

    // Get pointer to m_fpr_ppc64 variable and set the data to it.
    uint32_t fpr_offset = CalculateFprOffset(reg_info);
    assert(fpr_offset < GetFPRSize());
    uint8_t *dst = (uint8_t *)&m_fpr_ppc64 + fpr_offset;
    ::memcpy(dst, reg_value.GetBytes(), reg_value.GetByteSize());

    error = WriteFPR();
    if (error.Fail())
      return error;

    return Status();
  }

  if (IsVMX(reg_index)) {
    error = ReadVMX();
    if (error.Fail())
      return error;

    // Get pointer to m_vmx_ppc64 variable and set the data to it.
    uint32_t vmx_offset = CalculateVmxOffset(reg_info);
    assert(vmx_offset < sizeof(m_vmx_ppc64));
    uint8_t *dst = (uint8_t *)&m_vmx_ppc64 + vmx_offset;
    ::memcpy(dst, reg_value.GetBytes(), reg_value.GetByteSize());

    error = WriteVMX();
    if (error.Fail())
      return error;

    return Status();
  }

  if (IsVSX(reg_index)) {
    uint32_t vsx_offset = CalculateVsxOffset(reg_info);
    assert(vsx_offset < sizeof(m_vsx_ppc64));

    if (vsx_offset < sizeof(m_vsx_ppc64) / 2) {
      error = ReadVSX();
      if (error.Fail())
        return error;

      error = ReadFPR();
      if (error.Fail())
        return error;

      uint64_t value[2];
      ::memcpy(value, reg_value.GetBytes(), 16);
      uint8_t *dst, *src;
      src = (uint8_t *)value;
      dst = (uint8_t *)&m_vsx_ppc64 + vsx_offset / 2;
      ::memcpy(dst, src, 8);
      src += 8;
      dst = (uint8_t *)&m_fpr_ppc64 + vsx_offset / 2;
      ::memcpy(dst, src, 8);

      WriteVSX();
      WriteFPR();
    } else {
      error = ReadVMX();
      if (error.Fail())
        return error;

      // Get pointer to m_vmx_ppc64 variable and set the data from it.
      uint32_t vmx_offset = vsx_offset - sizeof(m_vsx_ppc64) / 2;
      uint8_t *dst = (uint8_t *)&m_vmx_ppc64 + vmx_offset;
      ::memcpy(dst, reg_value.GetBytes(), reg_value.GetByteSize());
      WriteVMX();
    }

    return Status();
  }

  return Status("failed - register wasn't recognized to be a GPR, FPR, VSX "
                "or VMX, write strategy unknown");
}

Status NativeRegisterContextAIX_ppc64::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error;

  data_sp.reset(new DataBufferHeap(REG_CONTEXT_SIZE, 0));
  error = ReadGPR();
  if (error.Fail())
    return error;

  error = ReadFPR();
  if (error.Fail())
    return error;

  error = ReadVMX();
  if (error.Fail())
    return error;

  error = ReadVSX();
  if (error.Fail())
    return error;

  uint8_t *dst = data_sp->GetBytes();
  ::memcpy(dst, GetGPRBuffer(), GetGPRSize());
  dst += GetGPRSize();
  ::memcpy(dst, &m_fpr_ppc64, GetFPRSize());
  dst += GetFPRSize();
  ::memcpy(dst, &m_vmx_ppc64, sizeof(m_vmx_ppc64));
  dst += sizeof(m_vmx_ppc64);
  ::memcpy(dst, &m_vsx_ppc64, sizeof(m_vsx_ppc64));

  return error;
}

Status NativeRegisterContextAIX_ppc64::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  Status error;

  if (!data_sp) {
    error = Status::FromErrorStringWithFormat( 
        "NativeRegisterContextAIX_ppc64::%s invalid data_sp provided",
        __FUNCTION__);
    return error;
  }

  if (data_sp->GetByteSize() != REG_CONTEXT_SIZE) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextAIX_ppc64::%s data_sp contained mismatched "
        "data size, expected %" PRIu64 ", actual %" PRIu64,
        __FUNCTION__, REG_CONTEXT_SIZE, data_sp->GetByteSize());
    return error;
  }

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr) {
    error = Status::FromErrorStringWithFormat("NativeRegisterContextAIX_ppc64::%s "
                                   "DataBuffer::GetBytes() returned a null "
                                   "pointer",
                                   __FUNCTION__);
    return error;
  }

  ::memcpy(GetGPRBuffer(), src, GetGPRSize());
  error = WriteGPR();

  if (error.Fail())
    return error;

  src += GetGPRSize();
  ::memcpy(&m_fpr_ppc64, src, GetFPRSize());

  error = WriteFPR();
  if (error.Fail())
    return error;

  src += GetFPRSize();
  ::memcpy(&m_vmx_ppc64, src, sizeof(m_vmx_ppc64));

  error = WriteVMX();
  if (error.Fail())
    return error;

  src += sizeof(m_vmx_ppc64);
  ::memcpy(&m_vsx_ppc64, src, sizeof(m_vsx_ppc64));
  error = WriteVSX();

  return error;
}

bool NativeRegisterContextAIX_ppc64::IsGPR(unsigned reg) const {
  return reg <= k_last_gpr_ppc64; // GPR's come first.
}

bool NativeRegisterContextAIX_ppc64::IsFPR(unsigned reg) const {
  return (k_first_fpr_ppc64 <= reg && reg <= k_last_fpr_ppc64);
}

uint32_t NativeRegisterContextAIX_ppc64::CalculateFprOffset(
    const RegisterInfo *reg_info) const {
  return reg_info->byte_offset -
         GetRegisterInfoAtIndex(k_first_fpr_ppc64)->byte_offset;
}

uint32_t NativeRegisterContextAIX_ppc64::CalculateVmxOffset(
    const RegisterInfo *reg_info) const {
  return reg_info->byte_offset -
         GetRegisterInfoAtIndex(k_first_vmx_ppc64)->byte_offset;
}

uint32_t NativeRegisterContextAIX_ppc64::CalculateVsxOffset(
    const RegisterInfo *reg_info) const {
  return reg_info->byte_offset -
         GetRegisterInfoAtIndex(k_first_vsx_ppc64)->byte_offset;
}

Status NativeRegisterContextAIX_ppc64::ReadGPR() {
  Status error = NativeProcessAIX::PtraceWrapper(
      PTT_READ_GPRS, m_thread.GetID(), nullptr, GetGPRBuffer(), GetGPRSize());

  if (error.Success())
    return error;

  // On AIX, ptrace(PTT_READ_GPRS) fails with EPERM when the thread is suspended
  // in kernel mode (e.g. sleep/waiting in a syscall) and is not the stopping thread.
  // We reconstruct the user-space state using the saved user stack pointer (ti_ustk)
  // from getthrds64().
  if (error.GetError() == EPERM) {
    NativeProcessAIX &process =
        static_cast<NativeProcessAIX &>(m_thread.GetProcess());
    lldb::addr_t user_sp = 0;
    bool in_kernel_mode = false;

    if (process.GetKernelThreadUserStack(m_thread.GetID(), user_sp,
                                         in_kernel_mode) &&
        user_sp != 0) {
      if (GetGPRSize() == sizeof(GPR_PPC64)) {
        ::memset(&m_gpr_storage.gpr64, 0, sizeof(m_gpr_storage.gpr64));
        m_gpr_storage.gpr64.r1 = user_sp;

        // PowerPC AIX 64-bit ABI stack frame:
        // *(user_sp)        = Caller SP (back chain)
        // *(caller_sp + 16) = Saved Link Register (LR) in caller's frame
        uint64_t caller_sp = 0;
        size_t bytes_read = 0;
        Status mem_err = process.ReadMemory(
            user_sp, &caller_sp, sizeof(caller_sp), bytes_read);
        if (mem_err.Success() && caller_sp != 0) {
          uint64_t caller_lr = 0;
          mem_err = process.ReadMemory(
              caller_sp + 16, &caller_lr, sizeof(caller_lr), bytes_read);
          if (mem_err.Success() && caller_lr != 0) {
            m_gpr_storage.gpr64.lr = caller_lr;

            // Check if instruction before caller_lr is a branch-and-link (bl)
            uint32_t branch_insn = 0;
            mem_err = process.ReadMemory(caller_lr - 4, &branch_insn,
                                         sizeof(branch_insn), bytes_read);
            if (mem_err.Success() &&
                (branch_insn & 0xFC000001) == 0x48000001) {
              int64_t li = (branch_insn & 0x03FFFFFC);
              if (li & 0x02000000)
                li |= 0xFFFFFFFFFC000000ULL;
              if (branch_insn & 2)
                m_gpr_storage.gpr64.pc = static_cast<uint64_t>(li);
              else
                m_gpr_storage.gpr64.pc = (caller_lr - 4) + li;
            } else {
              m_gpr_storage.gpr64.pc = caller_lr;
            }
          }
        }
      } else if (GetGPRSize() == sizeof(GPR_PPC)) {
        ::memset(&m_gpr_storage.gpr32, 0, sizeof(m_gpr_storage.gpr32));
        user_sp &= 0xFFFFFFFFULL;
        m_gpr_storage.gpr32.r1 = static_cast<uint32_t>(user_sp);

        // PowerPC AIX 32-bit ABI stack frame:
        // *(user_sp)       = Caller SP (back chain, 4 bytes)
        // *(caller_sp + 8) = Saved Link Register (LR) in caller's frame
        uint32_t caller_sp = 0;
        size_t bytes_read = 0;
        Status mem_err = process.ReadMemory(
            user_sp, &caller_sp, sizeof(caller_sp), bytes_read);
        if (mem_err.Success() && caller_sp != 0) {
          caller_sp &= 0xFFFFFFFFULL;
          uint32_t caller_lr = 0;
          mem_err = process.ReadMemory(
              caller_sp + 8, &caller_lr, sizeof(caller_lr), bytes_read);
          if (mem_err.Success() && caller_lr != 0) {
            caller_lr &= 0xFFFFFFFFULL;
            m_gpr_storage.gpr32.lr = caller_lr;

            uint32_t branch_insn = 0;
            mem_err = process.ReadMemory(caller_lr - 4, &branch_insn,
                                         sizeof(branch_insn), bytes_read);
            if (mem_err.Success() &&
                (branch_insn & 0xFC000001) == 0x48000001) {
              int32_t li = (branch_insn & 0x03FFFFFC);
              if (li & 0x02000000)
                li |= 0xFC000000;
              if (branch_insn & 2)
                m_gpr_storage.gpr32.pc = static_cast<uint32_t>(li);
              else
                m_gpr_storage.gpr32.pc = static_cast<uint32_t>((caller_lr - 4) + li);
            } else {
              m_gpr_storage.gpr32.pc = caller_lr;
            }
          }
        }
      }
      return Status();
    }
  }

  return error;
}

Status NativeRegisterContextAIX_ppc64::ReadFPR() {
  Status error = NativeProcessAIX::PtraceWrapper(
      PTT_READ_FPRS, m_thread.GetID(), nullptr, GetFPRBuffer(), GetFPRSize());
  if (error.GetError() == EPERM) {
    ::memset(GetFPRBuffer(), 0, GetFPRSize());
    return Status();
  }
  return error;
}

Status NativeRegisterContextAIX_ppc64::ReadVMX() {
  Status error = NativeProcessAIX::PtraceWrapper(PTT_READ_VEC, m_thread.GetID(),
                                           nullptr, &m_vmx_ppc64,
                                           sizeof(m_vmx_ppc64));
  if (error.GetError() == EPERM) {
    ::memset(&m_vmx_ppc64, 0, sizeof(m_vmx_ppc64));
    return Status();
  }
  return error;
}

Status NativeRegisterContextAIX_ppc64::WriteVMX() {
  //FIXME
  int regset = 0/*NT_PPC_VMX*/;
  return NativeProcessAIX::PtraceWrapper(PT_CLEAR/*PTRACE_SETVRREGS*/, m_thread.GetProcess().GetID(),
                                           &regset, &m_vmx_ppc64,
                                           sizeof(m_vmx_ppc64));
}

Status NativeRegisterContextAIX_ppc64::ReadVSX() {
  Status error = NativeProcessAIX::PtraceWrapper(PTT_READ_VSX, m_thread.GetID(),
                                           nullptr, &m_vsx_ppc64,
                                           sizeof(m_vsx_ppc64));
  if (error.GetError() == EPERM) {
    ::memset(&m_vsx_ppc64, 0, sizeof(m_vsx_ppc64));
    return Status();
  }
  return error;
}

Status NativeRegisterContextAIX_ppc64::WriteVSX() {
  //FIXME
  int regset = 0/*NT_PPC_VSX*/;
  return NativeProcessAIX::PtraceWrapper(PT_CLEAR/*PTRACE_SETVSRREGS*/, m_thread.GetProcess().GetID(),
                                           &regset, &m_vsx_ppc64,
                                           sizeof(m_vsx_ppc64));
}

bool NativeRegisterContextAIX_ppc64::IsVMX(unsigned reg) {
  return (reg >= k_first_vmx_ppc64) && (reg <= k_last_vmx_ppc64);
}

bool NativeRegisterContextAIX_ppc64::IsVSX(unsigned reg) {
  return (reg >= k_first_vsx_ppc64) && (reg <= k_last_vsx_ppc64);
}

uint32_t NativeRegisterContextAIX_ppc64::NumSupportedHardwareWatchpoints() {
  Log *log = GetLog(POSIXLog::Watchpoints);

  // Read hardware breakpoint and watchpoint information.
  Status error = ReadHardwareDebugInfo();

  if (error.Fail())
    return 0;

  LLDB_LOG(log, "{0}", m_max_hwp_supported);
  return m_max_hwp_supported;
}

uint32_t NativeRegisterContextAIX_ppc64::SetHardwareWatchpoint(
    lldb::addr_t addr, size_t size, uint32_t watch_flags) {
  Log *log = GetLog(POSIXLog::Watchpoints);
  LLDB_LOG(log, "addr: {0:x}, size: {1:x} watch_flags: {2:x}", addr, size,
           watch_flags);

  // Read hardware breakpoint and watchpoint information.
  Status error = ReadHardwareDebugInfo();

  if (error.Fail())
    return LLDB_INVALID_INDEX32;

  uint32_t wp_index = 0;
  lldb::addr_t real_addr = addr; // the unaligned address which is supposed to be watched

  // Check if we are setting watchpoint other than read/write/access Update
  // watchpoint flag to match ppc64 write-read bit configuration.
  switch (watch_flags) {
  case eWatchpointKindWrite:
  case (eWatchpointKindRead | eWatchpointKindWrite): //in rw mode atleast check w 
    watch_flags = 2;
    break;
  // Watchpoint read not supported
  case eWatchpointKindRead:
  default:
    LLDB_LOG(log, "AIX only supports write watchpoints");
    return LLDB_INVALID_INDEX32;
  }

  size = m_min_wp_size;
  if (m_alignment != 3)  { // 2^3 = 8
       LLDB_LOG(log, "AIX is supposed to have 8-byte alignment, exit!");
       return LLDB_INVALID_INDEX32;
   }

  // Check 8-byte alignment for hardware watchpoint target address. Below is a
  // hack to recalculate address and size in order to make sure we can watch
  // non 8-byte aligned addresses as well.
  if (addr & 0x07) {
    addr_t begin = llvm::alignDown(addr, 8);
    addr_t end = llvm::alignTo(addr + size, 8);

    addr = addr & (~0x07);
  }

  // Iterate over stored watchpoints and find a free wp_index
  wp_index = LLDB_INVALID_INDEX32;
  if (m_hwp_regs[0].slot_occupied == false) {
      wp_index = 0; // Mark last free slot
  } else if (m_hwp_regs[0].address == addr) {
      return LLDB_INVALID_INDEX32; // We do not support duplicate watchpoints.
  }

  if (wp_index == LLDB_INVALID_INDEX32)
    return LLDB_INVALID_INDEX32;

  // Update watchpoint in local cache
  m_hwp_regs[wp_index].real_addr = real_addr;
  m_hwp_regs[wp_index].address = addr;
  m_hwp_regs[wp_index].size = size;
  m_hwp_regs[wp_index].mode = watch_flags;

  // PTRACE call to set corresponding watchpoint register.
  error = WriteHardwareDebugRegs();
  m_hwp_regs[wp_index].slot_occupied = true;
    LLDB_LOG(log, "wp_index: {0}, real_addr: {1:x}, address: {2:x}, size: {3}, slot_occupied: {4}, mode: {5}",
             wp_index,
             m_hwp_regs[wp_index].real_addr,
             m_hwp_regs[wp_index].address,
             m_hwp_regs[wp_index].size,
             m_hwp_regs[wp_index].slot_occupied,
             m_hwp_regs[wp_index].mode);

  if (error.Fail()) {
      m_hwp_regs[wp_index].real_addr = 0;
      m_hwp_regs[wp_index].address = 0;
      m_hwp_regs[wp_index].size = 0;
      m_hwp_regs[wp_index].slot_occupied = false;
      return LLDB_INVALID_INDEX32;
  }


  return wp_index;
}

bool NativeRegisterContextAIX_ppc64::ClearHardwareWatchpoint(
    uint32_t wp_index) {
  Log *log = GetLog(POSIXLog::Watchpoints);
  LLDB_LOG(log, "wp_index: {0}", wp_index);

  // Read hardware breakpoint and watchpoint information.
  Status error = ReadHardwareDebugInfo();

  if (error.Fail())
    return false;

  if (wp_index >= m_max_hwp_supported)
    return false;

  // Create a backup we can revert to in case of failure.
  lldb::addr_t tempAddr = m_hwp_regs[wp_index].address;
  int tempMode = m_hwp_regs[wp_index].mode;
  int tempSize = m_hwp_regs[wp_index].size;

  // Update watchpoint in local cache
  m_hwp_regs[wp_index].address = 0;
  m_hwp_regs[wp_index].slot_occupied = false;
  m_hwp_regs[wp_index].mode = 0;
  m_hwp_regs[wp_index].size = 0;

  // Ptrace call to disable hardware watchpoint
  error = NativeProcessAIX::PtraceWrapper(PT_WATCH,
                                          m_thread.GetProcess().GetID(),
                                          nullptr, nullptr, 0);

  if (error.Fail()) {
    m_hwp_regs[wp_index].address = tempAddr;
    m_hwp_regs[wp_index].slot_occupied = true;
    m_hwp_regs[wp_index].mode = tempMode;
    m_hwp_regs[wp_index].size = tempSize;

    return false;
  }

  return true;
}

uint32_t
NativeRegisterContextAIX_ppc64::GetWatchpointSize(uint32_t wp_index) {
  Log *log = GetLog(POSIXLog::Watchpoints);
  unsigned size = m_hwp_regs[wp_index].size;
  LLDB_LOG(log, "wp_index: {0}, size: {1}", wp_index, size);
  if (llvm::isPowerOf2_32(size)) {
      return llvm::popcount(size);
  }

  return 0;
}

bool NativeRegisterContextAIX_ppc64::WatchpointIsEnabled(
    uint32_t wp_index) {
  Log *log = GetLog(POSIXLog::Watchpoints);
  LLDB_LOG(log, "wp_index: {0}, slot_occupied: {1}",
           wp_index,
           m_hwp_regs[wp_index].slot_occupied);

  return m_hwp_regs[wp_index].slot_occupied;
}

Status NativeRegisterContextAIX_ppc64::GetWatchpointHitIndex(
    uint32_t &wp_index, lldb::addr_t trap_addr) {
  Log *log = GetLog(POSIXLog::Watchpoints);
  LLDB_LOG(log, "wp_index: {0}, trap_addr: {1:x}", wp_index, trap_addr);

  uint32_t watch_size;
  lldb::addr_t watch_addr;

  for (wp_index = 0; wp_index < m_max_hwp_supported; ++wp_index) {
    watch_size = GetWatchpointSize(wp_index);
    watch_addr = m_hwp_regs[wp_index].address;
    if (WatchpointIsEnabled(wp_index)) {
      return Status();
    }
  }

  wp_index = LLDB_INVALID_INDEX32;
  return Status();
}

lldb::addr_t
NativeRegisterContextAIX_ppc64::GetWatchpointAddress(uint32_t wp_index) {
  Log *log = GetLog(POSIXLog::Watchpoints);
  LLDB_LOG(log, "wp_index: {0}, real_addr {1}",
           wp_index, m_hwp_regs[wp_index].real_addr);

  if (wp_index >= m_max_hwp_supported)
    return LLDB_INVALID_ADDRESS;

  if (WatchpointIsEnabled(wp_index))
    return m_hwp_regs[wp_index].real_addr;
  else
    return LLDB_INVALID_ADDRESS;
}

lldb::addr_t
NativeRegisterContextAIX_ppc64::GetWatchpointHitAddress(uint32_t wp_index) {
  Log *log = GetLog(POSIXLog::Watchpoints);
  LLDB_LOG(log, "wp_index: {0}", wp_index);

  if (wp_index >= m_max_hwp_supported)
    return LLDB_INVALID_ADDRESS;

  if (WatchpointIsEnabled(wp_index))
    return m_hwp_regs[wp_index].address;

  return LLDB_INVALID_ADDRESS;
}

Status NativeRegisterContextAIX_ppc64::ReadHardwareDebugInfo() {
  if (!m_refresh_hwdebug_info) {
    return Status();
  }
  Log *log = GetLog(POSIXLog::Watchpoints);
  lldb::pid_t pid = m_thread.GetProcess().GetID();
  LLDB_LOG(log, "pid: {0}",pid);
  int size = sizeof(struct _ptrace_info) +
      sizeof(struct _pt_watchpoints_hdr) +
      sizeof(struct _pt_watchpoint);
  unsigned char query_buffer[size];

  _ptrace_info *info = (_ptrace_info *)query_buffer;
  _pt_watchpoints_hdr *wp_hdr =
      (_pt_watchpoints_hdr *)(query_buffer + sizeof(struct _ptrace_info));
  _pt_watchpoint *wp_info =
      (_pt_watchpoint *)(query_buffer + sizeof(struct _ptrace_info) +
                         sizeof(*wp_hdr));
  memset(query_buffer, 0, size);

  Status error = NativeProcessAIX::PtraceWrapper(PT_QUERY, pid, nullptr,
                                  query_buffer, size);
  if (error.Fail())
      return error;

  unsigned int pt_wp_write = wp_hdr->pt_wp_write;
  unsigned int wp_write = wp_info->wp_write;
  m_max_hwp_supported = wp_hdr->pt_watchpoints_count;
  m_max_hbp_supported = 0;
  if (pt_wp_write == 0 || wp_write == 0 || m_max_hwp_supported == 0) {
      m_max_hwp_supported = 0;
      LLDB_LOG(log, "Watchpoint not available");
      return Status();
  }
  m_max_wp_size = wp_info->wp_size;
  m_min_wp_size = wp_info->pt_wp_u.pt_watchpoint_info.wp_minsize;
  m_alignment = wp_info->pt_wp_u.pt_watchpoint_info.wp_align;

  return Status();
}

Status NativeRegisterContextAIX_ppc64::WriteHardwareDebugRegs() {
  Status error;

  if (m_hwp_regs[0].slot_occupied == true)
      return Status();

  error = NativeProcessAIX::PtraceWrapper(PT_WATCH,
                                          m_thread.GetProcess().GetID(),
                                          reinterpret_cast<void *>(m_hwp_regs[0].address),
                                          nullptr,
                                          m_hwp_regs[0].size);

  if (error.Fail()) {
      return Status::FromErrorString("Setting Watchpoint failed due to"
                                     " internal error");
  }
  return error;
}

#endif // defined(__powerpc64__)
