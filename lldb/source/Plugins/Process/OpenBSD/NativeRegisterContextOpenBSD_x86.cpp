//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__i386__) || defined(__x86_64__)

#include "NativeRegisterContextOpenBSD_x86.h"

#include <cinttypes>
#include <cpuid.h>
#include <cstring>
#include <iterator>

#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/Status.h"

#include "Register/OpenBSD/RegisterInfoOpenBSD_i386.h"
#include "Register/OpenBSD/RegisterInfoOpenBSD_x86_64.h"

// clang-format off
#include <sys/types.h>
#include <sys/ptrace.h>
#if defined(__x86_64__)
#include <machine/specialreg.h>
#endif
// clang-format on

using namespace lldb_private;
using namespace lldb_private::process_openbsd;

namespace {

enum {
  k_xsave_offset_legacy_region = 160,
  k_xsave_offset_invalid = UINT32_MAX,
};

#if defined(__x86_64__)

// x86 64-bit general purpose registers.
const uint32_t g_gpr_regnums_x86_64[] = {
    registers::x86_64::id::rax,  registers::x86_64::id::rbx,
    registers::x86_64::id::rcx,  registers::x86_64::id::rdx,
    registers::x86_64::id::rdi,  registers::x86_64::id::rsi,
    registers::x86_64::id::rbp,  registers::x86_64::id::rsp,
    registers::x86_64::id::r8,   registers::x86_64::id::r9,
    registers::x86_64::id::r10,  registers::x86_64::id::r11,
    registers::x86_64::id::r12,  registers::x86_64::id::r13,
    registers::x86_64::id::r14,  registers::x86_64::id::r15,
    registers::x86_64::id::rip,  registers::x86_64::id::rflags,
    registers::x86_64::id::cs,   registers::x86_64::id::fs,
    registers::x86_64::id::gs,   registers::x86_64::id::ss,
    registers::x86_64::id::ds,   registers::x86_64::id::es,
    registers::x86_64::id::eax,  registers::x86_64::id::ebx,
    registers::x86_64::id::ecx,  registers::x86_64::id::edx,
    registers::x86_64::id::edi,  registers::x86_64::id::esi,
    registers::x86_64::id::ebp,  registers::x86_64::id::esp,
    registers::x86_64::id::r8d,  registers::x86_64::id::r9d,
    registers::x86_64::id::r10d, registers::x86_64::id::r11d,
    registers::x86_64::id::r12d, registers::x86_64::id::r13d,
    registers::x86_64::id::r14d, registers::x86_64::id::r15d,
    registers::x86_64::id::ax,   registers::x86_64::id::bx,
    registers::x86_64::id::cx,   registers::x86_64::id::dx,
    registers::x86_64::id::di,   registers::x86_64::id::si,
    registers::x86_64::id::bp,   registers::x86_64::id::sp,
    registers::x86_64::id::r8w,  registers::x86_64::id::r9w,
    registers::x86_64::id::r10w, registers::x86_64::id::r11w,
    registers::x86_64::id::r12w, registers::x86_64::id::r13w,
    registers::x86_64::id::r14w, registers::x86_64::id::r15w,
    registers::x86_64::id::ah,   registers::x86_64::id::bh,
    registers::x86_64::id::ch,   registers::x86_64::id::dh,
    registers::x86_64::id::al,   registers::x86_64::id::bl,
    registers::x86_64::id::cl,   registers::x86_64::id::dl,
    registers::x86_64::id::dil,  registers::x86_64::id::sil,
    registers::x86_64::id::bpl,  registers::x86_64::id::spl,
    registers::x86_64::id::r8l,  registers::x86_64::id::r9l,
    registers::x86_64::id::r10l, registers::x86_64::id::r11l,
    registers::x86_64::id::r12l, registers::x86_64::id::r13l,
    registers::x86_64::id::r14l, registers::x86_64::id::r15l,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};
static_assert((sizeof(g_gpr_regnums_x86_64) / sizeof(g_gpr_regnums_x86_64[0])) -
                      1 ==
                  registers::x86_64::id::k_num_gpr_registers,
              "g_gpr_regnums_x86_64 has wrong number of register infos");

// x86 64-bit floating point registers.
const uint32_t g_fpu_regnums_x86_64[] = {
    registers::x86_64::id::fctrl, registers::x86_64::id::fstat,
    registers::x86_64::id::ftag,  registers::x86_64::id::fop,
    registers::x86_64::id::fiseg, registers::x86_64::id::fioff,
    registers::x86_64::id::fip,   registers::x86_64::id::foseg,
    registers::x86_64::id::fooff, registers::x86_64::id::fdp,
    registers::x86_64::id::mxcsr, registers::x86_64::id::mxcsrmask,
    registers::x86_64::id::st0,   registers::x86_64::id::st1,
    registers::x86_64::id::st2,   registers::x86_64::id::st3,
    registers::x86_64::id::st4,   registers::x86_64::id::st5,
    registers::x86_64::id::st6,   registers::x86_64::id::st7,
    registers::x86_64::id::mm0,   registers::x86_64::id::mm1,
    registers::x86_64::id::mm2,   registers::x86_64::id::mm3,
    registers::x86_64::id::mm4,   registers::x86_64::id::mm5,
    registers::x86_64::id::mm6,   registers::x86_64::id::mm7,
    registers::x86_64::id::xmm0,  registers::x86_64::id::xmm1,
    registers::x86_64::id::xmm2,  registers::x86_64::id::xmm3,
    registers::x86_64::id::xmm4,  registers::x86_64::id::xmm5,
    registers::x86_64::id::xmm6,  registers::x86_64::id::xmm7,
    registers::x86_64::id::xmm8,  registers::x86_64::id::xmm9,
    registers::x86_64::id::xmm10, registers::x86_64::id::xmm11,
    registers::x86_64::id::xmm12, registers::x86_64::id::xmm13,
    registers::x86_64::id::xmm14, registers::x86_64::id::xmm15,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};
static_assert((sizeof(g_fpu_regnums_x86_64) / sizeof(g_fpu_regnums_x86_64[0])) -
                      1 ==
                  registers::x86_64::id::k_num_fpr_registers,
              "g_fpu_regnums_x86_64 has wrong number of register infos");

// x86 64-bit AVX registers.
const uint32_t g_avx_regnums_x86_64[] = {
    registers::x86_64::id::ymm0,  registers::x86_64::id::ymm1,
    registers::x86_64::id::ymm2,  registers::x86_64::id::ymm3,
    registers::x86_64::id::ymm4,  registers::x86_64::id::ymm5,
    registers::x86_64::id::ymm6,  registers::x86_64::id::ymm7,
    registers::x86_64::id::ymm8,  registers::x86_64::id::ymm9,
    registers::x86_64::id::ymm10, registers::x86_64::id::ymm11,
    registers::x86_64::id::ymm12, registers::x86_64::id::ymm13,
    registers::x86_64::id::ymm14, registers::x86_64::id::ymm15,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};
static_assert((sizeof(g_avx_regnums_x86_64) / sizeof(g_avx_regnums_x86_64[0])) -
                      1 ==
                  registers::x86_64::id::k_num_avx_registers,
              "g_avx_regnums_x86_64 has wrong number of register infos");

// Register sets for x86 64-bit.
const RegisterSet g_reg_sets[] = {
    {"General Purpose Registers", "gpr",
     registers::x86_64::id::k_num_gpr_registers, g_gpr_regnums_x86_64},
    {"Floating Point Registers", "fpu",
     registers::x86_64::id::k_num_fpr_registers, g_fpu_regnums_x86_64},
    {"Advanced Vector Extensions", "avx",
     registers::x86_64::id::k_num_avx_registers, g_avx_regnums_x86_64},
};

#else // defined(__i386__)

// x86 32-bit general purpose registers.
const uint32_t g_gpr_regnums_i386[] = {
    registers::x86_32::id::eax, registers::x86_32::id::ebx,
    registers::x86_32::id::ecx, registers::x86_32::id::edx,
    registers::x86_32::id::edi, registers::x86_32::id::esi,
    registers::x86_32::id::ebp, registers::x86_32::id::esp,
    registers::x86_32::id::eip, registers::x86_32::id::eflags,
    registers::x86_32::id::cs,  registers::x86_32::id::fs,
    registers::x86_32::id::gs,  registers::x86_32::id::ss,
    registers::x86_32::id::ds,  registers::x86_32::id::es,
    registers::x86_32::id::ax,  registers::x86_32::id::bx,
    registers::x86_32::id::cx,  registers::x86_32::id::dx,
    registers::x86_32::id::di,  registers::x86_32::id::si,
    registers::x86_32::id::bp,  registers::x86_32::id::sp,
    registers::x86_32::id::ah,  registers::x86_32::id::bh,
    registers::x86_32::id::ch,  registers::x86_32::id::dh,
    registers::x86_32::id::al,  registers::x86_32::id::bl,
    registers::x86_32::id::cl,  registers::x86_32::id::dl,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};
static_assert((sizeof(g_gpr_regnums_i386) / sizeof(g_gpr_regnums_i386[0])) -
                      1 ==
                  registers::x86_32::id::k_num_gpr_registers,
              "g_gpr_regnums_i386 has wrong number of register infos");

// x86 32-bit floating point registers.
const uint32_t g_fpu_regnums_i386[] = {
    registers::x86_32::id::fctrl, registers::x86_32::id::fstat,
    registers::x86_32::id::ftag,  registers::x86_32::id::fop,
    registers::x86_32::id::fiseg, registers::x86_32::id::fioff,
    registers::x86_32::id::foseg, registers::x86_32::id::fooff,
    registers::x86_32::id::mxcsr, registers::x86_32::id::mxcsrmask,
    registers::x86_32::id::st0,   registers::x86_32::id::st1,
    registers::x86_32::id::st2,   registers::x86_32::id::st3,
    registers::x86_32::id::st4,   registers::x86_32::id::st5,
    registers::x86_32::id::st6,   registers::x86_32::id::st7,
    registers::x86_32::id::mm0,   registers::x86_32::id::mm1,
    registers::x86_32::id::mm2,   registers::x86_32::id::mm3,
    registers::x86_32::id::mm4,   registers::x86_32::id::mm5,
    registers::x86_32::id::mm6,   registers::x86_32::id::mm7,
    registers::x86_32::id::xmm0,  registers::x86_32::id::xmm1,
    registers::x86_32::id::xmm2,  registers::x86_32::id::xmm3,
    registers::x86_32::id::xmm4,  registers::x86_32::id::xmm5,
    registers::x86_32::id::xmm6,  registers::x86_32::id::xmm7,
    LLDB_INVALID_REGNUM // register sets need to end with this flag
};
static_assert((sizeof(g_fpu_regnums_i386) / sizeof(g_fpu_regnums_i386[0])) -
                      1 ==
                  registers::x86_32::id::k_num_fpr_registers,
              "g_fpu_regnums_i386 has wrong number of register infos");

// Register sets for x86 32-bit.  OpenBSD/i386 has no PT_GETXSTATE, so the AVX
// registers are not available.
const RegisterSet g_reg_sets[] = {
    {"General Purpose Registers", "gpr",
     registers::x86_32::id::k_num_gpr_registers, g_gpr_regnums_i386},
    {"Floating Point Registers", "fpu",
     registers::x86_32::id::k_num_fpr_registers, g_fpu_regnums_i386},
};

#endif

constexpr uint32_t k_num_register_sets = std::size(g_reg_sets);

} // namespace

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  return std::make_unique<NativeRegisterContextOpenBSD_x86>(target_arch,
                                                            native_thread);
}

// NativeRegisterContextOpenBSD_x86 members.

static RegisterInfoInterface *
CreateRegisterInfoInterface(const ArchSpec &target_arch) {
  // OpenBSD/amd64 cannot run i386 executables, so the register layout always
  // matches the host.
#if defined(__x86_64__)
  return new RegisterInfoOpenBSD_x86_64(target_arch);
#else
  return new RegisterInfoOpenBSD_i386(target_arch);
#endif
}

NativeRegisterContextOpenBSD_x86::NativeRegisterContextOpenBSD_x86(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread)
    : NativeRegisterContextOpenBSD(native_thread,
                                   CreateRegisterInfoInterface(target_arch)),
      m_gpr(), m_fpr(), m_regset_offsets() {
  assert(m_gpr.size() == GetRegisterInfoInterface().GetGPRSize());
#if defined(__x86_64__)
  static_assert(sizeof(struct fpreg) == sizeof(FXSAVE),
                "struct fpreg is not an FXSAVE area");
  const uint32_t first_fpr = registers::x86_64::id::fctrl;
#else
  static_assert(sizeof(struct xmmregs) == sizeof(FXSAVE),
                "struct xmmregs is not an FXSAVE area");
  const uint32_t first_fpr = registers::x86_32::id::fctrl;
#endif

  // The RegisterInfo byte offsets describe a UserArea with the FPR area
  // following the GPRs; remember where it starts so that the offsets can be
  // mapped into m_fpr.
  m_regset_offsets[FPRegSet] =
      GetRegisterInfoInterface().GetRegisterInfo()[first_fpr].byte_offset;

  m_xsave_offsets.fill(k_xsave_offset_invalid);

#if defined(PT_GETXSTATE_INFO)
  struct ptrace_xstate_info info;
  const Status error = NativeProcessOpenBSD::PtraceWrapper(
      PT_GETXSTATE_INFO, m_thread.GetID(), &info, sizeof(info));
  if (error.Fail())
    return;

  assert(info.xsave_mask & XFEATURE_X87);
  assert(info.xsave_mask & XFEATURE_SSE);

  if (info.xsave_mask & XFEATURE_AVX) {
    uint32_t eax, ecx, edx;
    __get_cpuid_count(0x0D, 2, &eax, &m_xsave_offsets[YMMRegSet], &ecx, &edx);
  }

  m_xsave.resize(info.xsave_len);
#endif
}

uint32_t NativeRegisterContextOpenBSD_x86::GetUserRegisterCount() const {
  uint32_t count = 0;
  for (const RegisterSet &set : g_reg_sets)
    count += set.num_registers;
  return count;
}

uint32_t NativeRegisterContextOpenBSD_x86::GetRegisterSetCount() const {
  return k_num_register_sets;
}

const RegisterSet *
NativeRegisterContextOpenBSD_x86::GetRegisterSet(uint32_t set_index) const {
  if (set_index >= k_num_register_sets)
    return nullptr;

  return &g_reg_sets[set_index];
}

std::optional<NativeRegisterContextOpenBSD_x86::RegSetKind>
NativeRegisterContextOpenBSD_x86::GetSetForNativeRegNum(
    uint32_t reg_num) const {
#if defined(__x86_64__)
  if (reg_num >= registers::x86_64::id::k_first_gpr &&
      reg_num <= registers::x86_64::id::k_last_gpr)
    return GPRegSet;

  if (reg_num >= registers::x86_64::id::k_first_fpr &&
      reg_num <= registers::x86_64::id::k_last_fpr)
    return FPRegSet;

  if (reg_num >= registers::x86_64::id::k_first_avx &&
      reg_num <= registers::x86_64::id::k_last_avx)
    return YMMRegSet;
#else
  if (reg_num >= registers::x86_32::id::k_first_gpr &&
      reg_num <= registers::x86_32::id::k_last_gpr)
    return GPRegSet;

  if (reg_num >= registers::x86_32::id::k_first_fpr &&
      reg_num <= registers::x86_32::id::k_last_fpr)
    return FPRegSet;
#endif

  return std::nullopt;
}

Status NativeRegisterContextOpenBSD_x86::ReadRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETREGS, m_thread.GetID(),
                                               m_gpr.data());
  case FPRegSet:
#if defined(__x86_64__)
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETFPREGS, m_thread.GetID(),
                                               m_fpr.data());
#else
    // On i386 struct fpreg is not an FXSAVE area; PT_GETXMMREGS returns one.
    return NativeProcessOpenBSD::PtraceWrapper(PT_GETXMMREGS, m_thread.GetID(),
                                               m_fpr.data());
#endif
  case YMMRegSet:
#if defined(PT_GETXSTATE)
    if (m_xsave.empty())
      return Status::FromErrorString("XSAVE area is not available");

    return NativeProcessOpenBSD::PtraceWrapper(PT_GETXSTATE, m_thread.GetID(),
                                               m_xsave.data(), m_xsave.size());
#else
    return Status::FromErrorString("XSAVE area is not available");
#endif
  }
  llvm_unreachable("NativeRegisterContextOpenBSD_x86::ReadRegisterSet");
}

Status NativeRegisterContextOpenBSD_x86::WriteRegisterSet(RegSetKind set) {
  switch (set) {
  case GPRegSet:
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETREGS, m_thread.GetID(),
                                               m_gpr.data());
  case FPRegSet:
#if defined(__x86_64__)
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETFPREGS, m_thread.GetID(),
                                               m_fpr.data());
#else
    return NativeProcessOpenBSD::PtraceWrapper(PT_SETXMMREGS, m_thread.GetID(),
                                               m_fpr.data());
#endif
  case YMMRegSet:
#if defined(PT_SETXSTATE)
    // ReadRegisterSet() must always be called before WriteRegisterSet().
    if (m_xsave.empty())
      return Status::FromErrorString("XSAVE area is not available");

    return NativeProcessOpenBSD::PtraceWrapper(PT_SETXSTATE, m_thread.GetID(),
                                               m_xsave.data(), m_xsave.size());
#else
    return Status::FromErrorString("XSAVE area is not available");
#endif
  }
  llvm_unreachable("NativeRegisterContextOpenBSD_x86::WriteRegisterSet");
}

Status
NativeRegisterContextOpenBSD_x86::ReadRegister(const RegisterInfo *reg_info,
                                               RegisterValue &reg_value) {
  if (!reg_info)
    return Status::FromErrorString("reg_info NULL");

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg == LLDB_INVALID_REGNUM) {
    // This is likely an internal register for lldb use only and should not be
    // directly queried.
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is an internal-only lldb register, cannot read "
        "directly",
        reg_info->name);
  }

  std::optional<RegSetKind> set = GetSetForNativeRegNum(reg);
  if (!set)
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is not in any register set", reg_info->name);

  Status error = ReadRegisterSet(*set);
  if (error.Fail())
    return error;

  if (*set == YMMRegSet) {
    std::optional<YMMSplitPtr> ymm_reg = GetYMMSplitReg(reg);
    if (!ymm_reg)
      return Status::FromErrorStringWithFormat(
          "register \"%s\" not supported by CPU/kernel", reg_info->name);
    YMMReg ymm = XStateToYMM(ymm_reg->xmm, ymm_reg->ymm_hi);
    reg_value.SetBytes(ymm.bytes, reg_info->byte_size,
                       endian::InlHostByteOrder());
    return error;
  }

  void *data = GetOffsetRegSetData(*set, reg_info->byte_offset);
  FXSAVE *fpr = reinterpret_cast<FXSAVE *>(m_fpr.data());
  if (data == &fpr->ftag) // FXSAVE stores the abridged tag word.
    reg_value.SetUInt16(
        AbridgedToFullTagWord(fpr->ftag, fpr->fstat, fpr->stmm));
  else
    reg_value.SetBytes(data, reg_info->byte_size, endian::InlHostByteOrder());
  return error;
}

Status NativeRegisterContextOpenBSD_x86::WriteRegister(
    const RegisterInfo *reg_info, const RegisterValue &reg_value) {
  if (!reg_info)
    return Status::FromErrorString("reg_info NULL");

  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  if (reg == LLDB_INVALID_REGNUM) {
    // This is likely an internal register for lldb use only and should not be
    // directly queried.
    return Status::FromErrorStringWithFormat(
        "register \"%s\" is an internal-only lldb register, cannot write "
        "directly",
        reg_info->name);
  }

  std::optional<RegSetKind> set = GetSetForNativeRegNum(reg);
  if (!set)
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

  if (*set == YMMRegSet) {
    std::optional<YMMSplitPtr> ymm_reg = GetYMMSplitReg(reg);
    if (!ymm_reg)
      return Status::FromErrorStringWithFormat(
          "register \"%s\" not supported by CPU/kernel", reg_info->name);
    YMMReg ymm;
    ::memcpy(ymm.bytes, reg_value.GetBytes(), reg_value.GetByteSize());
    YMMToXState(ymm, ymm_reg->xmm, ymm_reg->ymm_hi);
  } else {
    void *data = GetOffsetRegSetData(*set, reg_info->byte_offset);
    FXSAVE *fpr = reinterpret_cast<FXSAVE *>(m_fpr.data());
    if (data == &fpr->ftag) // FXSAVE stores the abridged tag word.
      fpr->ftag = FullToAbridgedTagWord(reg_value.GetAsUInt16());
    else
      ::memcpy(data, reg_value.GetBytes(), reg_value.GetByteSize());
  }

  return WriteRegisterSet(*set);
}

Status NativeRegisterContextOpenBSD_x86::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error = ReadRegisterSet(GPRegSet);
  if (error.Fail())
    return error;

  error = ReadRegisterSet(FPRegSet);
  if (error.Fail())
    return error;

  data_sp.reset(new DataBufferHeap(m_gpr.size() + m_fpr.size(), 0));
  uint8_t *dst = data_sp->GetBytes();
  ::memcpy(dst, m_gpr.data(), m_gpr.size());
  dst += m_gpr.size();
  ::memcpy(dst, m_fpr.data(), m_fpr.size());

  return error;
}

Status NativeRegisterContextOpenBSD_x86::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  if (!data_sp)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_x86::%s invalid data_sp provided",
        __FUNCTION__);

  const size_t expected = m_gpr.size() + m_fpr.size();
  if (data_sp->GetByteSize() != expected)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_x86::%s data_sp contained mismatched "
        "data size, expected %zu, actual %" PRIu64,
        __FUNCTION__, expected, data_sp->GetByteSize());

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr)
    return Status::FromErrorStringWithFormat(
        "NativeRegisterContextOpenBSD_x86::%s DataBuffer::GetBytes() returned "
        "a null pointer",
        __FUNCTION__);

  ::memcpy(m_gpr.data(), src, m_gpr.size());
  Status error = WriteRegisterSet(GPRegSet);
  if (error.Fail())
    return error;

  src += m_gpr.size();

  ::memcpy(m_fpr.data(), src, m_fpr.size());
  return WriteRegisterSet(FPRegSet);
}

uint8_t *
NativeRegisterContextOpenBSD_x86::GetOffsetRegSetData(RegSetKind set,
                                                      size_t reg_offset) {
  uint8_t *base;
  switch (set) {
  case GPRegSet:
    base = m_gpr.data();
    break;
  case FPRegSet:
    base = m_fpr.data();
    break;
  case YMMRegSet:
    llvm_unreachable("GetOffsetRegSetData() is unsuitable for this regset.");
  }
  assert(reg_offset >= m_regset_offsets[set]);
  return base + (reg_offset - m_regset_offsets[set]);
}

std::optional<NativeRegisterContextOpenBSD_x86::YMMSplitPtr>
NativeRegisterContextOpenBSD_x86::GetYMMSplitReg(uint32_t reg) {
#if defined(__x86_64__)
  if (m_xsave_offsets[YMMRegSet] == k_xsave_offset_invalid)
    return std::nullopt;

  uint32_t reg_index = reg - registers::x86_64::id::ymm0;
  auto *xmm =
      reinterpret_cast<XMMReg *>(m_xsave.data() + k_xsave_offset_legacy_region);
  auto *ymm =
      reinterpret_cast<XMMReg *>(m_xsave.data() + m_xsave_offsets[YMMRegSet]);
  return YMMSplitPtr{&xmm[reg_index], &ymm[reg_index]};
#else
  return std::nullopt;
#endif
}

#endif // defined(__i386__) || defined(__x86_64__)
