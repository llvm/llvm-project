//===-- NativeRegisterContextLinux_x86.cpp --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__i386__) || defined(__x86_64__)

#include "NativeRegisterContextLinux_x86.h"
#include "lldb/Register/X86_64/ID.h"
#include "lldb/Utility/ArchSpec.h"
#include <set>

#include "lldb/Register/X86_32/ID.h"

#include "Plugins/Process/Linux/NativeProcessLinux.h"
#include "Plugins/Process/Linux/NativeThreadLinux.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Register/X86_32/Linux.h"
#include "lldb/Register/X86_64/Linux.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Status.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstddef>
#include <optional>

// System includes - They have to be included after framework includes because
// they define some macros which collide with variable names in other modules.
#include <asm/ldt.h>
#include <cpuid.h>
#include <linux/elf.h>
#include <sys/ptrace.h>
#include <sys/user.h>

#ifndef PTRACE_GET_THREAD_AREA
#define PTRACE_GET_THREAD_AREA 25
#endif

// Newer toolchains define __get_cpuid_count in cpuid.h, but some
// older-but-still-supported ones (e.g. gcc 5.4.0) don't, so we
// define it locally here, following the definition in clang/lib/Headers.
static inline int get_cpuid_count(unsigned int __leaf, unsigned int __subleaf,
                                  unsigned int *__eax, unsigned int *__ebx,
                                  unsigned int *__ecx, unsigned int *__edx) {
  unsigned int __max_leaf = __get_cpuid_max(__leaf & 0x80000000, nullptr);

  if (__max_leaf == 0 || __max_leaf < __leaf)
    return 0;

  __cpuid_count(__leaf, __subleaf, *__eax, *__ebx, *__ecx, *__edx);
  return 1;
}

using namespace lldb_private;
using FXSAVE = registers::x86::FXSAVE;
using namespace lldb_private::process_linux;

#define REG_CONTEXT_SIZE                                                       \
  (GetBufferSize(registers::x86::buffer::GPR) + sizeof(FPR))

// Required ptrace defines.

// Support ptrace extensions even when compiled without required kernel support
#ifndef NT_X86_XSTATE
#define NT_X86_XSTATE 0x202
#endif
#ifndef NT_PRXFPREG
#define NT_PRXFPREG 0x46e62b7f
#endif

// On x86_64 NT_PRFPREG is used to access the FXSAVE area. On i386, we need to
// use NT_PRXFPREG.
static inline unsigned int fxsr_regset(const ArchSpec &arch) {
  return arch.GetAddressByteSize() == 8 ? NT_PRFPREG : NT_PRXFPREG;
}

// Required MPX define.

// Support MPX extensions also if compiled with compiler without MPX support.
#ifndef bit_MPX
#define bit_MPX 0x4000
#endif

// XCR0 extended register sets masks.
#define mask_XSTATE_AVX (1ULL << 2)
#define mask_XSTATE_BNDREGS (1ULL << 3)
#define mask_XSTATE_BNDCFG (1ULL << 4)
#define mask_XSTATE_MPX (mask_XSTATE_BNDREGS | mask_XSTATE_BNDCFG)

std::unique_ptr<NativeRegisterContextLinux>
NativeRegisterContextLinux::CreateHostNativeRegisterContextLinux(
    const ArchSpec &target_arch, NativeThreadLinux &native_thread) {
  return std::unique_ptr<NativeRegisterContextLinux>(
      new NativeRegisterContextLinux_x86(target_arch, native_thread));
}

llvm::Expected<ArchSpec>
NativeRegisterContextLinux::DetermineArchitecture(lldb::tid_t tid) {
  return DetermineArchitectureViaGPR(tid, registers::x86_64::linux_::GPRSize);
}

// NativeRegisterContextLinux_x86 members.

static RegisterLayout
CreateRegisterLayout(const ArchSpec &target_arch,
                     registers::x86::NativeFeatures features) {
  const bool host32 = HostInfo::GetArchitecture().GetAddressByteSize() == 4;
  if (target_arch.GetMachine() == llvm::Triple::x86) {
    registers::x86_32::linux_::Config config;
    if (!host32)
      config.mode = registers::x86::GPRMode::Compat64;
    config.native = features;
    return llvm::cantFail(registers::x86_32::linux_::CreateLayout(config));
  }
  assert(!host32 && target_arch.GetMachine() == llvm::Triple::x86_64 &&
         "unsupported native x86 target");
  registers::x86_64::linux_::Config config;
  config.native = features;
  return llvm::cantFail(registers::x86_64::linux_::CreateLayout(config));
}

// Return the size of the XSTATE area supported on this cpu. It is necessary to
// allocate the full size of the area even if we do not use/recognise all of it
// because ptrace(PTRACE_SETREGSET, NT_X86_XSTATE) will refuse to write to it if
// we do not pass it a buffer of sufficient size. The size is always at least
// sizeof(FPR) so that the allocated buffer can be safely cast to FPR*.
static std::size_t GetXSTATESize() {
  unsigned int eax, ebx, ecx, edx;
  // First check whether the XSTATE are is supported at all.
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || !(ecx & bit_XSAVE))
    return sizeof(FPR);

  // Then fetch the maximum size of the area.
  if (!get_cpuid_count(0x0d, 0, &eax, &ebx, &ecx, &edx))
    return sizeof(FPR);
  return std::max<std::size_t>(ecx, sizeof(FPR));
}

NativeRegisterContextLinux_x86::NativeRegisterContextLinux_x86(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread)
    : NativeRegisterContext(native_thread, target_arch),
      NativeRegisterContextLinux(native_thread),
      m_xstate_type(XStateType::Invalid), m_reg_info(), m_gpr_x86_64() {
  const bool host64 = HostInfo::GetArchitecture().GetAddressByteSize() == 8;
  m_orig_ax = {
      host64 ? "orig_rax" : "orig_eax",
      host64 ? registers::x86_64::linux_::GetOriginalSyscallNumberOffset()
             : registers::x86_32::linux_::GetOriginalSyscallNumberOffset()};

  // Set up data about ranges of valid registers.
  switch (target_arch.GetMachine()) {
  case llvm::Triple::x86: {
    m_reg_info.num_registers = registers::x86_32::id::k_num_registers + 1;
    m_reg_info.num_gpr_registers = registers::x86_32::id::k_num_gpr_registers;
    m_reg_info.num_fpr_registers = registers::x86_32::id::k_num_fpr_registers;
    m_reg_info.num_avx_registers = registers::x86_32::id::k_num_avx_registers;
    m_reg_info.num_mpx_registers = registers::x86_32::id::k_num_mpx_registers;
    m_reg_info.last_gpr = registers::x86_32::id::k_last_gpr;
    m_reg_info.first_fpr = registers::x86_32::id::k_first_fpr;
    m_reg_info.last_fpr = registers::x86_32::id::k_last_fpr;
    m_reg_info.first_st = registers::x86_32::id::st0;
    m_reg_info.last_st = registers::x86_32::id::st7;
    m_reg_info.first_mm = registers::x86_32::id::mm0;
    m_reg_info.last_mm = registers::x86_32::id::mm7;
    m_reg_info.first_xmm = registers::x86_32::id::xmm0;
    m_reg_info.last_xmm = registers::x86_32::id::xmm7;
    m_reg_info.first_ymm = registers::x86_32::id::ymm0;
    m_reg_info.last_ymm = registers::x86_32::id::ymm7;
    m_reg_info.first_mpxr = registers::x86_32::id::bnd0;
    m_reg_info.last_mpxr = registers::x86_32::id::bnd3;
    m_reg_info.first_mpxc = registers::x86_32::id::bndcfgu;
    m_reg_info.last_mpxc = registers::x86_32::id::bndstatus;
    m_reg_info.first_dr = registers::x86_32::id::dr0;
    m_reg_info.last_dr = registers::x86_32::id::dr7;
    m_reg_info.gpr_flags = registers::x86_32::id::eflags;
    break;
  }
  case llvm::Triple::x86_64:
    m_reg_info.num_registers = x86_64_regnum::k_num_registers;
    m_reg_info.num_gpr_registers = x86_64_regnum::k_num_gpr_registers;
    m_reg_info.num_fpr_registers = x86_64_regnum::k_num_fpr_registers;
    m_reg_info.num_avx_registers = x86_64_regnum::k_num_avx_registers;
    m_reg_info.num_mpx_registers = x86_64_regnum::k_num_mpx_registers;
    m_reg_info.last_gpr = x86_64_regnum::k_last_gpr;
    m_reg_info.first_fpr = x86_64_regnum::k_first_fpr;
    m_reg_info.last_fpr = x86_64_regnum::k_last_fpr;
    m_reg_info.first_st = x86_64_regnum::st0;
    m_reg_info.last_st = x86_64_regnum::st7;
    m_reg_info.first_mm = x86_64_regnum::mm0;
    m_reg_info.last_mm = x86_64_regnum::mm7;
    m_reg_info.first_xmm = x86_64_regnum::xmm0;
    m_reg_info.last_xmm = x86_64_regnum::xmm15;
    m_reg_info.first_ymm = x86_64_regnum::ymm0;
    m_reg_info.last_ymm = x86_64_regnum::ymm15;
    m_reg_info.first_mpxr = x86_64_regnum::bnd0;
    m_reg_info.last_mpxr = x86_64_regnum::bnd3;
    m_reg_info.first_mpxc = x86_64_regnum::bndcfgu;
    m_reg_info.last_mpxc = x86_64_regnum::bndstatus;
    m_reg_info.first_dr = x86_64_regnum::dr0;
    m_reg_info.last_dr = x86_64_regnum::dr7;
    m_reg_info.gpr_flags = x86_64_regnum::rflags;
    break;
  default:
    assert(false && "Unhandled target architecture.");
    break;
  }

  std::size_t xstate_size = GetXSTATESize();
  m_xstate.reset(static_cast<FPR *>(std::malloc(xstate_size)));
  m_iovec.iov_base = m_xstate.get();
  m_iovec.iov_len = xstate_size;

  // Clear out the FPR state.
  ::memset(m_xstate.get(), 0, xstate_size);

  SetRegisterLayout(
      CreateRegisterLayout(target_arch, {IsCPUFeatureAvailable(RegSet::avx),
                                         IsCPUFeatureAvailable(RegSet::mpx)}));
}

Status NativeRegisterContextLinux_x86::ReadRegisterBuffers(
    llvm::ArrayRef<RegisterBufferID> buffers) {
  // FXSAVE, the upper halves of YMM registers and the bounds registers
  // are separate views of the same XSAVE image. Fetch it only once.
  bool need_gpr = false, need_fpr = false, need_avx = false, need_mpx = false;
  for (RegisterBufferID buffer : buffers) {
    switch (buffer) {
    case registers::x86::buffer::GPR:
      need_gpr = true;
      break;
    case registers::x86::buffer::FPR:
      need_fpr = true;
      break;
    case registers::x86::buffer::YMMHigh:
      need_avx = true;
      break;
    case registers::x86::buffer::Bounds:
    case registers::x86::buffer::BoundsControl:
      need_mpx = true;
      break;
    default:
      return Status::FromErrorString("unsupported register buffer");
    }
  }

  if (need_gpr)
    if (Status status = ReadGPR(); status.Fail())
      return status;
  if (need_fpr || need_avx || need_mpx) {
    if (Status status = ReadFPR(); status.Fail())
      return status;
    if (need_avx && !IsCPUFeatureAvailable(RegSet::avx))
      return Status::FromErrorString("AVX state is unavailable");
    if (need_mpx && !IsCPUFeatureAvailable(RegSet::mpx))
      return Status::FromErrorString("MPX state is unavailable");
  }
  return Status();
}

llvm::Expected<RegisterValue>
NativeRegisterContextLinux_x86::ReadRegister(RegisterID id) {
  RegisterValue reg_value;
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  if (IsThreadPointer(*descriptor)) {
    if (Status status = ReadThreadPointer(reg_value); status.Fail())
      return status.ToError();

    return reg_value;
  }

  const uint32_t reg = descriptor->numbers[lldb::eRegisterKindLLDB];
  if (IsDR(reg)) {
    if (Status status = ReadRegisterRaw(reg, reg_value); status.Fail())
      return status.ToError();

    return reg_value;
  }

  // PEEKUSER reads one aligned host word, including for an i386 inferior
  // on x86-64. The layout gives the byte position of aliases such as AH.
  if (IsGPR(reg)) {
    const auto *location = GetLayout().Find(id);
    if (location && location->GetMappings().size() == 1) {
      const auto &mapping = location->GetMappings().front();
      const uint32_t offset = mapping.byte_offset;
      const uint32_t skip = offset % sizeof(long);
      if (mapping.buffer == registers::x86::buffer::GPR &&
          mapping.byte_size == descriptor->byte_size &&
          skip + mapping.byte_size <= sizeof(long)) {
        Status status = DoReadRegisterValue(
            offset - skip, descriptor->name.c_str(), sizeof(long), reg_value);
        if (status.Fail())
          return status.ToError();
        if (mapping.byte_size < sizeof(long))
          reg_value.SetUInt(reg_value.GetAsUInt64() >> (8 * skip),
                            mapping.byte_size);
        return reg_value;
      }
    }
  }

  auto required = GetLayout().GetRequiredBuffers(descriptor->id,
                                                 RegisterLayout::Access::Read);
  if (!required)
    return required.takeError();

  if (Status status = ReadRegisterBuffers(*required); status.Fail())
    return status.ToError();

  auto value = ReadMappedRegister(
      descriptor->id,
      {{registers::x86::buffer::GPR,
        {reinterpret_cast<const uint8_t *>(&m_gpr_x86_64), GetGPRSize()}},
       {registers::x86::buffer::FPR,
        {reinterpret_cast<const uint8_t *>(&m_xstate->fxsave), sizeof(FXSAVE)}},
       {registers::x86::buffer::YMMHigh,
        {reinterpret_cast<const uint8_t *>(&m_xstate->xsave.ymmh),
         sizeof(m_xstate->xsave.ymmh)}},
       {registers::x86::buffer::Bounds,
        {reinterpret_cast<const uint8_t *>(&m_xstate->xsave.mpxr),
         sizeof(m_xstate->xsave.mpxr)}},
       {registers::x86::buffer::BoundsControl,
        {reinterpret_cast<const uint8_t *>(&m_xstate->xsave.mpxc),
         sizeof(m_xstate->xsave.mpxc)}}});

  return value;
}

void NativeRegisterContextLinux_x86::UpdateXSTATEforWrite(uint32_t reg_index) {
  XSAVE_HDR::XFeature &xstate_bv = m_xstate->xsave.header.xstate_bv;
  if (IsFPR(reg_index)) {
    // IsFPR considers both %st and %xmm registers as floating point, but these
    // map to two features. Set both flags, just in case.
    xstate_bv |= XSAVE_HDR::XFeature::FP | XSAVE_HDR::XFeature::SSE;
  } else if (IsAVX(reg_index)) {
    // Lower bytes of some %ymm registers are shared with %xmm registers.
    xstate_bv |= XSAVE_HDR::XFeature::YMM | XSAVE_HDR::XFeature::SSE;
  } else if (IsMPX(reg_index)) {
    // MPX registers map to two XSAVE features.
    xstate_bv |= XSAVE_HDR::XFeature::BNDREGS | XSAVE_HDR::XFeature::BNDCSR;
  }
}

llvm::Error
NativeRegisterContextLinux_x86::WriteRegister(RegisterID id,
                                              const RegisterValue &reg_value) {
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  if (IsThreadPointer(*descriptor))
    return Status::FromErrorString("the i386 thread pointer is read-only")
        .ToError();

  const uint32_t reg = descriptor->numbers[lldb::eRegisterKindLLDB];
  if (IsDR(reg))
    return WriteRegisterRaw(reg, reg_value).ToError();

  auto required = GetLayout().GetRequiredBuffers(descriptor->id,
                                                 RegisterLayout::Access::Write);
  if (!required)
    return required.takeError();

  if (Status status = ReadRegisterBuffers(*required); status.Fail())
    return status.ToError();

  if (auto error = WriteMappedRegister(
          descriptor->id, reg_value,
          {{registers::x86::buffer::GPR,
            {reinterpret_cast<uint8_t *>(&m_gpr_x86_64), GetGPRSize()}},
           {registers::x86::buffer::FPR,
            {reinterpret_cast<uint8_t *>(&m_xstate->fxsave), sizeof(FXSAVE)}},
           {registers::x86::buffer::YMMHigh,
            {reinterpret_cast<uint8_t *>(&m_xstate->xsave.ymmh),
             sizeof(m_xstate->xsave.ymmh)}},
           {registers::x86::buffer::Bounds,
            {reinterpret_cast<uint8_t *>(&m_xstate->xsave.mpxr),
             sizeof(m_xstate->xsave.mpxr)}},
           {registers::x86::buffer::BoundsControl,
            {reinterpret_cast<uint8_t *>(&m_xstate->xsave.mpxc),
             sizeof(m_xstate->xsave.mpxc)}}}))
    return error;

  if (llvm::is_contained(*required, registers::x86::buffer::GPR)) {
    Status status = WriteGPR();
    if (status.Fail())
      return status.ToError();
  }

  if (llvm::any_of(*required, [](RegisterBufferID id) {
        return id != registers::x86::buffer::GPR;
      })) {
    UpdateXSTATEforWrite(reg);

    return WriteFPR().ToError();
  }

  return llvm::Error::success();
}

Status NativeRegisterContextLinux_x86::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error;

  data_sp.reset(new DataBufferHeap(REG_CONTEXT_SIZE, 0));
  error = ReadGPR();
  if (error.Fail())
    return error;

  error = ReadFPR();
  if (error.Fail())
    return error;

  uint8_t *dst = data_sp->GetBytes();
  ::memcpy(dst, &m_gpr_x86_64, GetBufferSize(registers::x86::buffer::GPR));
  dst += GetBufferSize(registers::x86::buffer::GPR);
  if (m_xstate_type == XStateType::FXSAVE)
    ::memcpy(dst, &m_xstate->fxsave, sizeof(m_xstate->fxsave));
  else if (m_xstate_type == XStateType::XSAVE) {
    ::memcpy(dst, m_xstate.get(), sizeof(FPR));
  } else {
    assert(false && "how do we save the floating point registers?");
    error = Status::FromErrorString(
        "unsure how to save the floating point registers");
  }
  /** The following code is specific to Linux x86 based architectures,
   *  where the register orig_eax (32 bit)/orig_rax (64 bit) is set to
   *  -1 to solve the bug 23659, such a setting prevents the automatic
   *  decrement of the instruction pointer which was causing the SIGILL
   *  exception.
   * **/

  RegisterValue value((uint64_t)-1);
  const auto &info = m_orig_ax;
  return DoWriteRegisterValue(info.byte_offset, info.name, value);

  return error;
}

Status NativeRegisterContextLinux_x86::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  Status error;

  if (!data_sp) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextLinux_x86::%s invalid data_sp provided",
        __FUNCTION__);
    return error;
  }

  if (data_sp->GetByteSize() != REG_CONTEXT_SIZE) {
    error = Status::FromErrorStringWithFormatv(
        "data_sp contained mismatched data size, expected {0}, actual {1}",
        REG_CONTEXT_SIZE, data_sp->GetByteSize());
    return error;
  }

  const uint8_t *src = data_sp->GetBytes();
  if (src == nullptr) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextLinux_x86::%s "
        "DataBuffer::GetBytes() returned a null "
        "pointer",
        __FUNCTION__);
    return error;
  }

  ::memcpy(&m_gpr_x86_64, src, GetBufferSize(registers::x86::buffer::GPR));

  error = WriteGPR();
  if (error.Fail())
    return error;

  src += GetBufferSize(registers::x86::buffer::GPR);
  if (m_xstate_type == XStateType::FXSAVE)
    ::memcpy(&m_xstate->fxsave, src, sizeof(m_xstate->fxsave));
  else if (m_xstate_type == XStateType::XSAVE)
    ::memcpy(&m_xstate->xsave, src, sizeof(m_xstate->xsave));

  error = WriteFPR();
  if (error.Fail())
    return error;

  return error;
}

bool NativeRegisterContextLinux_x86::IsCPUFeatureAvailable(
    RegSet feature_code) const {
  if (m_xstate_type == XStateType::Invalid) {
    if (const_cast<NativeRegisterContextLinux_x86 *>(this)->ReadFPR().Fail())
      return false;
  }
  switch (feature_code) {
  case RegSet::gpr:
  case RegSet::fpu:
    return true;
  case RegSet::avx: // Check if CPU has AVX and if there is kernel support, by
                    // reading in the XCR0 area of XSAVE.
    if ((m_xstate->xsave.i387.xcr0 & mask_XSTATE_AVX) == mask_XSTATE_AVX)
      return true;
    break;
  case RegSet::mpx: // Check if CPU has MPX and if there is kernel support, by
                    // reading in the XCR0 area of XSAVE.
    if ((m_xstate->xsave.i387.xcr0 & mask_XSTATE_MPX) == mask_XSTATE_MPX)
      return true;
    break;
  }
  return false;
}

bool NativeRegisterContextLinux_x86::IsGPR(uint32_t reg_index) const {
  // GPRs come first.
  return reg_index <= m_reg_info.last_gpr;
}

bool NativeRegisterContextLinux_x86::IsFPR(uint32_t reg_index) const {
  return (m_reg_info.first_fpr <= reg_index &&
          reg_index <= m_reg_info.last_fpr);
}

bool NativeRegisterContextLinux_x86::IsDR(uint32_t reg_index) const {
  return (m_reg_info.first_dr <= reg_index && reg_index <= m_reg_info.last_dr);
}

Status NativeRegisterContextLinux_x86::WriteFPR() {
  switch (m_xstate_type) {
  case XStateType::FXSAVE:
    return WriteRegisterSet(&m_iovec, sizeof(m_xstate->fxsave),
                            fxsr_regset(GetTargetArchitecture()));
  case XStateType::XSAVE:
    return WriteRegisterSet(&m_iovec, sizeof(m_xstate->xsave), NT_X86_XSTATE);
  default:
    return Status::FromErrorString("Unrecognized FPR type.");
  }
}

bool NativeRegisterContextLinux_x86::IsAVX(uint32_t reg_index) const {
  if (!IsCPUFeatureAvailable(RegSet::avx))
    return false;
  return (m_reg_info.first_ymm <= reg_index &&
          reg_index <= m_reg_info.last_ymm);
}

void *NativeRegisterContextLinux_x86::GetFPRBuffer() {
  switch (m_xstate_type) {
  case XStateType::FXSAVE:
    return &m_xstate->fxsave;
  case XStateType::XSAVE:
    return &m_iovec;
  default:
    return nullptr;
  }
}

std::vector<uint32_t>
NativeRegisterContextLinux_x86::GetRegisterPacketOffsets() const {
  // The Linux packet reserves an aligned GPR region before FXSAVE.
  // Each YMM value has its own full-width slot after the XSAVE header.
  const uint32_t fp =
      llvm::alignTo(GetBufferSize(registers::x86::buffer::GPR), 16);
  std::vector<uint32_t> offsets;
  for (RegisterID id : GetSchema()->GetUserRegisters()) {
    const auto *loc = GetLayout().Find(id);
    if (!loc) {
      // The i386 thread pointer is supplied by the thread-area API.
      offsets.push_back(GetBufferSize(registers::x86::buffer::GPR));
      continue;
    }
    const auto &ranges = loc->GetRequiredRanges();
    if (ranges.empty())
      return {};
    auto range = ranges.front();
    uint32_t offset = range.byte_offset;
    if (range.buffer == registers::x86::buffer::FPR)
      offset += fp;
    for (const auto &part : ranges)
      if (part.buffer == registers::x86::buffer::YMMHigh)
        offset = fp + offsetof(XSAVE, ymmh) + 2 * part.byte_offset;
    offsets.push_back(offset);
  }
  return offsets;
}

size_t NativeRegisterContextLinux_x86::GetFPRSize() {
  switch (m_xstate_type) {
  case XStateType::FXSAVE:
    return sizeof(m_xstate->fxsave);
  case XStateType::XSAVE:
    return sizeof(m_iovec);
  default:
    return 0;
  }
}

Status NativeRegisterContextLinux_x86::ReadFPR() {
  Status error;

  // Probe XSAVE and if it is not supported fall back to FXSAVE.
  if (m_xstate_type != XStateType::FXSAVE) {
    error = ReadRegisterSet(&m_iovec, sizeof(m_xstate->xsave), NT_X86_XSTATE);
    if (!error.Fail()) {
      m_xstate_type = XStateType::XSAVE;
      return error;
    }
  }

  error = ReadRegisterSet(&m_iovec, sizeof(m_xstate->xsave),
                          fxsr_regset(GetTargetArchitecture()));

  if (!error.Fail()) {
    m_xstate_type = XStateType::FXSAVE;
    return error;
  }
  return Status::FromErrorString("Unrecognized FPR type.");
}

bool NativeRegisterContextLinux_x86::IsMPX(uint32_t reg_index) const {
  if (!IsCPUFeatureAvailable(RegSet::mpx))
    return false;
  return (m_reg_info.first_mpxr <= reg_index &&
          reg_index <= m_reg_info.last_mpxc);
}

bool NativeRegisterContextLinux_x86::IsThreadPointer(
    const RegisterDescriptor &reg_info) const {
  return GetTargetArchitecture().GetMachine() == llvm::Triple::x86 &&
         reg_info.numbers[lldb::eRegisterKindGeneric] == LLDB_REGNUM_GENERIC_TP;
}

Status
NativeRegisterContextLinux_x86::ReadThreadPointer(RegisterValue &reg_value) {
  RegisterValue selector;
  Status error = ReadRegisterRaw(registers::x86_32::id::gs, selector);
  if (error.Fail())
    return error;

  const uint32_t gs = selector.GetAsUInt32();
  // Selectors 0 through 3 refer to the null GDT descriptor with different
  // requested privilege levels.
  if (gs < 4) {
    reg_value.SetUInt32(0);
    return Status();
  }
  if (gs & 4)
    return Status::FromErrorString(
        "cannot read the i386 thread pointer from an LDT selector");

  const uintptr_t entry_number = gs >> 3;
  user_desc descriptor = {};
  error = NativeProcessLinux::PtraceWrapper(
      PTRACE_GET_THREAD_AREA, m_thread.GetID(),
      reinterpret_cast<void *>(entry_number), &descriptor, sizeof(descriptor));
  if (error.Fail())
    return error;

  reg_value.SetUInt32(descriptor.base_addr);
  return Status();
}

uint32_t NativeRegisterContextLinux_x86::GetPtraceOffset(uint32_t reg_index) {
  const auto *info =
      GetSchemaOrEmpty()->FindByNumber(lldb::eRegisterKindLLDB, reg_index);
  const auto *reg = GetSchema()->Find(info->name);
  const auto *location = GetLayout().Find(reg->id);
  assert(location && location->GetMappings().size() == 1);

  const auto &mapping = location->GetMappings().front();
  if (mapping.buffer == registers::x86::buffer::Debug) {
    // PEEKUSER/POKEUSER offsets are native ABI details, not packet offsets.
#if defined(__x86_64__)
    return offsetof(struct user, u_debugreg) + mapping.byte_offset;
#else
    return 0xfc + mapping.byte_offset;
#endif
  }

  assert(mapping.buffer == registers::x86::buffer::GPR);

  return mapping.byte_offset;
}

std::optional<NativeRegisterContextLinux::SyscallData>
NativeRegisterContextLinux_x86::GetSyscallData() {
  switch (GetTargetArchitecture().GetMachine()) {
  case llvm::Triple::x86: {
    static const uint8_t Int80[] = {0xcd, 0x80};
    static const uint32_t Args[] = {
        registers::x86_32::id::eax, registers::x86_32::id::ebx,
        registers::x86_32::id::ecx, registers::x86_32::id::edx,
        registers::x86_32::id::esi, registers::x86_32::id::edi,
        registers::x86_32::id::ebp};
    return SyscallData{Int80, Args, registers::x86_32::id::eax};
  }
  case llvm::Triple::x86_64: {
    static const uint8_t Syscall[] = {0x0f, 0x05};
    static const uint32_t Args[] = {x86_64_regnum::rax, x86_64_regnum::rdi,
                                    x86_64_regnum::rsi, x86_64_regnum::rdx,
                                    x86_64_regnum::r10, x86_64_regnum::r8,
                                    x86_64_regnum::r9};
    return SyscallData{Syscall, Args, x86_64_regnum::rax};
  }
  default:
    llvm_unreachable("Unhandled architecture!");
  }
}

std::optional<NativeRegisterContextLinux::MmapData>
NativeRegisterContextLinux_x86::GetMmapData() {
  switch (GetTargetArchitecture().GetMachine()) {
  case llvm::Triple::x86:
    return MmapData{192, 91};
  case llvm::Triple::x86_64:
    return MmapData{9, 11};
  default:
    llvm_unreachable("Unhandled architecture!");
  }
}

#endif // defined(__i386__) || defined(__x86_64__)
