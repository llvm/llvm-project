//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc64__)

#include "NativeRegisterContextFreeBSD_ppc64.h"
#include "NativeProcessFreeBSD.h"
#include "NativeRegisterContextFreeBSD_ppc32be.h"
#include "NativeThreadFreeBSD.h"
#include "lldb/Register/PPC64/FreeBSD.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "llvm/ADT/STLExtras.h"
#include <cstring>
#include <sys/ptrace.h>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_freebsd;
using namespace lldb_private::registers::ppc64::freebsd;

static_assert(sizeof(reg) == GPRSize && offsetof(reg, pc) == 36 * 8);
static_assert(sizeof(fpreg) == FPRSize && offsetof(fpreg, fpscr) == 32 * 8);
static_assert(sizeof(vmxreg) == VMXSize && offsetof(vmxreg, vrsave) == 520 &&
              offsetof(vmxreg, vscr) == 524);

NativeRegisterContextFreeBSD *
NativeRegisterContextFreeBSD::CreateHostNativeRegisterContextFreeBSD(
    const ArchSpec &arch, NativeThreadFreeBSD &thread) {
  switch (arch.GetMachine()) {
  case llvm::Triple::ppc64:
  case llvm::Triple::ppc64le:
    return new NativeRegisterContextFreeBSD_ppc64(arch, thread);
  case llvm::Triple::ppc:
    return new NativeRegisterContextFreeBSD_ppc32be(arch, thread);
  default:
    llvm_unreachable("unsupported native FreeBSD PowerPC architecture");
  }
}

static registers::ppc64::VectorState GetVectorState(lldb::tid_t tid) {
  using registers::ppc64::VectorState;
  // The native VSX presentation requires VMX for vs32..vs63.
  vmxreg vmx{};
  if (NativeProcessFreeBSD::PtraceWrapper(PT_GETVRREGS, tid, &vmx).Fail())
    return VectorState::None;
#if defined(PT_GETVSRREGS) && defined(PT_SETVSRREGS)
  // PT_GETVSRREGS supplies only the half of vs0..vs31 absent from the FP set.
  uint64_t extra[32]{};
  if (NativeProcessFreeBSD::PtraceWrapper(PT_GETVSRREGS, tid, extra).Success())
    return VectorState::VSX;
#endif
  return VectorState::VMX;
}

NativeRegisterContextFreeBSD_ppc64::NativeRegisterContextFreeBSD_ppc64(
    const ArchSpec &arch, NativeThreadFreeBSD &thread)
    : NativeRegisterContext(
          thread, arch,
          llvm::cantFail(CreateLayout(
              {arch.GetByteOrder(), GetVectorState(thread.GetID())}))) {}

llvm::SmallVector<MutableRegisterBuffer, 4>
NativeRegisterContextFreeBSD_ppc64::GetRegisterBuffers() {
  llvm::SmallVector<MutableRegisterBuffer, 4> buffers;
  auto add = [&](RegisterBufferID set, auto &state) {
    if (GetLayout().FindBuffer(set))
      buffers.push_back(
          {set, {reinterpret_cast<uint8_t *>(&state), sizeof(state)}});
  };
  add(buffer::GPR, m_gpr);
  add(buffer::FPR, m_fpr);
  add(buffer::VMX, m_vmx);
  add(buffer::VSX, m_vsx);
  return buffers;
}

Status NativeRegisterContextFreeBSD_ppc64::Transfer(RegisterBufferID set,
                                                    bool write) {
  switch (set) {
  case buffer::GPR:
    return NativeProcessFreeBSD::PtraceWrapper(write ? PT_SETREGS : PT_GETREGS,
                                               GetThreadID(), &m_gpr);
  case buffer::FPR:
    return NativeProcessFreeBSD::PtraceWrapper(
        write ? PT_SETFPREGS : PT_GETFPREGS, GetThreadID(), &m_fpr);
  case buffer::VMX:
    return NativeProcessFreeBSD::PtraceWrapper(
        write ? PT_SETVRREGS : PT_GETVRREGS, GetThreadID(), &m_vmx);
#if defined(PT_GETVSRREGS) && defined(PT_SETVSRREGS)
  case buffer::VSX:
    return NativeProcessFreeBSD::PtraceWrapper(
        write ? PT_SETVSRREGS : PT_GETVSRREGS, GetThreadID(), m_vsx);
#endif
  default:
    return Status::FromErrorString("unsupported PowerPC register set");
  }
}

llvm::Expected<RegisterValue>
NativeRegisterContextFreeBSD_ppc64::ReadRegister(RegisterID id) {
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Read);
  if (!required)
    return required.takeError();
  llvm::SmallVector<RegisterBuffer, 2> buffers;
  for (auto [set, bytes] : GetRegisterBuffers()) {
    if (!llvm::is_contained(*required, set))
      continue;
    if (Status error = Transfer(set, false); error.Fail())
      return error.takeError();
    buffers.push_back({set, bytes});
  }
  return GetLayout().Read(id, buffers);
}

llvm::Error
NativeRegisterContextFreeBSD_ppc64::WriteRegister(RegisterID id,
                                                  const RegisterValue &value) {
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Write);
  if (!required)
    return required.takeError();
  // Read both halves of a split VSX register before changing either set.
  for (auto set : *required)
    if (Status error = Transfer(set, false); error.Fail())
      return error.takeError();
  if (auto error = GetLayout().Write(id, value, GetRegisterBuffers()))
    return error;
  for (auto set : *required)
    if (Status error = Transfer(set, true); error.Fail())
      return error.takeError();
  return llvm::Error::success();
}

static size_t GetCheckpointSize(llvm::ArrayRef<MutableRegisterBuffer> buffers) {
  size_t size = 0;
  for (const auto &buffer : buffers)
    size += buffer.bytes.size();
  return size;
}

Status NativeRegisterContextFreeBSD_ppc64::ReadAllRegisterValues(
    WritableDataBufferSP &data) {
  auto buffers = GetRegisterBuffers();
  auto image = std::make_shared<DataBufferHeap>(GetCheckpointSize(buffers), 0);
  auto *dst = image->GetBytes();
  for (auto [set, bytes] : buffers) {
    if (Status error = Transfer(set, false); error.Fail())
      return error;
    std::memcpy(dst, bytes.data(), bytes.size());
    dst += bytes.size();
  }
  data = std::move(image);
  return Status();
}

Status NativeRegisterContextFreeBSD_ppc64::WriteAllRegisterValues(
    const DataBufferSP &data) {
  auto buffers = GetRegisterBuffers();
  if (!data || data->GetByteSize() != GetCheckpointSize(buffers))
    return Status::FromErrorString("invalid PowerPC register checkpoint");
  const auto *src = data->GetBytes();
  for (auto [set, bytes] : buffers) {
    std::memcpy(bytes.data(), src, bytes.size());
    src += bytes.size();
    if (Status error = Transfer(set, true); error.Fail())
      return error;
  }
  return Status();
}

#endif // defined(__powerpc64__)
