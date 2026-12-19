//===-- NativeRegisterContextLinux_riscv64.cpp ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__riscv) && __riscv_xlen == 64

#include "NativeRegisterContextLinux_riscv64.h"

#include "Plugins/Process/Linux/NativeProcessLinux.h"
#include "Plugins/Process/Linux/Procfs.h"
#include "Plugins/Process/Linux/RegisterPacketOffsets_riscv64.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Register/RISCV/ID.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Status.h"

// System includes - They have to be included after framework includes because
// they define some macros which collide with variable names in other modules
#include <elf.h>
#include <sys/ptrace.h>
#include <sys/uio.h>

#ifndef PTRACE_GETREGSET
#define PTRACE_GETREGSET 0x4204
#endif

namespace reg_ids = lldb_private::registers::riscv::id;
using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_linux;

std::unique_ptr<NativeRegisterContextLinux>
NativeRegisterContextLinux::CreateHostNativeRegisterContextLinux(
    const ArchSpec &target_arch, NativeThreadLinux &native_thread) {
  switch (target_arch.GetMachine()) {
  case llvm::Triple::riscv64: {
    using namespace registers::riscv;
    auto fp = registers::riscv::eRegsetMaskDefault;

    std::array<uint8_t, registers::riscv::linux_::FPRSize> fpr;
    struct iovec ioVec;
    ioVec.iov_base = fpr.data();
    ioVec.iov_len = sizeof(fpr);
    unsigned int regset = NT_FPREGSET;

    if (NativeProcessLinux::PtraceWrapper(PTRACE_GETREGSET,
                                          native_thread.GetID(), &regset,
                                          &ioVec, sizeof(fpr))
            .Success()) {
      fp = registers::riscv::eRegsetMaskFP;
    }

    auto layout = llvm::cantFail(registers::riscv::linux_::CreateLayout(
        llvm::cantFail(CreateSchema({XLEN::RV64, fp}))));
    return std::make_unique<NativeRegisterContextLinux_riscv64>(
        target_arch, native_thread, std::move(layout));
  }
  default:
    llvm_unreachable("have no register context for architecture");
  }
}

llvm::Expected<ArchSpec>
NativeRegisterContextLinux::DetermineArchitecture(lldb::tid_t tid) {
  return HostInfo::GetArchitecture();
}

NativeRegisterContextLinux_riscv64::NativeRegisterContextLinux_riscv64(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread,
    RegisterLayout layout)
    : NativeRegisterContext(native_thread, target_arch, std::move(layout)),
      NativeRegisterContextLinux(native_thread) {
  m_gpr_is_valid = false;
  m_fpu_is_valid = false;
}

std::vector<uint32_t>
NativeRegisterContextLinux_riscv64::GetRegisterPacketOffsets() const {
  return GetRISCV64PacketOffsets(*GetSchema());
}

llvm::Expected<RegisterValue>
NativeRegisterContextLinux_riscv64::ReadRegister(RegisterID id) {
  using namespace registers::riscv;
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Read);
  if (!required)
    return required.takeError();
  if (required->empty())
    return GetLayout().Read(id, {});
  // Linux RV64 stores each non-constant value in exactly one regset.
  assert(required->size() == 1);
  bool gp = required->front() == buffer::GPR;
  if (Status error = gp ? ReadGPR() : ReadFPR(); error.Fail())
    return error.takeError();
  auto bytes =
      gp ? llvm::ArrayRef<uint8_t>(m_gpr) : llvm::ArrayRef<uint8_t>(m_fpr);
  return GetLayout().Read(id, {{required->front(), bytes}});
}

llvm::Error
NativeRegisterContextLinux_riscv64::WriteRegister(RegisterID id,
                                                  const RegisterValue &value) {
  using namespace registers::riscv;
  if (auto *reg = GetSchema()->Find(id); reg && !reg->constant_value.empty())
    return llvm::Error::success();
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Write);
  if (!required)
    return required.takeError();
  assert(required->size() == 1);
  bool gp = required->front() == buffer::GPR;
  if (Status error = gp ? ReadGPR() : ReadFPR(); error.Fail())
    return error.takeError();
  auto bytes = gp ? llvm::MutableArrayRef<uint8_t>(m_gpr)
                  : llvm::MutableArrayRef<uint8_t>(m_fpr);
  if (auto error = GetLayout().Write(id, value, {{required->front(), bytes}}))
    return error;
  return (gp ? WriteGPR() : WriteFPR()).takeError();
}

Status NativeRegisterContextLinux_riscv64::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  Status error;

  data_sp.reset(new DataBufferHeap(GetRegContextSize(), 0));

  error = ReadGPR();
  if (error.Fail())
    return error;

  if (GetSchema()->Find(registers::riscv::id::FCSR)) {
    error = ReadFPR();
    if (error.Fail())
      return error;
  }

  uint8_t *dst = const_cast<uint8_t *>(data_sp->GetBytes());
  ::memcpy(dst, GetGPRBuffer(), GetGPRSize());
  dst += GetGPRSize();
  if (GetSchema()->Find(registers::riscv::id::FCSR))
    ::memcpy(dst, GetFPRBuffer(), GetFPRSize());

  return error;
}

Status NativeRegisterContextLinux_riscv64::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  Status error;

  if (!data_sp) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextLinux_riscv64::%s invalid data_sp provided",
        __FUNCTION__);
    return error;
  }

  if (data_sp->GetByteSize() != GetRegContextSize()) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextLinux_riscv64::%s data_sp contained mismatched "
        "data size, expected %" PRIu64 ", actual %" PRIu64,
        __FUNCTION__, GetRegContextSize(), data_sp->GetByteSize());
    return error;
  }

  uint8_t *src = const_cast<uint8_t *>(data_sp->GetBytes());
  if (src == nullptr) {
    error = Status::FromErrorStringWithFormat(
        "NativeRegisterContextLinux_riscv64::%s "
        "DataBuffer::GetBytes() returned a null "
        "pointer",
        __FUNCTION__);
    return error;
  }
  // This is a full saved image. WriteGPR and WriteFPR must not fetch
  // current values over the restored bytes after a stop invalidated them.
  ::memcpy(GetGPRBuffer(), src, GetGPRSize());
  m_gpr_is_valid = true;

  error = WriteGPR();
  if (error.Fail())
    return error;

  src += GetGPRSize();

  if (GetSchema()->Find(registers::riscv::id::FCSR)) {
    ::memcpy(GetFPRBuffer(), src, GetFPRSize());
    m_fpu_is_valid = true;

    error = WriteFPR();
    if (error.Fail())
      return error;
  }

  return error;
}

size_t NativeRegisterContextLinux_riscv64::GetRegContextSize() {
  size_t size = GetGPRSize();
  if (GetSchema()->Find(registers::riscv::id::FCSR))
    size += GetFPRSize();
  return size;
}

Status NativeRegisterContextLinux_riscv64::ReadGPR() {
  Status error;

  if (m_gpr_is_valid)
    return error;

  struct iovec ioVec;
  ioVec.iov_base = GetGPRBuffer();
  ioVec.iov_len = GetGPRSize();

  error = ReadRegisterSet(&ioVec, GetGPRSize(), NT_PRSTATUS);

  if (error.Success())
    m_gpr_is_valid = true;

  return error;
}

Status NativeRegisterContextLinux_riscv64::WriteGPR() {
  Status error = ReadGPR();
  if (error.Fail())
    return error;

  struct iovec ioVec;
  ioVec.iov_base = GetGPRBuffer();
  ioVec.iov_len = GetGPRSize();

  m_gpr_is_valid = false;

  return WriteRegisterSet(&ioVec, GetGPRSize(), NT_PRSTATUS);
}

Status NativeRegisterContextLinux_riscv64::ReadFPR() {
  Status error;

  if (m_fpu_is_valid)
    return error;

  struct iovec ioVec;
  ioVec.iov_base = GetFPRBuffer();
  ioVec.iov_len = GetFPRSize();

  error = ReadRegisterSet(&ioVec, GetFPRSize(), NT_FPREGSET);

  if (error.Success())
    m_fpu_is_valid = true;

  return error;
}

Status NativeRegisterContextLinux_riscv64::WriteFPR() {
  Status error = ReadFPR();
  if (error.Fail())
    return error;

  struct iovec ioVec;
  ioVec.iov_base = GetFPRBuffer();
  ioVec.iov_len = GetFPRSize();

  m_fpu_is_valid = false;

  return WriteRegisterSet(&ioVec, GetFPRSize(), NT_FPREGSET);
}

void NativeRegisterContextLinux_riscv64::InvalidateAllRegisters() {
  m_gpr_is_valid = false;
  m_fpu_is_valid = false;
}

#endif // defined (__riscv) && __riscv_xlen == 64
