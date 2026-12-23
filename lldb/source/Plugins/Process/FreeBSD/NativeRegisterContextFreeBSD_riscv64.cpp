//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__riscv) && __riscv_xlen == 64

#include "NativeRegisterContextFreeBSD_riscv64.h"
#include "NativeProcessFreeBSD.h"
#include "NativeThreadFreeBSD.h"
#include "lldb/Register/RISCV/FreeBSD.h"
#include "lldb/Register/RISCV/Schema.h"
#include "lldb/Utility/DataBufferHeap.h"
#include <cstring>
#include <sys/ptrace.h>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_freebsd;
using namespace lldb_private::registers::riscv;

static_assert(sizeof(reg) == registers::riscv::freebsd::GPRSize);
static_assert(offsetof(reg, t) == 4 * 8);
static_assert(offsetof(reg, s) == 11 * 8);
static_assert(offsetof(reg, a) == 23 * 8);
static_assert(offsetof(reg, sepc) == 31 * 8);
static_assert(sizeof(fpreg) == registers::riscv::freebsd::FPRSize);
static_assert(offsetof(fpreg, fp_fcsr) ==
              registers::riscv::freebsd::FCSROffset);

NativeRegisterContextFreeBSD *
NativeRegisterContextFreeBSD::CreateHostNativeRegisterContextFreeBSD(
    const ArchSpec &arch, NativeThreadFreeBSD &thread) {
  return new NativeRegisterContextFreeBSD_riscv64(arch, thread);
}

static RegisterLayout CreateNativeLayout(NativeThreadFreeBSD &thread) {
  fpreg state{};
  bool fp =
      NativeProcessFreeBSD::PtraceWrapper(PT_GETFPREGS, thread.GetID(), &state)
          .Success();
  auto schema = llvm::cantFail(
      CreateSchema({XLEN::RV64, fp ? registers::riscv::eRegsetMaskFP
                                   : registers::riscv::eRegsetMaskDefault}));
  return llvm::cantFail(registers::riscv::freebsd::CreateLayout(schema));
}

NativeRegisterContextFreeBSD_riscv64::NativeRegisterContextFreeBSD_riscv64(
    const ArchSpec &arch, NativeThreadFreeBSD &thread)
    : NativeRegisterContext(thread, arch, CreateNativeLayout(thread)) {}

llvm::Expected<MutableRegisterBuffer>
NativeRegisterContextFreeBSD_riscv64::ReadRegisterSet(RegisterBufferID set) {
  if (set == buffer::GPR) {
    if (auto error = NativeProcessFreeBSD::PtraceWrapper(PT_GETREGS,
                                                         GetThreadID(), &m_gpr);
        error.Fail())
      return error.takeError();
    return MutableRegisterBuffer{
        buffer::GPR, {reinterpret_cast<uint8_t *>(&m_gpr), sizeof(m_gpr)}};
  }
  if (set == buffer::FPR) {
    if (auto error = NativeProcessFreeBSD::PtraceWrapper(PT_GETFPREGS,
                                                         GetThreadID(), &m_fpr);
        error.Fail())
      return error.takeError();
    return MutableRegisterBuffer{
        buffer::FPR, {reinterpret_cast<uint8_t *>(&m_fpr), sizeof(m_fpr)}};
  }
  return llvm::createStringError("unsupported RISC-V register set");
}

Status
NativeRegisterContextFreeBSD_riscv64::WriteRegisterSet(RegisterBufferID set) {
  if (set == buffer::GPR)
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETREGS, GetThreadID(),
                                               &m_gpr);
  if (set == buffer::FPR)
    return NativeProcessFreeBSD::PtraceWrapper(PT_SETFPREGS, GetThreadID(),
                                               &m_fpr);
  return Status::FromErrorString("unsupported RISC-V register set");
}

llvm::Expected<RegisterValue>
NativeRegisterContextFreeBSD_riscv64::ReadRegister(RegisterID id) {
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Read);
  if (!required)
    return required.takeError();
  if (required->empty())
    return GetLayout().Read(id, {});
  assert(required->size() == 1);
  auto buffer = ReadRegisterSet(required->front());
  if (!buffer)
    return buffer.takeError();
  return GetLayout().Read(id, {{buffer->buffer, buffer->bytes}});
}

llvm::Error NativeRegisterContextFreeBSD_riscv64::WriteRegister(
    RegisterID id, const RegisterValue &value) {
  // A bulk write can include the architectural zero register.
  if (const auto *reg = GetSchema()->Find(id);
      reg && !reg->constant_value.empty())
    return llvm::Error::success();
  auto required =
      GetLayout().GetRequiredBuffers(id, RegisterLayout::Access::Write);
  if (!required)
    return required.takeError();
  assert(required->size() == 1);
  auto buffer = ReadRegisterSet(required->front());
  if (!buffer)
    return buffer.takeError();
  if (auto error = GetLayout().Write(id, value, {*buffer}))
    return error;
  return WriteRegisterSet(buffer->buffer).takeError();
}

Status NativeRegisterContextFreeBSD_riscv64::ReadAllRegisterValues(
    WritableDataBufferSP &data) {
  auto image = std::make_shared<DataBufferHeap>(
      sizeof(m_gpr) + GetBufferSize(buffer::FPR), 0);
  auto *dst = image->GetBytes();
  for (auto set : {buffer::GPR, buffer::FPR}) {
    if (!GetLayout().FindBuffer(set))
      continue;
    auto buffer = ReadRegisterSet(set);
    if (!buffer)
      return Status::FromError(buffer.takeError());
    std::memcpy(dst, buffer->bytes.data(), buffer->bytes.size());
    dst += buffer->bytes.size();
  }
  data = std::move(image);
  return Status();
}

Status NativeRegisterContextFreeBSD_riscv64::WriteAllRegisterValues(
    const DataBufferSP &data) {
  if (!data ||
      data->GetByteSize() != sizeof(m_gpr) + GetBufferSize(buffer::FPR))
    return Status::FromErrorString("invalid RISC-V register checkpoint");
  std::memcpy(&m_gpr, data->GetBytes(), sizeof(m_gpr));
  if (Status error = WriteRegisterSet(buffer::GPR); error.Fail())
    return error;
  if (!GetLayout().FindBuffer(buffer::FPR))
    return Status();
  std::memcpy(&m_fpr, data->GetBytes() + sizeof(m_gpr), sizeof(m_fpr));
  return WriteRegisterSet(buffer::FPR);
}

#endif // defined(__riscv) && __riscv_xlen == 64
