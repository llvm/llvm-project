//===------ NativeRegisterContextAIX_ppc64.cpp ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc64__)

#include "NativeRegisterContextAIX_ppc64.h"

#include "NativeThreadAIX.h"
#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/RegisterValue.h"

namespace reg_ids = lldb_private::registers::ppc64::id;
using namespace lldb;
using namespace lldb_private;

namespace {
namespace OSLayout = registers::ppc64::aix;
} // namespace
using namespace lldb_private::process_aix;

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
    : NativeRegisterContext(
          native_thread, target_arch,
          llvm::cantFail(registers::ppc64::aix::CreateLayout(target_arch))),
      NativeRegisterContextAIX(native_thread) {
  switch (target_arch.GetMachine()) {
  case llvm::Triple::ppc:
    new (&m_gpr_storage.gpr32) OSLayout::GPR_PPC{};
    m_gpr = &m_gpr_storage.gpr32;
    break;
  case llvm::Triple::ppc64:
    new (&m_gpr_storage.gpr64) OSLayout::GPR_PPC64{};
    m_gpr = &m_gpr_storage.gpr64;
    break;
  default:
    llvm_unreachable("Unhandled target architecture.");
  }
}

llvm::Expected<RegisterValue>
NativeRegisterContextAIX_ppc64::ReadRegister(RegisterID id) {
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  auto required = GetLayout().GetRequiredBuffers(descriptor->id,
                                                 RegisterLayout::Access::Read);
  if (!required)
    return required.takeError();

  for (RegisterBufferID buffer : *required) {
    Status status;

    switch (buffer) {
    case OSLayout::buffer::GPR:
      status = ReadGPR();
      break;
    default:
      return Status::FromErrorString("unsupported register buffer").ToError();
    }

    if (status.Fail())
      return status.ToError();
  }

  auto value = ReadMappedRegister(
      descriptor->id,
      {{OSLayout::buffer::GPR,
        {reinterpret_cast<const uint8_t *>(GetGPRBuffer()), GetGPRSize()}}});

  return value;
}

llvm::Error
NativeRegisterContextAIX_ppc64::WriteRegister(RegisterID id,
                                              const RegisterValue &reg_value) {
  auto description = GetSchema();
  const auto *descriptor = description ? description->Find(id) : nullptr;
  if (!descriptor)
    return Status::FromErrorString("unknown register").ToError();

  auto required = GetLayout().GetRequiredBuffers(descriptor->id,
                                                 RegisterLayout::Access::Write);
  if (!required)
    return required.takeError();

  for (RegisterBufferID buffer : *required) {
    Status status;

    switch (buffer) {
    case OSLayout::buffer::GPR:
      status = ReadGPR();
      break;
    default:
      return Status::FromErrorString("unsupported register buffer").ToError();
    }

    if (status.Fail())
      return status.ToError();
  }

  if (auto error = WriteMappedRegister(
          descriptor->id, reg_value,
          {{OSLayout::buffer::GPR,
            {reinterpret_cast<uint8_t *>(GetGPRBuffer()), GetGPRSize()}}}))
    return error;

  for (RegisterBufferID buffer : *required) {
    Status status;

    switch (buffer) {
    case OSLayout::buffer::GPR:
      status = WriteGPR();
      break;
    default:
      return Status::FromErrorString("unsupported register buffer").ToError();
    }

    if (status.Fail())
      return status.ToError();
  }

  return llvm::Error::success();
}

Status NativeRegisterContextAIX_ppc64::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  return Status("unimplemented");
}

Status NativeRegisterContextAIX_ppc64::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  return Status("unimplemented");
}

bool NativeRegisterContextAIX_ppc64::IsGPR(unsigned reg) const {
  return reg <= reg_ids::k_last_gpr;
}

bool NativeRegisterContextAIX_ppc64::IsFPR(unsigned reg) const {
  return (reg_ids::k_first_fpr <= reg && reg <= reg_ids::k_last_fpr);
}

bool NativeRegisterContextAIX_ppc64::IsVMX(unsigned reg) const {
  return (reg >= reg_ids::k_first_vmx) && (reg <= reg_ids::k_last_vmx);
}

bool NativeRegisterContextAIX_ppc64::IsVSX(unsigned reg) const {
  return (reg >= reg_ids::k_first_vsx) && (reg <= reg_ids::k_last_vsx);
}

uint32_t NativeRegisterContextAIX_ppc64::CalculateFprOffset(
    const RegisterDescriptor *reg_info) const {
  return 0;
}

uint32_t NativeRegisterContextAIX_ppc64::CalculateVmxOffset(
    const RegisterDescriptor *reg_info) const {
  return 0;
}

uint32_t NativeRegisterContextAIX_ppc64::CalculateVsxOffset(
    const RegisterDescriptor *reg_info) const {
  return 0;
}

#endif // defined(__powerpc64__)
