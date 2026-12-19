//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterContextELFCore_s390x.h"

#include "lldb/Target/Thread.h"
#include "lldb/Register/S390X/Linux.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Register/RegisterValue.h"

#include <memory>

namespace buffer = lldb_private::registers::s390x::linux_::buffer;
using namespace lldb_private;

RegisterContextELFCore_s390x::RegisterContextELFCore_s390x(
    Thread &thread, RegisterLayout layout, const DataExtractor &gpregset,
    llvm::ArrayRef<CoreNote> notes)
    : ThreadRegisterContext(thread, 0, std::move(layout)) {
  m_gpr_buffer = std::make_shared<DataBufferHeap>(gpregset.GetDataStart(),
                                                  gpregset.GetByteSize());
  m_gpr.SetData(m_gpr_buffer);
  m_gpr.SetByteOrder(gpregset.GetByteOrder());

  DataExtractor fpregset =
      getRegset(notes, GetTargetArchitecture().GetTriple(), FPR_Desc);
  m_fpr_buffer = std::make_shared<DataBufferHeap>(fpregset.GetDataStart(),
                                                  fpregset.GetByteSize());
  m_fpr.SetData(m_fpr_buffer);
  m_fpr.SetByteOrder(fpregset.GetByteOrder());
}

RegisterContextELFCore_s390x::~RegisterContextELFCore_s390x() = default;

llvm::Expected<RegisterValue>
RegisterContextELFCore_s390x::ReadRegister(RegisterID id) {
  auto description = GetSchema();
  const auto *reg_info = description ? description->Find(id) : nullptr;
  if (!reg_info)
    return llvm::createStringError("unknown register ID");

  RegisterValue value;
  if (!reg_info)
    return llvm::createStringError("register value is unavailable");

  const auto *reg = GetSchema()->Find(reg_info->id);
  if (!reg)
    return llvm::createStringError("register value is unavailable");

  auto result = ReadMappedRegister(
      reg->id, {{buffer::GPR, {m_gpr.GetDataStart(), m_gpr.GetByteSize()}},
                {buffer::FPR, {m_fpr.GetDataStart(), m_fpr.GetByteSize()}}});

  return result;
}

bool RegisterContextELFCore_s390x::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  return false;
}

llvm::Error
RegisterContextELFCore_s390x::WriteRegister(RegisterID id,
                                            const RegisterValue &value) {
  return llvm::createStringError("register write is unavailable");
}

bool RegisterContextELFCore_s390x::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  return false;
}

bool RegisterContextELFCore_s390x::HardwareSingleStep(bool enable) {
  return false;
}
