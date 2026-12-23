//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Metadata lookup and scalar access shared by register backends.
///
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterContext.h"

using namespace lldb_private;

RegisterSchema::SP RegisterContext::GetSchemaOrEmpty() const {
  if (auto schema = GetSchema())
    return schema;
  static const auto empty = llvm::cantFail(RegisterSchema::Create({}));
  return empty;
}

llvm::Expected<RegisterID>
RegisterContext::ResolveRegisterNumber(lldb::RegisterKind kind,
                                       uint32_t number) const {
  auto description = GetSchema();
  const auto *reg =
      description ? description->FindByNumber(kind, number) : nullptr;
  if (!reg)
    return llvm::createStringError("unknown register number");

  return reg->id;
}

uint64_t RegisterContext::ReadRegisterAsUnsigned(RegisterID id,
                                                 uint64_t fail_value) {
  auto value = ReadRegister(id);
  if (!value) {
    llvm::consumeError(value.takeError());
    return fail_value;
  }

  return value->GetAsUInt64(fail_value);
}

llvm::Error RegisterContext::WriteRegisterFromUnsigned(RegisterID id,
                                                       uint64_t value) {
  auto description = GetSchema();
  const auto *reg = description ? description->Find(id) : nullptr;
  if (!reg)
    return llvm::createStringError("unknown register ID");

  RegisterValue encoded;
  if (!encoded.SetUInt(value, reg->byte_size))
    return llvm::createStringError("register cannot hold an unsigned value");

  return WriteRegister(id, encoded);
}
