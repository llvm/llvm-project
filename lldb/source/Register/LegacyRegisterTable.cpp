//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/LegacyRegisterTable.h"
#include "llvm/ADT/STLExtras.h"

using namespace lldb;
using namespace lldb_private;

llvm::Expected<LegacyRegisterTable>
LegacyRegisterTable::Create(RegisterSchema::SP schema,
                            llvm::ArrayRef<uint32_t> offsets) {
  if (!schema || schema->GetRegisters().size() != offsets.size())
    return llvm::createStringError("expected one legacy offset per register");

  LegacyRegisterTable table;
  table.m_schema = schema;
  auto numbers =
      [&](llvm::ArrayRef<RegisterID> ids) -> llvm::Expected<uint32_t *> {
    if (ids.empty())
      return nullptr;
    auto &list = table.m_lists.emplace_back();
    for (auto id : ids) {
      uint32_t number = schema->Find(id)->numbers[eRegisterKindLLDB];
      if (number == LLDB_INVALID_REGNUM)
        return llvm::createStringError(
            "missing LLDB number for register reference");
      list.push_back(number);
    }
    list.push_back(LLDB_INVALID_REGNUM);
    return list.data();
  };

  for (const auto &[reg, offset] :
       llvm::zip_equal(schema->GetRegisters(), offsets)) {
    auto sources = numbers(reg.value_registers);
    if (!sources)
      return sources.takeError();
    auto invalidates = numbers(reg.invalidate_registers);
    if (!invalidates)
      return invalidates.takeError();

    RegisterInfo &info = table.m_registers.emplace_back();
    info.name = reg.name.c_str();
    info.alt_name = reg.alt_name.empty() ? nullptr : reg.alt_name.c_str();
    info.byte_size = reg.byte_size;
    info.byte_offset = offset;
    info.encoding = reg.encoding;
    info.format = reg.format;
    llvm::copy(reg.numbers, info.kinds);
    info.value_regs = *sources;
    info.invalidate_regs = *invalidates;
    info.register_type = reg.type;
  }

  for (const RegisterGroup &group : schema->GetGroups()) {
    auto &indices = table.m_lists.emplace_back();
    for (auto id : group.registers)
      indices.push_back(*schema->GetIndex(id));
    indices.push_back(LLDB_INVALID_REGNUM);
    table.m_sets.push_back({group.name.c_str(), group.short_name.c_str(),
                            group.registers.size(), indices.data()});
  }
  return table;
}
