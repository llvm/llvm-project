//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_LEGACYREGISTERTABLE_H
#define LLDB_REGISTER_LEGACYREGISTERTABLE_H

#include "lldb/Register/RegisterSchema.h"
#include "lldb/Utility/RegisterInfo.h"

namespace lldb_private {
/// Temporary projection for a migrated producer serving record-based clients.
/// The producer supplies its historical offsets in table order. They can be
/// placeholders and must never be used to infer a RegisterLayout.
class LegacyRegisterTable {
public:
  static llvm::Expected<LegacyRegisterTable>
  Create(RegisterSchema::SP schema, llvm::ArrayRef<uint32_t> offsets);

  LegacyRegisterTable(LegacyRegisterTable &&) = default;
  RegisterSchema::SP GetSchema() const { return m_schema; }
  llvm::ArrayRef<RegisterInfo> GetRegisters() const { return m_registers; }
  llvm::ArrayRef<RegisterSet> GetSets() const { return m_sets; }

private:
  LegacyRegisterTable() = default;

  // Records borrow names and types from the schema. Sentinel-terminated lists
  // are owned here because legacy records allow clients to modify them.
  RegisterSchema::SP m_schema;
  std::vector<std::vector<uint32_t>> m_lists;
  std::vector<RegisterInfo> m_registers;
  std::vector<RegisterSet> m_sets;
};
} // namespace lldb_private
#endif
