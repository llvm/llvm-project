//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterPacketLayout.h"
#include "llvm/ADT/STLExtras.h"
#include <limits>

using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;

llvm::Expected<RegisterPacketLayout>
RegisterPacketLayout::Create(std::shared_ptr<const RegisterSchema> schema,
                             llvm::ArrayRef<RegisterID> order,
                             lldb::ByteOrder byte_order,
                             llvm::ArrayRef<uint32_t> wire_offsets) {
  if (!schema || (byte_order != lldb::eByteOrderLittle &&
                  byte_order != lldb::eByteOrderBig))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid register packet schema");

  RegisterPacketLayout result;
  result.m_schema = std::move(schema);

  for (RegisterID id : order)
    if (!result.m_schema->Find(id) ||
        !result.m_indices.emplace(id, result.m_indices.size()).second)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "invalid register packet order");

  // Existing servers can publish a sparse packet, including padding and
  // composite registers backed by several other entries.
  if (!wire_offsets.empty()) {
    if (order.size() != wire_offsets.size())
      return llvm::createStringError("inconsistent packet offsets");
    for (auto [i, id] : llvm::enumerate(order)) {
      const auto &reg = *result.m_schema->Find(id);
      uint32_t offset = wire_offsets[i];
      bool primary = reg.value_registers.empty();
      if (primary) {
        if (offset > UINT32_MAX - reg.byte_size)
          return llvm::createStringError("register packet is too large");
        result.m_byte_size =
            std::max(result.m_byte_size, offset + reg.byte_size);
      }
      result.m_entries.push_back(
          {id, offset, reg.byte_size, primary, result.m_indices.at(id)});
    }
    return result;
  }

  for (RegisterID id : order) {
    const auto &reg = *result.m_schema->Find(id);
    bool alias = reg.value_registers.size() == 1 &&
                 result.m_indices.count(reg.value_registers.front());
    uint32_t offset = 0;
    if (!alias) {
      if (reg.byte_size >
          std::numeric_limits<uint32_t>::max() - result.m_byte_size)
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "register packet is too large");

      offset = result.m_byte_size;
      result.m_byte_size += reg.byte_size;
    }

    result.m_entries.push_back(
        {id, offset, reg.byte_size, !alias, result.m_indices.at(id)});
  }

  // The schema has already checked slice bounds and cycles. Follow visible
  // parents only. A hidden parent leaves its child with its own packet slot.
  for (Entry &entry : result.m_entries) {
    if (entry.primary)
      continue;
    const Entry *current = &entry;
    uint32_t offset = 0;
    while (!current->primary) {
      const auto &reg = *result.m_schema->Find(current->id);
      current =
          &result.m_entries[result.m_indices.at(reg.value_registers.front())];
      offset += byte_order == lldb::eByteOrderBig
                    ? current->byte_size - reg.byte_size - reg.value_byte_offset
                    : reg.value_byte_offset;
    }
    entry.byte_offset = current->byte_offset + offset;
  }
  return result;
}

std::optional<uint32_t>
RegisterPacketLayout::GetWireNumber(RegisterID id) const {
  auto position = m_indices.find(id);
  if (position == m_indices.end())
    return std::nullopt;
  auto number = m_entries[position->second].wire_number;
  return number == LLDB_INVALID_REGNUM ? std::nullopt
                                       : std::optional<uint32_t>(number);
}
std::vector<uint32_t>
RegisterPacketLayout::GetWireNumbers(llvm::ArrayRef<RegisterID> ids) const {
  std::vector<uint32_t> numbers;
  for (RegisterID id : ids)
    if (auto number = GetWireNumber(id))
      numbers.push_back(*number);
  return numbers;
}
