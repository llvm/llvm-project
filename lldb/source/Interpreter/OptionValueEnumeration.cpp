//===-- OptionValueEnumeration.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Interpreter/OptionValueEnumeration.h"

#include "lldb/Interpreter/OptionValue.h"
#include "lldb/Utility/StringList.h"
#include "llvm/ADT/STLExtras.h"

using namespace lldb;
using namespace lldb_private;

OptionValueEnumeration::OptionValueEnumeration(
    const OptionEnumValues &enumerators, enum_type value)
    : m_current_value(value), m_default_value(value) {
  SetEnumerations(enumerators);
}

void OptionValueEnumeration::DumpEnum(Stream &strm, enum_type value) {
  for (llvm::StringRef name : GetSortedNames())
    if (m_enumerations.find(name)->second.value == value) {
      strm.PutCString(name);
      return;
    }

  strm.Printf("%" PRIu64, (uint64_t)value);
}

void OptionValueEnumeration::DumpValue(const ExecutionContext *exe_ctx,
                                       Stream &strm, uint32_t dump_mask) {
  if (dump_mask & eDumpOptionType)
    strm.Printf("(%s)", GetTypeAsCString());
  if (dump_mask & eDumpOptionValue) {
    if (dump_mask & eDumpOptionType)
      strm.PutCString(" = ");
    DumpEnum(strm, m_current_value);
    if (dump_mask & eDumpOptionDefaultValue &&
        m_current_value != m_default_value) {
      DefaultValueFormat label(strm);
      DumpEnum(strm, m_default_value);
    }
  }
}

llvm::json::Value
OptionValueEnumeration::ToJSON(const ExecutionContext *exe_ctx) const {
  for (llvm::StringRef name : GetSortedNames()) {
    if (m_enumerations.find(name)->second.value == m_current_value)
      return name;
  }

  return std::to_string(static_cast<uint64_t>(m_current_value));
}

Status OptionValueEnumeration::SetValueFromString(llvm::StringRef value,
                                                  VarSetOperationType op) {
  Status error;
  switch (op) {
  case eVarSetOperationClear:
    Clear();
    NotifyValueChanged();
    break;

  case eVarSetOperationReplace:
  case eVarSetOperationAssign: {
    auto enumerator_it = m_enumerations.find(value.trim());
    if (enumerator_it != m_enumerations.end()) {
      m_current_value = enumerator_it->second.value;
      NotifyValueChanged();
    } else {
      StreamString error_strm;
      error_strm.Format("invalid enumeration value '{0}'", value);
      llvm::SmallVector<llvm::StringRef> names = GetSortedNames();
      if (!names.empty()) {
        error_strm.Format(", valid values are: {0}", names[0]);
        for (llvm::StringRef name : llvm::ArrayRef(names).drop_front())
          error_strm.Format(", {0}", name);
      }
      error = Status(error_strm.GetString().str());
    }
    break;
  }

  case eVarSetOperationInsertBefore:
  case eVarSetOperationInsertAfter:
  case eVarSetOperationRemove:
  case eVarSetOperationAppend:
  case eVarSetOperationInvalid:
    error = OptionValue::SetValueFromString(value, op);
    break;
  }
  return error;
}

void OptionValueEnumeration::SetEnumerations(
    const OptionEnumValues &enumerators) {
  m_enumerations.clear();

  for (const auto &enumerator : enumerators)
    m_enumerations.try_emplace(
        enumerator.string_value,
        EnumeratorInfo{enumerator.value, enumerator.usage});
}

llvm::SmallVector<llvm::StringRef>
OptionValueEnumeration::GetSortedNames() const {
  llvm::SmallVector<llvm::StringRef> names(m_enumerations.keys());
  llvm::sort(names);
  return names;
}

void OptionValueEnumeration::AutoComplete(CommandInterpreter &interpreter,
                                          CompletionRequest &request) {
  const bool has_prefix = !request.GetCursorArgumentPrefix().empty();
  for (llvm::StringRef name : GetSortedNames()) {
    if (has_prefix)
      request.TryCompleteCurrentArg(name);
    else
      request.AddCompletion(name);
  }
}
