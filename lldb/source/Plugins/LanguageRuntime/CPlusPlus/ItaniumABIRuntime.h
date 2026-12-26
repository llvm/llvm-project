//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_LANGUAGERUNTIME_CPLUSPLUS_ITANIUMABIRUNTIME_H
#define LLDB_SOURCE_PLUGINS_LANGUAGERUNTIME_CPLUSPLUS_ITANIUMABIRUNTIME_H

#include "CommonABIRuntime.h"
#include "lldb/Target/LanguageRuntime.h"
#include "lldb/ValueObject/ValueObject.h"

#include <vector>

namespace lldb_private {

class ItaniumABIRuntime : public CommonABIRuntime {
public:
  ItaniumABIRuntime(Process *process);

  llvm::StringRef GetName() const override;

  bool IsVTableSymbol(Mangled &manged) const override;

  bool GetDynamicTypeAndAddress(ValueObject &in_value,
                                lldb::DynamicValueType use_dynamic,
                                const LanguageRuntime::VTableInfo &vtable_info,
                                TypeAndOrName &class_type_or_name,
                                Address &dynamic_address) override;

  bool GetDynamicTypeAndAddressFromVTablePointer(
      ValueObject &in_value, lldb::DynamicValueType use_dynamic,
      lldb::addr_t vtable_load_addr, TypeAndOrName &class_type_or_name,
      Address &dynamic_address) override;

  void AppendExceptionBreakpointFunctions(std::vector<const char *> &names,
                                          bool catch_bp, bool throw_bp,
                                          bool for_expressions) override;

  void AppendExceptionBreakpointFilterModules(FileSpecList &list,
                                              const Target &target) override;

  lldb::ValueObjectSP
  GetExceptionObjectForThread(lldb::ThreadSP thread_sp) override;

private:
  TypeAndOrName FindTypeInfoWithClangVTable(
      ValueObject &in_value,
      const LanguageRuntime::VTableInfo &vtable_info) const;

  TypeAndOrName FindTypeInfoWithDemangling(
      ValueObject &in_value,
      const LanguageRuntime::VTableInfo &vtable_info) const;

  TypeAndOrName GetTypeInfo(ValueObject &in_value,
                            const LanguageRuntime::VTableInfo &vtable_info);

  /// Derive the dynamic type by reading the Itanium RTTI reachable from the
  /// vtable pointer, for when no vtable symbol covers it.
  TypeAndOrName GetTypeInfoFromRTTI(ValueObject &in_value,
                                    lldb::addr_t vtable_load_addr);

  /// Shared tail of both dynamic-type paths: reject a non-dynamic result and
  /// apply the Itanium offset_to_top to find the start of the complete object.
  bool ApplyOffsetToTop(ValueObject &in_value,
                        const TypeAndOrName &class_type_or_name,
                        lldb::addr_t vtable_load_addr,
                        Address &dynamic_address);
};

} // namespace lldb_private

#endif
