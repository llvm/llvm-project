//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_LANGUAGERUNTIME_CPLUSPLUS_COMMONABIRUNTIME_H
#define LLDB_SOURCE_PLUGINS_LANGUAGERUNTIME_CPLUSPLUS_COMMONABIRUNTIME_H

#include "lldb/Target/LanguageRuntime.h"
#include "lldb/Target/Process.h"
#include "lldb/ValueObject/ValueObject.h"

#include <map>
#include <mutex>

namespace lldb_private {

class CommonABIRuntime {
public:
  virtual ~CommonABIRuntime() = default;

  virtual llvm::StringRef GetName() const = 0;

  virtual bool IsVTableSymbol(Mangled &mangled) const { return false; }

  virtual bool GetDynamicTypeAndAddress(
      ValueObject &in_value, lldb::DynamicValueType use_dynamic,
      const LanguageRuntime::VTableInfo &vtable_info,
      TypeAndOrName &class_type_or_name, Address &dynamic_address) {
    return false;
  }

  /// Derive the dynamic type from the ABI's runtime type information, given
  /// only the vtable pointer. This is the fallback for when the symbol-based
  /// path above finds no type: no vtable symbol covers the pointer, or the one
  /// that does names no class of the module.
  ///
  /// \return
  ///     True if a dynamic type was resolved, false if this ABI cannot
  ///     resolve one without a vtable symbol.
  virtual bool GetDynamicTypeAndAddressFromVTablePointer(
      ValueObject &in_value, lldb::DynamicValueType use_dynamic,
      lldb::addr_t vtable_load_addr, TypeAndOrName &class_type_or_name,
      Address &dynamic_address) {
    return false;
  }

  virtual void
  AppendExceptionBreakpointFunctions(std::vector<const char *> &names,
                                     bool catch_bp, bool throw_bp,
                                     bool for_expressions) {}

  virtual void AppendExceptionBreakpointFilterModules(FileSpecList &list,
                                                      const Target &target) {}

  virtual lldb::ValueObjectSP
  GetExceptionObjectForThread(lldb::ThreadSP thread_sp) {
    return {};
  }

protected:
  CommonABIRuntime(Process *process);

  /// Find a type by its name, preferably in `preferred_module`.
  ///
  /// `any_found` will be set to `true` if any type with the name is found.
  /// Even if a type with the name was found, this function may return an empty
  /// `TypeSP` if the type is not a C++ type.
  lldb::TypeSP LookupTypeByName(llvm::StringRef type_name,
                                lldb::ModuleSP preferred_module,
                                bool &any_found) const;

  TypeAndOrName GetDynamicTypeInfo(const lldb_private::Address &vtable_addr);

  void SetDynamicTypeInfo(const lldb_private::Address &vtable_addr,
                          const TypeAndOrName &type_info);

protected:
  Process *m_process;
  std::mutex m_mutex;

private:
  using DynamicTypeCache = std::map<Address, TypeAndOrName>;

  DynamicTypeCache m_dynamic_type_map;
};

} // namespace lldb_private

#endif
