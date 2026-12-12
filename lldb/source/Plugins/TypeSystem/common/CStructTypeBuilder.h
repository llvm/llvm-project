//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_TYPESYSTEM_COMMON_CSTRUCTTYPEBUILDER_H
#define LLDB_SOURCE_PLUGINS_TYPESYSTEM_COMMON_CSTRUCTTYPEBUILDER_H

#include "lldb/Symbol/CompilerType.h"
#include "lldb/lldb-forward.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

#include <string>

namespace lldb_private {

/// Builds a synthetic plain C struct or union type.
class CStructTypeBuilder {
public:
  /// Start building a struct (or union if \p is_union) named \p name in
  /// \p type_system.
  CStructTypeBuilder(lldb::TypeSystemSP type_system, llvm::StringRef name,
                     bool is_union = false);
  ~CStructTypeBuilder();

  CStructTypeBuilder(const CStructTypeBuilder &) = delete;
  CStructTypeBuilder &operator=(const CStructTypeBuilder &) = delete;

  /// Append a field named \p name of type \p type. \p type must belong to the
  /// TypeSystem the struct is built in.
  void AddField(llvm::StringRef name, CompilerType type);

  /// Complete the type and return it.
  ///
  /// The type can no longer be modified after this function is called.
  ///
  /// Returns an error if any error occurred while building the type.
  llvm::Expected<CompilerType> Finish();

private:
  void AddError(const llvm::Twine &message);

  lldb::TypeSystemSP m_type_system;
  /// The record being built. Invalid if building it failed.
  CompilerType m_type;
  bool m_finished = false;
  /// The errors encountered while building the record.
  std::string m_error;
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_TYPESYSTEM_COMMON_CSTRUCTTYPEBUILDER_H
