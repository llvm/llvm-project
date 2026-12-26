//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_CONTEXT_H
#define LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_CONTEXT_H

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "BuiltinTypes.h"
#include "DeclarationContext.h"
#include "LanguageOpts.h"
#include "Type.h"

#include "llvm/Support/Casting.h"

#include <map>
#include <tuple>

namespace lldb_private {
namespace clike {

/// Owns all the Type nodes in one TypeSystemClike instance.
class Context {
public:
  explicit Context(LanguageOpts opts)
      : m_opts(std::move(opts)), builtin_types(m_opts, identifiers) {
    // The canonical builtins are created by KnownBuiltinTypes rather than
    // through Track, so claim ownership of them here.
    builtin_types.ForEachType(
        [this](Type *type) { type->SetOwningContext(*this); });
  }

  const LanguageOpts &GetLanguageOpts() const { return m_opts; }

  /// The declaration context of all declarations that are not nested in a
  /// namespace, record or function.
  const DeclarationContext &GetGlobalScope() const { return m_global_scope; }

  /// Returns the target's pointer width in bytes.
  uint64_t GetPointerSize() const {
    return m_opts.GetBuiltinSizes().pointer_size;
  }

  /// Returns a builtin type for the given attributes. When the attributes
  /// match one of the enumerated C/C++/Objective-C builtin types, the shared
  /// canonical instance is returned. Otherwise, a bespoke type is created.
  BuiltinType *GetBuiltinType(llvm::StringRef name,
                              std::optional<uint64_t> byte_size,
                              lldb::Encoding encoding, lldb::Format format);

  /// The canonical builtin type instance for a specific builtin kind.
  BuiltinType *GetBuiltinType(BuiltinKind kind) {
    return builtin_types.Get(kind);
  }

  /// Return the builtin kind for a \p bit_size wide value of \p encoding.
  std::optional<BuiltinKind>
  GetBuiltinKindForEncodingAndBitSize(lldb::Encoding encoding,
                                      size_t bit_size) const {
    return builtin_types.KindForEncodingAndBitSize(encoding, bit_size);
  }

  /// The canonical builtin type whose spelling is \p name (e.g. "unsigned
  /// long"), or std::nullopt if no builtin is spelled that way.
  std::optional<BuiltinType *> GetBuiltinTypeByName(llvm::StringRef name) {
    return builtin_types.MatchByName(name);
  }

  /// Intern a name into this Context's IdentifierMap.
  Identifier GetIdentifier(llvm::StringRef name) {
    return identifiers.get(name);
  }

private:
  /// Required to be called for all types (except known builtins) that belong to
  /// this context.
  template <typename T> T *Track(std::unique_ptr<T> type) {
    T *result = type.get();
    result->SetOwningContext(*this);
    m_types.push_back(std::move(type));
    return result;
  }

  std::vector<std::unique_ptr<Type>> m_types;
  /// Target/language configuration.
  LanguageOpts m_opts;
  IdentifierMap identifiers;
  KnownBuiltinTypes builtin_types;
  /// The global scope (see GetGlobalScope).
  GlobalScope m_global_scope;
};

} // namespace clike
} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_CONTEXT_H
