//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_SCOPEDTYPE_H
#define LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_SCOPEDTYPE_H

#include <cassert>
#include <string>
#include <utility>

#include "DeclarationContext.h"
#include "Identifier.h"
#include "NamedType.h"
#include "Type.h"

namespace lldb_private {
namespace clike {

/// A named type declared in a scope.
///
/// \see DeclarationContext
template <typename Base> class ScopedType : public NamedType<Base> {
public:
  /// \p unqualified_name The name without the enclosing scopes. Must not be
  /// empty.
  /// \p decl_context The scope the type is declared in. Any remaining
  /// arguments are forwarded to the base class.
  template <typename... Args>
  ScopedType(Identifier unqualified_name,
             const DeclarationContext &decl_context, Args &&...args)
      : NamedType<Base>(unqualified_name, std::forward<Args>(args)...),
        m_decl_context(decl_context) {
    assert(!unqualified_name.GetName().empty() && "ScopedType needs a name");
  }

  std::string GetName() const override {
    return QualifyName(&m_decl_context, this->GetUnqualifiedName().GetName());
  }

  const DeclarationContext &GetDeclContext() const override {
    return m_decl_context;
  }

private:
  const DeclarationContext &m_decl_context;
};

} // namespace clike
} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_SCOPEDTYPE_H
