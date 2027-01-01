//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_DECLARATIONCONTEXT_H
#define LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_DECLARATIONCONTEXT_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ExtensibleRTTI.h"

#include <string>

namespace lldb_private {
namespace clike {

/// A scope that declarations can be declared in.
///
/// Contexts form a chain via GetParent from the innermost scope towards the
/// global scope.
class DeclarationContext
    : public llvm::RTTIExtends<DeclarationContext, llvm::RTTIRoot> {
public:
  static char ID;

  ~DeclarationContext() override;

  /// The enclosing declaration context, or null if this is the context is
  /// declared in the global scope.
  virtual const DeclarationContext *GetParent() const = 0;

  /// The spelling of this scope as it qualifies the names declared in it,
  /// including all enclosing scopes (e.g. `ns::Outer`). Empty for the global
  /// scope.
  virtual std::string GetQualifiedName() const = 0;
};

/// \p name qualified with the scope \p scope (e.g. `ns::name`). \p name is
/// returned unchanged if \p scope is null or has an empty qualified name (as
/// the global scope does).
std::string QualifyName(const DeclarationContext *scope, llvm::StringRef name);

/// The global scope, i.e. the declaration context of declarations that are
/// not nested in any namespace, record or function.
class GlobalScope : public llvm::RTTIExtends<GlobalScope, DeclarationContext> {
public:
  static char ID;

  /// The global scope is the outermost scope, so it has no parent.
  const DeclarationContext *GetParent() const override;
  /// Names in the global scope are unqualified.
  std::string GetQualifiedName() const override;
};

} // namespace clike
} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_DECLARATIONCONTEXT_H
