//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_SCRATCHTYPESYSTEMCLIKE_H
#define LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_SCRATCHTYPESYSTEMCLIKE_H

#include "TypeSystemClike.h"

#include "lldb/lldb-forward.h"

#include <memory>
#include <string>

namespace lldb_private {

class Target;

/// The TypeSystemClike that is specific to a target.
///
/// This TypeSystem instance owns types not owned by a module. E.g., types from
/// the Objective-C runtime or types defined in expressions.
class ScratchTypeSystemClike : public TypeSystemClike {
  static char ID;

public:
  ScratchTypeSystemClike(Target &target, clike::LanguageOpts opts);
  ~ScratchTypeSystemClike() override;

  /// The scratch type system for \p target, or an error if language options
  /// cannot be derived for \p triple.
  static llvm::Expected<lldb::TypeSystemSP> Create(Target &target,
                                                   llvm::Triple triple);

  bool isA(const void *ClassID) const override {
    return ClassID == &ID || TypeSystemClike::isA(ClassID);
  }
  static bool classof(const TypeSystem *ts) { return ts->isA(&ID); }
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_SCRATCHTYPESYSTEMCLIKE_H
