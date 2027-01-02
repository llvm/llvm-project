//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_TYPE_NAME_H
#define LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_TYPE_NAME_H

#include <string>

#include "llvm/ADT/StringRef.h"

namespace lldb_private {
namespace clike {

class Type;

/// Returns type's display name that is shown to the user.
///
/// \see TypeSystem::GetDisplayTypeName
std::string BuildDisplayName(const Type &t);

} // namespace clike
} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_TYPESYSTEM_CLIKE_TYPE_NAME_H
