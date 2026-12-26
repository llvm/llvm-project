//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TypeName.h"

#include "Type.h"

namespace lldb_private {
using namespace lldb_private::clike;

std::string clike::BuildDisplayName(const Type &t) {
  return t.GetDisplayName();
}

std::string clike::Type::GetDisplayName() const {
  return GetUnqualifiedName().GetName().str();
}

} // namespace lldb_private
