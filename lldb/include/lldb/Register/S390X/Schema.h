//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_S390X_SCHEMA_H
#define LLDB_REGISTER_S390X_SCHEMA_H

#include "lldb/Register/RegisterSchema.h"
#include <utility>

namespace lldb_private::registers::s390x {
llvm::Expected<RegisterSchema::SP> CreateSchema();
} // namespace lldb_private::registers::s390x

#endif
