//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC32_SCHEMA_H
#define LLDB_REGISTER_PPC32_SCHEMA_H

#include "lldb/Register/RegisterSchema.h"

namespace lldb_private::registers::ppc32 {
llvm::Expected<RegisterSchema::SP> CreateSchema();
} // namespace lldb_private::registers::ppc32

#endif
