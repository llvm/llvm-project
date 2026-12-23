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
enum class Registers { All, GeneralPurpose };
llvm::Expected<RegisterSchema::SP>
CreateSchema(Registers registers = Registers::All);
} // namespace lldb_private::registers::ppc32

#endif
