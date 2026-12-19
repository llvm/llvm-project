//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_MIPS_SCHEMA_H
#define LLDB_REGISTER_MIPS_SCHEMA_H

#include "lldb/Register/RegisterSchema.h"

namespace lldb_private::registers::mips {

enum class ABI { O32, N64 };

llvm::Expected<RegisterSchema::SP> CreateSchema(ABI abi);

} // namespace lldb_private::registers::mips

#endif // LLDB_REGISTER_MIPS_SCHEMA_H
