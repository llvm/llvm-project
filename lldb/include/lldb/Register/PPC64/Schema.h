//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC64_SCHEMA_H
#define LLDB_REGISTER_PPC64_SCHEMA_H

#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/RegisterSchema.h"

namespace lldb_private::registers::ppc64 {
enum class Numbering { AIX, ELF };

struct Config {
  lldb::ByteOrder order;
  Numbering numbering = Numbering::ELF;
};

llvm::Expected<RegisterSchema::SP> CreateSchema(const Config &config);
} // namespace lldb_private::registers::ppc64

#endif
