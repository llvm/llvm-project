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

enum class VectorState { None, VMX, VSX, VSXWithoutVMX };
/// Full preserves the native ISA catalog, including MSR and the LLDB
/// numbering for each byte order. Compact ELF views omit MSR and
/// select only the vector groups present in the saved state. PowerPC puts LR
/// first and uses v0. PPC64 keeps the endian-specific order and uses vr0.
enum class Presentation { Full, PowerPC, PPC64 };

struct Config {
  lldb::ByteOrder order;
  Numbering numbering = Numbering::ELF;
  VectorState vectors = VectorState::VSX;
  Presentation presentation = Presentation::Full;
};

llvm::Expected<RegisterSchema::SP> CreateSchema(const Config &config);
} // namespace lldb_private::registers::ppc64

#endif
