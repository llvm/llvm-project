//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_RISCV_SCHEMA_H
#define LLDB_REGISTER_RISCV_SCHEMA_H

#include "lldb/Register/RISCV/ID.h"
#include "lldb/Register/RegisterSchema.h"
#include "lldb/Utility/Flags.h"

namespace lldb_private::registers::riscv {
enum {
  eRegsetMaskDefault = 0,
  eRegsetMaskFP = 1,
  eRegsetMaskVector = 2,
  eRegsetMaskAll = eRegsetMaskFP | eRegsetMaskVector
};

/// Arrays are borrowed only during construction. Duplicate and invalid CSR
/// addresses are omitted, preserving the original order of the remaining CSRs.
struct Config {
  Flags features = Flags(eRegsetMaskFP);
  llvm::ArrayRef<uint32_t> csr_addresses = {};
  llvm::ArrayRef<std::string> extensions = {};
};

llvm::Expected<RegisterSchema::SP> CreateSchema(const Config &config);
} // namespace lldb_private::registers::riscv

#endif
