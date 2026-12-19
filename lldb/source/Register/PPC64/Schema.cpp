//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC64/Schema.h"
#include "../PPC/Schema.h"
#include "lldb/Register/PPC64/DWARF.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

namespace lldb_private::registers::ppc64 {

#include "Registers.inc"

llvm::Expected<RegisterSchema::SP> CreateSchema(const Config &config) {
  if (config.order == lldb::eByteOrderLittle) {
    if (config.numbering == Numbering::AIX)
      return llvm::createStringError(
          "AIX numbering requires big-endian PowerPC");
    static const auto little =
        llvm::cantFail(BuildSchema(lldb::eByteOrderLittle, Numbering::ELF));
    return little;
  }
  if (config.order != lldb::eByteOrderBig)
    return llvm::createStringError("invalid PowerPC byte order");

  static const auto aix =
      llvm::cantFail(BuildSchema(lldb::eByteOrderBig, Numbering::AIX));
  static const auto elf =
      llvm::cantFail(BuildSchema(lldb::eByteOrderBig, Numbering::ELF));
  return config.numbering == Numbering::AIX ? aix : elf;
}

} // namespace lldb_private::registers::ppc64
