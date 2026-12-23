//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM32/Schema.h"
#include "lldb/Register/ARM32/DWARF.h"
#include "lldb/Register/ARM32/EHFrame.h"
#include "lldb/Register/ARM32/ID.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

namespace {

namespace reg_ids = lldb_private::registers::arm32::id;
namespace dwarf_regs = lldb_private::registers::arm32::dwarf;
namespace ehframe_regs = lldb_private::registers::arm32::ehframe;

#include "Registers.inc"

} // namespace

static llvm::Expected<RegisterSchema::SP> BuildSchema(bool tls) {
  std::vector<RegisterGroup> groups = {
      MakeRegisterGroup("General Purpose Registers", "gpr", GPRRegisters),
      MakeRegisterGroup("Floating Point Registers", "fpu", FPRRegisters),
  };

  if (tls)
    groups.push_back(MakeRegisterGroup("Thread Local Storage Registers", "tls",
                                       TLSRegisters));

  auto values = SelectRegisterDefinitions(GetDefinitions(), groups);

  return RegisterSchema::Create(std::move(values), std::move(groups));
}

llvm::Expected<RegisterSchema::SP> registers::arm32::CreateSchema(bool tls) {
  static const auto base = llvm::cantFail(BuildSchema(false));
  static const auto with_tls = llvm::cantFail(BuildSchema(true));
  return tls ? with_tls : base;
}
