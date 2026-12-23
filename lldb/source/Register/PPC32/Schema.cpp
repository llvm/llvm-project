//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC32/Schema.h"
#include "../PPC/Schema.h"
#include "lldb/Register/PPC32/DWARF.h"
#include "lldb/Register/PPC32/EHFrame.h"
#include "lldb/Register/PPC32/ID.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

namespace {

namespace reg_ids = lldb_private::registers::ppc32::id;
namespace dwarf_regs = lldb_private::registers::ppc32::dwarf;
namespace ehframe_regs = lldb_private::registers::ppc32::ehframe;

#include "Registers.inc"

} // namespace

llvm::Expected<RegisterSchema::SP>
registers::ppc32::CreateSchema(Registers registers) {
  if (registers == Registers::GeneralPurpose) {
    auto group =
        MakeRegisterGroup("General Purpose Registers", "gpr", GPRRegisters);
    auto regs = SelectRegisterDefinitions(GetDefinitions(), {group});
    return RegisterSchema::Create(std::move(regs), {std::move(group)});
  }
  static const auto schema = llvm::cantFail(ppc::BuildSchema(
      GetDefinitions(), GPRRegisters, FPRRegisters, VMXRegisters));
  return schema;
}
