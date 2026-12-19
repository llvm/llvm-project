//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/LoongArch/Schema.h"
#include "lldb/Register/LoongArch/DWARF.h"
#include "lldb/Register/LoongArch/EHFrame.h"
#include "lldb/Register/LoongArch/ID.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

namespace {

namespace reg_ids = lldb_private::registers::loongarch::id;
namespace dwarf_regs = lldb_private::registers::loongarch::dwarf;
namespace ehframe_regs = lldb_private::registers::loongarch::ehframe;

#include "Registers.inc"

} // namespace

static llvm::Expected<RegisterSchema::SP> BuildSchema() {
  std::vector<RegisterGroup> groups = {
      MakeRegisterGroup("General Purpose Registers", "gpr", GPRRegisters),
      MakeRegisterGroup("Floating Point Registers", "fpr", FPRRegisters),
      MakeRegisterGroup("LSX Vector Registers", "lsx", LSXRegisters),
      MakeRegisterGroup("LASX Vector Registers", "lasx", LASXRegisters),
  };

  auto values = SelectRegisterDefinitions(GetDefinitions(), groups);

  return RegisterSchema::Create(std::move(values), std::move(groups));
}

llvm::Expected<RegisterSchema::SP> registers::loongarch::CreateSchema() {
  static const auto schema = llvm::cantFail(BuildSchema());
  return schema;
}
