//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/S390X/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
#include "lldb/Register/S390X/DWARF.h"
#include "lldb/Register/S390X/EHFrame.h"
#include "lldb/Register/S390X/ID.h"

using namespace lldb_private;

namespace {

namespace reg_ids = lldb_private::registers::s390x::id;
namespace dwarf_regs = lldb_private::registers::s390x::dwarf;
namespace ehframe_regs = lldb_private::registers::s390x::ehframe;

#include "Registers.inc"

} // namespace

static llvm::Expected<RegisterSchema::SP> BuildSchema() {
  std::vector<RegisterGroup> groups = {
      MakeRegisterGroup("General Purpose Registers", "gpr", GPRRegisters),
      MakeRegisterGroup("Floating Point Registers", "fpr", FPRRegisters),
  };

  auto values = SelectRegisterDefinitions(GetDefinitions(), groups);

  return RegisterSchema::Create(std::move(values), std::move(groups));
}

llvm::Expected<RegisterSchema::SP> registers::s390x::CreateSchema() {
  static const auto schema = llvm::cantFail(BuildSchema());
  return schema;
}
