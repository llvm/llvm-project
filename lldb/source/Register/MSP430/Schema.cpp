//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/MSP430/Schema.h"
#include "lldb/Register/MSP430/EHFrame.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

llvm::Expected<RegisterSchema::SP> registers::msp430::CreateSchema() {
  std::vector<RegisterDescriptor> regs;
  for (uint32_t i = dwarf::pc; i <= dwarf::r15; ++i) {
    const char *alias = nullptr;
    uint32_t generic = LLDB_INVALID_REGNUM;
    switch (i) {
    case dwarf::pc:
      alias = "pc";
      generic = LLDB_REGNUM_GENERIC_PC;
      break;
    case dwarf::sp:
      alias = "sp";
      generic = LLDB_REGNUM_GENERIC_SP;
      break;
    case dwarf::fp:
      alias = "fp";
      generic = LLDB_REGNUM_GENERIC_FP;
      break;
    }
    auto reg = DefineRegister(RegisterID{i}, "r" + std::to_string(i), alias, 2,
                              i, i, generic);
    reg.numbers[lldb::eRegisterKindLLDB] = LLDB_INVALID_REGNUM;
    regs.push_back(std::move(reg));
  }
  return RegisterSchema::Create(std::move(regs));
}
