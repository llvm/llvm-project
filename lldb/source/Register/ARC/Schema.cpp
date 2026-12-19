//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARC/Schema.h"
#include "lldb/Register/ARC/EHFrame.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

llvm::Expected<RegisterSchema::SP> registers::arc::CreateSchema() {
  std::vector<RegisterDescriptor> regs;
  auto add = [&](uint32_t number, llvm::StringRef name,
                 const char *alias = nullptr,
                 uint32_t generic = LLDB_INVALID_REGNUM) {
    auto reg = DefineRegister(RegisterID{static_cast<uint32_t>(regs.size())},
                              name, alias, 4, number, number, generic);
    reg.numbers[lldb::eRegisterKindLLDB] = number;
    regs.push_back(std::move(reg));
  };
  for (uint32_t i = dwarf::r0; i < dwarf::gp; ++i)
    add(i, "r" + std::to_string(i), nullptr,
        i < 8 ? LLDB_REGNUM_GENERIC_ARG1 + i : LLDB_INVALID_REGNUM);
  add(dwarf::gp, "r26", "gp");
  add(dwarf::fp, "r27", "fp", LLDB_REGNUM_GENERIC_FP);
  add(dwarf::sp, "r28", "sp", LLDB_REGNUM_GENERIC_SP);
  add(dwarf::ilink, "r29", "ilink");
  add(dwarf::r30, "r30");
  add(dwarf::blink, "r31", "blink", LLDB_REGNUM_GENERIC_RA);
  for (uint32_t i = dwarf::r32; i < dwarf::accl; ++i)
    add(i, "r" + std::to_string(i));
  add(dwarf::accl, "r58", "accl");
  add(dwarf::acch, "r59", "acch");
  add(dwarf::lp_count, "r60", "lp_count");
  add(dwarf::pcl, "r63", "pcl");
  add(dwarf::pc, "pc", nullptr, LLDB_REGNUM_GENERIC_PC);
  add(dwarf::status32, "status32", nullptr, LLDB_REGNUM_GENERIC_FLAGS);
  return RegisterSchema::Create(std::move(regs));
}
