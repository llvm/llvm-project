//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC32/OpenBSD.h"
#include "lldb/Register/PPC32/DWARF.h"
#include "lldb/Register/PPC32/EHFrame.h"
#include "lldb/Register/PPC32/ID.h"
#include "lldb/Register/PPC32/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

namespace lldb_private::registers::ppc32::openbsd {
static llvm::Expected<RegisterSchema::SP> BuildSchema() {
  auto cpu = CreateSchema();
  if (!cpu)
    return cpu.takeError();

  // Preserve the OpenBSD register order and LLDB numbers. The 32-bit
  // architecture supplies the value sizes, generic roles and unwind numbers.
  auto gpr = *(*cpu)->FindGroup("gpr");
  auto fpr = *(*cpu)->FindGroup("fpr");
  gpr.registers.clear();
  for (unsigned i = 0; i < 32; ++i)
    gpr.registers.push_back(id::R(i));
  gpr.registers.insert(gpr.registers.end(),
                       {id::CR, id::MSR, id::XER, id::LR, id::CTR, id::PC});
  std::vector<RegisterGroup> groups{std::move(gpr), std::move(fpr)};
  std::vector<RegisterDescriptor> regs;
  for (const auto &group : groups) {
    for (RegisterID reg : group.registers) {
      if (reg == id::MSR)
        regs.push_back(DefineRegister(id::MSR, "msr", nullptr, 4, ehframe::msr,
                                      dwarf::msr));
      else
        regs.push_back(*(*cpu)->Find(reg));
      regs.back().numbers[lldb::eRegisterKindLLDB] = regs.size() - 1;
    }
  }
  return RegisterSchema::Create(std::move(regs), std::move(groups));
}

llvm::Expected<RegisterLayout> CreateLayout() {
  static const auto schema = llvm::cantFail(BuildSchema());
  RegisterLayoutBuilder builder(schema, lldb::eByteOrderBig);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  for (unsigned i = 0; i < 32; ++i) {
    builder.Map(id::R(i), buffer::GPR, i * 4);
    builder.Map(id::F(i), buffer::FPR, i * 8);
  }
  // struct reg also contains the FPR array before the special registers.
  // Floating-point values come from the separate struct fpreg image.
  constexpr unsigned special = 32 * 4 + 32 * 8;
  builder.Map(id::PC, buffer::GPR, special);
  builder.Map(id::MSR, buffer::GPR, special + 4);
  builder.Map(id::CR, buffer::GPR, special + 8);
  builder.Map(id::LR, buffer::GPR, special + 12);
  builder.Map(id::CTR, buffer::GPR, special + 16);
  builder.Map(id::XER, buffer::GPR, special + 20);
  // The saved FPSCR supplies only the low 32 bits of the logical value.
  builder.AddLocation(
      id::FPSCR, RegisterLocation::Split({{buffer::FPR, 32 * 8, 4, 4}}, true));
  return std::move(builder).Build();
}
} // namespace lldb_private::registers::ppc32::openbsd
