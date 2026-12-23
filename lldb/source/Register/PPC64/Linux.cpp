//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC64/Linux.h"
#include "lldb/Register/PPC64/DWARF.h"
#include "lldb/Register/PPC64/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

namespace lldb_private::registers::ppc64::linux_ {
namespace cpu = registers::ppc64::id;
namespace id {
constexpr RegisterID ORIG_R3{cpu::k_num_registers};
constexpr RegisterID SOFTE{cpu::k_num_registers + 1};
constexpr RegisterID TRAP{cpu::k_num_registers + 2};
} // namespace id

static llvm::Expected<RegisterSchema::SP>
BuildSchema(Presentation presentation) {
  auto schema = registers::ppc64::CreateSchema({lldb::eByteOrderLittle});
  if (!schema)
    return schema.takeError();
  auto regs = (*schema)->GetRegisters().vec();
  auto groups = (*schema)->GetGroups().vec();
  // The Linux regset interleaves syscall state with architectural GPRs.
  auto insert = [&](unsigned slot, RegisterID id, llvm::StringRef name,
                    uint32_t number) {
    regs.insert(regs.begin() + slot,
                DefineRegister(id, name, nullptr, 8, number, number));
    auto &gpr = groups.front().registers;
    gpr.insert(gpr.begin() + slot, id);
  };
  insert(34, id::ORIG_R3, "origr3", dwarf::elf::origr3);
  insert(39, id::SOFTE, "softe", dwarf::elf::softe);
  insert(40, id::TRAP, "trap", dwarf::elf::trap);
  for (uint32_t i = 0; i < regs.size(); ++i)
    regs[i].numbers[lldb::eRegisterKindLLDB] = i;
  if (presentation == Presentation::Native)
    for (auto &group : groups)
      if (group.short_name == "vmx")
        group.name = "AltiVec/VMX Registers";
  return RegisterSchema::Create(std::move(regs), std::move(groups));
}

llvm::Expected<RegisterLayout> CreateLayout(Presentation presentation) {
  static const auto core = llvm::cantFail(BuildSchema(Presentation::Core));
  static const auto native = llvm::cantFail(BuildSchema(Presentation::Native));
  const auto &schema = presentation == Presentation::Native ? native : core;

  RegisterLayoutBuilder builder(schema, lldb::eByteOrderLittle);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  builder.AddBuffer(buffer::VMX, VMXSize);
  builder.AddBuffer(buffer::VSX, VSXSize);
  for (unsigned i = 0; i < 32; ++i) {
    builder.Map(cpu::R(i), buffer::GPR, i * 8);
    builder.Map(cpu::F(i), buffer::FPR, i * 8);
    builder.Map(cpu::VR(i), buffer::VMX, i * 16);
    builder.Map(cpu::VS(i + 32), buffer::VMX, i * 16);
    // NT_PPC_VSX supplies the low doubleword, NT_FPREGSET the high one.
    builder.MapBytes(cpu::VS(i), {buffer::VSX, i * 8, 8, 0});
    builder.MapBytes(cpu::VS(i), {buffer::FPR, i * 8, 8, 8});
  }
  builder.Map(cpu::PC, buffer::GPR, 32 * 8);
  builder.Map(cpu::MSR, buffer::GPR, 33 * 8);
  builder.Map(id::ORIG_R3, buffer::GPR, 34 * 8);
  builder.Map(cpu::CTR, buffer::GPR, 35 * 8);
  builder.Map(cpu::LR, buffer::GPR, 36 * 8);
  builder.Map(cpu::XER, buffer::GPR, 37 * 8);
  builder.Map(cpu::CR, buffer::GPR, 38 * 8);
  builder.Map(id::SOFTE, buffer::GPR, 39 * 8);
  builder.Map(id::TRAP, buffer::GPR, 40 * 8);
  builder.Map(cpu::FPSCR, buffer::FPR, 32 * 8);
  builder.Map(cpu::VSCR, buffer::VMX, 32 * 16 + 8);
  builder.Map(cpu::VRSAVE, buffer::VMX, 33 * 16);
  return std::move(builder).Build();
}
} // namespace lldb_private::registers::ppc64::linux_
