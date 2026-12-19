//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Both ABIs number DWARF and EH frame registers alike. Build the same
// logical file for each presentation, assigning LLDB numbers in display order.
static llvm::Expected<RegisterSchema::SP> BuildSchema(lldb::ByteOrder order,
                                                      Numbering numbering) {
  const bool aix = numbering == Numbering::AIX;
  const bool little = order == lldb::eByteOrderLittle;
  auto abi_number = [aix](uint32_t aix_number, uint32_t elf_number) {
    return aix ? aix_number : elf_number;
  };
  std::vector<RegisterDescriptor> regs;
  std::vector<RegisterID> gpr, fpr, vmx, vsx;
  uint32_t lldb_number = 0;
  auto add = [&](std::vector<RegisterID> &group, RegisterID id,
                 llvm::StringRef name, uint32_t size, uint32_t number,
                 uint32_t role = LLDB_INVALID_REGNUM) -> RegisterDescriptor & {
    auto reg = DefineRegister(id, name, nullptr, size, number, number, role);
    group.push_back(id);
    reg.numbers[lldb::eRegisterKindLLDB] = lldb_number++;
    return regs.emplace_back(std::move(reg));
  };

  for (unsigned i = 0; i < 32; ++i) {
    uint32_t role = LLDB_INVALID_REGNUM;
    if (i == 1)
      role = LLDB_REGNUM_GENERIC_SP;
    else if (i >= 3 && i <= 10)
      role = LLDB_REGNUM_GENERIC_ARG1 + i - 3;
    add(gpr, id::R(i), "r" + std::to_string(i), 8, dwarf::elf::r0 + i, role);
  }

  if (little) {
    add(gpr, id::PC, "pc", 8, dwarf::elf::pc, LLDB_REGNUM_GENERIC_PC);
    add(gpr, id::MSR, "msr", 8, dwarf::elf::msr);
    add(gpr, id::CTR, "ctr", 8, dwarf::elf::ctr);
    add(gpr, id::LR, "lr", 8, dwarf::elf::lr, LLDB_REGNUM_GENERIC_RA);
    add(gpr, id::XER, "xer", 8, dwarf::elf::xer);
    add(gpr, id::CR, "cr", 8, dwarf::elf::cr, LLDB_REGNUM_GENERIC_FLAGS);
  } else {
    add(gpr, id::CR, "cr", 8, abi_number(dwarf::aix::cr, dwarf::elf::cr),
        LLDB_REGNUM_GENERIC_FLAGS);
    add(gpr, id::MSR, "msr", 8, abi_number(dwarf::aix::msr, dwarf::elf::msr));
    add(gpr, id::XER, "xer", 8, abi_number(dwarf::aix::xer, dwarf::elf::xer));
    add(gpr, id::LR, "lr", 8, abi_number(dwarf::aix::lr, dwarf::elf::lr),
        LLDB_REGNUM_GENERIC_RA);
    add(gpr, id::CTR, "ctr", 8, abi_number(dwarf::aix::ctr, dwarf::elf::ctr));
    add(gpr, id::PC, "pc", 8, abi_number(dwarf::aix::pc, dwarf::elf::pc),
        LLDB_REGNUM_GENERIC_PC);
  }

  for (unsigned i = 0; i < 32; ++i) {
    auto &reg =
        add(fpr, id::F(i), "f" + std::to_string(i), 8, dwarf::elf::f0 + i);
    reg.encoding = lldb::eEncodingIEEE754;
    reg.format = lldb::eFormatFloat;
    reg.invalidate_registers = {id::VS(i)};
  }
  add(fpr, id::FPSCR, "fpscr", 8,
      abi_number(dwarf::aix::fpscr, dwarf::elf::fpscr));

  auto vector = [&](std::vector<RegisterID> &group, RegisterID id,
                    llvm::StringRef name, uint32_t number, RegisterID alias) {
    auto &reg = add(group, id, name, 16, number);
    reg.encoding = lldb::eEncodingVector;
    reg.format = lldb::eFormatVectorOfUInt32;
    reg.invalidate_registers = {alias};
  };
  const uint32_t vr0 = abi_number(dwarf::aix::vr0, dwarf::elf::vr0);
  for (unsigned i = 0; i < 32; ++i)
    vector(vmx, id::VR(i), "vr" + std::to_string(i), vr0 + i, id::VS(i + 32));
  add(vmx, id::VSCR, "vscr", 4, abi_number(dwarf::aix::vscr, dwarf::elf::vscr));
  add(vmx, id::VRSAVE, "vrsave", 4,
      abi_number(dwarf::aix::vrsave, dwarf::elf::vrsave));

  const uint32_t vs0 = abi_number(dwarf::aix::vs0, dwarf::elf::vs0);
  for (unsigned i = 0; i < 64; ++i)
    vector(vsx, id::VS(i), "vs" + std::to_string(i), vs0 + i,
           i < 32 ? id::F(i) : id::VR(i - 32));

  return ppc::BuildSchema(regs, gpr, fpr, vmx, vsx);
}
