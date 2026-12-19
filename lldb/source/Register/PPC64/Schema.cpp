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

// The compact ELF views omit id::MSR, preserve stable logical IDs across both
// byte orders, and retain the external numbering of the ISA catalog.
static llvm::Expected<RegisterSchema::SP>
SelectELFRegisters(const RegisterSchema &catalog, const Config &config) {
  std::vector<RegisterDescriptor> regs;
  std::vector<RegisterGroup> groups;
  const bool powerpc = config.presentation == Presentation::PowerPC;
  const bool vmx =
      config.vectors == VectorState::VMX || config.vectors == VectorState::VSX;
  const bool vsx = config.vectors == VectorState::VSX ||
                   config.vectors == VectorState::VSXWithoutVMX;
  auto group = [&](llvm::StringRef name) {
    groups.push_back(*catalog.FindGroup(name));
    groups.back().registers.clear();
  };
  auto add = [&](RegisterID id) -> RegisterDescriptor & {
    auto reg = *catalog.Find(id);
    reg.numbers[lldb::eRegisterKindLLDB] = regs.size();
    reg.invalidate_registers.clear();
    groups.back().registers.push_back(id);
    return regs.emplace_back(std::move(reg));
  };

  group("gpr");
  for (unsigned i = 0; i < 32; ++i)
    add(id::R(i));
  if (powerpc) {
    add(id::LR);
    add(id::CR);
    add(id::XER);
    add(id::CTR);
    add(id::PC);
  } else if (config.order == lldb::eByteOrderBig) {
    add(id::CR);
    add(id::XER);
    add(id::LR);
    add(id::CTR);
    add(id::PC);
  } else {
    add(id::PC);
    add(id::CTR);
    add(id::LR);
    add(id::XER);
    add(id::CR);
  }
  group("fpr");
  for (unsigned i = 0; i < 32; ++i) {
    auto &reg = add(id::F(i));
    if (vsx)
      reg.invalidate_registers = {id::VS(i)};
  }
  add(id::FPSCR);
  if (vmx) {
    group("vmx");
    for (unsigned i = 0; i < 32; ++i) {
      auto &reg = add(id::VR(i));
      if (powerpc) {
        reg.alt_name = reg.name;
        reg.name.erase(1, 1);
      }
      if (vsx)
        reg.invalidate_registers = {id::VS(i + 32)};
    }
    if (!powerpc)
      add(id::VSCR);
    add(id::VRSAVE);
    if (powerpc)
      add(id::VSCR);
  }
  if (vsx) {
    group("vsx");
    for (unsigned i = 0; i < (vmx ? 64u : 32u); ++i)
      add(id::VS(i)).invalidate_registers = {i < 32 ? id::F(i)
                                                    : id::VR(i - 32)};
  }
  return RegisterSchema::Create(std::move(regs), std::move(groups));
}

llvm::Expected<RegisterSchema::SP> CreateSchema(const Config &config) {
  if (config.presentation == Presentation::Full &&
      config.vectors != VectorState::VSX)
    return llvm::createStringError(
        "full PowerPC catalog requires the complete vector register set");
  if (config.order == lldb::eByteOrderLittle) {
    if (config.numbering == Numbering::AIX)
      return llvm::createStringError(
          "AIX numbering requires big-endian PowerPC");
    static const auto little =
        llvm::cantFail(BuildSchema(lldb::eByteOrderLittle, Numbering::ELF));
    if (config.presentation != Presentation::Full)
      return SelectELFRegisters(*little, config);
    return little;
  }
  if (config.order != lldb::eByteOrderBig)
    return llvm::createStringError("invalid PowerPC byte order");

  static const auto aix =
      llvm::cantFail(BuildSchema(lldb::eByteOrderBig, Numbering::AIX));
  static const auto elf =
      llvm::cantFail(BuildSchema(lldb::eByteOrderBig, Numbering::ELF));
  if (config.presentation != Presentation::Full) {
    if (config.numbering != Numbering::ELF)
      return llvm::createStringError(
          "compact PowerPC register sets require ELF numbering");
    return SelectELFRegisters(*elf, config);
  }
  return config.numbering == Numbering::AIX ? aix : elf;
}

} // namespace lldb_private::registers::ppc64
