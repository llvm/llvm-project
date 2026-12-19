//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/LoongArch/Linux.h"
#include "lldb/Register/LoongArch/ID.h"
#include "lldb/Register/LoongArch/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
#include "lldb/Utility/ArchSpec.h"
#include "llvm/ADT/STLExtras.h"

using namespace lldb_private;

namespace lldb_private::registers::loongarch::linux_ {
namespace cpu = registers::loongarch::id;

static llvm::Expected<RegisterSchema::SP> BuildSchema() {
  auto schema = CreateSchema();
  if (!schema)
    return schema.takeError();
  auto definitions = (*schema)->GetRegisters();
  auto groups = (*schema)->GetGroups();
  std::vector<RegisterDescriptor> regs(definitions.begin(), definitions.end());
  std::vector<RegisterGroup> sets(groups.begin(), groups.end());

  // Keep the historical synthetic unwind numbers for the Linux slots.
  auto add = [&](RegisterID reg, llvm::StringRef name, uint32_t number) {
    regs.push_back(DefineRegister(reg, name, nullptr, 8, number, number));
    sets.front().registers.push_back(reg);
  };
  add(id::ORIG_A0, "orig_a0", 57006);
  for (unsigned i = 0; i < 10; ++i)
    add(id::Reserved(i), "reserved" + std::to_string(i), 57008 + i);
  llvm::sort(regs, [](const auto &a, const auto &b) { return a.id < b.id; });
  llvm::sort(sets.front().registers);

  return RegisterSchema::Create(std::move(regs), std::move(sets));
}
llvm::Expected<RegisterLayout> CreateLayout(const ArchSpec &arch) {
  if (arch.GetMachine() != llvm::Triple::loongarch64)
    return llvm::createStringError("Linux register layout requires LA64");
  static const auto schema = llvm::cantFail(BuildSchema());
  RegisterLayoutBuilder builder(schema, arch.GetByteOrder());
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  builder.AddBuffer(buffer::LSX, LSXSize);
  builder.AddBuffer(buffer::LASX, LASXSize);

  // r0 is an architectural constant.
  for (unsigned i = 1; i < 32; ++i)
    builder.Map(cpu::R(i), buffer::GPR, i * 8);
  builder.Map(id::ORIG_A0, buffer::GPR, 256);
  builder.Map(cpu::PC, buffer::GPR, 264);
  builder.Map(cpu::BADV, buffer::GPR, 272);
  for (unsigned i = 0; i < 10; ++i)
    builder.Map(id::Reserved(i), buffer::GPR, 280 + i * 8);
  for (unsigned i = 0; i < 32; ++i) {
    builder.Map(cpu::F(i), buffer::FPR, i * 8);
    builder.Map(cpu::VR(i), buffer::LSX, i * 16);
    builder.Map(cpu::XR(i), buffer::LASX, i * 32);
  }
  for (unsigned i = 0; i < 8; ++i)
    builder.Map(cpu::FCC(i), buffer::FPR, 256 + i);
  builder.Map(cpu::FCSR, buffer::FPR, 264);

  return std::move(builder).Build();
}
} // namespace lldb_private::registers::loongarch::linux_
