//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterLayoutAIX_ppc64.h"
#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/PPC64/Schema.h"
#include "lldb/Utility/ArchSpec.h"

using namespace lldb_private;

namespace lldb_private::registers::ppc64::aix {
static llvm::Expected<RegisterSchema::SP> BuildSchema(bool is_32_bit) {
  auto cpu = CreateSchema({lldb::eByteOrderBig, Numbering::AIX});
  if (!cpu)
    return cpu.takeError();
  auto values = (*cpu)->GetRegisters().vec();
  if (is_32_bit) {
    // AIX exposes a 32-bit view of the same hardware register buffers.
    for (auto &reg : values)
      if ((*cpu)->IsInGroup(reg.id, "gpr"))
        reg.byte_size = 4;
  }
  auto groups = (*cpu)->GetGroups().vec();
  for (auto &group : groups)
    if (group.short_name == "vmx")
      group.name = "AltiVec/VMX Registers";
  return RegisterSchema::Create(std::move(values), std::move(groups));
}

template <typename GP> static void MapGPR(RegisterLayoutBuilder &builder) {
  builder.AddBuffer(buffer::GPR, sizeof(GP));
  for (unsigned i = 0; i < 32; ++i)
    builder.Map(id::R(i), buffer::GPR, offsetof(GP, r0) + i * sizeof(GP::r0));
  builder.Map(id::CR, buffer::GPR, offsetof(GP, cr));
  builder.Map(id::MSR, buffer::GPR, offsetof(GP, msr));
  builder.Map(id::XER, buffer::GPR, offsetof(GP, xer));
  builder.Map(id::LR, buffer::GPR, offsetof(GP, lr));
  builder.Map(id::CTR, buffer::GPR, offsetof(GP, ctr));
  builder.Map(id::PC, buffer::GPR, offsetof(GP, pc));
}

llvm::Expected<RegisterLayout> CreateLayout(const ArchSpec &arch) {
  const bool is_32_bit = arch.GetMachine() == llvm::Triple::ppc;
  auto schema = BuildSchema(is_32_bit);
  if (!schema)
    return schema.takeError();
  RegisterLayoutBuilder builder(*schema, arch.GetByteOrder());
  if (is_32_bit)
    MapGPR<GPR_PPC>(builder);
  else
    MapGPR<GPR_PPC64>(builder);
  builder.AddBuffer(buffer::FPR, sizeof(FPR_PPC64));
  builder.AddBuffer(buffer::VMX, sizeof(VMX_PPC64));
  builder.AddBuffer(buffer::VSX, sizeof(VSX_PPC64));
  for (unsigned i = 0; i < 32; ++i) {
    builder.Map(id::F(i), buffer::FPR,
                offsetof(FPR_PPC64, f0) + i * sizeof(FPR_PPC64::f0));
    builder.Map(id::VR(i), buffer::VMX,
                offsetof(VMX_PPC64, vr0) + i * sizeof(VMX_PPC64::vr0));
  }
  for (unsigned i = 0; i < 64; ++i)
    builder.Map(id::VS(i), buffer::VSX,
                offsetof(VSX_PPC64, vs0) + i * sizeof(VSX_PPC64::vs0));
  builder.Map(id::FPSCR, buffer::FPR, offsetof(FPR_PPC64, fpscr));
  builder.Map(id::VSCR, buffer::VMX, offsetof(VMX_PPC64, vscr));
  builder.Map(id::VRSAVE, buffer::VMX, offsetof(VMX_PPC64, vrsave));
  return std::move(builder).Build();
}
} // namespace lldb_private::registers::ppc64::aix
