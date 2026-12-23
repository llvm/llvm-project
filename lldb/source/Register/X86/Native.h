//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_REGISTER_X86_NATIVE_H
#define LLDB_SOURCE_REGISTER_X86_NATIVE_H

#include "lldb/Register/X86/XState.h"
#include "lldb/Register/X86_32/ID.h"
#include "llvm/ADT/STLExtras.h"

namespace lldb_private::registers::x86 {
/// Keep all descriptors for raw register access. Group membership and
/// the user register order depend on the native backend.
inline llvm::Expected<RegisterSchema::SP>
BuildLinuxSchema(const RegisterSchema &cpu, NativeFeatures features,
                 RegisterID thread_pointer = RegisterID::Invalid) {
  auto regs = cpu.GetRegisters().vec();
  auto groups = cpu.GetGroups().vec();
  auto order = cpu.GetUserRegisters().vec();
  if (thread_pointer != RegisterID::Invalid) {
    // PTRACE_GET_THREAD_AREA supplies gs_base outside the saved GPRs.
    // Its historical position is between the FPU and extended registers.
    constexpr unsigned index = x86_32::id::k_first_avx;
    RegisterDescriptor tp;
    tp.id = thread_pointer;
    tp.name = "gs_base";
    tp.byte_size = 4;
    tp.numbers[lldb::eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_TP;
    tp.numbers[lldb::eRegisterKindLLDB] = static_cast<uint32_t>(tp.id);
    order.insert(order.begin() + index, tp.id);
    regs.insert(regs.begin() + index, std::move(tp));
  }
  llvm::erase_if(groups, [&](const RegisterGroup &group) {
    if (group.short_name == "dbr")
      return true;
    if ((group.short_name == "avx" && !features.avx) ||
        (group.short_name == "mpx" && !features.mpx)) {
      llvm::erase_if(order, [&](RegisterID id) {
        return llvm::is_contained(group.registers, id);
      });
      return true;
    }
    return false;
  });
  auto schema = RegisterSchema::Build(std::move(regs), std::move(groups),
                                      cpu.GetOwnedTypes().vec());
  if (!schema)
    return schema.takeError();
  auto visible = schema->WithUserRegisters(order);
  if (!visible)
    return visible.takeError();
  return std::make_shared<const RegisterSchema>(std::move(*visible));
}

/// FreeBSD and NetBSD list debug registers before extended state.
inline llvm::Expected<RegisterSchema::SP>
BuildBSDSchema(const RegisterSchema &cpu) {
  std::vector<RegisterGroup> groups;
  for (auto name : {"gpr", "fpu", "dbr", "avx", "mpx"}) {
    const auto *group = cpu.FindGroup(name);
    if (!group)
      continue;
    groups.push_back(*group);
    if (group->short_name == "dbr")
      groups.back().name = "Debug Registers";
  }
  auto schema = RegisterSchema::Build(
      cpu.GetRegisters().vec(), std::move(groups), cpu.GetOwnedTypes().vec());
  if (!schema)
    return schema.takeError();
  auto visible = schema->WithUserRegisters(cpu.GetUserRegisters());
  if (!visible)
    return visible.takeError();
  return std::make_shared<const RegisterSchema>(std::move(*visible));
}

} // namespace lldb_private::registers::x86
#endif
