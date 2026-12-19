//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_PLUGINS_PROCESS_FREEBSD_KERNEL_CORE_POWERPCPCB_H
#define LLDB_PLUGINS_PROCESS_FREEBSD_KERNEL_CORE_POWERPCPCB_H

#include "lldb/Register/PPC32/ID.h"
#include "lldb/Register/PPC64/Schema.h"
#include "lldb/Register/RegisterLayout.h"

namespace lldb_private::freebsd_kernel {
constexpr RegisterBufferID PCB{0}, CurrentThread{1};
constexpr unsigned PCBWords = 24;

/// Only the prefix through pcb_lr is required. pcb_context[0] is r12.
/// The 64-bit switch code keeps curthread in r13 and never saves that slot.
inline llvm::Expected<RegisterLayout>
CreatePowerPCPCBLayout(RegisterSchema::SP schema, lldb::ByteOrder order) {
  const auto *pc = schema ? schema->FindByNumber(lldb::eRegisterKindGeneric,
                                                 LLDB_REGNUM_GENERIC_PC)
                          : nullptr;
  if (!pc || (pc->byte_size != 8 && pc->byte_size != 4))
    return llvm::createStringError("invalid PowerPC PCB word size");
  const unsigned width = pc->byte_size;
  RegisterLayoutBuilder builder(schema, order);
  builder.AddBuffer(PCB, PCBWords * width);
  namespace p32 = registers::ppc32::id;
  namespace p64 = registers::ppc64::id;
  auto map = [&](RegisterID id, unsigned slot) {
    builder.Map(id, PCB, slot * width);
  };
  auto gpr = [&](unsigned i) { return width == 8 ? p64::R(i) : p32::R(i); };
  for (unsigned i = 12; i < 32; ++i) {
    if (i == 13 && width == 8)
      continue;
    map(gpr(i), i - 12);
  }
  map(width == 8 ? p64::CR : p32::CR, 20);
  map(gpr(1), 21);
  if (width == 8) {
    map(gpr(2), 22);
    builder.AddBuffer(CurrentThread, 8);
    builder.Map(gpr(13), CurrentThread, 0);
  }
  map(width == 8 ? p64::LR : p32::LR, 23);
  map(width == 8 ? p64::PC : p32::PC,
      23); // The continuation PC is the saved link register.
  return std::move(builder).Build();
}
} // namespace lldb_private::freebsd_kernel
#endif
