//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_WINDOWS_COMMON_X86_H
#define LLDB_REGISTER_WINDOWS_COMMON_X86_H

#include "lldb/Register/RegisterLayout.h"
#include "lldb/Register/X86_32/Schema.h"
#include "lldb/Register/X86_64/ID.h"
#include "lldb/Register/X86_64/Schema.h"
#include "lldb/Utility/ArchSpec.h"

namespace lldb_private::registers::x86::windows {
enum class Mode { Target, X86, X86_64 };
enum class ContextKind { Native, Frame };

inline llvm::Expected<RegisterSchema::SP> BuildSchema(bool is_64,
                                                      ContextKind context) {
  const bool frame = context == ContextKind::Frame;
  auto select = [&]() -> llvm::Expected<RegisterSchema::SP> {
    if (is_64) {
      using Config = registers::x86_64::Config;
      Config config;
      config.abi = Config::ABI::Windows;
      config.features = Flags(frame ? Config::eRegsetMaskAliases
                                    : Config::eRegsetMaskSegments);
      if (frame)
        return registers::x86_64::CreateSchema(config);
      // Native x86-64 CONTEXT segment selectors are 16-bit values.
      namespace id = registers::x86_64::id;
      return registers::x86_64::CreateSchema(config, {{RegisterID{id::cs}, 2},
                                                      {RegisterID{id::ds}, 2},
                                                      {RegisterID{id::es}, 2},
                                                      {RegisterID{id::fs}, 2},
                                                      {RegisterID{id::gs}, 2},
                                                      {RegisterID{id::ss}, 2}});
    }
    using Config = registers::x86_32::Config;
    Config config;
    config.abi = Config::ABI::Windows;
    config.features = Flags(frame ? 0 : Config::eRegsetMaskSegments);
    return registers::x86_32::CreateSchema(config);
  };
  auto cpu = select();
  if (!cpu)
    return cpu.takeError();
  if (!frame && !is_64)
    return *cpu;

  auto values = (*cpu)->GetRegisters().vec();
  auto groups = (*cpu)->GetGroups().vec();
  if (!frame) {
    for (auto &group : groups)
      if (group.short_name == "fpu")
        group.short_name = "fpr";
    return RegisterSchema::Create(std::move(values), std::move(groups),
                                  (*cpu)->GetOwnedTypes().vec());
  }
  for (auto &reg : values) {
    // Frame contexts access subregisters directly through their CONTEXT
    // fields and historically expose no dependency lists.
    reg.value_registers.clear();
    reg.value_byte_offset = 0;
    reg.invalidate_registers.clear();
    switch (reg.numbers[lldb::eRegisterKindGeneric]) {
    case LLDB_REGNUM_GENERIC_FP:
      reg.alt_name = "fp";
      break;
    case LLDB_REGNUM_GENERIC_SP:
      reg.alt_name = "sp";
      break;
    case LLDB_REGNUM_GENERIC_PC:
      reg.alt_name = "pc";
      break;
    case LLDB_REGNUM_GENERIC_FLAGS:
      reg.name = "eflags";
      reg.alt_name = "flags";
      reg.format = lldb::eFormatBinary;
      if (is_64) {
        reg.numbers[lldb::eRegisterKindDWARF] = LLDB_INVALID_REGNUM;
        reg.numbers[lldb::eRegisterKindEHFrame] = LLDB_INVALID_REGNUM;
      }
      break;
    }
  }

  return RegisterSchema::Create(std::move(values), std::move(groups),
                                (*cpu)->GetOwnedTypes().vec());
}

inline llvm::Expected<RegisterLayout>
CreateLayout(const ArchSpec &arch, Mode mode,
             ContextKind context = ContextKind::Native) {
  const bool is_64 =
      mode == Mode::X86_64 ||
      (mode == Mode::Target && arch.GetMachine() == llvm::Triple::x86_64);
  auto schema = BuildSchema(is_64, context);
  if (!schema)
    return schema.takeError();
  return RegisterLayoutBuilder(*schema, arch.GetByteOrder()).Build();
}

} // namespace lldb_private::registers::x86::windows

#endif
