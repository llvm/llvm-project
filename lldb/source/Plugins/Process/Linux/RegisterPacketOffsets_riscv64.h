//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_LINUX_REGISTERPACKETOFFSETS_RISCV64_H
#define LLDB_SOURCE_PLUGINS_PROCESS_LINUX_REGISTERPACKETOFFSETS_RISCV64_H

#include "lldb/Register/RISCV/Schema.h"

namespace lldb_private::process_linux {

/// Linux has always advertised x0 immediately after the 32 stored GPRs.
/// It has a register number but consumes no bytes before ft0 in a g packet.
/// The constant is read separately for p. When FP state is absent the packet
/// still has room for the trailing zero as its last entry.
inline std::vector<uint32_t>
GetRISCV64PacketOffsets(const RegisterSchema &schema) {
  std::vector<uint32_t> offsets;
  offsets.reserve(schema.GetUserRegisters().size());
  uint32_t next = 0;
  for (RegisterID id : schema.GetUserRegisters()) {
    offsets.push_back(next);
    if (id != registers::riscv::id::X(0))
      next += schema.Find(id)->byte_size;
  }
  return offsets;
}

} // namespace lldb_private::process_linux

#endif
