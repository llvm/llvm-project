//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_REGISTER_ARM32_MAPPING_H
#define LLDB_SOURCE_REGISTER_ARM32_MAPPING_H

#include "lldb/Register/ARM32/Buffers.h"
#include "lldb/Register/ARM32/ID.h"

namespace lldb_private::registers::arm32 {
inline void MapGeneralRegisters(RegisterLayoutBuilder &builder) {
  for (unsigned i = 0; i < 16; ++i)
    builder.Map(id::R(i), buffer::GPR, i * 4);
  builder.Map(id::CPSR, buffer::GPR, 16 * 4);
}

inline void MapVFPRegisters(RegisterLayoutBuilder &builder,
                            lldb::ByteOrder order) {
  // The VFP save area stores S and D registers in increasing address
  // order even on big-endian targets. Preserve those explicit alias offsets.
  if (order == lldb::eByteOrderBig)
    for (unsigned i = 0; i < 32; ++i) {
      builder.AddLocation(id::S(i),
                          RegisterLocation::InBuffer(buffer::FPR, i * 4, 4));
      builder.AddLocation(id::D(i),
                          RegisterLocation::InBuffer(buffer::FPR, i * 8, 8));
    }
  for (unsigned i = 0; i < 16; ++i)
    builder.Map(id::Q(i), buffer::FPR, i * 16);
  builder.Map(id::FPSCR, buffer::FPR, 32 * 8);
}
} // namespace lldb_private::registers::arm32

#endif
