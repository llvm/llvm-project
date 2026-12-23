//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_REGISTER_RISCV_MAPPING_H
#define LLDB_SOURCE_REGISTER_RISCV_MAPPING_H

#include "lldb/Register/RISCV/Buffers.h"
#include "lldb/Register/RISCV/Schema.h"

namespace lldb_private::registers::riscv {

inline bool IsRV64(const RegisterSchema::SP &schema) {
  const auto *pc = schema ? schema->Find(id::PC) : nullptr;
  return pc && pc->byte_size == 8;
}

// Both Linux and OpenBSD store D registers at an eight-byte stride.
inline void MapDState(RegisterLayoutBuilder &builder, uint32_t size) {
  builder.AddBuffer(buffer::FPR, size);
  for (unsigned i = 0; i < 32; ++i)
    builder.Map(id::F(i), buffer::FPR, i * 8);
  builder.Map(id::FCSR, buffer::FPR, 256);
}

// struct reg groups temporary, saved and argument registers, followed by
// sepc and sstatus. Only sepc is exposed by the current schema.
inline void MapBSDGPR(RegisterLayoutBuilder &builder, uint32_t size) {
  builder.AddBuffer(buffer::GPR, size);
  auto map = [&](unsigned first, unsigned count, unsigned slot) {
    for (unsigned i = 0; i < count; ++i)
      builder.Map(id::X(first + i), buffer::GPR, (slot + i) * 8);
  };
  map(1, 4, 0);    // ra, sp, gp, tp
  map(5, 3, 4);    // t0-t2
  map(28, 4, 7);   // t3-t6
  map(8, 2, 11);   // s0-s1
  map(18, 10, 13); // s2-s11
  map(10, 8, 23);  // a0-a7
  builder.Map(id::PC, buffer::GPR, 31 * 8);
}

} // namespace lldb_private::registers::riscv

#endif
