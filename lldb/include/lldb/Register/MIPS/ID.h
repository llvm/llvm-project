//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Logical register IDs for MIPS.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_MIPS_ID_H
#define LLDB_REGISTER_MIPS_ID_H

#include <cstdint>

namespace lldb_private::registers::mips::id {

enum : uint32_t {
  // General Purpose Registers.
  zero = 0,
  r1,
  r2,
  r3,
  r4,
  r5,
  r6,
  r7,
  r8,
  r9,
  r10,
  r11,
  r12,
  r13,
  r14,
  r15,
  r16,
  r17,
  r18,
  r19,
  r20,
  r21,
  r22,
  r23,
  r24,
  r25,
  r26,
  r27,
  gp,
  sp,
  r30,
  ra,

  // Control and Status Registers.
  sr,
  lo,
  hi,
  bad,
  cause,
  pc,
};

} // namespace lldb_private::registers::mips::id

#endif // LLDB_REGISTER_MIPS_ID_H
