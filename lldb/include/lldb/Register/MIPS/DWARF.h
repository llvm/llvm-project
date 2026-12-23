//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// DWARF register numbers for MIPS.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_MIPS_DWARF_H
#define LLDB_REGISTER_MIPS_DWARF_H

#include <cstdint>

namespace lldb_private::registers::mips::dwarf {

// DWARF register numbers (eRegisterKindDWARF)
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

  // LLVM uses the same numbers for the FPR and MSA views of each register.
  f0 = 32,
  f1,
  f2,
  f3,
  f4,
  f5,
  f6,
  f7,
  f8,
  f9,
  f10,
  f11,
  f12,
  f13,
  f14,
  f15,
  f16,
  f17,
  f18,
  f19,
  f20,
  f21,
  f22,
  f23,
  f24,
  f25,
  f26,
  f27,
  f28,
  f29,
  f30,
  f31,

  hi = 64,
  lo = 65,

  w0 = f0,
  w1 = f1,
  w2 = f2,
  w3 = f3,
  w4 = f4,
  w5 = f5,
  w6 = f6,
  w7 = f7,
  w8 = f8,
  w9 = f9,
  w10 = f10,
  w11 = f11,
  w12 = f12,
  w13 = f13,
  w14 = f14,
  w15 = f15,
  w16 = f16,
  w17 = f17,
  w18 = f18,
  w19 = f19,
  w20 = f20,
  w21 = f21,
  w22 = f22,
  w23 = f23,
  w24 = f24,
  w25 = f25,
  w26 = f26,
  w27 = f27,
  w28 = f28,
  w29 = f29,
  w30 = f30,
  w31 = f31,
};

} // namespace lldb_private::registers::mips::dwarf

#endif // LLDB_REGISTER_MIPS_DWARF_H
