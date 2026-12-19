//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// LLDB register IDs for loongarch.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_LOONGARCH_ID_H
#define LLDB_REGISTER_LOONGARCH_ID_H

#include "lldb/Register/RegisterSchema.h"
#include <cassert>
#include <cstdint>

namespace lldb_private::registers::loongarch::id {

// LLDB register codes (e.g. RegisterKind == eRegisterKindLLDB)
enum : uint32_t {
  // General Purpose Registers.
  // note: these enum values are used as byte_offset
  gpr_first = 0,
  gpr_r0 = gpr_first,
  gpr_r1,
  gpr_r2,
  gpr_r3,
  gpr_r4,
  gpr_r5,
  gpr_r6,
  gpr_r7,
  gpr_r8,
  gpr_r9,
  gpr_r10,
  gpr_r11,
  gpr_r12,
  gpr_r13,
  gpr_r14,
  gpr_r15,
  gpr_r16,
  gpr_r17,
  gpr_r18,
  gpr_r19,
  gpr_r20,
  gpr_r21,
  gpr_r22,
  gpr_r23,
  gpr_r24,
  gpr_r25,
  gpr_r26,
  gpr_r27,
  gpr_r28,
  gpr_r29,
  gpr_r30,
  gpr_r31,
  gpr_orig_a0,
  gpr_pc,
  gpr_badv,

  // Reserved Register Numbers.
  gpr_reserved0,
  gpr_reserved1,
  gpr_reserved2,
  gpr_reserved3,
  gpr_reserved4,
  gpr_reserved5,
  gpr_reserved6,
  gpr_reserved7,
  gpr_reserved8,
  gpr_reserved9,
  gpr_last = 44,

  // General Purpose Registers.
  gpr_zero = gpr_r0,
  gpr_ra = gpr_r1,
  gpr_tp = gpr_r2,
  gpr_sp = gpr_r3,
  gpr_a0 = gpr_r4,
  gpr_a1 = gpr_r5,
  gpr_a2 = gpr_r6,
  gpr_a3 = gpr_r7,
  gpr_a4 = gpr_r8,
  gpr_a5 = gpr_r9,
  gpr_a6 = gpr_r10,
  gpr_a7 = gpr_r11,
  gpr_t0 = gpr_r12,
  gpr_t1 = gpr_r13,
  gpr_t2 = gpr_r14,
  gpr_t3 = gpr_r15,
  gpr_t4 = gpr_r16,
  gpr_t5 = gpr_r17,
  gpr_t6 = gpr_r18,
  gpr_t7 = gpr_r19,
  gpr_t8 = gpr_r20,
  gpr_fp = gpr_r22,
  gpr_s0 = gpr_r23,
  gpr_s1 = gpr_r24,
  gpr_s2 = gpr_r25,
  gpr_s3 = gpr_r26,
  gpr_s4 = gpr_r27,
  gpr_s5 = gpr_r28,
  gpr_s6 = gpr_r29,
  gpr_s7 = gpr_r30,
  gpr_s8 = gpr_r31,

  // Floating Point Registers.
  fpr_first = 45,
  fpr_f0 = fpr_first,
  fpr_f1,
  fpr_f2,
  fpr_f3,
  fpr_f4,
  fpr_f5,
  fpr_f6,
  fpr_f7,
  fpr_f8,
  fpr_f9,
  fpr_f10,
  fpr_f11,
  fpr_f12,
  fpr_f13,
  fpr_f14,
  fpr_f15,
  fpr_f16,
  fpr_f17,
  fpr_f18,
  fpr_f19,
  fpr_f20,
  fpr_f21,
  fpr_f22,
  fpr_f23,
  fpr_f24,
  fpr_f25,
  fpr_f26,
  fpr_f27,
  fpr_f28,
  fpr_f29,
  fpr_f30,
  fpr_f31,

  // Floating Point Condition Codes.
  fpr_fcc0,
  fpr_fcc1,
  fpr_fcc2,
  fpr_fcc3,
  fpr_fcc4,
  fpr_fcc5,
  fpr_fcc6,
  fpr_fcc7,

  // Floating Point Control and Status Registers.
  fpr_fcsr,
  fpr_last = fpr_fcsr,

  // Floating Point Registers.
  fpr_fa0 = fpr_f0,
  fpr_fa1 = fpr_f1,
  fpr_fa2 = fpr_f2,
  fpr_fa3 = fpr_f3,
  fpr_fa4 = fpr_f4,
  fpr_fa5 = fpr_f5,
  fpr_fa6 = fpr_f6,
  fpr_fa7 = fpr_f7,
  fpr_ft0 = fpr_f8,
  fpr_ft1 = fpr_f9,
  fpr_ft2 = fpr_f10,
  fpr_ft3 = fpr_f11,
  fpr_ft4 = fpr_f12,
  fpr_ft5 = fpr_f13,
  fpr_ft6 = fpr_f14,
  fpr_ft7 = fpr_f15,
  fpr_ft8 = fpr_f16,
  fpr_ft9 = fpr_f17,
  fpr_ft10 = fpr_f18,
  fpr_ft11 = fpr_f19,
  fpr_ft12 = fpr_f20,
  fpr_ft13 = fpr_f21,
  fpr_ft14 = fpr_f22,
  fpr_ft15 = fpr_f23,
  fpr_fs0 = fpr_f24,
  fpr_fs1 = fpr_f25,
  fpr_fs2 = fpr_f26,
  fpr_fs3 = fpr_f27,
  fpr_fs4 = fpr_f28,
  fpr_fs5 = fpr_f29,
  fpr_fs6 = fpr_f30,
  fpr_fs7 = fpr_f31,

  // LSX Vector Registers.
  lsx_first = fpr_last + 1,
  lsx_vr0 = lsx_first,
  lsx_vr1,
  lsx_vr2,
  lsx_vr3,
  lsx_vr4,
  lsx_vr5,
  lsx_vr6,
  lsx_vr7,
  lsx_vr8,
  lsx_vr9,
  lsx_vr10,
  lsx_vr11,
  lsx_vr12,
  lsx_vr13,
  lsx_vr14,
  lsx_vr15,
  lsx_vr16,
  lsx_vr17,
  lsx_vr18,
  lsx_vr19,
  lsx_vr20,
  lsx_vr21,
  lsx_vr22,
  lsx_vr23,
  lsx_vr24,
  lsx_vr25,
  lsx_vr26,
  lsx_vr27,
  lsx_vr28,
  lsx_vr29,
  lsx_vr30,
  lsx_vr31,
  lsx_last = lsx_vr31,

  // LASX Vector Registers.
  lasx_first = lsx_last + 1,
  lasx_xr0 = lasx_first,
  lasx_xr1,
  lasx_xr2,
  lasx_xr3,
  lasx_xr4,
  lasx_xr5,
  lasx_xr6,
  lasx_xr7,
  lasx_xr8,
  lasx_xr9,
  lasx_xr10,
  lasx_xr11,
  lasx_xr12,
  lasx_xr13,
  lasx_xr14,
  lasx_xr15,
  lasx_xr16,
  lasx_xr17,
  lasx_xr18,
  lasx_xr19,
  lasx_xr20,
  lasx_xr21,
  lasx_xr22,
  lasx_xr23,
  lasx_xr24,
  lasx_xr25,
  lasx_xr26,
  lasx_xr27,
  lasx_xr28,
  lasx_xr29,
  lasx_xr30,
  lasx_xr31,
  lasx_last = lasx_xr31,

  k_num_registers
};

constexpr RegisterID R(unsigned index) {
  assert(index < 32);
  return RegisterID{gpr_r0 + index};
}
constexpr RegisterID F(unsigned index) {
  assert(index < 32);
  return RegisterID{fpr_f0 + index};
}
constexpr RegisterID FCC(unsigned index) {
  assert(index < 8);
  return RegisterID{fpr_fcc0 + index};
}
constexpr RegisterID VR(unsigned index) {
  assert(index < 32);
  return RegisterID{lsx_vr0 + index};
}
constexpr RegisterID XR(unsigned index) {
  assert(index < 32);
  return RegisterID{lasx_xr0 + index};
}
constexpr RegisterID PC{gpr_pc};
constexpr RegisterID BADV{gpr_badv};
constexpr RegisterID FCSR{fpr_fcsr};

} // namespace lldb_private::registers::loongarch::id

#endif // LLDB_REGISTER_LOONGARCH_ID_H
