//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// LLDB register IDs for ppc64.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC64_ID_H
#define LLDB_REGISTER_PPC64_ID_H

#include "lldb/Register/RegisterSchema.h"
#include <cassert>
#include <cstdint>

namespace lldb_private::registers::ppc64::id {

// Logical register IDs shared by the PPC64 presentations.
enum : uint32_t {
  // General Purpose Registers.
  k_first_gpr,
  gpr_r0 = k_first_gpr,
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
  gpr_cr,
  gpr_msr,
  gpr_xer,
  gpr_lr,
  gpr_ctr,
  gpr_pc,
  k_last_gpr = gpr_pc,

  // Floating Point Registers.
  k_first_fpr,
  fpr_f0 = k_first_fpr,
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
  fpr_fpscr,
  k_last_fpr = fpr_fpscr,

  // Vector Registers.
  k_first_vmx,
  vmx_vr0 = k_first_vmx,
  vmx_vr1,
  vmx_vr2,
  vmx_vr3,
  vmx_vr4,
  vmx_vr5,
  vmx_vr6,
  vmx_vr7,
  vmx_vr8,
  vmx_vr9,
  vmx_vr10,
  vmx_vr11,
  vmx_vr12,
  vmx_vr13,
  vmx_vr14,
  vmx_vr15,
  vmx_vr16,
  vmx_vr17,
  vmx_vr18,
  vmx_vr19,
  vmx_vr20,
  vmx_vr21,
  vmx_vr22,
  vmx_vr23,
  vmx_vr24,
  vmx_vr25,
  vmx_vr26,
  vmx_vr27,
  vmx_vr28,
  vmx_vr29,
  vmx_vr30,
  vmx_vr31,
  vmx_vscr,
  vmx_vrsave,
  k_last_vmx = vmx_vrsave,

  // Vector-Scalar Registers.
  k_first_vsx,
  vsx_vs0 = k_first_vsx,
  vsx_vs1,
  vsx_vs2,
  vsx_vs3,
  vsx_vs4,
  vsx_vs5,
  vsx_vs6,
  vsx_vs7,
  vsx_vs8,
  vsx_vs9,
  vsx_vs10,
  vsx_vs11,
  vsx_vs12,
  vsx_vs13,
  vsx_vs14,
  vsx_vs15,
  vsx_vs16,
  vsx_vs17,
  vsx_vs18,
  vsx_vs19,
  vsx_vs20,
  vsx_vs21,
  vsx_vs22,
  vsx_vs23,
  vsx_vs24,
  vsx_vs25,
  vsx_vs26,
  vsx_vs27,
  vsx_vs28,
  vsx_vs29,
  vsx_vs30,
  vsx_vs31,
  vsx_vs32,
  vsx_vs33,
  vsx_vs34,
  vsx_vs35,
  vsx_vs36,
  vsx_vs37,
  vsx_vs38,
  vsx_vs39,
  vsx_vs40,
  vsx_vs41,
  vsx_vs42,
  vsx_vs43,
  vsx_vs44,
  vsx_vs45,
  vsx_vs46,
  vsx_vs47,
  vsx_vs48,
  vsx_vs49,
  vsx_vs50,
  vsx_vs51,
  vsx_vs52,
  vsx_vs53,
  vsx_vs54,
  vsx_vs55,
  vsx_vs56,
  vsx_vs57,
  vsx_vs58,
  vsx_vs59,
  vsx_vs60,
  vsx_vs61,
  vsx_vs62,
  vsx_vs63,
  k_last_vsx = vsx_vs63,

  // Register Counts.
  k_num_registers,
  k_num_gpr_registers = k_last_gpr - k_first_gpr + 1,
  k_num_fpr_registers = k_last_fpr - k_first_fpr + 1,
  k_num_vmx_registers = k_last_vmx - k_first_vmx + 1,
  k_num_vsx_registers = k_last_vsx - k_first_vsx + 1,
};

constexpr RegisterID R(unsigned i) {
  assert(i < 32);
  return RegisterID{gpr_r0 + i};
}
constexpr RegisterID LR{gpr_lr}, CR{gpr_cr}, XER{gpr_xer}, CTR{gpr_ctr},
    PC{gpr_pc}, MSR{gpr_msr};
constexpr RegisterID F(unsigned i) {
  assert(i < 32);
  return RegisterID{fpr_f0 + i};
}
constexpr RegisterID FPSCR{fpr_fpscr};
constexpr RegisterID VR(unsigned i) {
  assert(i < 32);
  return RegisterID{vmx_vr0 + i};
}
constexpr RegisterID VSCR{vmx_vscr}, VRSAVE{vmx_vrsave};
constexpr RegisterID VS(unsigned i) {
  assert(i < 64);
  return RegisterID{vsx_vs0 + i};
}

} // namespace lldb_private::registers::ppc64::id

#endif // LLDB_REGISTER_PPC64_ID_H
