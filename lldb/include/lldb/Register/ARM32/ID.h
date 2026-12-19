//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// LLDB register IDs for arm32.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARM32_ID_H
#define LLDB_REGISTER_ARM32_ID_H

#include "lldb/Register/RegisterSchema.h"
#include <cassert>
#include <cstdint>

namespace lldb_private::registers::arm32::id {

// LLDB register codes (e.g. RegisterKind == eRegisterKindLLDB)
enum : uint32_t {
  // General Purpose Registers.
  k_first_gpr = 0,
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
  gpr_sp = gpr_r13,
  gpr_r14,
  gpr_lr = gpr_r14,
  gpr_r15,
  gpr_pc = gpr_r15,
  gpr_cpsr,

  k_last_gpr = gpr_cpsr,

  // Floating Point Registers.
  k_first_fpr,

  // Floating Point and Vector Registers.
  fpu_s0 = k_first_fpr,
  fpu_s1,
  fpu_s2,
  fpu_s3,
  fpu_s4,
  fpu_s5,
  fpu_s6,
  fpu_s7,
  fpu_s8,
  fpu_s9,
  fpu_s10,
  fpu_s11,
  fpu_s12,
  fpu_s13,
  fpu_s14,
  fpu_s15,
  fpu_s16,
  fpu_s17,
  fpu_s18,
  fpu_s19,
  fpu_s20,
  fpu_s21,
  fpu_s22,
  fpu_s23,
  fpu_s24,
  fpu_s25,
  fpu_s26,
  fpu_s27,
  fpu_s28,
  fpu_s29,
  fpu_s30,
  fpu_s31,
  fpu_fpscr,
  fpu_d0,
  fpu_d1,
  fpu_d2,
  fpu_d3,
  fpu_d4,
  fpu_d5,
  fpu_d6,
  fpu_d7,
  fpu_d8,
  fpu_d9,
  fpu_d10,
  fpu_d11,
  fpu_d12,
  fpu_d13,
  fpu_d14,
  fpu_d15,
  fpu_d16,
  fpu_d17,
  fpu_d18,
  fpu_d19,
  fpu_d20,
  fpu_d21,
  fpu_d22,
  fpu_d23,
  fpu_d24,
  fpu_d25,
  fpu_d26,
  fpu_d27,
  fpu_d28,
  fpu_d29,
  fpu_d30,
  fpu_d31,
  fpu_q0,
  fpu_q1,
  fpu_q2,
  fpu_q3,
  fpu_q4,
  fpu_q5,
  fpu_q6,
  fpu_q7,
  fpu_q8,
  fpu_q9,
  fpu_q10,
  fpu_q11,
  fpu_q12,
  fpu_q13,
  fpu_q14,
  fpu_q15,
  k_last_fpr = fpu_q15,

  // Exception Registers.
  exc_exception,
  exc_fsr,
  exc_far,

  // Debug Registers.
  dbg_bvr0,
  dbg_bvr1,
  dbg_bvr2,
  dbg_bvr3,
  dbg_bvr4,
  dbg_bvr5,
  dbg_bvr6,
  dbg_bvr7,
  dbg_bvr8,
  dbg_bvr9,
  dbg_bvr10,
  dbg_bvr11,
  dbg_bvr12,
  dbg_bvr13,
  dbg_bvr14,
  dbg_bvr15,
  dbg_bcr0,
  dbg_bcr1,
  dbg_bcr2,
  dbg_bcr3,
  dbg_bcr4,
  dbg_bcr5,
  dbg_bcr6,
  dbg_bcr7,
  dbg_bcr8,
  dbg_bcr9,
  dbg_bcr10,
  dbg_bcr11,
  dbg_bcr12,
  dbg_bcr13,
  dbg_bcr14,
  dbg_bcr15,
  dbg_wvr0,
  dbg_wvr1,
  dbg_wvr2,
  dbg_wvr3,
  dbg_wvr4,
  dbg_wvr5,
  dbg_wvr6,
  dbg_wvr7,
  dbg_wvr8,
  dbg_wvr9,
  dbg_wvr10,
  dbg_wvr11,
  dbg_wvr12,
  dbg_wvr13,
  dbg_wvr14,
  dbg_wvr15,
  dbg_wcr0,
  dbg_wcr1,
  dbg_wcr2,
  dbg_wcr3,
  dbg_wcr4,
  dbg_wcr5,
  dbg_wcr6,
  dbg_wcr7,
  dbg_wcr8,
  dbg_wcr9,
  dbg_wcr10,
  dbg_wcr11,
  dbg_wcr12,
  dbg_wcr13,
  dbg_wcr14,
  dbg_wcr15,

  // Register Counts.
  k_num_registers,
  k_num_gpr_registers = k_last_gpr - k_first_gpr + 1,
  k_num_fpr_registers = k_last_fpr - k_first_fpr + 1
};

// Register table variant with TLS before exception and debug registers.
// GPR and FPU indices above are shared with the variant without TLS.
enum : uint32_t {
  // Thread-Local Storage Registers.
  tls_tpidruro = fpu_q15 + 1,

  // Exception Registers.
  exc_exception_with_tls,
  exc_fsr_with_tls,
  exc_far_with_tls,

  // Debug Registers.
  dbg_bvr0_with_tls,
  dbg_bvr1_with_tls,
  dbg_bvr2_with_tls,
  dbg_bvr3_with_tls,
  dbg_bvr4_with_tls,
  dbg_bvr5_with_tls,
  dbg_bvr6_with_tls,
  dbg_bvr7_with_tls,
  dbg_bvr8_with_tls,
  dbg_bvr9_with_tls,
  dbg_bvr10_with_tls,
  dbg_bvr11_with_tls,
  dbg_bvr12_with_tls,
  dbg_bvr13_with_tls,
  dbg_bvr14_with_tls,
  dbg_bvr15_with_tls,
  dbg_bcr0_with_tls,
  dbg_bcr1_with_tls,
  dbg_bcr2_with_tls,
  dbg_bcr3_with_tls,
  dbg_bcr4_with_tls,
  dbg_bcr5_with_tls,
  dbg_bcr6_with_tls,
  dbg_bcr7_with_tls,
  dbg_bcr8_with_tls,
  dbg_bcr9_with_tls,
  dbg_bcr10_with_tls,
  dbg_bcr11_with_tls,
  dbg_bcr12_with_tls,
  dbg_bcr13_with_tls,
  dbg_bcr14_with_tls,
  dbg_bcr15_with_tls,
  dbg_wvr0_with_tls,
  dbg_wvr1_with_tls,
  dbg_wvr2_with_tls,
  dbg_wvr3_with_tls,
  dbg_wvr4_with_tls,
  dbg_wvr5_with_tls,
  dbg_wvr6_with_tls,
  dbg_wvr7_with_tls,
  dbg_wvr8_with_tls,
  dbg_wvr9_with_tls,
  dbg_wvr10_with_tls,
  dbg_wvr11_with_tls,
  dbg_wvr12_with_tls,
  dbg_wvr13_with_tls,
  dbg_wvr14_with_tls,
  dbg_wvr15_with_tls,
  dbg_wcr0_with_tls,
  dbg_wcr1_with_tls,
  dbg_wcr2_with_tls,
  dbg_wcr3_with_tls,
  dbg_wcr4_with_tls,
  dbg_wcr5_with_tls,
  dbg_wcr6_with_tls,
  dbg_wcr7_with_tls,
  dbg_wcr8_with_tls,
  dbg_wcr9_with_tls,
  dbg_wcr10_with_tls,
  dbg_wcr11_with_tls,
  dbg_wcr12_with_tls,
  dbg_wcr13_with_tls,
  dbg_wcr14_with_tls,
  dbg_wcr15_with_tls,

  // Register Counts.
  k_num_registers_with_tls,
};

constexpr RegisterID R(unsigned index) {
  assert(index < 16);
  return RegisterID{gpr_r0 + index};
}
constexpr RegisterID Q(unsigned index) {
  assert(index < 16);
  return RegisterID{fpu_q0 + index};
}
constexpr RegisterID D(unsigned index) {
  assert(index < 32);
  return RegisterID{fpu_d0 + index};
}
constexpr RegisterID S(unsigned index) {
  assert(index < 32);
  return RegisterID{fpu_s0 + index};
}
constexpr RegisterID CPSR{gpr_cpsr};
constexpr RegisterID FPSCR{fpu_fpscr};
constexpr RegisterID TPIDRURO{tls_tpidruro};

} // namespace lldb_private::registers::arm32::id

#endif // LLDB_REGISTER_ARM32_ID_H
