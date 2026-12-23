//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// LLDB register IDs for arm64.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARM64_ID_H
#define LLDB_REGISTER_ARM64_ID_H

#include "lldb/Register/RegisterSchema.h"
#include <cassert>
#include <cstdint>

namespace lldb_private::registers::arm64::id {

// LLDB register codes (e.g. RegisterKind == eRegisterKindLLDB)
enum : uint32_t {
  // General Purpose Registers.
  k_first_gpr,
  gpr_x0 = k_first_gpr,
  gpr_x1,
  gpr_x2,
  gpr_x3,
  gpr_x4,
  gpr_x5,
  gpr_x6,
  gpr_x7,
  gpr_x8,
  gpr_x9,
  gpr_x10,
  gpr_x11,
  gpr_x12,
  gpr_x13,
  gpr_x14,
  gpr_x15,
  gpr_x16,
  gpr_x17,
  gpr_x18,
  gpr_x19,
  gpr_x20,
  gpr_x21,
  gpr_x22,
  gpr_x23,
  gpr_x24,
  gpr_x25,
  gpr_x26,
  gpr_x27,
  gpr_x28,
  gpr_fp,
  gpr_lr,
  gpr_sp,
  gpr_pc,
  gpr_cpsr,

  gpr_w0,
  gpr_w1,
  gpr_w2,
  gpr_w3,
  gpr_w4,
  gpr_w5,
  gpr_w6,
  gpr_w7,
  gpr_w8,
  gpr_w9,
  gpr_w10,
  gpr_w11,
  gpr_w12,
  gpr_w13,
  gpr_w14,
  gpr_w15,
  gpr_w16,
  gpr_w17,
  gpr_w18,
  gpr_w19,
  gpr_w20,
  gpr_w21,
  gpr_w22,
  gpr_w23,
  gpr_w24,
  gpr_w25,
  gpr_w26,
  gpr_w27,
  gpr_w28,

  k_last_gpr = gpr_w28,

  // Floating Point Registers.
  k_first_fpr,

  // Floating Point and Vector Registers.
  fpu_v0 = k_first_fpr,
  fpu_v1,
  fpu_v2,
  fpu_v3,
  fpu_v4,
  fpu_v5,
  fpu_v6,
  fpu_v7,
  fpu_v8,
  fpu_v9,
  fpu_v10,
  fpu_v11,
  fpu_v12,
  fpu_v13,
  fpu_v14,
  fpu_v15,
  fpu_v16,
  fpu_v17,
  fpu_v18,
  fpu_v19,
  fpu_v20,
  fpu_v21,
  fpu_v22,
  fpu_v23,
  fpu_v24,
  fpu_v25,
  fpu_v26,
  fpu_v27,
  fpu_v28,
  fpu_v29,
  fpu_v30,
  fpu_v31,

  fpu_s0,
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

  fpu_fpsr,
  fpu_fpcr,
  k_last_fpr = fpu_fpcr,

  // Exception Registers.
  exc_far,
  exc_esr,
  exc_exception,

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

// Alternative names used by the register descriptions.
enum : uint32_t {
  // General Purpose Registers.
  gpr_x29 = gpr_fp,
  gpr_x30 = gpr_lr,
  gpr_ra = gpr_lr,
  gpr_x31 = gpr_sp,
};

// SVE replaces the exception-register portion of the base table.
enum : uint32_t {
  // Scalable Vector Registers.
  sve_vg = exc_far,
  sve_z0,
  sve_z1,
  sve_z2,
  sve_z3,
  sve_z4,
  sve_z5,
  sve_z6,
  sve_z7,
  sve_z8,
  sve_z9,
  sve_z10,
  sve_z11,
  sve_z12,
  sve_z13,
  sve_z14,
  sve_z15,
  sve_z16,
  sve_z17,
  sve_z18,
  sve_z19,
  sve_z20,
  sve_z21,
  sve_z22,
  sve_z23,
  sve_z24,
  sve_z25,
  sve_z26,
  sve_z27,
  sve_z28,
  sve_z29,
  sve_z30,
  sve_z31,
  sve_p0,
  sve_p1,
  sve_p2,
  sve_p3,
  sve_p4,
  sve_p5,
  sve_p6,
  sve_p7,
  sve_p8,
  sve_p9,
  sve_p10,
  sve_p11,
  sve_p12,
  sve_p13,
  sve_p14,
  sve_p15,
  sve_ffr,
};

// Optional architectural register identities, independent of presentation
// order.
enum : uint32_t {
  tls_tpidr = 0x10020,
  tls_tpidr2 = 0x10021,
  sme_svcr = 0x10030,
  sme_svg = 0x10031,
  sme_za = 0x10032,
  sme_zt0 = 0x10033,
  fpmr_fpmr = 0x10040,
  gcs_gcspr_el0 = 0x10052,
  poe_por_el0 = 0x10060,
};

constexpr RegisterID X(unsigned index) {
  assert(index < 31);
  return RegisterID{gpr_x0 + index};
}
constexpr RegisterID W(unsigned index) {
  assert(index < 29);
  return RegisterID{gpr_w0 + index};
}
constexpr RegisterID V(unsigned index) {
  assert(index < 32);
  return RegisterID{fpu_v0 + index};
}
constexpr RegisterID D(unsigned index) {
  assert(index < 32);
  return RegisterID{fpu_d0 + index};
}
constexpr RegisterID S(unsigned index) {
  assert(index < 32);
  return RegisterID{fpu_s0 + index};
}
constexpr RegisterID SP{gpr_sp};
constexpr RegisterID PC{gpr_pc};
constexpr RegisterID CPSR{gpr_cpsr};
constexpr RegisterID FPSR{fpu_fpsr};
constexpr RegisterID FPCR{fpu_fpcr};
constexpr RegisterID TPIDR{tls_tpidr};
constexpr RegisterID TPIDR2{tls_tpidr2};
constexpr RegisterID SVCR{sme_svcr};
constexpr RegisterID SVG{sme_svg};
constexpr RegisterID ZA{sme_za};
constexpr RegisterID ZT0{sme_zt0};
constexpr RegisterID FPMR{fpmr_fpmr};
constexpr RegisterID GCSPR_EL0{gcs_gcspr_el0};
constexpr RegisterID POR_EL0{poe_por_el0};

} // namespace lldb_private::registers::arm64::id

#endif // LLDB_REGISTER_ARM64_ID_H
