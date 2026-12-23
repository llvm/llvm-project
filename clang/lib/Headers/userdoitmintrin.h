/*===------------- userdoitmintrin.h - USER_DOITM intrinsics ---------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===-----------------------------------------------------------------------===
 */

#ifndef __X86GPRINTRIN_H
#error                                                                         \
    "Never use <userdoitmintrin.h> directly; include <x86gprintrin.h> instead."
#endif // __X86GPRINTRIN_H

#ifndef __USERDOITMINTRIN_H
#define __USERDOITMINTRIN_H

#define __DEFAULT_FN_ATTRS                                                     \
  __attribute__((__always_inline__, __nodebug__, __target__("userdoitm")))

/// Reads the Data Operand Independent Timing Mode (DOITM) control of the
///    current privilege level.
///
///    If the DOITM instructions are not enabled by the operating system, the
///    instruction is a NOP and the returned value is undefined.
///
/// \headerfile <x86gprintrin.h>
///
/// This intrinsic corresponds to the \c RDDOITM instruction.
///
/// \code{.operation}
/// IF IA32_SPEC_CTRL[USER_DOITM_EN]
///   result[0] := IA32_UARCH_MISC_CTL[DOITM_U]
///   result[31:1] := 0
/// FI
/// \endcode
///
/// \returns A 32-bit value that is 1 if DOITM is set and 0 if it is clear.
static __inline__ unsigned int __DEFAULT_FN_ATTRS _readdoitm_u32(void) {
  return __builtin_ia32_rddoitm32();
}

/// Writes bit 0 of \a __A to the Data Operand Independent Timing Mode (DOITM)
///    control of the current privilege level.
///
///    If the DOITM instructions are not enabled by the operating system, the
///    instruction is a NOP.
///
/// \headerfile <x86gprintrin.h>
///
/// This intrinsic corresponds to the \c WRDOITM instruction.
///
/// \code{.operation}
/// IF IA32_SPEC_CTRL[USER_DOITM_EN]
///   IA32_UARCH_MISC_CTL[DOITM_U] := __A[0]
/// FI
/// \endcode
///
/// \param __A
///    A 32-bit value whose bit 0 is the new DOITM value.
static __inline__ void __DEFAULT_FN_ATTRS _writedoitm_u32(unsigned int __A) {
  __builtin_ia32_wrdoitm32(__A);
}

/// Sets the Data Operand Independent Timing Mode (DOITM) control of the
///    current privilege level to 1.
///
///    If the DOITM instructions are not enabled by the operating system, the
///    instruction is a NOP.
///
/// \headerfile <x86gprintrin.h>
///
/// This intrinsic corresponds to the \c SETDOITM instruction.
///
/// \code{.operation}
/// IF IA32_SPEC_CTRL[USER_DOITM_EN]
///   IA32_UARCH_MISC_CTL[DOITM_U] := 1
/// FI
/// \endcode
static __inline__ void __DEFAULT_FN_ATTRS _setdoitm(void) {
  __builtin_ia32_setdoitm();
}

#ifdef __x86_64__

/// Reads the Data Operand Independent Timing Mode (DOITM) control of the
///    current privilege level.
///
///    If the DOITM instructions are not enabled by the operating system, the
///    instruction is a NOP and the returned value is undefined.
///
/// \headerfile <x86gprintrin.h>
///
/// This intrinsic corresponds to the \c RDDOITM instruction.
///
/// \code{.operation}
/// IF IA32_SPEC_CTRL[USER_DOITM_EN]
///   result[0] := IA32_UARCH_MISC_CTL[DOITM_U]
///   result[63:1] := 0
/// FI
/// \endcode
///
/// \returns A 64-bit value that is 1 if DOITM is set and 0 if it is clear.
static __inline__ unsigned long long __DEFAULT_FN_ATTRS _readdoitm_u64(void) {
  return __builtin_ia32_rddoitm64();
}

/// Writes bit 0 of \a __A to the Data Operand Independent Timing Mode (DOITM)
///    control of the current privilege level.
///
///    If the DOITM instructions are not enabled by the operating system, the
///    instruction is a NOP.
///
/// \headerfile <x86gprintrin.h>
///
/// This intrinsic corresponds to the \c WRDOITM instruction.
///
/// \code{.operation}
/// IF IA32_SPEC_CTRL[USER_DOITM_EN]
///   IA32_UARCH_MISC_CTL[DOITM_U] := __A[0]
/// FI
/// \endcode
///
/// \param __A
///    A 64-bit value whose bit 0 is the new DOITM value.
static __inline__ void __DEFAULT_FN_ATTRS
_writedoitm_u64(unsigned long long __A) {
  __builtin_ia32_wrdoitm64(__A);
}

#endif // __x86_64__

#undef __DEFAULT_FN_ATTRS

#endif // __USERDOITMINTRIN_H
