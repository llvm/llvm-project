//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This header file defines portable macros for performance optimization.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MACROS_OPTIMIZATION_H
#define LLVM_LIBC_SRC___SUPPORT_MACROS_OPTIMIZATION_H

#include "src/__support/macros/attributes.h" // LIBC_INLINE
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/macros/properties/compiler.h" // LIBC_COMPILER_IS_CLANG
#include "src/__support/macros/properties/cpu_features.h"

// We use a template to implement likely/unlikely to make sure that we don't
// accidentally pass an integer.
// Note that `__builtin_expect` requires the second argument to be a constant
// expression.
namespace LIBC_NAMESPACE_DECL {
namespace details {
template <typename T>
LIBC_ALWAYS_INLINE constexpr bool expects_bool_condition(T value) = delete;

template <>
LIBC_ALWAYS_INLINE constexpr bool expects_bool_condition<bool>(bool value) {
  return value;
}

// Native register-class inline-asm constraint for float and double operands.
// Undefined on `cl.exe` (`LIBC_COMPILER_IS_MSVC`, which excludes `clang-cl`)
// and targets without an explicit single-register constraint.
#if !defined(LIBC_COMPILER_IS_MSVC)

#if defined(LIBC_TARGET_CPU_HAS_ARM_FPU_FLOAT)
#define LIBC_INTERNAL_FP_REG_FLOAT "w"
#elif defined(LIBC_TARGET_ARCH_IS_X86) && defined(LIBC_TARGET_CPU_HAS_SSE2)
#define LIBC_INTERNAL_FP_REG_FLOAT "x"
#elif defined(LIBC_TARGET_ARCH_IS_X86)
#define LIBC_INTERNAL_FP_REG_FLOAT "t"
#elif defined(LIBC_TARGET_CPU_HAS_RISCV_FPU_FLOAT) ||                          \
    defined(LIBC_TARGET_ARCH_IS_NVPTX) ||                                      \
    ((defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC) ||                              \
      defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) ||                            \
      defined(LIBC_TARGET_ARCH_IS_S390X)) &&                                   \
     defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT))
#define LIBC_INTERNAL_FP_REG_FLOAT "f"
#elif defined(LIBC_TARGET_ARCH_IS_AMDGPU)
#define LIBC_INTERNAL_FP_REG_FLOAT "v"
#elif defined(LIBC_TARGET_ARCH_IS_ARM) ||                                      \
    defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) ||                                  \
    defined(LIBC_TARGET_ARCH_IS_WASM) ||                                       \
    defined(LIBC_TARGET_ARCH_IS_HEXAGON) ||                                    \
    defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC) ||                                \
    defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) ||                              \
    defined(LIBC_TARGET_ARCH_IS_S390X)
#define LIBC_INTERNAL_FP_REG_FLOAT "r"
#endif // float register constraint

#if defined(LIBC_TARGET_CPU_HAS_ARM_FPU_DOUBLE)
#define LIBC_INTERNAL_FP_REG_DOUBLE "w"
#elif defined(LIBC_TARGET_ARCH_IS_X86) && defined(LIBC_TARGET_CPU_HAS_SSE2)
#define LIBC_INTERNAL_FP_REG_DOUBLE "x"
#elif defined(LIBC_TARGET_ARCH_IS_X86)
#define LIBC_INTERNAL_FP_REG_DOUBLE "t"
#elif defined(LIBC_TARGET_CPU_HAS_RISCV_FPU_DOUBLE) ||                         \
    ((defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC) ||                              \
      defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) ||                            \
      defined(LIBC_TARGET_ARCH_IS_S390X)) &&                                   \
     defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE))
#define LIBC_INTERNAL_FP_REG_DOUBLE "f"
#elif defined(LIBC_TARGET_ARCH_IS_AMDGPU)
#define LIBC_INTERNAL_FP_REG_DOUBLE "v"
#elif defined(LIBC_TARGET_ARCH_IS_NVPTX)
#define LIBC_INTERNAL_FP_REG_DOUBLE "d"
#elif defined(LIBC_TARGET_ARCH_IS_RISCV64) ||                                  \
    defined(LIBC_TARGET_ARCH_IS_WASM) ||                                       \
    defined(LIBC_TARGET_ARCH_IS_HEXAGON) ||                                    \
    defined(LIBC_TARGET_ARCH_IS_POWERPC64) ||                                  \
    defined(LIBC_TARGET_ARCH_IS_LOONGARCH64) ||                                \
    defined(LIBC_TARGET_ARCH_IS_S390X)
#define LIBC_INTERNAL_FP_REG_DOUBLE "r"
#endif // double register constraint

#endif // !LIBC_COMPILER_IS_MSVC

template <typename T> void do_not_optimize_impl(T &) = delete;

// Zero-cost SSA value barrier for float and double: keeps `val` in its native
// register class without spilling to memory or moving across GPR/FPR banks,
// while preventing the optimizer from looking through or duplicating `val`.
// Kept in non-constexpr helpers because C++17 rejects inline `asm` statements
// directly inside `constexpr` functions (`-Wc++20-extensions`).
LIBC_ALWAYS_INLINE void do_not_optimize_impl(LIBC_UNUSED float &val) {
#ifdef LIBC_INTERNAL_FP_REG_FLOAT
  asm("" : "+" LIBC_INTERNAL_FP_REG_FLOAT(val));
#endif // LIBC_INTERNAL_FP_REG_FLOAT
}

LIBC_ALWAYS_INLINE void do_not_optimize_impl(LIBC_UNUSED double &val) {
#ifdef LIBC_INTERNAL_FP_REG_DOUBLE
  asm("" : "+" LIBC_INTERNAL_FP_REG_DOUBLE(val));
#endif // LIBC_INTERNAL_FP_REG_DOUBLE
}

template <typename T, typename... Ts>
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT void do_not_optimize(T &first,
                                                               Ts &...rest) {
#if LIBC_HAS_BUILTIN_IS_CONSTANT_EVALUATED
  if (!__builtin_is_constant_evaluated())
#endif // LIBC_HAS_BUILTIN_IS_CONSTANT_EVALUATED
    (do_not_optimize_impl(first), ..., do_not_optimize_impl(rest));
}

template <typename T, typename... Ts>
LIBC_ALWAYS_INLINE constexpr auto do_not_optimize_noop(T &first, Ts &...rest)
    -> decltype((do_not_optimize_impl(first), ...,
                 do_not_optimize_impl(rest))) {
  (static_cast<void>(first), ..., static_cast<void>(rest));
}

template <typename T> void force_eval_impl(T) = delete;

// Force evaluation of a float or double expression (preserving its FP
// exception side effects) by sinking `val` into its native register class via
// a volatile asm input, avoiding a stack spill on supported targets. Falls
// back to a volatile store on MSVC and targets without an explicit register
// constraint.
LIBC_ALWAYS_INLINE void force_eval_impl(float val) {
#ifdef LIBC_INTERNAL_FP_REG_FLOAT
  asm volatile("" : : LIBC_INTERNAL_FP_REG_FLOAT(val));
#else
  LIBC_UNUSED volatile float sink = val;
#endif // LIBC_INTERNAL_FP_REG_FLOAT
}

LIBC_ALWAYS_INLINE void force_eval_impl(double val) {
#ifdef LIBC_INTERNAL_FP_REG_DOUBLE
  asm volatile("" : : LIBC_INTERNAL_FP_REG_DOUBLE(val));
#else
  LIBC_UNUSED volatile double sink = val;
#endif // LIBC_INTERNAL_FP_REG_DOUBLE
}

#undef LIBC_INTERNAL_FP_REG_FLOAT
#undef LIBC_INTERNAL_FP_REG_DOUBLE

template <typename T, typename... Ts>
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT void force_eval(T first, Ts... rest) {
#if LIBC_HAS_BUILTIN_IS_CONSTANT_EVALUATED
  if (!__builtin_is_constant_evaluated())
#endif // LIBC_HAS_BUILTIN_IS_CONSTANT_EVALUATED
    (force_eval_impl(first), ..., force_eval_impl(rest));
}

// Hide the base pointer of a constant table from the optimizer on targets
// where loading paired constants from memory (such as AArch64 ldp) is cheaper
// than materializing each floating-point constant individually.
// Intentionally not `constexpr`: its argument is typically a constant address
// `&TABLE`, so a `constexpr` wrapper guarded by `is_constant_evaluated()`
// would be constant-evaluated by the front-end for `const T &c = *...`,
// dropping the barrier.
template <typename T>
LIBC_ALWAYS_INLINE const T *load_constants_from(const T *table) {
#if defined(LIBC_TARGET_ARCH_IS_AARCH64) && !defined(LIBC_COMPILER_IS_MSVC)
  asm("" : "+r"(table));
#endif // LIBC_TARGET_ARCH_IS_AARCH64 && !LIBC_COMPILER_IS_MSVC
  return table;
}

} // namespace details
} // namespace LIBC_NAMESPACE_DECL

#define LIBC_DO_NOT_OPTIMIZE(...)                                              \
  LIBC_NAMESPACE::details::do_not_optimize(__VA_ARGS__)

#define LIBC_FORCE_EVAL(...) LIBC_NAMESPACE::details::force_eval(__VA_ARGS__)

#define LIBC_LIKELY(x)                                                         \
  (__builtin_expect(LIBC_NAMESPACE::details::expects_bool_condition((x)), true))
#define LIBC_UNLIKELY(x)                                                       \
  (__builtin_expect(LIBC_NAMESPACE::details::expects_bool_condition((x)),      \
                    false))

#if defined(LIBC_COMPILER_IS_CLANG)
#define LIBC_LOOP_NOUNROLL _Pragma("nounroll")
#define LIBC_LOOP_UNROLL _Pragma("unroll")
#elif defined(LIBC_COMPILER_IS_GCC)
#if LIBC_COMPILER_GCC_VER >= 800
#define LIBC_LOOP_NOUNROLL _Pragma("GCC unroll 0")
#define LIBC_LOOP_UNROLL _Pragma("GCC unroll 2048")
#else
#define LIBC_LOOP_NOUNROLL
#define LIBC_LOOP_UNROLL
#endif
#elif defined(LIBC_COMPILER_IS_MSVC)
#define LIBC_LOOP_NOUNROLL
#define LIBC_LOOP_UNROLL
#else
#error "Unhandled compiler"
#endif

// Defining optimization options for math functions.
// TODO: Exporting this to public generated headers?
#define LIBC_MATH_SKIP_ACCURATE_PASS 0x01
#define LIBC_MATH_SMALL_TABLES 0x02
#define LIBC_MATH_NO_ERRNO 0x04
#define LIBC_MATH_NO_EXCEPT 0x08
#define LIBC_MATH_INTERMEDIATE_COMP_IN_FLOAT 0x10
#define LIBC_MATH_ASSUME_ROUND_NEAREST_ONLY 0x20
#define LIBC_MATH_FAST                                                         \
  (LIBC_MATH_SKIP_ACCURATE_PASS | LIBC_MATH_SMALL_TABLES |                     \
   LIBC_MATH_NO_ERRNO | LIBC_MATH_NO_EXCEPT |                                  \
   LIBC_MATH_ASSUME_ROUND_NEAREST_ONLY)

#ifndef LIBC_MATH
#define LIBC_MATH 0
#endif // LIBC_MATH

#if ((LIBC_MATH) & LIBC_MATH_SKIP_ACCURATE_PASS)
#define LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#endif

#if ((LIBC_MATH) & LIBC_MATH_SMALL_TABLES)
#define LIBC_MATH_HAS_SMALL_TABLES
#define LIBC_MATH_SMALL_TABLES_INLINE LIBC_NOINLINE LIBC_INLINE
#else
#define LIBC_MATH_SMALL_TABLES_INLINE LIBC_ALWAYS_INLINE
#endif

#if ((LIBC_MATH) & LIBC_MATH_INTERMEDIATE_COMP_IN_FLOAT)
#define LIBC_MATH_HAS_INTERMEDIATE_COMP_IN_FLOAT
#endif

#if ((LIBC_MATH) & LIBC_MATH_NO_ERRNO)
#define LIBC_MATH_HAS_NO_ERRNO
#endif

#if ((LIBC_MATH) & LIBC_MATH_NO_EXCEPT)
#define LIBC_MATH_HAS_NO_EXCEPT
#endif

#if ((LIBC_MATH) & LIBC_MATH_ASSUME_ROUND_NEAREST_ONLY)
#define LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#define LIBC_DO_NOT_OPTIMIZE_ROUNDING(...)                                     \
  LIBC_NAMESPACE::details::do_not_optimize_noop(__VA_ARGS__)
#else
#define LIBC_DO_NOT_OPTIMIZE_ROUNDING(...) LIBC_DO_NOT_OPTIMIZE(__VA_ARGS__)
#endif // ((LIBC_MATH) & LIBC_MATH_ASSUME_ROUND_NEAREST_ONLY)

// Helper macros to compare math implementation namespace tokens in #if
// directives (e.g. when LIBC_MATH_<FUNC>_IMPL is overridden via -D).
#define LIBC_MATH_IMPL_ID_double_eval 1
#define LIBC_MATH_IMPL_ID_double_eval_fast 2
#define LIBC_MATH_IMPL_ID_double_eval_small 3
#define LIBC_MATH_IMPL_ID_float_eval 4
#define LIBC_MATH_IMPL_ID_float_eval_cr_rn 5
#define LIBC_MATH_IMPL_ID_integer_eval 6

#define LIBC_MATH_IMPL_CONCAT_INNER(a, b) a##b
#define LIBC_MATH_IMPL_CONCAT(a, b) LIBC_MATH_IMPL_CONCAT_INNER(a, b)
#define LIBC_MATH_IMPL_IS(impl, target)                                        \
  (LIBC_MATH_IMPL_CONCAT(LIBC_MATH_IMPL_ID_, impl) ==                          \
   LIBC_MATH_IMPL_CONCAT(LIBC_MATH_IMPL_ID_, target))

#endif // LLVM_LIBC_SRC___SUPPORT_MACROS_OPTIMIZATION_H
