//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for isnan.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ISNAN_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ISNAN_H

#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/cpu_features.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

#undef isnan
LIBC_INLINE LIBC_CONSTEXPR int isnan(double x) {
#if __has_builtin(__builtin_isnan) && defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
  if (!cpp::is_constant_evaluated())
    return __builtin_isnan(x);
#endif // __builtin_isnan && FPU_DOUBLE
  return fputil::FPBits<double>(x).is_nan();
}

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ISNAN_H
