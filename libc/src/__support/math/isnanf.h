//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation header for isnanf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_ISNANF_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_ISNANF_H

#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/cpu_features.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {

#undef isnanf
LIBC_INLINE LIBC_CONSTEXPR int isnanf(float x) {
#if __has_builtin(__builtin_isnan) && defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT)
  if (!cpp::is_constant_evaluated())
    return __builtin_isnan(x);
#endif // __builtin_isnan && FPU_FLOAT
  return fputil::FPBits<float>(x).is_nan();
}

} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_ISNANF_H
