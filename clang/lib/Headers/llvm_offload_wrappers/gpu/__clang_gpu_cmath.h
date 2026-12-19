//===-- __clang_gpu_cmath.h - GPU C++ math overloads --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef __CLANG_GPU_CMATH_H__
#define __CLANG_GPU_CMATH_H__

#if defined(__HIP__) || defined(__CUDA__)

#pragma push_macro("__GPU_MATH__")
#define __GPU_MATH__ static __inline__ __attribute__((device, always_inline))

// Float overloads use the existing libclc-backed C math entry points.
__GPU_MATH__ float acos(float __x) { return ::acosf(__x); }
__GPU_MATH__ float acosh(float __x) { return ::acoshf(__x); }
__GPU_MATH__ float asin(float __x) { return ::asinf(__x); }
__GPU_MATH__ float asinh(float __x) { return ::asinhf(__x); }
__GPU_MATH__ float atan(float __x) { return ::atanf(__x); }
__GPU_MATH__ float atan2(float __x, float __y) { return ::atan2f(__x, __y); }
__GPU_MATH__ float atanh(float __x) { return ::atanhf(__x); }
__GPU_MATH__ float cbrt(float __x) { return ::cbrtf(__x); }
__GPU_MATH__ float ceil(float __x) { return ::ceilf(__x); }
__GPU_MATH__ float copysign(float __x, float __y) {
  return ::copysignf(__x, __y);
}
__GPU_MATH__ float cos(float __x) { return ::cosf(__x); }
__GPU_MATH__ float cosh(float __x) { return ::coshf(__x); }
__GPU_MATH__ float erf(float __x) { return ::erff(__x); }
__GPU_MATH__ float erfc(float __x) { return ::erfcf(__x); }
__GPU_MATH__ float exp(float __x) { return ::expf(__x); }
__GPU_MATH__ float exp2(float __x) { return ::exp2f(__x); }
__GPU_MATH__ float expm1(float __x) { return ::expm1f(__x); }
__GPU_MATH__ float fabs(float __x) { return ::fabsf(__x); }
__GPU_MATH__ float fdim(float __x, float __y) { return ::fdimf(__x, __y); }
__GPU_MATH__ float floor(float __x) { return ::floorf(__x); }
__GPU_MATH__ float fma(float __x, float __y, float __z) {
  return ::fmaf(__x, __y, __z);
}
__GPU_MATH__ float fmax(float __x, float __y) { return ::fmaxf(__x, __y); }
__GPU_MATH__ float fmin(float __x, float __y) { return ::fminf(__x, __y); }
__GPU_MATH__ float fmod(float __x, float __y) { return ::fmodf(__x, __y); }
__GPU_MATH__ float frexp(float __x, int *__y) { return ::frexpf(__x, __y); }
__GPU_MATH__ float hypot(float __x, float __y) { return ::hypotf(__x, __y); }
__GPU_MATH__ int ilogb(float __x) { return ::ilogbf(__x); }
__GPU_MATH__ float ldexp(float __x, int __y) { return ::ldexpf(__x, __y); }
__GPU_MATH__ float lgamma(float __x) { return ::lgammaf(__x); }
__GPU_MATH__ long long llrint(float __x) { return ::llrintf(__x); }
__GPU_MATH__ long long llround(float __x) { return ::llroundf(__x); }
__GPU_MATH__ float log(float __x) { return ::logf(__x); }
__GPU_MATH__ float log10(float __x) { return ::log10f(__x); }
__GPU_MATH__ float log1p(float __x) { return ::log1pf(__x); }
__GPU_MATH__ float log2(float __x) { return ::log2f(__x); }
__GPU_MATH__ float logb(float __x) { return ::logbf(__x); }
__GPU_MATH__ long lrint(float __x) { return ::lrintf(__x); }
__GPU_MATH__ long lround(float __x) { return ::lroundf(__x); }
__GPU_MATH__ float modf(float __x, float *__y) { return ::modff(__x, __y); }
__GPU_MATH__ float nearbyint(float __x) { return ::nearbyintf(__x); }
__GPU_MATH__ float nextafter(float __x, float __y) {
  return ::nextafterf(__x, __y);
}
__GPU_MATH__ float pow(float __x, float __y) { return ::powf(__x, __y); }
__GPU_MATH__ float remainder(float __x, float __y) {
  return ::remainderf(__x, __y);
}
__GPU_MATH__ float remquo(float __x, float __y, int *__z) {
  return ::remquof(__x, __y, __z);
}
__GPU_MATH__ float rint(float __x) { return ::rintf(__x); }
__GPU_MATH__ float round(float __x) { return ::roundf(__x); }
__GPU_MATH__ float scalbln(float __x, long __y) { return ::scalblnf(__x, __y); }
__GPU_MATH__ float scalbn(float __x, int __y) { return ::scalbnf(__x, __y); }
__GPU_MATH__ float sin(float __x) { return ::sinf(__x); }
__GPU_MATH__ float sinh(float __x) { return ::sinhf(__x); }
__GPU_MATH__ float sqrt(float __x) { return ::sqrtf(__x); }
__GPU_MATH__ float tan(float __x) { return ::tanf(__x); }
__GPU_MATH__ float tanh(float __x) { return ::tanhf(__x); }
__GPU_MATH__ float tgamma(float __x) { return ::tgammaf(__x); }
__GPU_MATH__ float trunc(float __x) { return ::truncf(__x); }

#pragma pop_macro("__GPU_MATH__")

// Match the standard library's namespace, including its ABI inline namespace.
#ifdef _LIBCPP_BEGIN_NAMESPACE_STD
_LIBCPP_BEGIN_NAMESPACE_STD
#else
namespace std {
#ifdef _GLIBCXX_BEGIN_NAMESPACE_VERSION
_GLIBCXX_BEGIN_NAMESPACE_VERSION
#endif
#endif

using ::acos;
using ::acosh;
using ::asin;
using ::asinh;
using ::atan;
using ::atan2;
using ::atanh;
using ::cbrt;
using ::ceil;
using ::copysign;
using ::cos;
using ::cosh;
using ::erf;
using ::erfc;
using ::exp;
using ::exp2;
using ::expm1;
using ::fabs;
using ::fdim;
using ::floor;
using ::fma;
using ::fmax;
using ::fmin;
using ::fmod;
using ::frexp;
using ::hypot;
using ::ilogb;
using ::ldexp;
using ::lgamma;
using ::llrint;
using ::llround;
using ::log;
using ::log10;
using ::log1p;
using ::log2;
using ::logb;
using ::lrint;
using ::lround;
using ::modf;
using ::nearbyint;
using ::nextafter;
using ::pow;
using ::remainder;
using ::remquo;
using ::rint;
using ::round;
using ::scalbln;
using ::scalbn;
using ::sin;
using ::sinh;
using ::sqrt;
using ::tan;
using ::tanh;
using ::tgamma;
using ::trunc;

#ifdef _LIBCPP_END_NAMESPACE_STD
_LIBCPP_END_NAMESPACE_STD
#else
#ifdef _GLIBCXX_END_NAMESPACE_VERSION
_GLIBCXX_END_NAMESPACE_VERSION
#endif
} // namespace std
#endif

#endif // defined(__HIP__) || defined(__CUDA__)
#endif // __CLANG_GPU_CMATH_H__
