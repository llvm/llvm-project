//===-- __clang_gpu_math_forward_declares.h - GPU math declarations --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef __CLANG_GPU_MATH_FORWARD_DECLARES_H__
#define __CLANG_GPU_MATH_FORWARD_DECLARES_H__

#if defined(__HIP__) || defined(__CUDA__)

#pragma push_macro("__GPU_MATH__")
#define __GPU_MATH__ static __inline__ __attribute__((device, always_inline))

// These declarations must precede <cmath>. Otherwise its constexpr functions
// can become implicitly host/device and prevent device-only overloads. Declare
// only overloads implemented by __clang_gpu_math.h and __clang_gpu_cmath.h.
__GPU_MATH__ double acos(double);
__GPU_MATH__ float acos(float);
__GPU_MATH__ double acosh(double);
__GPU_MATH__ float acosh(float);
__GPU_MATH__ double asin(double);
__GPU_MATH__ float asin(float);
__GPU_MATH__ double asinh(double);
__GPU_MATH__ float asinh(float);
__GPU_MATH__ double atan(double);
__GPU_MATH__ float atan(float);
__GPU_MATH__ double atan2(double, double);
__GPU_MATH__ float atan2(float, float);
__GPU_MATH__ double atanh(double);
__GPU_MATH__ float atanh(float);
__GPU_MATH__ double cbrt(double);
__GPU_MATH__ float cbrt(float);
__GPU_MATH__ double ceil(double);
__GPU_MATH__ float ceil(float);
__GPU_MATH__ double copysign(double, double);
__GPU_MATH__ float copysign(float, float);
__GPU_MATH__ double cos(double);
__GPU_MATH__ float cos(float);
__GPU_MATH__ double cosh(double);
__GPU_MATH__ float cosh(float);
__GPU_MATH__ double erf(double);
__GPU_MATH__ float erf(float);
__GPU_MATH__ double erfc(double);
__GPU_MATH__ float erfc(float);
__GPU_MATH__ double exp(double);
__GPU_MATH__ float exp(float);
__GPU_MATH__ double exp2(double);
__GPU_MATH__ float exp2(float);
__GPU_MATH__ double expm1(double);
__GPU_MATH__ float expm1(float);
__GPU_MATH__ double fabs(double);
__GPU_MATH__ float fabs(float);
__GPU_MATH__ double fdim(double, double);
__GPU_MATH__ float fdim(float, float);
__GPU_MATH__ double floor(double);
__GPU_MATH__ float floor(float);
__GPU_MATH__ double fma(double, double, double);
__GPU_MATH__ float fma(float, float, float);
__GPU_MATH__ double fmax(double, double);
__GPU_MATH__ float fmax(float, float);
__GPU_MATH__ double fmin(double, double);
__GPU_MATH__ float fmin(float, float);
__GPU_MATH__ double fmod(double, double);
__GPU_MATH__ float fmod(float, float);
__GPU_MATH__ double frexp(double, int *);
__GPU_MATH__ float frexp(float, int *);
__GPU_MATH__ double hypot(double, double);
__GPU_MATH__ float hypot(float, float);
__GPU_MATH__ int ilogb(double);
__GPU_MATH__ int ilogb(float);
__GPU_MATH__ double ldexp(double, int);
__GPU_MATH__ float ldexp(float, int);
__GPU_MATH__ double lgamma(double);
__GPU_MATH__ float lgamma(float);
__GPU_MATH__ long long llrint(double);
__GPU_MATH__ long long llrint(float);
__GPU_MATH__ long long llround(double);
__GPU_MATH__ long long llround(float);
__GPU_MATH__ double log(double);
__GPU_MATH__ float log(float);
__GPU_MATH__ double log10(double);
__GPU_MATH__ float log10(float);
__GPU_MATH__ double log1p(double);
__GPU_MATH__ float log1p(float);
__GPU_MATH__ double log2(double);
__GPU_MATH__ float log2(float);
__GPU_MATH__ double logb(double);
__GPU_MATH__ float logb(float);
__GPU_MATH__ long lrint(double);
__GPU_MATH__ long lrint(float);
__GPU_MATH__ long lround(double);
__GPU_MATH__ long lround(float);
__GPU_MATH__ double modf(double, double *);
__GPU_MATH__ float modf(float, float *);
__GPU_MATH__ double nearbyint(double);
__GPU_MATH__ float nearbyint(float);
__GPU_MATH__ double nextafter(double, double);
__GPU_MATH__ float nextafter(float, float);
__GPU_MATH__ double pow(double, double);
__GPU_MATH__ float pow(float, float);
__GPU_MATH__ double remainder(double, double);
__GPU_MATH__ float remainder(float, float);
__GPU_MATH__ double remquo(double, double, int *);
__GPU_MATH__ float remquo(float, float, int *);
__GPU_MATH__ double rint(double);
__GPU_MATH__ float rint(float);
__GPU_MATH__ double round(double);
__GPU_MATH__ float round(float);
__GPU_MATH__ double scalbln(double, long);
__GPU_MATH__ float scalbln(float, long);
__GPU_MATH__ double scalbn(double, int);
__GPU_MATH__ float scalbn(float, int);
__GPU_MATH__ double sin(double);
__GPU_MATH__ float sin(float);
__GPU_MATH__ double sinh(double);
__GPU_MATH__ float sinh(float);
__GPU_MATH__ double sqrt(double);
__GPU_MATH__ float sqrt(float);
__GPU_MATH__ double tan(double);
__GPU_MATH__ float tan(float);
__GPU_MATH__ double tanh(double);
__GPU_MATH__ float tanh(float);
__GPU_MATH__ double tgamma(double);
__GPU_MATH__ float tgamma(float);
__GPU_MATH__ double trunc(double);
__GPU_MATH__ float trunc(float);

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
#endif // __CLANG_GPU_MATH_FORWARD_DECLARES_H__
