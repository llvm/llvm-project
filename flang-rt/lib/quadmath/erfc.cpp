//===-- lib/quadmath/erfc.cpp -----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "math-entries.h"
#include "flang/Common/erfc-scaled.h"
#include "flang/Runtime/numeric.h"

#if HAS_LDBL128 || HAS_FLOAT128
namespace Fortran::runtime {
namespace {
using Real16 = CppTypeFor<TypeCategory::Real, 16>;

struct ErfcScaledRuntimeOps {
  static Real16 exp(Real16 x) { return Exp<true>::invoke(x); }
  static Real16 erfc(Real16 x) { return Erfc<true>::invoke(x); }
  static Real16 fma(Real16 x, Real16 y, Real16 z) {
    return Fma<true>::invoke(x, y, z);
  }
};
} // namespace

extern "C" {
Real16 RTDEF(ErfcF128)(Real16 x) { return Erfc<true>::invoke(x); }

Real16 RTDEF(ErfcScaled16)(Real16 x) {
  return common::ErfcScaledQuad<Real16, ErfcScaledRuntimeOps>(x);
}
} // extern "C"
} // namespace Fortran::runtime
#endif
