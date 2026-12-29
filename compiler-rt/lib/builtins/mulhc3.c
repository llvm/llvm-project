//===-- mulhc3.c - Implement __mulhc3 -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "int_lib.h"

#if defined(COMPILER_RT_HAS_FLOAT16)

COMPILER_RT_ABI Fcomplex __mulsc3(float, float, float, float);

COMPILER_RT_ABI Hcomplex __mulhc3(_Float16 __a, _Float16 __b, _Float16 __c,
                                  _Float16 __d) {
  Fcomplex r = __mulsc3((float)__a, (float)__b, (float)__c, (float)__d);
  Hcomplex z;
  COMPLEX_REAL(z) = (_Float16)COMPLEX_REAL(r);
  COMPLEX_IMAGINARY(z) = (_Float16)COMPLEX_IMAGINARY(r);
  return z;
}

#endif // COMPILER_RT_HAS_FLOAT16
