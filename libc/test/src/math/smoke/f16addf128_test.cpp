//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for f16addf128.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/float128.h"
#include "src/math/f16addf128.h"
#include "test/src/math/smoke/AddTest.h"

#ifndef LIBC_TYPES_HAS_NATIVE_FLOAT128
using float128 = LIBC_NAMESPACE::fputil::Float128;
#endif // LIBC_TYPES_HAS_NATIVE_FLOAT128

LIST_ADD_TESTS(F16addf128, float16, float128, LIBC_NAMESPACE::f16addf128)
