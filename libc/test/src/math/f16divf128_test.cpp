//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for f16divf128.
///
//===----------------------------------------------------------------------===//

#include "DivTest.h"

#include "src/__support/FPUtil/float128.h"
#include "src/math/f16divf128.h"

LIST_DIV_TESTS(F16divf128, float16, float128, LIBC_NAMESPACE::f16divf128)
