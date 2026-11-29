//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for isnanbf16.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/bfloat16.h"
#include "test/src/math/smoke/IsNanTest.h"

#include "src/math/isnanbf16.h"

LIST_ISNAN_TESTS(Isnanbf16, bfloat16, LIBC_NAMESPACE::isnanbf16)
