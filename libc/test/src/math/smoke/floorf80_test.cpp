//===-- Unittests for floorf80 --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FloorTest.h"

#include "src/__support/FPUtil/float80.h"
#include "src/math/floorf80.h"

LIST_FLOOR_TESTS(Floorf80, float80, LIBC_NAMESPACE::floorf80)
