//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation of the pownbf16 function.
///
//===----------------------------------------------------------------------===//

#include "src/math/pownbf16.h"
#include "src/__support/math/pownbf16.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(bfloat16, pownbf16, (bfloat16 x, long long int n)) {
  return math::pownbf16(x, n);
}

} // namespace LIBC_NAMESPACE_DECL
