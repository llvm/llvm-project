//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation of the powbf16 function.
///
//===----------------------------------------------------------------------===//

#include "src/math/powbf16.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/math/powbf16.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(bfloat16, powbf16, (bfloat16 x, bfloat16 y)) {
  return math::powbf16(x, y);
}

} // namespace LIBC_NAMESPACE_DECL
