//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation of the atan2bf16 function.
///
//===----------------------------------------------------------------------===//

#include "src/math/atan2bf16.h"
#include "src/__support/math/atan2bf16.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(bfloat16, atan2bf16, (bfloat16 y, bfloat16 x)) {
  return math::atan2bf16(y, x);
}

} // namespace LIBC_NAMESPACE_DECL
