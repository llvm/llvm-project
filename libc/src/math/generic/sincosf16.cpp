//===-- Float16 sincos function -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/math/sincosf16.h"
#include "src/__support/math/sincosf16.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(void, sincosf16, (float16 x, float16 *sinp, float16 *cosp)) {
  return math::sincosf16(x, sinp, cosp);
}

} // namespace LIBC_NAMESPACE_DECL
