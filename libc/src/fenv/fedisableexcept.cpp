//===-- Implementation of fedisableexcept function ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/fenv/fedisableexcept.h"
#include "src/__support/FPUtil/FEnvInternalImpl.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(int, fedisableexcept, (int e)) {
  return fputil::internal::disable_except(e);
}

} // namespace LIBC_NAMESPACE_DECL
