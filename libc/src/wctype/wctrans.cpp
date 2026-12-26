//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of wctrans.
///
//===----------------------------------------------------------------------===//

#include "src/wctype/wctrans.h"
#include "hdr/types/wctrans_t.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/common.h"
#include "src/__support/macros/null_check.h"
#include "src/__support/wctype/wctrans_impl.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(wctrans_t, wctrans, (const char *property)) {
  LIBC_CRASH_ON_NULLPTR(property);

  cpp::string_view prop(property);

  if (prop == "tolower")
    return internal::WCTRANS_TOLOWER;

  if (prop == "toupper")
    return internal::WCTRANS_TOUPPER;

  return internal::WCTRANS_INVALID;
}

} // namespace LIBC_NAMESPACE_DECL
