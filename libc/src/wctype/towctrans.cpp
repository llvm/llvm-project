//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of towctrans.
///
//===----------------------------------------------------------------------===//

#include "src/wctype/towctrans.h"
#include "hdr/types/wctrans_t.h"
#include "hdr/types/wint_t.h"
#include "hdr/wchar_macros.h"
#include "src/__support/common.h"
#include "src/__support/wctype/wctrans_impl.h"
#include "src/__support/wctype_utils.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(wint_t, towctrans, (wint_t c, wctrans_t desc)) {
  if (c == static_cast<wint_t>(WEOF))
    return c;

  if (c != static_cast<wint_t>(static_cast<wchar_t>(c)))
    return c;

  switch (desc) {
  case internal::WCTRANS_TOLOWER:
    return static_cast<wint_t>(internal::tolower(static_cast<wchar_t>(c)));
  case internal::WCTRANS_TOUPPER:
    return static_cast<wint_t>(internal::toupper(static_cast<wchar_t>(c)));
  default:
    return c;
  }
}

} // namespace LIBC_NAMESPACE_DECL
