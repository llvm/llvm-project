//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of wcslcat.
///
//===----------------------------------------------------------------------===//

#include "src/wchar/wcslcat.h"

#include "hdr/types/size_t.h"
#include "hdr/types/wchar_t.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/string/string_utils.h"

namespace LIBC_NAMESPACE_DECL {

LLVM_LIBC_FUNCTION(size_t, wcslcat,
                   (wchar_t *__restrict dst, const wchar_t *__restrict src,
                    size_t dstsize)) {
  size_t dstlen = 0;
  while (dstlen < dstsize && dst[dstlen] != L'\0')
    ++dstlen;
  const size_t srclen = internal::string_length(src);
  if (dstlen == dstsize)
    return dstsize + srclen;
  const size_t copy_limit = dstsize - dstlen - 1;
  size_t i = 0;
  for (; i < copy_limit && src[i] != L'\0'; ++i)
    dst[dstlen + i] = src[i];
  dst[dstlen + i] = L'\0';
  return dstlen + srclen;
}

} // namespace LIBC_NAMESPACE_DECL
