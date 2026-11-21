//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Internal iconv conversion descriptor definitions.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_ICONV_DESCRIPTOR_H
#define LLVM_LIBC_SRC___SUPPORT_ICONV_DESCRIPTOR_H

#include "hdr/stdint_proxy.h"
#include "include/llvm-libc-types/iconv_t.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace iconv_internal {

enum class EncodingId : uint8_t {
  Ascii,
  Iso8859_1,
};

LIBC_INLINE iconv_t invalid_iconv_descriptor() {
  return reinterpret_cast<iconv_t>(-1);
}

LIBC_INLINE bool is_invalid_descriptor(iconv_t cd) {
  return cd == nullptr || cd == invalid_iconv_descriptor();
}

struct IconvDescriptor {
  EncodingId from;
  EncodingId to;

  LIBC_INLINE constexpr IconvDescriptor(EncodingId f, EncodingId t)
      : from(f), to(t) {}
};

} // namespace iconv_internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_ICONV_DESCRIPTOR_H
