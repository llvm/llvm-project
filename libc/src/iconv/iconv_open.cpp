//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of iconv_open.
///
//===----------------------------------------------------------------------===//

#include "src/iconv/iconv_open.h"

#include "hdr/errno_macros.h"
#include "hdr/types/size_t.h"
#include "include/llvm-libc-types/iconv_t.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/checked_ptr.h"
#include "src/__support/common.h"
#include "src/__support/ctype_utils.h"
#include "src/__support/iconv/descriptor.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/null_check.h"
#include "src/__support/macros/optimization.h"

namespace LIBC_NAMESPACE_DECL {

namespace {

struct EncodingAlias {
  cpp::string_view name;
  iconv_internal::EncodingId id;
};

} // namespace

static constexpr size_t MAX_CANONICAL_LEN = 12;

// Canonical aliases are lowercase with '-' and '_' stripped. Other
// punctuation such as '/' is preserved so POSIX.1-2024 indicator suffixes
// (//IGNORE, //NON_IDENTICAL_DISCARD, //TRANSLIT), which are not yet
// supported, fail with EINVAL.
static constexpr EncodingAlias ENCODING_ALIASES[] = {
    {"usascii", iconv_internal::EncodingId::Ascii},
    {"ascii", iconv_internal::EncodingId::Ascii},
    {"ansix3.41968", iconv_internal::EncodingId::Ascii},
    {"iso646us", iconv_internal::EncodingId::Ascii},
    {"646", iconv_internal::EncodingId::Ascii},
    {"iso88591", iconv_internal::EncodingId::Iso8859_1},
    {"latin1", iconv_internal::EncodingId::Iso8859_1},
};

static constexpr bool all_aliases_fit() {
  for (const EncodingAlias &alias : ENCODING_ALIASES) {
    if (alias.name.size() > MAX_CANONICAL_LEN)
      return false;
  }
  return true;
}

static_assert(all_aliases_fit(), "Canonical alias exceeds MAX_CANONICAL_LEN.");

static constexpr bool is_ignorable_sep(char c) { return c == '-' || c == '_'; }

static constexpr cpp::optional<iconv_internal::EncodingId>
find_encoding(cpp::string_view name) {
  char normalized[MAX_CANONICAL_LEN] = {};
  size_t len = 0;
  for (char c : name) {
    if (is_ignorable_sep(c))
      continue;
    if (len == MAX_CANONICAL_LEN)
      return cpp::nullopt;
    normalized[len++] = internal::tolower(c);
  }
  cpp::string_view key(normalized, len);
  for (const EncodingAlias &alias : ENCODING_ALIASES) {
    if (key == alias.name)
      return alias.id;
  }
  return cpp::nullopt;
}

LLVM_LIBC_FUNCTION(iconv_t, iconv_open,
                   (const char *tocode, const char *fromcode)) {
  LIBC_CRASH_ON_NULLPTR(tocode);
  LIBC_CRASH_ON_NULLPTR(fromcode);

  cpp::optional<iconv_internal::EncodingId> to = find_encoding(tocode);
  if (!to.has_value()) {
    libc_errno = EINVAL;
    return iconv_internal::invalid_iconv_descriptor();
  }
  cpp::optional<iconv_internal::EncodingId> from = find_encoding(fromcode);
  if (!from.has_value()) {
    libc_errno = EINVAL;
    return iconv_internal::invalid_iconv_descriptor();
  }

  CheckedPtr<iconv_internal::IconvDescriptor> desc =
      make_unique<iconv_internal::IconvDescriptor>(*from, *to);
  if (LIBC_UNLIKELY(!desc)) {
    libc_errno = ENOMEM;
    return iconv_internal::invalid_iconv_descriptor();
  }

  return reinterpret_cast<iconv_t>(desc.release());
}

} // namespace LIBC_NAMESPACE_DECL
