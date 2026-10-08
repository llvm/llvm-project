//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// LIBC_CONF_WCHAR_UTF16_MODE related macros
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_WCHAR_UTF16_MODE_H
#define LLVM_LIBC_SRC___SUPPORT_WCHAR_UTF16_MODE_H

// wchar_t use UCS-2 and rejects all non-BMP
#define LIBC_WCHAR_UTF16_MODE_UCS2 1
// mbrtowc and mbtowc silently replace with U+FFFD on non-BMP
// Windows UCRT behavior
#define LIBC_WCHAR_UTF16_MODE_WINDOWS 2
// mbrtowc and mbtowc fail on non-BMP
#define LIBC_WCHAR_UTF16_MODE_STRICT 3

#ifndef LIBC_COPT_WCHAR_UTF16_MODE
#define LIBC_COPT_WCHAR_UTF16_MODE LIBC_WCHAR_UTF16_MODE_STRICT
#endif

#if LIBC_COPT_WCHAR_UTF16_MODE != LIBC_WCHAR_UTF16_MODE_UCS2 &&                \
    LIBC_COPT_WCHAR_UTF16_MODE != LIBC_WCHAR_UTF16_MODE_WINDOWS &&             \
    LIBC_COPT_WCHAR_UTF16_MODE != LIBC_WCHAR_UTF16_MODE_STRICT
#error LIBC_COPT_WCHAR_UTF16_MODE must be one of the following values: \
LIBC_WCHAR_UTF16_MODE_UCS2, \
LIBC_WCHAR_UTF16_MODE_WINDOWS, \
LIBC_WCHAR_UTF16_MODE_STRICT.
#endif

#endif // LLVM_LIBC_SRC___SUPPORT_WCHAR_UTF16_MODE_H
