//===-----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___LOCALE_DIR_SUPPORT_NEWLIB_H
#define _LIBCPP___LOCALE_DIR_SUPPORT_NEWLIB_H

#include <__config>
#include <__cstddef/size_t.h>
#include <__std_mbstate_t.h>
#include <clocale> // std::lconv
#include <cstdio>
#include <cstdlib>
#include <ctype.h>
#include <langinfo.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#if _LIBCPP_HAS_WIDE_CHARACTERS
#  include <cwchar>
#  include <wctype.h>
#endif

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_BEGIN_NAMESPACE_STD
namespace __locale {

struct __locale_guard {
  __locale_guard(locale_t __loc) : __old_loc_(::uselocale(__loc)) {}

  ~__locale_guard() {
    if (__old_loc_)
      ::uselocale(__old_loc_);
  }

  locale_t __old_loc_;

  __locale_guard(__locale_guard const&)            = delete;
  __locale_guard& operator=(__locale_guard const&) = delete;
};

//
// Locale management
//
#define _LIBCPP_COLLATE_MASK LC_COLLATE_MASK
#define _LIBCPP_CTYPE_MASK LC_CTYPE_MASK
#define _LIBCPP_MONETARY_MASK LC_MONETARY_MASK
#define _LIBCPP_NUMERIC_MASK LC_NUMERIC_MASK
#define _LIBCPP_TIME_MASK LC_TIME_MASK
#define _LIBCPP_MESSAGES_MASK LC_MESSAGES_MASK
#define _LIBCPP_ALL_MASK LC_ALL_MASK
#define _LIBCPP_LC_ALL LC_ALL

using __locale_t _LIBCPP_NODEBUG = ::locale_t;

// Forward declared for use below.
inline __locale_t __get_c_locale();

#if defined(_LIBCPP_BUILDING_LIBRARY)
using __lconv_t _LIBCPP_NODEBUG = std::lconv;

inline __locale_t __newlocale(int __category_mask, const char* __locale, __locale_t __base) {
  return ::newlocale(__category_mask, __locale, __base);
}

inline void __freelocale(__locale_t __loc) { ::freelocale(__loc); }

inline char* __setlocale(int __category, char const* __locale) { return ::setlocale(__category, __locale); }

inline __lconv_t* __localeconv(__locale_t& __loc) {
  __locale_guard __current(__loc);
  return std::localeconv();
}

inline const char* __get_locale_encoding(__locale_t __loc) { return ::nl_langinfo_l(CODESET, __loc); }
#endif // _LIBCPP_BUILDING_LIBRARY

//
// ctype masks
//

struct __ctype_base {
#ifdef _LIBCPP_LIBC_PICOLIBC
  // Same type as Picolibc's _ctype_wide array in picolibc/libc/include/ctype.h.
  using mask                         = short;
  using __regex_mask _LIBCPP_NODEBUG = mask;
  static const mask space            = __CTYPE_SPACE;
  static const mask print            = __CTYPE_PUNCT | __CTYPE_UPPER | __CTYPE_LOWER | __CTYPE_DIGIT | __CTYPE_BLANK;
  static const mask cntrl            = __CTYPE_CNTRL;
  static const mask upper            = __CTYPE_UPPER;
  static const mask lower            = __CTYPE_LOWER;
  static const mask alpha            = __CTYPE_UPPER | __CTYPE_LOWER;
  static const mask digit            = __CTYPE_DIGIT;
  static const mask punct            = __CTYPE_PUNCT;
  static const mask xdigit           = __CTYPE_HEX | __CTYPE_DIGIT;
  static const mask blank            = __CTYPE_BLANK | __CTYPE_TAB;
  static const __regex_mask __regex_word = 0x200;
#else
  // Same type as Newlib's _ctype_ array in newlib/libc/include/ctype.h.
  using mask                         = char;
  using __regex_mask _LIBCPP_NODEBUG = uint16_t;
  // In case char is signed, static_cast is needed to avoid warning on
  // positive value becomming negative.
  static const mask space  = static_cast<mask>(_S);
  static const mask print  = static_cast<mask>(_P | _U | _L | _N | _B);
  static const mask cntrl  = static_cast<mask>(_C);
  static const mask upper  = static_cast<mask>(_U);
  static const mask lower  = static_cast<mask>(_L);
  static const mask alpha  = static_cast<mask>(_U | _L);
  static const mask digit  = static_cast<mask>(_N);
  static const mask punct  = static_cast<mask>(_P);
  static const mask xdigit = static_cast<mask>(_X | _N);
  static const mask blank  = static_cast<mask>(_B);
  // mask is already fully saturated, use a different type in regex_type_traits.
  static const __regex_mask __regex_word = 0x100;
#endif
#define _LIBCPP_CTYPE_MASK_IS_COMPOSITE_PRINT
#define _LIBCPP_CTYPE_MASK_IS_COMPOSITE_ALPHA
#define _LIBCPP_CTYPE_MASK_IS_COMPOSITE_XDIGIT
};

#ifdef _LIBCPP_BUILDING_LIBRARY
inline const __ctype_base::mask* __classic_table() noexcept {
#  if _LIBCPP_LIBC_PICOLIBC
  // Picolibc has a 257-entry table in ctype_wide.c, where char(0) starts at [1].
  // Picolibc also includes Newlib's _ctype_ table, but _ctype_wide is intended
  // for use with C++.
  return _ctype_wide + 1;
#  else
  // Newlib has a 257-entry table in ctype_.c, where (char)0 starts at [1].
  return _ctype_ + 1;
#  endif
}
#endif

//
// Strtonum functions
//
template <class _FloatT>
_FloatT __str_to_float_c_locale(const char* __nptr, char** __endptr);

template <>
inline float __str_to_float_c_locale<float>(const char* __nptr, char** __endptr) {
  return ::strtof_l(__nptr, __endptr, __get_c_locale());
}

template <>
inline double __str_to_float_c_locale<double>(const char* __nptr, char** __endptr) {
  return ::strtod_l(__nptr, __endptr, __get_c_locale());
}

template <>
inline long double __str_to_float_c_locale<long double>(const char* __nptr, char** __endptr) {
  return ::strtold_l(__nptr, __endptr, __get_c_locale());
}

//
// Character manipulation functions
//
#if defined(_LIBCPP_BUILDING_LIBRARY)
inline int __toupper(int __c, __locale_t __loc) { return toupper_l(__c, __loc); }

inline int __tolower(int __c, __locale_t __loc) { return tolower_l(__c, __loc); }

inline int __strcoll(const char* __s1, const char* __s2, __locale_t __loc) { return strcoll_l(__s1, __s2, __loc); }

inline size_t __strxfrm(char* __dest, const char* __src, size_t __n, __locale_t __loc) {
  return strxfrm_l(__dest, __src, __n, __loc);
}

#  if _LIBCPP_HAS_WIDE_CHARACTERS
inline int __iswctype(wint_t __c, wctype_t __type, __locale_t __loc) { return iswctype_l(__c, __type, __loc); }

inline int __iswspace(wint_t __c, __locale_t __loc) { return iswspace_l(__c, __loc); }

inline int __iswprint(wint_t __c, __locale_t __loc) { return iswprint_l(__c, __loc); }

inline int __iswcntrl(wint_t __c, __locale_t __loc) { return iswcntrl_l(__c, __loc); }

inline int __iswupper(wint_t __c, __locale_t __loc) { return iswupper_l(__c, __loc); }

inline int __iswlower(wint_t __c, __locale_t __loc) { return iswlower_l(__c, __loc); }

inline int __iswalpha(wint_t __c, __locale_t __loc) { return iswalpha_l(__c, __loc); }

inline int __iswblank(wint_t __c, __locale_t __loc) { return iswblank_l(__c, __loc); }

inline int __iswdigit(wint_t __c, __locale_t __loc) { return iswdigit_l(__c, __loc); }

inline int __iswpunct(wint_t __c, __locale_t __loc) { return iswpunct_l(__c, __loc); }

inline int __iswxdigit(wint_t __c, __locale_t __loc) { return iswxdigit_l(__c, __loc); }

inline wint_t __towupper(wint_t __c, __locale_t __loc) { return towupper_l(__c, __loc); }

inline wint_t __towlower(wint_t __c, __locale_t __loc) { return towlower_l(__c, __loc); }

inline int __wcscoll(const wchar_t* __ws1, const wchar_t* __ws2, __locale_t __loc) {
  return wcscoll_l(__ws1, __ws2, __loc);
}

inline size_t __wcsxfrm(wchar_t* __dest, const wchar_t* __src, size_t __n, __locale_t __loc) {
  return wcsxfrm_l(__dest, __src, __n, __loc);
}
#  endif // _LIBCPP_HAS_WIDE_CHARACTERS

inline _LIBCPP_ATTRIBUTE_FORMAT(__strftime__, 3, 0) size_t
    __strftime(char* __s, size_t __max, const char* __format, const struct tm* __tm, __locale_t __loc) {
  return strftime_l(__s, __max, __format, __tm, __loc);
}

//
// Other functions
//
inline decltype(MB_CUR_MAX) __mb_len_max(__locale_t __loc) {
  __locale_guard __current(__loc);
  return MB_CUR_MAX;
}

#  if _LIBCPP_HAS_WIDE_CHARACTERS
inline wint_t __btowc(int __c, __locale_t __loc) {
  __locale_guard __current(__loc);
  return std::btowc(__c);
}

inline int __wctob(wint_t __c, __locale_t __loc) {
  __locale_guard __current(__loc);
  return std::wctob(__c);
}

inline size_t
__wcsnrtombs(char* __dest, const wchar_t** __src, size_t __nwc, size_t __len, mbstate_t* __ps, __locale_t __loc) {
  __locale_guard __current(__loc);
  return ::wcsnrtombs(__dest, __src, __nwc, __len, __ps); // non-standard
}

inline size_t __wcrtomb(char* __s, wchar_t __wc, mbstate_t* __ps, __locale_t __loc) {
  __locale_guard __current(__loc);
  return std::wcrtomb(__s, __wc, __ps);
}

inline size_t
__mbsnrtowcs(wchar_t* __dest, const char** __src, size_t __nms, size_t __len, mbstate_t* __ps, __locale_t __loc) {
  __locale_guard __current(__loc);
  return ::mbsnrtowcs(__dest, __src, __nms, __len, __ps); // non-standard
}

inline size_t __mbrtowc(wchar_t* __pwc, const char* __s, size_t __n, mbstate_t* __ps, __locale_t __loc) {
  __locale_guard __current(__loc);
  return std::mbrtowc(__pwc, __s, __n, __ps);
}

inline int __mbtowc(wchar_t* __pwc, const char* __pmb, size_t __max, __locale_t __loc) {
  __locale_guard __current(__loc);
  return std::mbtowc(__pwc, __pmb, __max);
}

inline size_t __mbrlen(const char* __s, size_t __n, mbstate_t* __ps, __locale_t __loc) {
  __locale_guard __current(__loc);
  return std::mbrlen(__s, __n, __ps);
}

inline size_t __mbsrtowcs(wchar_t* __dest, const char** __src, size_t __len, mbstate_t* __ps, __locale_t __loc) {
  __locale_guard __current(__loc);
  return std::mbsrtowcs(__dest, __src, __len, __ps);
}
#  endif // _LIBCPP_HAS_WIDE_CHARACTERS
#endif   // _LIBCPP_BUILDING_LIBRARY

#ifndef _LIBCPP_COMPILER_GCC // GCC complains that this can't be always_inline due to C-style varargs

#endif
inline _LIBCPP_ATTRIBUTE_FORMAT(__printf__, 4, 5) int __snprintf(
    char* __s, size_t __n, __locale_t __loc, const char* __format, ...) {
  va_list __va;
  va_start(__va, __format);
  __locale_guard __current(__loc);
  int __res = std::vsnprintf(__s, __n, __format, __va);
  va_end(__va);
  return __res;
}

#ifndef _LIBCPP_COMPILER_GCC // GCC complains that this can't be always_inline due to C-style varargs

#endif
inline _LIBCPP_ATTRIBUTE_FORMAT(__printf__, 3, 4) int __asprintf(
    char** __s, __locale_t __loc, const char* __format, ...) {
  va_list __va;
  va_start(__va, __format);
  __locale_guard __current(__loc);
  int __res = ::vasprintf(__s, __format, __va); // non-standard
  va_end(__va);
  return __res;
}
} // namespace __locale
_LIBCPP_END_NAMESPACE_STD

#include <__locale_dir/support/default/get_c_locale.h>

#endif // _LIBCPP___LOCALE_DIR_SUPPORT_NEWLIB_H
