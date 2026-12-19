//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Core data structures for printf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_CORE_STRUCTS_H
#define LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_CORE_STRUCTS_H

#include "src/__support/macros/config.h"

#include "src/__support/CPP/string_view.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/libc_assert.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/printf_core/printf_config.h"

#include <inttypes.h>
#include <stddef.h>

namespace LIBC_NAMESPACE_DECL {
namespace printf_core {

// These length modifiers match the length modifiers in the format string, which
// is why they are formatted differently from the rest of the file.
enum class LengthModifier {
  hh,
  h,
  l,
  ll,
  j,
  z,
  t,
  L,
#if defined(LIBC_INTERNAL_PRINTF_CONVERT_FLOAT128)
  Q,
#endif // LIBC_INTERNAL_PRINTF_CONVERT_FLOAT128
#ifndef LIBC_COPT_PRINTF_DISABLE_BITINT
  w,
  wf,
#endif // LIBC_COPT_PRINTF_DISABLE_BITINT
  none
};

struct LengthSpec {
  LengthModifier lm;
  size_t bit_width;
};

// Type large enough to store the raw bits of any floating point type.
//
// Does not use any specialization of FPBits, because it is unavailable on
// PowerPC.
using AnyFloatStorageType = UInt128;

enum FormatFlags : uint8_t {
  LEFT_JUSTIFIED = 0x01, // -
  FORCE_SIGN = 0x02,     // +
  SPACE_PREFIX = 0x04,   // space
  ALTERNATE_FORM = 0x08, // #
  LEADING_ZEROES = 0x10, // 0
  GROUP_DECIMALS = 0x20, // '

  // This flag comes from the GNU extensions which aren't yet implemented.
  //  locale_digits = 0x40,  // I
};

struct FormatOptions {
  FormatFlags flags = FormatFlags(0);
  LengthModifier length_modifier = LengthModifier::none;
  size_t bit_width = 0;
  int min_width = 0;
  int precision = -1;

  LIBC_INLINE constexpr bool operator==(const FormatOptions &other) const {
    return (static_cast<uint8_t>(flags) == static_cast<uint8_t>(other.flags)) &&
           (min_width == other.min_width) && (precision == other.precision) &&
           (bit_width == other.bit_width) &&
           (length_modifier == other.length_modifier);
  }
};

template <typename CharT> struct FormatSection;

template <char Conv> struct ConvPtr;
template <> struct ConvPtr<'n'> {
  using type = void *;
};
template <> struct ConvPtr<'p'> {
  using type = const void *;
};
template <> struct ConvPtr<'s'> {
  using type = const void *;
};

template <char Conv> using ConvPtrType = typename ConvPtr<Conv>::type;

template <char Conv, typename CharT>
LIBC_INLINE constexpr void set_ptr(FormatSection<CharT> &sec,
                                   ConvPtrType<Conv> ptr);

template <char Conv, typename CharT>
LIBC_INLINE constexpr ConvPtrType<Conv>
get_ptr(const FormatSection<CharT> &sec);

template <typename CharT> struct FormatSection : FormatOptions {
private:
  union {
    void *conv_val_ptr;
    const void *conv_val_const_ptr;
  };

public:
  cpp::basic_string_view<CharT> raw_string;
  AnyFloatStorageType conv_val_raw;
  bool has_conv;
  CharT conv_name;

  template <char Conv, typename C>
  friend LIBC_INLINE constexpr void set_ptr(FormatSection<C> &sec,
                                            ConvPtrType<Conv> ptr);

  template <char Conv, typename C>
  friend LIBC_INLINE constexpr ConvPtrType<Conv>
  get_ptr(const FormatSection<C> &sec);

  // This operator is only used for testing and should be automatically
  // optimized out for release builds.
  LIBC_INLINE constexpr bool operator==(const FormatSection &other) const {
    if (has_conv != other.has_conv)
      return false;

    if (raw_string != other.raw_string)
      return false;

    if (has_conv) {
      if (!FormatOptions::operator==(other) || conv_name != other.conv_name)
        return false;

      if (conv_name == CharT{'n'})
        return conv_val_ptr == other.conv_val_ptr;
      if (conv_name == CharT{'p'} || conv_name == CharT{'s'})
        return conv_val_const_ptr == other.conv_val_const_ptr;
      if (conv_name != CharT{'%'})
        return conv_val_raw == other.conv_val_raw;
    }
    return true;
  }
};

// Updates conv_name for the stored pointer while intentionally preserving
// has_conv so earlier parse errors (e.g., index-mode width/precision) remain
// invalid.
template <char Conv, typename CharT>
LIBC_INLINE constexpr void set_ptr(FormatSection<CharT> &sec,
                                   ConvPtrType<Conv> ptr) {
  sec.conv_name = CharT{Conv};
  if constexpr (Conv == 'n')
    sec.conv_val_ptr = ptr;
  else
    sec.conv_val_const_ptr = ptr;
}

template <char Conv, typename CharT>
LIBC_INLINE constexpr ConvPtrType<Conv>
get_ptr(const FormatSection<CharT> &sec) {
  LIBC_ASSERT(sec.has_conv && sec.conv_name == CharT{Conv});
  if constexpr (Conv == 'n')
    return sec.conv_val_ptr;
  else
    return sec.conv_val_const_ptr;
}

enum PrimaryType : uint8_t {
  Unknown = 0,
  Float = 1,
  Pointer = 2,
  Integer = 3,
  FixedPoint = 4,
};

// TypeDesc stores the information about a type that is relevant to printf in
// a relatively compact manner.
struct TypeDesc {
  uint8_t size;
  PrimaryType primary_type;
  LIBC_INLINE constexpr bool operator==(const TypeDesc &other) const {
    return (size == other.size) && (primary_type == other.primary_type);
  }
};

template <typename T> LIBC_INLINE constexpr TypeDesc type_desc_from_type() {
  if constexpr (cpp::is_same_v<T, void>) {
    return TypeDesc{0, PrimaryType::Unknown};
  } else {
    constexpr bool IS_POINTER = cpp::is_pointer_v<T>;
    constexpr bool IS_FLOAT = cpp::is_floating_point_v<T>;
#ifdef LIBC_INTERNAL_PRINTF_HAS_FIXED_POINT
    constexpr bool IS_FIXED_POINT = cpp::is_fixed_point_v<T>;
#else
    constexpr bool IS_FIXED_POINT = false;
#endif // LIBC_INTERNAL_PRINTF_HAS_FIXED_POINT

    return TypeDesc{sizeof(T), IS_POINTER       ? PrimaryType::Pointer
                               : IS_FLOAT       ? PrimaryType::Float
                               : IS_FIXED_POINT ? PrimaryType::FixedPoint
                                                : PrimaryType::Integer};
  }
}

// This is the value to be returned by conversions when no error has occurred.
constexpr int WRITE_OK = 0;
// These are the error return values used by the printf engine when an
// error has occurred. They are all large negative, distinct values starting
// from -1000 to not overlap with system errors.
constexpr int FILE_WRITE_ERROR = -1001;
constexpr int FILE_STATUS_ERROR = -1002;
constexpr int NULLPTR_WRITE_ERROR = -1003;
constexpr int INT_CONVERSION_ERROR = -1004;
constexpr int FIXED_POINT_CONVERSION_ERROR = -1005;
constexpr int ALLOCATION_ERROR = -1006;
constexpr int OVERFLOW_ERROR = -1007;
constexpr int ILLEGAL_WIDE_CHAR = -1008;
constexpr int MB_CONVERSION_ERROR = -1009;

} // namespace printf_core
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_PRINTF_CORE_CORE_STRUCTS_H
