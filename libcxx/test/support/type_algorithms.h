//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TEST_SUPPORT_TYPE_ALGORITHMS_H
#define TEST_SUPPORT_TYPE_ALGORITHMS_H

#include <type_traits>

#include "test_macros.h"

namespace types {
template <class... Types>
struct type_list {};

// concatenates N type_lists to one
template <class...>
struct concatenate;

template <class... Types>
using concatenate_t = typename concatenate<Types...>::type;

// for_each takes a type_list calls f with each element as the first template argument
template <class... Types, class Functor>
TEST_CONSTEXPR_CXX14 void for_each(type_list<Types...>, Functor f);

// impl
template <>
struct concatenate<> {
  using type = type_list<>;
};

template <class... Types>
struct concatenate<type_list<Types...> > {
  using type = type_list<Types...>;
};

template <class... Types1, class... Types2>
struct concatenate<type_list<Types1...>, type_list<Types2...> > {
  using type = type_list<Types1..., Types2...>;
};

template <class... Types1, class... Types2, class... Rest>
struct concatenate<type_list<Types1...>, type_list<Types2...>, Rest...> {
  using type = concatenate_t<type_list<Types1..., Types2...>, Rest...>;
};

template <class... Types>
TEST_CONSTEXPR_CXX14 void swallow(Types...) {}

template <class... Types, class Functor>
TEST_CONSTEXPR_CXX14 void for_each(type_list<Types...>, Functor f) {
  swallow((f.template operator()<Types>(), 0)...);
}

template <class T>
struct type_identity {
  using type = T;
};

#if TEST_STD_VER >= 17
template <class Func>
struct apply_type_identity {
  Func func_;

  apply_type_identity(Func func) : func_(func) {}

  template <class... Args>
  decltype(auto) operator()() const {
    return func_(type_identity<Args>{}...);
  }
};

template <class T>
apply_type_identity(T) -> apply_type_identity<T>;

#endif
template <template <class...> class T, class... Args>
struct partial_instantiation {
  template <class Other>
  using apply = T<Args..., Other>;
};

// type categories defined in [basic.fundamental] plus extensions (without CV-qualifiers)

using character_types =
    type_list<char
#ifndef TEST_HAS_NO_WIDE_CHARACTERS
              ,
              wchar_t
#endif
#ifndef TEST_HAS_NO_CHAR8_T
              ,
              char8_t
#endif
#if TEST_STD_VER >= 11
              ,
              char16_t,
              char32_t
#endif
              >;

using standard_signed_integer_types = type_list<signed char, short, int, long, long long>;

using extended_signed_integer_types = type_list<
#ifndef TEST_HAS_NO_INT128
    __int128_t
#endif
    >;

using bit_precise_signed_integer_types = type_list<
#if TEST_HAS_BITINT
    // TODO: Add _BitInt(1) once available
    _BitInt(2),
    _BitInt(4),
    _BitInt(8),
    _BitInt(16),
    _BitInt(32),
    _BitInt(64)
#  if __BITINT_MAXWIDTH__ >= 128
        ,
    _BitInt(128)
#  endif
#  if __BITINT_MAXWIDTH__ >= 256
        ,
    _BitInt(256)
#  endif
#endif
    >;

using signed_integer_types =
    concatenate_t<standard_signed_integer_types, extended_signed_integer_types, bit_precise_signed_integer_types>;

using standard_unsigned_integer_types =
    type_list<unsigned char, unsigned short, unsigned int, unsigned long, unsigned long long>;

using extended_unsigned_integer_types = type_list<
#ifndef TEST_HAS_NO_INT128
    __uint128_t
#endif
    >;

using bit_precise_unsigned_integer_types = type_list<
#if TEST_HAS_BITINT
    unsigned _BitInt(1),
    unsigned _BitInt(2),
    unsigned _BitInt(4),
    unsigned _BitInt(8),
    unsigned _BitInt(16),
    unsigned _BitInt(32),
    unsigned _BitInt(64)
#  if __BITINT_MAXWIDTH__ >= 128
        ,
    unsigned _BitInt(128)
#  endif
#  if __BITINT_MAXWIDTH__ >= 256
        ,
    unsigned _BitInt(256)
#  endif
#endif
    >;

using unsigned_integer_types =
    concatenate_t<standard_unsigned_integer_types, extended_unsigned_integer_types, bit_precise_unsigned_integer_types>;

#if TEST_HAS_BITINT
// TODO: Remove and fold into integer_types once possible.
using bit_ints_8_16_32_64 =
    type_list<_BitInt(8),
              unsigned _BitInt(8),
              _BitInt(16),
              unsigned _BitInt(16),
              _BitInt(32),
              unsigned _BitInt(32),
              _BitInt(64),
              unsigned _BitInt(64)>;
#endif

using standard_integer_types = concatenate_t<standard_signed_integer_types, standard_unsigned_integer_types>;

using extended_integer_types = concatenate_t<extended_signed_integer_types, extended_unsigned_integer_types>;

using bit_precise_integer_types = concatenate_t<bit_precise_signed_integer_types, bit_precise_unsigned_integer_types>;

// TODO: Consider renaming integer_types to nonbool_integer_types (or something similar).
// N5054 [basic.fundamental]/11:
// "The character types, bool, the signed and unsigned integer types, and cv-qualified versions
// ([basic.type.qualifier]) thereof, are collectively termed integral types.
// A synonym for integral type is integer type."
using integer_types = concatenate_t<character_types, signed_integer_types, unsigned_integer_types>;

using integral_types = concatenate_t<integer_types, type_list<bool> >;

using standard_floating_point_types = type_list<float, double, long double>;

using floating_point_types = standard_floating_point_types;

using arithmetic_types = concatenate_t<integral_types, floating_point_types>;

// N5054 [charconv.syn]/1:
// "When a function is specified with a type placeholder of integer-type, the implementation
// provides overloads for char and all signed and unsigned integer types in lieu of integer-type."
//
// We need to use a more limited type list because not every _BitInt size is supported yet.
using charconv_signed_integer_types =
    concatenate_t<standard_signed_integer_types,
                  extended_signed_integer_types
#if TEST_HAS_BITINT
                  ,
                  type_list<_BitInt(32), _BitInt(64)>
#  ifndef TEST_HAS_NO_INT128
                  ,
                  type_list<_BitInt(128)>
#  endif
#endif
                  >;

using charconv_unsigned_integer_types =
    concatenate_t<standard_unsigned_integer_types,
                  extended_unsigned_integer_types
#if TEST_HAS_BITINT
                  ,
                  type_list<unsigned _BitInt(32), unsigned _BitInt(64)>
#  ifndef TEST_HAS_NO_INT128
                  ,
                  type_list<unsigned _BitInt(128)>
#  endif
#endif
                  >;

using charconv_integer_types =
    concatenate_t<type_list<char>, charconv_signed_integer_types, charconv_unsigned_integer_types>;

template <class T>
using cv_qualified_versions = type_list<T, const T, volatile T, const volatile T>;

template <class T>
struct type_list_as_pointers;

template <class... Types>
struct type_list_as_pointers<type_list<Types...> > {
  using type = type_list<Types*...>;
};

template <class T>
using as_pointers = typename type_list_as_pointers<T>::type;
} // namespace types

#endif // TEST_SUPPORT_TYPE_ALGORITHMS_H
