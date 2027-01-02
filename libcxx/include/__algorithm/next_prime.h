// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_NEXT_PRIME_H
#define _LIBCPP___ALGORITHM_NEXT_PRIME_H

#include <__algorithm/lower_bound.h>
#include <__config>
#include <__cstddef/size_t.h>
#include <cstdint>
#include <stdexcept>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

_LIBCPP_BEGIN_EXPLICIT_ABI_ANNOTATIONS
_LIBCPP_EXPORTED_FROM_ABI size_t __next_prime(size_t __n);
_LIBCPP_END_EXPLICIT_ABI_ANNOTATIONS

inline void __check_for_next_prime_overflow(size_t __n) {
#if __SIZE_WIDTH__ == 32
  if (__n > 0xFFFFFFFB)
    std::__throw_overflow_error("__next_prime overflow");
#else
  if (__n > 0xFFFFFFFFFFFFFFC5ull)
    std::__throw_overflow_error("__next_prime overflow");
#endif
}

// Returns:  If __n == 0, returns 0.  Else returns the lowest prime number that
// is greater than or equal to __n.
//
// The algorithm creates a list of small primes, plus an open-ended list of
// potential primes.  All prime numbers are potential prime numbers.  However
// some potential prime numbers are not prime.  In an ideal world, all potential
// prime numbers would be prime.  Candidate prime numbers are chosen as the next
// highest potential prime.  Then this number is tested for prime by dividing it
// by all potential prime numbers less than the sqrt of the candidate.
//
// This implementation defines potential primes as those numbers not divisible
// by 2, 3, 5, and 7.  Other (common) implementations define potential primes
// as those not divisible by 2.  A few other implementations define potential
// primes as those not divisible by 2 or 3.  By raising the number of small
// primes which the potential prime is not divisible by, the set of potential
// primes more closely approximates the set of prime numbers.  And thus there
// are fewer potential primes to search, and fewer potential primes to divide
// against.

_LIBCPP_CONSTEXPR_SINCE_CXX26 inline size_t __next_prime_impl(size_t __n) {
  // handle all next_prime(i) for i in [1, 210), special case 0
  static _LIBCPP_CONSTEXPR const unsigned __small_primes[] = {
      0,   2,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,
      53,  59,  61,  67,  71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 127,
      131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211};

  // potential primes = 210*k + __indices[i], k >= 1
  //   these numbers are not divisible by 2, 3, 5 or 7
  //   (or any integer 2 <= j <= 10 for that matter).
  static _LIBCPP_CONSTEXPR const unsigned __indices[] = {
      1,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,  59,  61,  67,
      71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 121, 127, 131, 137, 139,
      143, 149, 151, 157, 163, 167, 169, 173, 179, 181, 187, 191, 193, 197, 199, 209};

  // These are the amount we increment by when checking for potential
  // primes in the  loop in __next_prime.
  static _LIBCPP_CONSTEXPR const uint8_t __increments[] = {
      0, 10, 2, 4, 2, 4, 6, 2, 6, 4, 2, 4, 6, 6, 2, 6, 4, 2, 6, 4, 6, 8, 4, 2,
      4, 2,  4, 8, 6, 4, 6, 2, 4, 6, 2, 6, 6, 4, 2, 4, 6, 2, 6, 4, 2, 4, 2, 10,
  };

  const size_t __small_bound        = 210;
  const size_t __small_primes_count = sizeof(__small_primes) / sizeof(__small_primes[0]);
  // If __n is small enough, search in __small_primes
  if (__n <= __small_primes[__small_primes_count - 1])
    return *std::lower_bound(__small_primes, __small_primes + __small_primes_count, __n);
  // Else __n > largest __small_primes
  // Check for overflow
  std::__check_for_next_prime_overflow(__n);
  // Start searching list of potential primes: __small_bound * __k0 + __indices[in]
  const size_t __indices_count = sizeof(__indices) / sizeof(__indices[0]);
  // Select first potential prime >= __n
  //   Known a-priori __n >= __small_bound
  size_t __k0 = __n / __small_bound;
  auto __ind  = static_cast<size_t>(
      std::lower_bound(__indices, __indices + __indices_count, __n - __k0 * __small_bound) - __indices);
  __n = __small_bound * __k0 + __indices[__ind];
  while (true) {
    // Divide __n by all primes or potential primes (i) until:
    //    1.  The division is even, so try next potential prime.
    //    2.  The i > sqrt(__n), in which case __n is prime.
    // It is known a-priori that __n is not divisible by 2, 3, 5 or 7,
    //    so don't test those (j == 5 ->  divide by 11 first).  And the
    //    potential primes start with 211, so don't test against the last
    //    small prime.
    bool __goto_next = false;
    for (size_t __j = 5; __j < __small_primes_count - 1; ++__j) {
      const size_t __p = __small_primes[__j];
      const size_t __q = __n / __p;
      if (__q < __p)
        return __n;
      if (__n == __q * __p) {
        __goto_next = true;
        break;
      }
    }
    // __n wasn't divisible by small primes, try potential primes
    if (!__goto_next) {
      size_t __i = 211;
      while (true) {
        for (auto __inc : __increments) {
          __i += __inc;
          size_t __q = __n / __i;
          if (__q < __i)
            return __n;
          if (__n == __q * __i) {
            __goto_next = true;
            break;
          }
        }
        if (__goto_next) {
          break;
        }

        // This will loop __i to the next "plane" of potential primes
        if (!__goto_next)
          if (__goto_next)
            break;

        // This will loop __i to the next "plane" of potential primes
        __i += 2;
      }
    }

    // __n is not prime.  Increment __n to next potential prime.
    if (++__ind == __indices_count) {
      ++__k0;
      __ind = 0;
    }
    __n = __small_bound * __k0 + __indices[__ind];
  }
}

_LIBCPP_CONSTEXPR_SINCE_CXX26 inline size_t __constexpr_next_prime(size_t __n) {
#if _LIBCPP_STD_VER >= 26
  if consteval {
    return std::__next_prime_impl(__n);
  }
#endif
  return std::__next_prime(__n);
}

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_NEXT_PRIME_H
