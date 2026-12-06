//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: no-localization

// <random>

// template <class UIntType, size_t w, size_t n, size_t m, size_t r,
//           UIntType a, size_t u, UIntType d, size_t s,
//           UIntType b, size_t t, UIntType c, size_t l, UIntType f>
// class mersenne_twister_engine;

// template <class charT, class traits,
//           class UIntType, size_t w, size_t n, size_t m, size_t r,
//           UIntType a, size_t u, UIntType d, size_t s,
//           UIntType b, size_t t, UIntType c, size_t l, UIntType f>
// basic_ostream<charT, traits>&
// operator<<(basic_ostream<charT, traits>& os,
//            const mersenne_twister_engine<UIntType, w, n, m, r, a, u, d, s, b, t, c, l, f>& x);
//
// template <class charT, class traits,
//           class UIntType, size_t w, size_t n, size_t m, size_t r,
//           UIntType a, size_t u, UIntType d, size_t s,
//           UIntType b, size_t t, UIntType c, size_t l, UIntType f>
// basic_ostream<charT, traits>&
// operator>>(basic_istream<charT, traits>& is,
//            mersenne_twister_engine<UIntType, w, n, m, r, a, u, d, s, b, t, c, l, f>& x);

#include <random>
#include <sstream>
#include <cassert>

#include "test_macros.h"

template <class E>
void test_round_trip(std::size_t draws) {
  E e1;
  e1.discard(draws);
  std::ostringstream os;
  os << e1;
  std::istringstream is(os.str());
  E e2;
  is >> e2;
  assert(!is.fail());
  assert(e1 == e2);
  for (std::size_t i = 0; i != 2 * E::state_size; ++i)
    assert(e1() == e2());
  assert(e1 == e2);
}

template <class E>
void test() {
  test_round_trip<E>(0);
  test_round_trip<E>(100);
  test_round_trip<E>(E::state_size - 1);
  test_round_trip<E>(E::state_size);
  test_round_trip<E>(E::state_size + 1);
}

int main(int, char**) {
  test<std::mt19937>();
  test<std::mt19937_64>();

  return 0;
}
