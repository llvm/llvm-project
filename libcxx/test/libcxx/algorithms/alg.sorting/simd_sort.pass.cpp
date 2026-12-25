//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

// <algorithm>

// Test 32-bit SIMD base-case sorting networks in std::sort across lengths
// 0..80 (including misaligned offsets), ascending and descending comparators,
// IEEE-754 signed-zero preservation, and trait exclusions.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include "test_macros.h"

template <class T>
void check_signed_zero_counts(const std::vector<T>&, const T*, std::size_t) {}

template <>
void check_signed_zero_counts<float>(const std::vector<float>& orig, const float* out, std::size_t n) {
  std::size_t orig_nz = 0, out_nz = 0, orig_pz = 0, out_pz = 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t a = 0, b = 0;
    std::memcpy(&a, &orig[i], sizeof(a));
    std::memcpy(&b, &out[i], sizeof(b));
    if (a == 0x80000000u)
      ++orig_nz;
    if (a == 0x00000000u)
      ++orig_pz;
    if (b == 0x80000000u)
      ++out_nz;
    if (b == 0x00000000u)
      ++out_pz;
  }
  assert(orig_nz == out_nz);
  assert(orig_pz == out_pz);
}

template <class T>
T make_edge_value(std::mt19937_64& rng, std::true_type) {
  switch (rng() % 14) {
  case 0:
    return T(-0.0);
  case 1:
    return T(+0.0);
#if !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
  case 2:
    return std::numeric_limits<T>::infinity();
  case 3:
    return -std::numeric_limits<T>::infinity();
#endif
#if !defined(__arm__)
  // 32-bit ARM NEON flushes subnormals to zero in libc++'s auto-vectorized
  // __bitset_partition, disagreeing with scalar VFP in std::stable_sort.
  case 4:
    return std::numeric_limits<T>::denorm_min();
  case 5:
    return -std::numeric_limits<T>::denorm_min();
#endif
  case 6:
    return std::numeric_limits<T>::min();
  case 7:
    return -std::numeric_limits<T>::min();
  case 8:
    return std::numeric_limits<T>::max();
  case 9:
    return std::numeric_limits<T>::lowest();
  default:
    return static_cast<T>(static_cast<std::int32_t>(rng())) * T(0.125);
  }
}

template <class T>
T make_edge_value(std::mt19937_64& rng, std::false_type) {
  switch (rng() % 8) {
  case 0:
    return std::numeric_limits<T>::min();
  case 1:
    return std::numeric_limits<T>::max();
  case 2:
    return T(0);
  default:
    return static_cast<T>(rng());
  }
}

template <class T, class SortFn>
void check_sort(const std::vector<T>& orig, const std::vector<T>& expected, SortFn sort_fn) {
  const std::size_t n = orig.size();
  // Check alignments +0..+3 with sentinel values flanking [first, last).
  for (std::size_t off = 0; off < 4; ++off) {
    std::vector<T> buf(n + off + 4, T(77));
    std::copy(orig.begin(), orig.end(), buf.begin() + off);
    sort_fn(buf.data() + off, buf.data() + off + n);
    for (std::size_t i = 0; i < off; ++i)
      assert(buf[i] == T(77));
    for (std::size_t i = 0; i < n; ++i)
      assert(buf[off + i] == expected[i]);
    for (std::size_t i = off + n; i < buf.size(); ++i)
      assert(buf[i] == T(77));
    check_signed_zero_counts(orig, buf.data() + off, n);
  }
}

template <class T>
void test_type(std::mt19937_64& rng) {
  for (std::size_t n = 0; n <= 80; ++n) {
    std::vector<T> orig(n);
    for (std::size_t i = 0; i < n; ++i)
      orig[i] = make_edge_value<T>(rng, std::is_floating_point<T>());

    std::vector<T> ref_asc = orig;
    std::stable_sort(ref_asc.begin(), ref_asc.end(), std::less<T>());
    check_sort(orig, ref_asc, [](T* first, T* last) { std::sort(first, last); });
    check_sort(orig, ref_asc, [](T* first, T* last) { std::sort(first, last, std::less<T>()); });

    std::vector<T> ref_desc = orig;
    std::stable_sort(ref_desc.begin(), ref_desc.end(), std::greater<T>());
    check_sort(orig, ref_desc, [](T* first, T* last) { std::sort(first, last, std::greater<T>()); });
  }
}

int main(int, char**) {
  std::mt19937_64 rng(0x51D5047ULL);

  test_type<std::int32_t>(rng);
  test_type<std::uint32_t>(rng);
  test_type<float>(rng);
  test_type<long>(rng);
  test_type<unsigned long>(rng);
#ifndef TEST_HAS_NO_WIDE_CHARACTERS
  test_type<wchar_t>(rng);
#endif
  test_type<char32_t>(rng);

#if defined(_LIBCPP_VECTORIZE_ALGORITHMS) && _LIBCPP_VECTORIZE_ALGORITHMS
  static_assert(std::__simd_sort_max_len<std::less<int>, volatile int*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<int>, const int*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<bool>, bool*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<char>, char*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<std::int16_t>, std::int16_t*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<std::int64_t>, std::int64_t*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<double>, double*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<long double>, long double*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<int>, std::deque<int>::iterator> == 0, "");
#endif

  return 0;
}
