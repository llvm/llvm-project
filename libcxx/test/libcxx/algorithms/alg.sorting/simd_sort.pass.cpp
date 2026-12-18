//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03

// <algorithm>

// Test SIMD base-case sorting networks in std::sort across all supported
// 16/32/64-bit arithmetic types, lengths 0..80 (including misaligned offsets),
// both ascending and descending comparators, IEEE-754 signed-zero preservation,
// and trait exclusions.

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
void check_signed_zero_counts(const std::vector<T>& orig, const T* out, std::size_t n) {
  (void)orig;
  (void)out;
  (void)n;
}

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

template <>
void check_signed_zero_counts<double>(const std::vector<double>& orig, const double* out, std::size_t n) {
  std::size_t orig_nz = 0, out_nz = 0, orig_pz = 0, out_pz = 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::uint64_t a = 0, b = 0;
    std::memcpy(&a, &orig[i], sizeof(a));
    std::memcpy(&b, &out[i], sizeof(b));
    if (a == 0x8000000000000000ULL)
      ++orig_nz;
    if (a == 0x0000000000000000ULL)
      ++orig_pz;
    if (b == 0x8000000000000000ULL)
      ++out_nz;
    if (b == 0x0000000000000000ULL)
      ++out_pz;
  }
  assert(orig_nz == out_nz);
  assert(orig_pz == out_pz);
}

template <class T>
T make_edge_value(std::mt19937_64& rng, std::true_type) {
  int r = static_cast<int>(rng() % 12);
  if (r == 0)
    return T(-0.0);
  if (r == 1)
    return T(+0.0);
#if !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
  if (r == 2)
    return std::numeric_limits<T>::infinity();
  if (r == 3)
    return -std::numeric_limits<T>::infinity();
#endif
  if (r == 4)
    return std::numeric_limits<T>::denorm_min();
  if (r == 5)
    return -std::numeric_limits<T>::denorm_min();
  if (r == 6)
    return std::numeric_limits<T>::max();
  if (r == 7)
    return std::numeric_limits<T>::lowest();
  return static_cast<T>(static_cast<std::int32_t>(rng())) * T(0.125);
}

template <class T>
T make_edge_value(std::mt19937_64& rng, std::false_type) {
  int r = static_cast<int>(rng() % 8);
  if (r == 0)
    return std::numeric_limits<T>::min();
  if (r == 1)
    return std::numeric_limits<T>::max();
  if (r == 2)
    return T(0);
  return static_cast<T>(rng());
}

template <class T>
void test_type(std::mt19937_64& rng) {
  for (std::size_t n = 0; n <= 80; ++n) {
    std::vector<T> orig(n);
    for (std::size_t i = 0; i < n; ++i)
      orig[i] = make_edge_value<T>(rng, std::is_floating_point<T>());

    std::vector<T> ref_asc = orig;
    std::stable_sort(ref_asc.begin(), ref_asc.end(), std::less<T>());
    std::vector<T> ref_desc = orig;
    std::stable_sort(ref_desc.begin(), ref_desc.end(), std::greater<T>());

    // Test alignments +0..+3 with sentinel values flanking [first, last).
    for (std::size_t off = 0; off < 4; ++off) {
      std::vector<T> buf(n + off + 4, T(77));
      std::copy(orig.begin(), orig.end(), buf.begin() + off);
      std::sort(buf.data() + off, buf.data() + off + n);
      for (std::size_t i = 0; i < off; ++i)
        assert(buf[i] == T(77));
      for (std::size_t i = 0; i < n; ++i)
        assert(buf[off + i] == ref_asc[i]);
      for (std::size_t i = off + n; i < buf.size(); ++i)
        assert(buf[i] == T(77));
      check_signed_zero_counts(orig, buf.data() + off, n);

      std::copy(orig.begin(), orig.end(), buf.begin() + off);
      std::sort(buf.data() + off, buf.data() + off + n, std::greater<T>());
      for (std::size_t i = 0; i < off; ++i)
        assert(buf[i] == T(77));
      for (std::size_t i = 0; i < n; ++i)
        assert(buf[off + i] == ref_desc[i]);
      for (std::size_t i = off + n; i < buf.size(); ++i)
        assert(buf[i] == T(77));
      check_signed_zero_counts(orig, buf.data() + off, n);
    }
  }
}

int main(int, char**) {
  std::mt19937_64 rng(0x51D5047ULL);

  test_type<std::int16_t>(rng);
  test_type<std::uint16_t>(rng);
  test_type<std::int32_t>(rng);
  test_type<std::uint32_t>(rng);
  test_type<std::int64_t>(rng);
  test_type<std::uint64_t>(rng);
  test_type<float>(rng);
  test_type<double>(rng);
  test_type<long>(rng);
  test_type<unsigned long>(rng);
#ifndef TEST_HAS_NO_WIDE_CHARACTERS
  test_type<wchar_t>(rng);
#endif
  test_type<char16_t>(rng);
  test_type<char32_t>(rng);

#if _LIBCPP_VECTORIZE_ALGORITHMS
  static_assert(std::__simd_sort_max_len<std::less<int>, volatile int*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<int>, const int*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<bool>, bool*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<char>, char*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<long double>, long double*> == 0, "");
  static_assert(std::__simd_sort_max_len<std::less<int>, std::deque<int>::iterator> == 0, "");
#endif

  return 0;
}
