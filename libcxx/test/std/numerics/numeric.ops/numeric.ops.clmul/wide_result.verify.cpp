//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++29

// template<class T>
// class wide_result {
// public:
//   constexpr wide_result(T high, T low) noexcept
//     : high-bits(high), low-bits(low) {}
//
//   constexpr T high() const noexcept { return high-bits; }
//   constexpr T low() const noexcept { return low-bits; }
//
//   friend constexpr bool operator==(const wide_result&, const wide_result&) = default;
//   friend constexpr strong_ordering operator<=>(const wide_result& x, const wide_result& y)
//     = default;
// private:
//   T high-bits, low-bits; // exposition only
// };

#include <numeric>

// expected-error-re@*:* {{static assertion failed{{.*}}}}
// expected-note@+1 {{in instantiation of template class 'std::wide_result<int>' requested here}}
std::wide_result<int> invalid_type(0, 0);
