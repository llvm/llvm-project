//===---------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20
// UNSUPPORTED: clang && c++20

// https://llvm.org/PR129646
// TODO: Test this in C++20 when supported Clang versions have implemetned P2280R4 as a DR in old modes.

// <span>

// template<class R>
//   constexpr explicit(Extent != dynamic_extent) span(R&& r);

// LWG4397: Improve span(R&& r)
// Mandates: If extent is not equal to dynamic_extent and ranges::size(r) is a constant expression, then
// ranges::size(r) == extent is true.

#include <cstddef>
#include <ranges>
#include <span>
#include <type_traits>

template <class T, std::size_t N>
class borrowed_wrapper {
public:
  constexpr explicit borrowed_wrapper(std::span<T, N> sp) noexcept : sp_{sp} {}

  constexpr auto begin() const noexcept { return sp_.begin(); }
  constexpr auto end() const noexcept { return sp_.end(); }
  constexpr std::size_t size() const noexcept { return sp_.size(); }

private:
  std::span<T, N> sp_;
};
template <class T, std::size_t N>
constexpr bool std::ranges::enable_borrowed_range<borrowed_wrapper<T, N>> = true;

static_assert(std::is_constructible_v<std::span<int, 42>, const borrowed_wrapper<int, 42>&>);
static_assert(std::is_constructible_v<std::span<int, 42>, borrowed_wrapper<int, 42>>);

template <class T, std::size_t N>
class nonborrowed_wrapper {
public:
  constexpr explicit nonborrowed_wrapper(std::span<T, N> sp) noexcept : sp_{sp} {}

  constexpr auto begin() const noexcept { return sp_.begin(); }
  constexpr auto end() const noexcept { return sp_.end(); }
  constexpr std::size_t size() const noexcept { return sp_.size(); }

private:
  std::span<T, N> sp_;
};

static_assert(std::is_constructible_v<std::span<int, 42>, const nonborrowed_wrapper<int, 42>&>);
static_assert(!std::is_constructible_v<std::span<int, 42>, nonborrowed_wrapper<int, 42>>);

void test_borrowed(const borrowed_wrapper<int, 42>& r) {
  // expected-error@*:* {{size mismatch in span's constructor (range)}}
  [[maybe_unused]] std::span<int, 17> s{r}; // expected-note {{requested here}}
}

void test_nonborrowed(const nonborrowed_wrapper<int, 17>& r) {
  // expected-error@*:* {{size mismatch in span's constructor (range)}}
  [[maybe_unused]] std::span<int, 42> s{r}; // expected-note {{requested here}}
}
