//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

//   template <class R>
//   chunk_view(R&&, range_difference_t<R>) -> chunk_view<all_t<R>>;

#include <ranges>

struct __view : std::ranges::view_base {
  int* begin() const;
  int* end() const;
};

struct __range {
  int* begin() const;
  int* end() const;
};

struct __borrowed_range {
  int* begin() const;
  int* end() const;
};

template <>
inline constexpr bool std::ranges::enable_borrowed_range<__borrowed_range> = true;

constexpr bool test() {
  __view v;
  __range r;
  __borrowed_range br;

  // clang-format off
  static_assert(std::same_as<decltype(std::ranges::chunk_view(v, 0)),
                                      std::ranges::chunk_view<std::views::all_t<__view&>>>);
  static_assert(std::same_as<decltype(std::ranges::chunk_view(std::move(v), 0)),
                                      std::ranges::chunk_view<std::views::all_t<__view&&>>>);
  static_assert(std::same_as<decltype(std::ranges::chunk_view(r, 0)),
                                      std::ranges::chunk_view<std::views::all_t<__range&>>>);
  static_assert(std::same_as<decltype(std::ranges::chunk_view(std::move(r), 0)),
                                      std::ranges::chunk_view<std::views::all_t<__range&&>>>);
  static_assert(std::same_as<decltype(std::ranges::chunk_view(br, 0)),
                                      std::ranges::chunk_view<std::views::all_t<__borrowed_range&>>>);
  static_assert(std::same_as<decltype(std::ranges::chunk_view(std::move(br), 0)),
                                      std::ranges::chunk_view<std::views::all_t<__borrowed_range&&>>>);
  // clang-format on

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
