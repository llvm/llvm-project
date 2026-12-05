//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20

// template<input_or_output_iterator I, sentinel_for<I> S>
//   constexpr void ranges::advance(I& i, S bound);
// template<input_or_output_iterator I>
//   constexpr void ranges::advance(I& i, iter_difference_t<I> n);

// LWG4510: calling ranges::advance with an integer second argument must not be
// ambiguous when the difference type also satisfies the sentinel requirements.
// https://cplusplus.github.io/LWG/issue4510
// https://github.com/llvm/llvm-project/issues/175091

#include <cassert>
#include <concepts>
#include <iterator>

// OmniConv is constructible from anything and has a hidden-friend operator==.
struct OmniConv {
  constexpr OmniConv(const auto&) {}
  friend constexpr bool operator==(OmniConv, OmniConv) { return true; }
};

// Reproducer from LWG4510. FwdIter<OmniConv> has OmniConv as an associated
// class, so comparing FwdIter<OmniConv> with int finds OmniConv's operator==
// via ADL. Before LWG4510, int therefore modeled sentinel_for<FwdIter<OmniConv>>
// and the sentinel and the difference_type overloads were ambiguous.
template <class T>
struct FwdIter {
  using value_type      = T;
  using difference_type = int;

  T* ptr_ = nullptr;

  constexpr T& operator*() const { return *ptr_; }
  constexpr FwdIter& operator++() {
    ++ptr_;
    return *this;
  }
  constexpr FwdIter operator++(int) {
    FwdIter tmp = *this;
    ++ptr_;
    return tmp;
  }

  friend constexpr bool operator==(const FwdIter& x, const FwdIter& y) { return x.ptr_ == y.ptr_; }
};

static_assert(std::forward_iterator<FwdIter<OmniConv>>);

constexpr bool test() {
  {
    int buffer[10] = {};
    int* it        = buffer;
    std::ranges::advance(it, 3);
    assert(it == buffer + 3);
  }

  {
    OmniConv o[2] = {0, 0};
    FwdIter<OmniConv> it{o};
    std::ranges::advance(it, 0);
    assert(it == FwdIter<OmniConv>{o});
    std::ranges::advance(it, 1);
    assert(it == FwdIter<OmniConv>{o + 1});
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
