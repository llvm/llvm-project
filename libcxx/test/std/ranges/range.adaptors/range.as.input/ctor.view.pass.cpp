//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <ranges>

//  template<input_range V>
//    requires view<V>
//  class as_input_view : public view_interface<as_input_view<V>>

//    constexpr explicit as_input_view(V base);

#include <cassert>
#include <concepts>
#include <ranges>
#include <utility>

#include "MoveOnly.h"

struct View : std::ranges::view_base {
  int i_;

  int* begin() const;
  int* end() const;
};

struct MoveOnlyView : View {
  MoveOnly m_;
};

struct CountingView : std::ranges::view_base {
  int copies_ = 0;

  constexpr CountingView() = default;
  constexpr CountingView(const CountingView& other) : copies_(other.copies_ + 1) {}
  constexpr CountingView(CountingView&& other) : copies_(other.copies_) {}
  CountingView& operator=(const CountingView&) = default;
  CountingView& operator=(CountingView&&)      = default;

  int* begin() const;
  int* end() const;
};

using AsInputView         = std::ranges::as_input_view<View>;
using MoveOnlyAsInputView = std::ranges::as_input_view<MoveOnlyView>;

// explicit
static_assert(std::constructible_from<AsInputView, View>);
static_assert(!std::convertible_to<View, AsInputView>);

static_assert(std::constructible_from<MoveOnlyAsInputView, MoveOnlyView>);
static_assert(!std::convertible_to<MoveOnlyView, MoveOnlyAsInputView>);

// The view is taken by value
static_assert(std::constructible_from<AsInputView, const View&>);
static_assert(!std::constructible_from<MoveOnlyAsInputView, const MoveOnlyView&>);

constexpr bool test() {
  { // lvalue
    View base{{}, 94};
    AsInputView view(base);
    assert(view.base().i_ == 94);
  }

  { // const lvalue
    const View base{{}, 94};
    AsInputView view(base);
    assert(view.base().i_ == 94);
  }

  { // rvalue
    AsInputView view(View{{}, 94});
    assert(view.base().i_ == 94);
  }

  { // move only: the argument is moved into the view
    MoveOnlyView base{{}, 94};
    MoveOnlyAsInputView view(std::move(base));
    assert(std::move(view).base().m_.get() == 94);
  }

  { // an lvalue is copied once, into the parameter
    CountingView base;
    std::ranges::as_input_view<CountingView> view(base);
    assert(std::move(view).base().copies_ == 1);
  }

  { // an rvalue is never copied
    std::ranges::as_input_view<CountingView> view(CountingView{});
    assert(std::move(view).base().copies_ == 0);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
