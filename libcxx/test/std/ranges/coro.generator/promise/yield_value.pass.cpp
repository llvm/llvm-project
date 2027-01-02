//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <generator>
// yield_value(yielded);
// yield_value(const remove_reference_t<yielded>&);
// yield_value(ranges::elements_of<R, Alloc>);

#include <generator>

#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <ranges>
#include <utility>

#include "MoveOnly.h"
#include "test_macros.h"

struct Copyable {
  int value;
  int* copies;
  Copyable(int v, int& count) : value(v), copies(&count) {}
  Copyable(const Copyable& other) : value(other.value), copies(other.copies) { ++*copies; }
  Copyable(Copyable&& other) : value(std::exchange(other.value, -1)), copies(other.copies) {}
};

std::generator<Copyable> copy_and_move(Copyable& value) {
  co_yield value;
  assert(value.value == 42);
  co_yield std::move(value);
  assert(value.value == -1);
}

void test_copy_and_move() {
  int copies = 0;
  Copyable value(42, copies);
  auto g = copy_and_move(value);
  auto i = g.begin();
  assert(copies == 1);
  Copyable first = *i;
  assert(first.value == 42 && value.value == 42 && copies == 1);
  ++i;
  Copyable second = *i;
  assert(second.value == 42 && value.value == -1 && copies == 1);
  ++i;
  assert(i == g.end());
}

std::generator<int&> references(int& value) {
  co_yield value;
  assert(value == 7);
}

struct Immovable {
  Immovable()                 = default;
  Immovable(const Immovable&) = delete;
  Immovable(Immovable&&)      = delete;
};

std::generator<const Immovable&> immovable() { co_yield Immovable{}; }
std::generator<MoveOnly> move_only() { co_yield MoveOnly(42); }

// The stored object is direct-non-list-initialized, including when its copy constructor is explicit.
struct ExplicitCopy {
  ExplicitCopy()                             = default;
  explicit ExplicitCopy(const ExplicitCopy&) = default;
};
std::generator<ExplicitCopy&&> explicit_copy() {
  const ExplicitCopy value;
  co_yield value;
}

struct ListConstructor {
  int value                               = 42;
  ListConstructor()                       = default;
  ListConstructor(const ListConstructor&) = default;
  ListConstructor(std::initializer_list<int>) : value(-1) {}
  operator int() const { return value; }
};
std::generator<ListConstructor> list_constructor() {
  const ListConstructor value;
  co_yield value;
}

// LWG 3899: co_yielding elements of an lvalue generator uses the generator overload.
namespace lwg3899 {

// A generator delegation does not use the allocator in elements_of.
// Instantiating the general range overload with this type would be ill-formed.
struct UnusedAllocator {};

using Child = std::generator<int&&, int, std::allocator<int>>;

Child child(std::shared_ptr<int> lifetime) { co_yield *lifetime; }

std::generator<int> parent(bool lvalue, bool& destroyed) {
  auto lifetime               = std::make_shared<int>(42);
  std::weak_ptr<int> observer = lifetime;
  auto g                      = child(std::move(lifetime));
  using P                     = std::generator<int>::promise_type;
  static_assert(noexcept(std::declval<P&>().yield_value(std::ranges::elements_of(g, UnusedAllocator{}))));
  static_assert(noexcept(std::declval<P&>().yield_value(std::ranges::elements_of(std::move(g), UnusedAllocator{}))));
  if (lvalue)
    co_yield std::ranges::elements_of(g, UnusedAllocator{});
  else
    co_yield std::ranges::elements_of(std::move(g), UnusedAllocator{});
  // Parameters live until the coroutine frame is destroyed, not merely until its body returns.
  assert(observer.expired());
  destroyed = true;
  co_yield 43;
}

void test() {
  for (bool lvalue : {false, true}) {
    bool destroyed = false;
    auto g         = parent(lvalue, destroyed);
    auto i         = g.begin();
    assert(*i == 42 && !destroyed);
    ++i;
    assert(*i == 43 && destroyed);
    ++i;
    assert(i == g.end());
  }
}

} // namespace lwg3899

#ifndef TEST_HAS_NO_EXCEPTIONS
struct ThrowingCopy {
  ThrowingCopy() = default;
  ThrowingCopy(const ThrowingCopy&) { throw 42; }
};
std::generator<ThrowingCopy> throwing_copy() {
  const ThrowingCopy value;
  co_yield value;
}

// LWG 3894: yield_value(elements_of<R, Alloc>) must allow exceptions to propagate.
namespace lwg3894 {

enum class Failure { Begin, End, IteratorMove, SentinelCopy, Dereference, Increment };
struct Error {};

template <Failure failure>
struct Iterator {
  using value_type      = int;
  using difference_type = std::ptrdiff_t;
  int* ptr;
  explicit Iterator(int* p) : ptr(p) {}
  Iterator(Iterator&& other) noexcept(failure != Failure::IteratorMove) : ptr(other.ptr) {
    if constexpr (failure == Failure::IteratorMove)
      throw Error{};
  }
  Iterator& operator=(Iterator&&) = default;
  int& operator*() const noexcept(failure != Failure::Dereference) {
    if constexpr (failure == Failure::Dereference)
      throw Error{};
    return *ptr;
  }
  Iterator& operator++() noexcept(failure != Failure::Increment) {
    if constexpr (failure == Failure::Increment)
      throw Error{};
    ++ptr;
    return *this;
  }
  void operator++(int) { ++*this; }
};

template <Failure failure>
struct Sentinel {
  int* ptr   = nullptr;
  Sentinel() = default;
  explicit Sentinel(int* p) : ptr(p) {}
  Sentinel(const Sentinel& other) noexcept(failure != Failure::SentinelCopy) : ptr(other.ptr) {
    if constexpr (failure == Failure::SentinelCopy)
      throw Error{};
  }
  Sentinel& operator=(const Sentinel&) = default;
  friend bool operator==(const Iterator<failure>& i, const Sentinel& s) noexcept { return i.ptr == s.ptr; }
};

template <Failure failure>
struct Range {
  int value = 42;
  Iterator<failure> begin() {
    if constexpr (failure == Failure::Begin)
      throw Error{};
    return Iterator<failure>(&value);
  }
  Sentinel<failure> end() {
    if constexpr (failure == Failure::End)
      throw Error{};
    return Sentinel<failure>(&value + 1);
  }
};

template <Failure failure>
std::generator<const int&> generate(bool& caught) {
  Range<failure> range;
  try {
    co_yield std::ranges::elements_of(range);
    assert(false);
  } catch (const Error&) {
    caught = true;
  }
  co_yield 99; // The parent can continue after a failure to initialize or iterate the nested range.
}

template <Failure failure>
void test_failure() {
  using R       = Range<failure>;
  using Promise = std::generator<const int&>::promise_type;
  static_assert(std::ranges::input_range<R>);
  static_assert(!noexcept(std::declval<Promise&>().yield_value(std::ranges::elements_of(std::declval<R&>()))));
  bool caught = false;
  auto g      = generate<failure>(caught);
  auto i      = g.begin();
  if constexpr (failure == Failure::Increment) {
    assert(*i == 42 && !caught);
    ++i;
  }
  assert(*i == 99 && caught);
  ++i;
  assert(i == g.end());
}

void test() {
  test_failure<Failure::Begin>();
  test_failure<Failure::End>();
  test_failure<Failure::IteratorMove>();
  test_failure<Failure::SentinelCopy>();
  test_failure<Failure::Dereference>();
  test_failure<Failure::Increment>();
}

} // namespace lwg3894
#endif

int main(int, char**) {
  test_copy_and_move();
  {
    int value = 1;
    auto g    = references(value);
    auto i    = g.begin();
    assert(std::addressof(*i) == &value);
    *i = 7;
    ++i;
    assert(i == g.end());
  }
  {
    auto g                                  = immovable();
    auto i                                  = g.begin();
    [[maybe_unused]] const Immovable& value = *i;
    ++i;
    assert(i == g.end());
  }
  {
    auto g         = move_only();
    auto i         = g.begin();
    MoveOnly value = *i;
    assert(value.get() == 42);
    ++i;
    assert(i == g.end());
  }
  {
    auto g = explicit_copy();
    auto i = g.begin();
    ++i;
    assert(i == g.end());
  }
  {
    auto g = list_constructor();
    auto i = g.begin();
    assert((*i).value == 42);
    ++i;
    assert(i == g.end());
  }
  lwg3899::test();
#ifndef TEST_HAS_NO_EXCEPTIONS
  lwg3894::test();
  try {
    auto g = throwing_copy();
    (void)g.begin();
    assert(false);
  } catch (int value) {
    assert(value == 42);
  }
#endif
  return 0;
}
