//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// UNSUPPORTED: no-exceptions

#include <cassert>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "test_macros.h"

static_assert(__cpp_lib_copyable_function >= 202306L);

template <class Sig>
using CF = std::copyable_function<Sig>;

struct MutableCallable {
  int value;
  int operator()(int x) {
    value += x;
    return value;
  }
};

struct AlwaysCallable {
  int operator()(int x) const noexcept { return x + 1; }
};

struct BothCallable {
  int operator()() { return 1; }
  int operator()() const { return 2; }
};

struct RefCallable {
  int operator()() & { return 3; }
  int operator()() && { return 4; }
};

struct NoexceptCallable {
  int operator()(int x) noexcept { return x * 2; }
};

struct ThrowingCallable {
  int operator()(int x) { return x * 2; }
};

struct AddValue {
  int value;
  AddValue(int a, int b) : value(a + b) {}
  int operator()() const { return value; }
};

struct ListCallable {
  int value;
  ListCallable(std::initializer_list<int> list) : value(0) {
    for (int x : list)
      value += x;
  }
  int operator()() const { return value; }
};

struct BigCallable {
  int data[16];
  int operator()() const { return data[0]; }
};

struct Tracked {
  static int alive;
  int value;

  explicit Tracked(int v) : value(v) { ++alive; }
  Tracked(const Tracked& other) : value(other.value) { ++alive; }
  Tracked(Tracked&& other) noexcept : value(other.value) {
    other.value = -1;
    ++alive;
  }
  Tracked& operator=(const Tracked&) = default;
  Tracked& operator=(Tracked&&) = default;
  ~Tracked() { --alive; }

  int operator()() const { return value; }
};

int Tracked::alive = 0;

struct ThrowOnCopy {
  static bool should_throw;
  int value;

  explicit ThrowOnCopy(int v) : value(v) {}
  ThrowOnCopy(const ThrowOnCopy& other) : value(other.value) {
    if (should_throw)
      throw std::runtime_error("copy failed");
  }
  ThrowOnCopy& operator=(const ThrowOnCopy&) = default;

  int operator()() const { return value; }
};

bool ThrowOnCopy::should_throw = false;

int plain_function(int x) { return x + 10; }
int noexcept_function(int x) noexcept { return x + 20; }

struct MemberObject {
  int value;
};

struct ReferenceTarget {
  int value = 0;
  int operator()() const { return value; }
};

struct alignas(64) OverAlignedCallable {
  int value;
  int operator()() const { return value; }
};

static_assert(std::is_copy_constructible_v<CF<void()>>);
static_assert(std::is_move_constructible_v<CF<void()>>);
static_assert(std::is_nothrow_move_constructible_v<CF<void()>>);
static_assert(std::is_default_constructible_v<CF<void()>>);
static_assert(!std::is_nothrow_move_assignable_v<CF<void()>>);
static_assert(!std::is_nothrow_move_assignable_v<CF<void() const>>);
static_assert(!std::is_nothrow_move_assignable_v<CF<void() &>>);
static_assert(!std::is_nothrow_move_assignable_v<CF<void() const &>>);
static_assert(!std::is_nothrow_move_assignable_v<CF<void() &&>>);
static_assert(!std::is_nothrow_move_assignable_v<CF<void() const &&>>);
static_assert(std::is_constructible_v<CF<void()>, std::nullptr_t>);
static_assert(!std::is_constructible_v<CF<void() const>, MutableCallable>);
static_assert(std::is_constructible_v<CF<int(int)>, MutableCallable>);
static_assert(std::is_invocable_v<CF<int()>&>);
static_assert(std::is_invocable_v<CF<int()>&&>);
static_assert(!std::is_invocable_v<CF<int()> const&>);
static_assert(std::is_invocable_v<CF<int() const>&>);
static_assert(std::is_invocable_v<CF<int() const> const&>);
static_assert(std::is_invocable_v<CF<int() &&>&&>);
static_assert(!std::is_invocable_v<CF<int() &&>&>);

int main() {
  {
    CF<void()> f;
    assert(!f);
    assert(f == nullptr);
    assert(nullptr == f);

    CF<void()> g(nullptr);
    assert(!g);

    int (*null_fp)() = nullptr;
    CF<void()> h = null_fp;
    assert(!h);

    int MemberObject::*null_mp = nullptr;
    CF<int(MemberObject*)> p = null_mp;
    assert(!p);
  }

  {
    CF<int(int)> f = MutableCallable{10};
    assert(f(5) == 15);
    assert(f(2) == 17);

    CF<int(int)> g = f;
    assert(g(0) == 17);
    assert(f(1) == 18);
    assert(g(0) == 17);

    CF<int(int)> h = std::move(g);
    assert(h(0) == 17);
    assert(!g);

    f = nullptr;
    assert(!f);

    f = MutableCallable{100};
    assert(f(1) == 101);
  }

  {
    CF<int() const> f = BothCallable{};
    const CF<int() const>& cf = f;
    assert(cf() == 2);
    assert(f() == 2);
  }

  {
    CF<int()> f = RefCallable{};
    assert(f() == 3);

    CF<int() &> g = RefCallable{};
    assert(g() == 3);

    CF<int() &&> h = RefCallable{};
    assert(std::move(h)() == 4);
  }

  {
    CF<int(int) noexcept> f = NoexceptCallable{};
    static_assert(noexcept(f(1)));
    assert(f(3) == 6);

    CF<int(int)> g = ThrowingCallable{};
    static_assert(!noexcept(g(1)));
    assert(g(3) == 6);

    CF<int(int) noexcept> h = noexcept_function;
    assert(h(1) == 21);

    CF<int(int)> i = noexcept_function;
    assert(i(1) == 21);
  }

  {
    CF<int(int)> a = AlwaysCallable{};
    CF<int(int) const> b = AlwaysCallable{};
    CF<int(int) noexcept> c = AlwaysCallable{};
    CF<int(int) const noexcept> d = AlwaysCallable{};

    const CF<int(int) const>& rb = b;
    const CF<int(int) const noexcept>& rd = d;
    assert(a(1) == 2);
    assert(rb(1) == 2);
    static_assert(noexcept(c(1)));
    static_assert(noexcept(rd(1)));
    assert(c(1) == 2);
    assert(rd(1) == 2);

    CF<int(int) &> e = AlwaysCallable{};
    CF<int(int) const &> f = AlwaysCallable{};
    CF<int(int) & noexcept> g = AlwaysCallable{};
    CF<int(int) const & noexcept> h = AlwaysCallable{};

    const CF<int(int) const &>& rf = f;
    const CF<int(int) const & noexcept>& rh = h;
    assert(e(1) == 2);
    assert(rf(1) == 2);
    static_assert(noexcept(g(1)));
    static_assert(noexcept(rh(1)));
    assert(g(1) == 2);
    assert(rh(1) == 2);

    CF<int(int) &&> i = AlwaysCallable{};
    CF<int(int) const &&> j = AlwaysCallable{};
    CF<int(int) && noexcept> k = AlwaysCallable{};
    CF<int(int) const && noexcept> l = AlwaysCallable{};

    const CF<int(int) const &&>& rj = j;
    const CF<int(int) const && noexcept>& rl = l;
    assert(std::move(i)(1) == 2);
    assert(std::move(rj)(1) == 2);
    static_assert(noexcept(std::move(k)(1)));
    static_assert(noexcept(std::move(rl)(1)));
    assert(std::move(k)(1) == 2);
    assert(std::move(rl)(1) == 2);
  }

  {
    int called = 0;
    CF<void() const> f = [&called]() { ++called; };
    f();
    assert(called == 1);

    CF<int()> g = OverAlignedCallable{17};
    assert(g() == 17);
  }

  {
    CF<int(int)> f = plain_function;
    int (*p)(int) = plain_function;
    CF<int(int)> g = p;
    assert(f(1) == 11);
    assert(g(2) == 12);

    CF<long(int)> h = plain_function;
    assert(h(3) == 13L);
  }

  {
    int MemberObject::*p = &MemberObject::value;
    CF<int(MemberObject&)> f = p;
    MemberObject obj{42};
    assert(f(obj) == 42);
  }

  {
    CF<int()> f(std::in_place_type<AddValue>, 20, 22);
    assert(f() == 42);

    CF<int()> g(std::in_place_type<ListCallable>,
                std::initializer_list<int>{1, 2, 3, 4});
    assert(g() == 10);
  }

  {
    CF<int()> a = BigCallable{};
    CF<int()> b = a;
    a = BigCallable{};
    assert(a() == 0);
    assert(b() == 0);
  }

  {
    assert(Tracked::alive == 0);
    {
      CF<int()> f = Tracked{1};
      {
        CF<int()> g = f;
        assert(g() == 1);
        CF<int()> h = std::move(g);
        assert(h() == 1);
      }
      assert(Tracked::alive == 1);
    }
    assert(Tracked::alive == 0);
  }

  {
    CF<int()> a = ThrowOnCopy{1};
    CF<int()> b = ThrowOnCopy{2};
    ThrowOnCopy::should_throw = true;
    try {
      a = b;
      assert(false);
    } catch (const std::runtime_error&) {
    }
    ThrowOnCopy::should_throw = false;
    assert(a() == 1);
    assert(b() == 2);
  }

  {
    CF<int()> a = AddValue{1, 2};
    CF<int()> empty;
    a.swap(empty);
    assert(!a);
    assert(empty() == 3);

    empty.swap(a);
    assert(!empty);
    assert(a() == 3);

    CF<int()> b = AddValue{4, 5};
    swap(a, b);
    assert(a() == 9);
    assert(b() == 3);
  }

  {
    CF<int()> a = AddValue{1, 1};
    CF<int()> b = AddValue{2, 2};
    a = b;
    assert(a() == 4);
    assert(b() == 4);

    CF<int()> c = AddValue{3, 3};
    a = std::move(c);
    assert(a() == 6);
  }

  {
    ReferenceTarget target{5};
    CF<int()> f = std::ref(target);
    target.value = 7;
    assert(f() == 7);
  }

  return 0;
}
