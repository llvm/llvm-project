// RUN: %clang_cc1 -std=c++20 -triple i686-pc-windows-msvc -verify -Wno-coroutines-unsupported-target %s

#include "Inputs/std-coroutine.h"

struct Immovable {
  int val;
  Immovable(int v);
  Immovable(const Immovable &) = delete;
  Immovable(Immovable &&) = delete; // expected-note 3 {{'Immovable' has been explicitly marked deleted here}}
  ~Immovable();
};

struct MoveOnly {
  int val;
  MoveOnly(int v);
  MoveOnly(const MoveOnly &) = delete; // expected-note {{'MoveOnly' has been explicitly marked deleted here}}
  MoveOnly(MoveOnly &&) noexcept;
  ~MoveOnly();
};

struct CopyOnly {
  int val;
  CopyOnly(int v);
  CopyOnly(const CopyOnly &);
  ~CopyOnly();
};

struct IntAwaiter {
  bool await_ready() noexcept { return false; }
  void await_suspend(std::coroutine_handle<>) noexcept {}
  int await_resume() noexcept;
};

template <typename T>
struct ValAwaiter {
  bool await_ready() noexcept { return false; }
  void await_suspend(std::coroutine_handle<>) noexcept {}
  T await_resume() noexcept;
};

struct task {
  struct promise_type {
    task get_return_object() { return {}; }
    std::suspend_never initial_suspend() { return {}; }
    std::suspend_never final_suspend() noexcept { return {}; }
    void return_void() {}
    void unhandled_exception() {}
  };
};

void consume(Immovable x); // expected-note 3 {{passing argument to parameter 'x' here}}
template <typename F>
void consume_lambda(Immovable x, F f);
void consume_move_only(MoveOnly x, MoveOnly y);
void consume_copy_only(CopyOnly x, CopyOnly y);

task my_coroutine() {
  consume(Immovable(42)); // OK, no suspend, no deferred move
  // A co_await inside a lambda body does not suspend the enclosing call.
  consume_lambda(Immovable(42), []() -> task { co_await IntAwaiter{}; });
  consume(co_await ValAwaiter<Immovable>{}); // expected-error {{call to deleted constructor of 'Immovable'}}
  consume(Immovable(co_await IntAwaiter{})); // expected-error {{call to deleted constructor of 'Immovable'}}

  MoveOnly m(1);
  consume_move_only(co_await ValAwaiter<MoveOnly>{}, MoveOnly(2)); // OK
  consume_move_only(co_await ValAwaiter<MoveOnly>{}, m); // expected-error {{call to deleted constructor of 'MoveOnly'}}

  CopyOnly c(1);
  consume_copy_only(co_await ValAwaiter<CopyOnly>{}, CopyOnly(2)); // OK (uses copy ctor)
  consume_copy_only(co_await ValAwaiter<CopyOnly>{}, c); // OK (copy into temp, copy into param)
}

template <typename T>
task templ_coroutine() {
  consume(co_await ValAwaiter<T>{}); // expected-error {{call to deleted constructor of 'Immovable'}}
}

void instantiate() {
  templ_coroutine<Immovable>(); // expected-note {{in instantiation of function template specialization}}
}
