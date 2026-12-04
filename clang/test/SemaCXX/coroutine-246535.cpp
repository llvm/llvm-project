// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify %s

#include "Inputs/std-coroutine.h"

struct S { // expected-note {{candidate constructor (the implicit copy constructor) not viable}} \
           // expected-note {{candidate constructor (the implicit move constructor) not viable}}
  struct promise_type {
    void get_return_object(); // expected-note {{member 'get_return_object' declared here}}
    std::suspend_never initial_suspend();
    std::suspend_never final_suspend() noexcept;
    void unhandled_exception();
  };
};

template <typename... T>
S foo(T... args) { // expected-error {{no viable conversion from returned value of type 'void' to function return type 'S'}}
  co_yield args;   // expected-error {{expression contains unexpanded parameter pack 'args'}}
}

void f() { foo(); } // expected-note {{in instantiation of function template specialization 'foo<>' requested here}}
