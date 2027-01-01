// RUN: %clang_cc1 -std=c++20 -verify %s

template <class T> constexpr bool v = true;

template <template <> typename... Args> // expected-error {{template template parameter must have its own template parameters}}
concept C = (v<Args<>> && ...);

template <template <> typename... Args> // expected-error {{template template parameter must have its own template parameters}}
void foo() requires C<Args...> { foo(); } // expected-error {{no matching function for call to 'foo'}}
