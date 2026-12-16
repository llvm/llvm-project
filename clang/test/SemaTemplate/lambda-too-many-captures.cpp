// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify %s

// The number of captures used to silently wrap around once it no longer fit in
// the closure type, hitting a "Wrong number of captures" assertion (GH252773).

template <class T, T... Is> struct Seq {};
template <class... Ts> void use(const Ts &...);

template <int... Is> void f(Seq<int, Is...>) {
  [](auto... xs) { // expected-note {{requested here}}
    (void)[&] { use(xs...); }; // expected-error {{lambda expression with 32768 captures exceeds the maximum supported number of captures}}
  }(Is...);
}

template void f(__make_integer_seq<Seq, int, 32767>);
template void f(__make_integer_seq<Seq, int, 32768>); // expected-note {{requested here}}
