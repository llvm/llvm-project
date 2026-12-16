// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify %s
// RUN: not %clang_cc1 -std=c++23 -fsyntax-only -DGH252773 %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GH252773

// A closure type can have at most 32767 captures. Diagnose the capture that
// goes past the limit, instead of building a lambda whose capture count has
// wrapped around (GH252773).

#ifdef GH252773
// The reproducer from the issue: the pack doubles on each recursive call.
auto L = [](this auto self, auto... args) {
  [self]<typename... Ts>(Ts... ts) {
    [&]<typename... Us>(Us... us) { self(ts..., us...); }(ts...)
  }(args...);
}(0);
// GH252773: :[[@LINE-3]]:65: error: expected ';' after expression
// GH252773: :[[@LINE-4]]:42: error: lambda expression cannot capture more than 32767 entities
// GH252773: :[[@LINE-5]]:5: note: lambda expression begins here
#else

template <class T, T... Is> struct Seq {};
template <class... Ts> void use(const Ts &...);

template <int... Is> void implicit(Seq<int, Is...>) {
  [](auto... xs) { // #implicit-outer
    (void)[&] { // #implicit-lambda
      use(xs...); // #implicit-use
    };
  }(Is...);
}
template void implicit(__make_integer_seq<Seq, int, 32767>);
template void implicit(__make_integer_seq<Seq, int, 32768>); // #implicit-inst
// expected-error@#implicit-use {{lambda expression cannot capture more than 32767 entities}}
// expected-note@#implicit-lambda {{lambda expression begins here}}
// expected-note@#implicit-lambda {{while substituting into a lambda expression here}}
// expected-note@#implicit-outer {{in instantiation of}}
// expected-note@#implicit-inst {{in instantiation of}}

template <int... Is> void explicit_pack(Seq<int, Is...>) {
  [](auto... xs) { // #explicit-outer
    (void)[xs...] {}; // #explicit-lambda
  }(Is...);
}
template void explicit_pack(__make_integer_seq<Seq, int, 32768>); // #explicit-inst
// expected-error@#explicit-lambda {{lambda expression cannot capture more than 32767 entities}}
// expected-note@#explicit-lambda {{lambda expression begins here}}
// expected-note@#explicit-outer {{in instantiation of}}
// expected-note@#explicit-inst {{in instantiation of}}

template <int... Is> void init_capture_pack(Seq<int, Is...>) {
  [](auto... xs) { // #init-outer
    (void)[... ys = xs] {}; // #init-lambda
  }(Is...);
}
template void init_capture_pack(__make_integer_seq<Seq, int, 32768>); // #init-inst
// expected-error@#init-lambda {{lambda expression cannot capture more than 32767 entities}}
// expected-note@#init-lambda {{lambda expression begins here}}
// expected-note@#init-outer {{in instantiation of}}
// expected-note@#init-inst {{in instantiation of}}

#endif
