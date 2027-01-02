// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s -fexperimental-new-constant-interpreter

namespace ns1 {
  auto lstatic = []() static { return 3; };
  int (*f2)(void) = lstatic;

}

namespace ns1_1 {

  auto lstatic = []() static consteval  // expected-note {{the address of consteval function 'operator()' is a consteval-only value}}
  { return 3; };

  int (*f2)(void) = lstatic; // expected-error {{non-constexpr variable 'f2' cannot be initialized with a consteval-only value}}
  constexpr int (*f3)(void) = lstatic;
  static_assert(f3() == 3);

}


namespace ns2 {
  auto lstatic = []() static { return 3; };
  constexpr int (*f2)(void) = lstatic;
  static_assert(lstatic() == f2());
}

namespace ns3 {
  void main() {
    static int x = 10;
    auto L = []() static { return x; };
  }
}
