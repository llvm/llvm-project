// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 %s

export module M;

// S is attached to the module and not exported. Another translation unit of
// the same module can still define S<int>::value, so the declaration is shown.
template <typename T> struct S {
  static int value; // expected-note{{forward declaration of template entity is here}}
};

int use() {
  return S<int>::value; // expected-warning{{instantiation of variable 'S<int>::value' required here, but no definition is available}}
                        // expected-note@-1{{add an explicit instantiation declaration ('extern template int S<int>::value;') to suppress this warning if 'S<int>::value' is explicitly instantiated in another translation unit}}
}
