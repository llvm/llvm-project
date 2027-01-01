// RUN: %clang_cc1 -fsyntax-only -verify -std=c++98 %s

// The note that suggests an explicit instantiation declaration is not emitted
// before C++11, where 'extern template' is not available.

template <class T> struct C1 {
  static char s_var_1; // expected-note{{forward declaration of template entity is here}}
};

char func() {
  return C1<int>::s_var_1; // expected-warning{{instantiation of variable 'C1<int>::s_var_1' required here, but no definition is available}}
}
