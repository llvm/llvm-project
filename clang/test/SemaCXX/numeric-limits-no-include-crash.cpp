// RUN: %clang_cc1 %s -std=c++20 -fsyntax-only -verify
// Regression test for issue #63497: using std::numeric_limits without
// including <limits> used to crash in getASTRecordLayout. Fixed by #94542.

namespace std {
template <class T> struct numeric_limits; // expected-note 2 {{template is declared here}}
}

using E = std::numeric_limits<int>;

auto fail(E e) -> decltype(throw e, void()) { // expected-error 2 {{implicit instantiation of undefined template 'std::numeric_limits<int>'}}
  throw e;
}

int main() {
  return 0;
}
