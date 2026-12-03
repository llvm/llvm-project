// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify -Woverload-constraint %s

template <class T> concept A = true;
template <class T> concept B = A<T> && true;

namespace function_templates {
template <class T> void f(T); // expected-note {{other declaration is here}}
template <A T> void f(T); // expected-warning {{'f' is constrained but another declaration is not}}
void g() {
  f(0);
  f(0); // Each pair of declarations is diagnosed once.
}
} // namespace function_templates

namespace member_functions {
template <class T> struct S {
  void f(); // expected-note {{other declaration is here}}
  void f() requires A<T>; // expected-warning {{'f' is constrained but another declaration is not}}
};
void g(S<int> s) { s.f(); }
} // namespace member_functions

namespace address_of_function {
template <class T> struct S {
  static void f(); // expected-note {{other declaration is here}}
  static void f() requires A<T>; // expected-warning {{'f' is constrained but another declaration is not}}
};
void (*p)() = &S<int>::f;
} // namespace address_of_function

namespace member_specialization {
template <class T> struct S {
  void f(); // expected-note {{other declaration is here}}
  void f() requires A<T>; // expected-warning {{'f' is constrained but another declaration is not}}
};
template <> void S<int>::f() {}
} // namespace member_specialization

namespace special_member_functions {
template <class T> struct S {
  S &operator=(const S &); // expected-note {{other declaration is here}}
  S &operator=(const S &) requires A<T>; // expected-warning {{'operator=' is constrained but another declaration is not}}
};
int n = sizeof(S<int>); // expected-note {{in instantiation of template class}}
} // namespace special_member_functions

namespace destructors {
template <class T> struct S {
  ~S(); // expected-note {{other declaration is here}}
  ~S() requires A<T>; // expected-warning {{'~S<T>' is constrained but another declaration is not}}
};
int n = sizeof(S<int>); // expected-note {{in instantiation of template class}}
} // namespace destructors

namespace partial_specialization_and_primary {
template <class T> struct S {}; // expected-note {{other declaration is here}}
template <class T> requires A<T> struct S<T> {}; // expected-warning {{'S<T>' is constrained but another declaration is not}}
} // namespace partial_specialization_and_primary

namespace partial_specializations {
template <class T> struct S;
template <class T> struct S<T *> {}; // expected-note {{other declaration is here}}
template <class T> requires A<T> struct S<T *> {}; // expected-warning {{'S<T *>' is constrained but another declaration is not}}
S<int *> s; // expected-note {{in instantiation of template class}}
} // namespace partial_specializations

namespace variable_template_partial_specializations {
template <class T> constexpr int v = 0;
template <class T> constexpr int v<T *> = 1; // expected-note {{other declaration is here}}
template <class T> requires A<T> constexpr int v<T *> = 2; // expected-warning {{'v<T *>' is constrained but another declaration is not}}
static_assert(v<int *> == 2);
} // namespace variable_template_partial_specializations

namespace template_template_argument {
template <template <A> class TT> struct X {}; // expected-warning {{'TT' is constrained but another declaration is not}}
template <class T> struct Y {}; // expected-note {{other declaration is here}}
X<Y> x;
} // namespace template_template_argument

namespace sfinae {
template <class T> void f(T); // expected-note {{other declaration is here}}
template <A T> void f(T); // expected-warning {{'f' is constrained but another declaration is not}}
template <class T> concept C = requires(T t) { // expected-note {{while substituting template arguments into constraint expression here}}
  f(t); // expected-note {{in instantiation of requirement here}}
};
static_assert(C<int>); // expected-note {{while checking the satisfaction of concept}}
} // namespace sfinae

// Diagnosed by -Woverload-subsumption instead.
namespace both_constrained {
template <A T> void f(T);
template <B T> void f(T);
void g() { f(0); }
} // namespace both_constrained
