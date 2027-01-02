// RUN: %clang_cc1 -std=c++17 -fsyntax-only -verify -verify-directives %s

// Candidates for a call without an object argument ignore the object
// argument slot. Only that slot may be skipped when ordering the candidates
// for display; the remaining conversions have to be compared on both sides.

namespace free_functions {
void h(int *, float); // #free-float
void h(int *, char);  // #free-char

void test() {
  h(1, 'a');
  // expected-error@-1 {{no matching function for call to 'h'}}
  //   expected-note@#free-char {{candidate function not viable: no known conversion from 'int' to 'int *' for 1st argument}}
  //   expected-note@#free-float {{candidate function not viable: no known conversion from 'int' to 'int *' for 1st argument}}
}
} // namespace free_functions

namespace static_members {
struct S {
  static void g(int *, float); // #static-float
  static void g(int *, char);  // #static-char
};

void test() {
  S::g(1, 'a');
  // expected-error@-1 {{no matching function for call to 'g'}}
  //   expected-note@#static-char {{candidate function not viable: no known conversion from 'int' to 'int *' for 1st argument}}
  //   expected-note@#static-float {{candidate function not viable: no known conversion from 'int' to 'int *' for 1st argument}}
}
} // namespace static_members

namespace static_member_template {
// A static member function template whose deduction succeeds but whose
// non-dependent conversion fails used to read an uninitialized object
// argument conversion while the candidates were sorted.
struct S {
  static void g(int *); // #static-non-template
  template <class U = int>
  static void g(int *); // #static-template
};

void test() {
  S::g(1);
  // expected-error@-1 {{no matching function for call to 'g'}}
  //   expected-note@#static-non-template {{candidate function not viable: no known conversion from 'int' to 'int *' for 1st argument}}
  //   expected-note@#static-template {{candidate function template not viable: no known conversion from 'int' to 'int *' for 1st argument}}
}

template <class T> T &&declval();

template <class, class T, class... A> struct has_g {
  static constexpr bool value = false;
};
template <class T, class... A>
struct has_g<decltype(void(T::g(declval<A>()...))), T, A...> {
  static constexpr bool value = true;
};

static_assert(!has_g<void, S, int>::value, "");
static_assert(has_g<void, S, int *>::value, "");
} // namespace static_member_template
