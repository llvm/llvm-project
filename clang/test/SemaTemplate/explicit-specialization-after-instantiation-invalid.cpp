// RUN: %clang_cc1 -fsyntax-only -verify -std=c++98 %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++11 %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++17 %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 %s

// Used to hit "Cannot get layout of invalid decl!" because the invalid
// specialization became the definition of the instantiated member.
// See GH207953.

template <typename T>
struct X {
  struct Y {
    Y() : v(0) {}
    int v;
    int getValue();
  } y; // expected-note {{implicit instantiation first required here}}
};

template <typename T>
int X<T>::Y::getValue() {
  return ++v;
}

template <> struct X<int>::Y { int getValue() { return 55; } };
// expected-error@-1 {{explicit specialization of 'Y' after instantiation}}

extern template class X<int>::Y;

int main() {
  X<int> x;
  return x.y.getValue();
}

// The invalid specialization is discarded: nothing from its body (bases, data
// members, static members) reaches the instantiated Y, and the layout of the
// enclosing class only depends on the instantiated Y.
namespace DiscardedBody {
template <typename T>
struct X {
  struct Y {
    int v;
  } y; // expected-note {{implicit instantiation first required here}}
};

struct Base { int base; };

template <> struct X<int>::Y : Base { int a; double d; static int s; };
// expected-error@-1 {{explicit specialization of 'Y' after instantiation}}

typedef char SizeOfX[sizeof(X<int>) == sizeof(int) ? 1 : -1];
typedef char SizeOfY[sizeof(X<int>::Y) == sizeof(int) ? 1 : -1];

int f(X<int> &x) {
  (void)x.y.v;
  (void)x.y.a;    // expected-error {{no member named 'a' in 'DiscardedBody::X<int>::Y'}}
  (void)x.y.base; // expected-error {{no member named 'base' in 'DiscardedBody::X<int>::Y'}}
  return X<int>::Y::s; // expected-error {{no member named 's' in 'DiscardedBody::X<int>::Y'}}
}

Base *g(X<int> &x) {
  return &x.y; // expected-error {{cannot initialize return object of type 'Base *' with an rvalue of type 'struct Y *'}}
}
} // namespace DiscardedBody

// The declaration-only form has no definition to start, but is still diagnosed.
namespace DeclarationOnly {
template <typename T>
struct X {
  struct Y {
    int v;
  } y; // expected-note {{implicit instantiation first required here}}
};

template <> struct X<int>::Y;
// expected-error@-1 {{explicit specialization of 'Y' after instantiation}}

typedef char SizeOfX[sizeof(X<int>) == sizeof(int) ? 1 : -1];
typedef char SizeOfY[sizeof(X<int>::Y) == sizeof(int) ? 1 : -1];
} // namespace DeclarationOnly

#if __cplusplus >= 201103L
// Same error path for a member enumeration.
namespace MemberEnum {
template <typename T>
struct X {
  enum E { A0 } e;
};

X<int> x; // expected-note {{implicit instantiation first required here}}

template <> enum X<int>::E { A1 };
// expected-error@-1 {{explicit specialization of 'E' after instantiation}}

static_assert(sizeof(X<int>) == sizeof(X<int>::E), "");
static_assert(X<int>::A0 == 0, "");
int f() { return X<int>::A1; } // expected-error {{no member named 'A1' in 'MemberEnum::X<int>'}}
} // namespace MemberEnum
#endif
