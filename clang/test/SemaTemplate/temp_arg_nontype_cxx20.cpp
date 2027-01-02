// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 %s

using size_t = __SIZE_TYPE__;

namespace std {
  struct type_info;
}

// floating-point arguments
template<float> struct Float {};
using F1 = Float<1.0f>;
using F1 = Float<2.0f / 2>;

struct S { int n[3]; } s; // expected-note 1+{{here}}
union U { int a, b; } u;
int n; // expected-note 1+{{here}}

// pointers to subobjects
template<int *> struct IntPtr {};
using IPn = IntPtr<&n + 1>;
using IPn = IntPtr<&n + 1>;

using IPn2 = IntPtr<&n + 2>; // expected-error {{not a constant expression}} expected-note {{cannot refer to element 2 of non-array object}}

using IP2 = IntPtr<&s.n[2]>;
using IP2 = IntPtr<s.n + 2>;

using IP3 = IntPtr<&s.n[3]>;
using IP3 = IntPtr<s.n + 3>;

using IP5 = IntPtr<&s.n[5]>; // expected-error {{not a constant expression}} expected-note {{cannot refer to element 5 of array of 3 elements}}

template<int &> struct IntRef {};
using IRn = IntRef<*(&n + 1)>; // expected-error {{not a constant expression}} expected-note {{dereferenced pointer past the end of 'n'}}
using IRn = IntRef<*(&n + 1)>; // expected-error {{not a constant expression}} expected-note {{dereferenced pointer past the end of 'n'}}

using IR2 = IntRef<s.n[2]>;
using IR2 = IntRef<*(s.n + 2)>;

using IR3 = IntRef<s.n[3]>; // expected-error {{not a constant expression}} expected-note {{dereferenced pointer past the end of subobject of 's'}}
using IR3 = IntRef<*(s.n + 3)>; // expected-error {{not a constant expression}} expected-note {{dereferenced pointer past the end of subobject of 's'}}

// classes
template<S> struct Struct {};
using S123 = Struct<S{1, 2, 3}>;
using S123 = Struct<S{1, 2, 3}>; // expected-note {{previous}}
using S123 = Struct<S{1, 2, 4}>; // expected-error {{different types}}
template<U> struct Union {};
using U1 = Union<U{1}>;
using U1 = Union<U{.a = 1}>; // expected-note {{previous}}
using U1 = Union<U{.b = 1}>; // expected-error {{different types}}

// miscellaneous scalar types
template<_Complex int> struct ComplexInt {};
using CI = ComplexInt<1 + 3i>;
using CI = ComplexInt<3i + 1>;

template<_Complex float> struct ComplexFloat {};
using CF = ComplexFloat<1.0f + 3.0fi>;
using CF = ComplexFloat<3.0fi + 1.0f>;

namespace ClassNTTP {
  struct A { // expected-note 2{{candidate}}
    int x, y;
  };
  template<A a> constexpr int f() { return a.y; }
  static_assert(f<A{1,2}>() == 2);

  template<A a> int id; // #ClassNTTP1
  constexpr A a = {1, 2};
  static_assert(&id<A{1,2}> == &id<a>);
  static_assert(&id<A{1,3}> != &id<a>);

  int k = id<1>; // expected-error {{no viable conversion from 'int' to 'A'}}
                 // expected-note@#ClassNTTP1 {{passing argument to parameter 'a' here}}

  struct B {
    constexpr B() {}
    constexpr B(int) = delete; // expected-note {{here}}
  };
  template<B> struct Q {}; // expected-note {{passing argument to parameter here}}
  Q<1> q; // expected-error {{conversion function from 'int' to 'B' invokes a deleted function}}

  struct C {
    constexpr C() {}
    C(const C&) = delete; // expected-note {{here}}
  };
  template<C> struct R {}; // expected-note {{passing argument to parameter here}}
  constexpr C c;
  R<c> r; // expected-error {{call to deleted constructor}}
}

namespace ConvertedConstant {
  struct A {
    constexpr A(float) {}
  };
  template <A> struct X {};
  void f(X<1.0f>) {}
  void g(X<2>) {}

  struct {
    int i : 2;
  } b;
  template <const int&> struct Y {}; // expected-note {{template parameter is declared here}}
  void f(Y<b.i>) {} // expected-error {{reference cannot bind to bit-field in converted constant expression}}
}

namespace CopyCounting {
  struct A { int n; constexpr A(int n = 0) : n(n) {} constexpr A(const A &a) : n(a.n+1) {} };
  template<A a> struct X {}; // #CopyCounting-X
  template<A a> constexpr int f(X<a> x) { return a.n; }

  static_assert(f(X<A{}>()) == 0);
  // expected-error@-1 {{non-type template argument is not equivalent to its copy}}
  //   expected-note@#CopyCounting-X {{passing argument to parameter 'a' here}}

  template<A a> struct Y { void f(); }; // #CopyCounting-Y
  template<A a> void g(Y<a> y) { y.Y<a>::f(); }
  void h() { constexpr A a; g<a>(Y<a>{}); }
  // expected-error@-1 {{non-type template argument is not equivalent to its copy}}
  //   expected-note@#CopyCounting-Y {{passing argument to parameter 'a' here}}

  template<A a> struct Z { // #CopyCounting-Z
    constexpr int f() {
      constexpr A v = a; // this is {a.n+1}
      return Z<v>().f() + 1; // this is Z<{a.n+2}>
    }
  };
  template<> struct Z<A{20}> {
  // expected-error@-1 {{non-type template argument is not equivalent to its copy}}
  //   expected-note@#CopyCounting-Z {{passing argument to parameter 'a' here}}
    constexpr int f() {
      return 32;
    }
  };
  static_assert(Z<A{}>().f() == 42);
  // expected-error@-1 {{non-type template argument is not equivalent to its copy}}
  //   expected-note@#CopyCounting-Z {{passing argument to parameter 'a' here}}
}

namespace ConditionallyModify {
struct A {
  int x;
  constexpr A(int x) : x(x) {}
  constexpr A(const A& a) : x(a.x + (a.x > 1)) {}
};
template <A a> // #ConditionallyModify-a
struct X {};
template struct X<1>;
template struct X<2>;
// expected-error@-1 {{non-type template argument is not equivalent to its copy}}
//   expected-note@#ConditionallyModify-a {{passing argument to parameter 'a' here}}
}

namespace CannotCopy {
template <typename T, template <T> typename TEMPLATE>
concept C = (TEMPLATE<{}>{}, true); // #CannotCopy-C

struct S1 {
  S1() = default; // #CannotCopy-S1-default-ctor
  S1(S1&) = default; // #CannotCopy-S1-copy-ctor
};
template <S1> // #CannotCopy-T1-S1
struct T1 {};
static_assert(C<S1, T1>);
// expected-error@#CannotCopy-C {{no matching constructor for initialization of 'S1'}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-4 {{while checking the satisfaction of concept 'C<S1, T1>' requested here}}
//   expected-note@#CannotCopy-S1-copy-ctor {{candidate constructor not viable: 1st argument ('const S1') would lose const qualifier}}
//   expected-note@#CannotCopy-S1-default-ctor {{candidate constructor not viable: requires 0 arguments, but 1 was provided}}
//   expected-note@#CannotCopy-T1-S1 {{passing argument to parameter here}}
// expected-error@-8 {{static assertion failed}}
//   expected-note@-9 {{because 'C<S1, T1>' evaluated to false}}

struct S2 {
  S2() = default; // #CannotCopy-S2-default-ctor
  explicit S2(const S2&) = default; // #CannotCopy-S2-copy-ctor
};
template <S2> // #CannotCopy-T2-S2
struct T2 {};
static_assert(C<S2, T2>);
// expected-error@#CannotCopy-C {{no matching constructor for initialization of 'S2'}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-4 {{while checking the satisfaction of concept 'C<S2, T2>' requested here}}
//   expected-note@#CannotCopy-S2-copy-ctor {{explicit constructor is not a candidate}}
//   expected-note@#CannotCopy-S2-default-ctor {{candidate constructor not viable: requires 0 arguments, but 1 was provided}}
//   expected-note@#CannotCopy-T2-S2 {{passing argument to parameter here}}
// expected-error@-8 {{static assertion failed}}
//   expected-note@-9 {{because 'C<S2, T2>' evaluated to false}}

struct S3 {
  S3() = default;
  S3(const S3&) {} // #CannotCopy-S3-copy-ctor
};
template <S3>
struct T3 {};
static_assert(C<S3, T3>);
// expected-error@#CannotCopy-C {{non-type template argument is not a constant expression}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-4 {{while checking the satisfaction of concept 'C<S3, T3>' requested here}}
//   expected-note@#CannotCopy-C {{non-constexpr constructor 'S3' cannot be used in a constant expression}}
//   expected-note@#CannotCopy-S3-copy-ctor {{declared here}}
// expected-error@-7 {{static assertion failed}}
//   expected-note@-8 {{because 'C<S3, T3>' evaluated to false}}

struct S4 {
  S4() = default;
private:
  S4(const S4&) = default; // #CannotCopy-S4-copy-ctor
};
template <S4>
struct T4 {};
static_assert(C<S4, T4>);
// expected-error@#CannotCopy-C {{calling a private constructor of class 'CannotCopy::S4'}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-4 {{while checking the satisfaction of concept 'C<S4, T4>' requested here}}
//   expected-note@#CannotCopy-S4-copy-ctor {{declared private here}}

struct Base5 {
  Base5() = default;
  Base5(const Base5&) = delete; // #CannotCopy-Base5-copy-ctor
};
struct S5 : Base5 {}; // #CannotCopy-S5
template <S5> // #CannotCopy-T5-S5
struct T5 {};
static_assert(C<S5, T5>);
// expected-error@#CannotCopy-C {{call to implicitly-deleted copy constructor of 'S5'}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-4 {{while checking the satisfaction of concept 'C<S5, T5>' requested here}}
//   expected-note@#CannotCopy-S5 {{copy constructor of 'S5' is implicitly deleted because base class 'Base5' has a deleted copy constructor}}
//   expected-note@#CannotCopy-Base5-copy-ctor {{'Base5' has been explicitly marked deleted here}}
//   expected-note@#CannotCopy-T5-S5 {{passing argument to parameter here}}
// expected-error@-8 {{static assertion failed}}
//   expected-note@-9 {{because 'C<S5, T5>' evaluated to false}}

template <typename = void>
struct S6 {
  S6() = default;
  S6(const S6&) = default;
  S6(const S6&) requires true = delete; // #CannotCopy-S6-copy-ctor
};
template <S6<>> // #CannotCopy-T6-S6
struct T6 {};
static_assert(C<S6<>, T6>);
// expected-error@#CannotCopy-C {{call to deleted constructor of 'S6<>'}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-4 {{while checking the satisfaction of concept 'C<S6<>, T6>' requested here}}
//   expected-note@#CannotCopy-S6-copy-ctor {{'S6' has been explicitly marked deleted here}}
//   expected-note@#CannotCopy-T6-S6 {{passing argument to parameter here}}
// expected-error@-7 {{static assertion failed}}
//   expected-note@-8 {{because 'C<S6<>, T6>' evaluated to false}}

struct Base7 {
  Base7() = default;
  Base7(Base7&) = default;
};
struct S7 : Base7 {}; // #CannotCopy-S7
template <S7> // #CannotCopy-T7-S7
struct T7 {};
static_assert(C<S7, T7>);
// expected-error@#CannotCopy-C {{no matching constructor for initialization of 'S7'}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-4 {{while checking the satisfaction of concept 'C<S7, T7>' requested here}}
//   expected-note@#CannotCopy-S7 {{candidate constructor (the implicit copy constructor) not viable: 1st argument ('const S7') would lose const qualifier}}
//   expected-note@#CannotCopy-S7 {{candidate constructor (the implicit default constructor) not viable: requires 0 arguments, but 1 was provided}}
//   expected-note@#CannotCopy-T7-S7 {{passing argument to parameter here}}
// expected-error@-8 {{static assertion failed}}
//   expected-note@-9 {{because 'C<S7, T7>' evaluated to false}}

template <typename> constexpr bool False = false;
template <typename T = void>
struct S8 {
  S8() = default;
  constexpr S8(const S8&) {
    static_assert(False<T>); // #CannotCopy-S8-copy-ctor
  }
};
template <S8<>> // #CannotCopy-T1-S8
struct T8 {};
static_assert(C<S8<>, T8>);
// expected-error@#CannotCopy-S8-copy-ctor {{static assertion failed due to requirement 'False<void>'}}
//   expected-note@#CannotCopy-C {{in instantiation of member function 'CannotCopy::S8<>::S8' requested here}}
//   expected-note@#CannotCopy-C {{while copying the non-type template argument to verify the copy is equivalent here}}
//   expected-note@#CannotCopy-C {{while substituting template arguments into constraint expression here}}
//   expected-note@-5 {{while checking the satisfaction of concept 'C<S8<>, T8>' requested here}}
}

namespace StableAddress {
  template<size_t N> struct str {
    char arr[N];
  };
  // FIXME: Deduction guide not needed with P1816R0.
  template<size_t N> str(const char (&)[N]) -> str<N>;

  template<str s> constexpr int sum() {
    int n = 0;
    for (char c : s.arr)
      n += c;
    return n;
  }
  static_assert(sum<str{"$hello $world."}>() == 1234);
}

namespace TemplateSpecializations {
  struct A { int arr[10]; };
  template<A> struct X; // expected-note {{here}}

  using T = X<A{1, 2, 3}>;
  using T = X<A{1, 2, 3, 0}>;
  using T = X<A{1, 2, 3, 0, 0}>;
  using T = X<A{1, 2, 3, 0, 0, 0}>;

  template<> struct X<A{1, 2, 3, 4}> {};
  X<A{1, 2, 3, 4, 0}> x;

  template<auto V, auto W> constexpr bool Same = false;
  template<auto V> constexpr bool Same<V, V> = true;
  static_assert(Same<A{}, A{0, 0}>);
  static_assert(Same<A{1}, A{1, 0}>);
  static_assert(!Same<A{1}, A{1, 1}>);

  // We can't directly specialize on member values...
  template<int N> // expected-note {{parameter 'N'}}
    struct X<A{N, N}> {}; // expected-error {{cannot be deduced}}

  // ... but we can fake it up.
  // template<int N> struct X<A{N, N}>
  template <A V> requires Same<V, A{V.arr[0], V.arr[0]}>
  struct X<V> {
    static constexpr bool match = true;
  };
  static_assert(X<A{1, 1}>::match);
  static_assert(X<A{2, 2}>::match);
  static_assert(X<A{1, 2}>::match); // expected-error {{undefined}}

  template<int, A> struct Y; // expected-note {{here}}
  template<int N> struct Y<N, A{N, N, N}> {};
  Y<1, A{1, 1, 1, 0}> y1;
  Y<1, A{1, 1, 1, 1}> y2; // expected-error {{undefined}}

  template<A, A> struct Z; // expected-note {{here}}
  template<A V> struct Z<V, V> {};
  Z<A{1, 2}, A{1, 2, 0}> z1;
  Z<A{1, 2}, A{1, 3}> z2; // expected-error {{undefined}}

  template struct Z<A{1}, A{1, 0}>;
}

namespace Diags {
  struct A { int n, m; };
  template<A a> struct X { static_assert(a.n == a.m); }; // expected-error {{static assertion failed due to requirement 'Diags::A{1, 2}.n == Diags::A{1, 2}.m'}} \
                                                         // expected-note {{evaluates to '1 == 2'}}
  template struct X<A{1, 2}>; // expected-note {{in instantiation of template class 'Diags::X<A{1, 2}>' requested here}}
}

namespace CTADPartialOrder {
  template<int> struct A {};
  template<typename T, typename U, A a> struct X; // expected-note {{declared here}}
  template<typename T, A a> struct X<T, int, a> { static constexpr int n = 1; }; // expected-note {{matches}}
  template<typename T, A a> struct X<T *, int, a> { static constexpr int n = 2; };
  template<typename T, A a> struct X<T, T, a> { static constexpr int n = 3; }; // expected-note {{matches}}

  A<0> a;
  static_assert(X<void, int, a>::n == 1);
  static_assert(X<int*, int, a>::n == 2);
  static_assert(X<void, void, a>::n == 3);
  static_assert(X<int, int, a>::n == -1); // expected-error {{ambiguous}}
  static_assert(X<int*, void, a>::n == 2); // expected-error {{undefined}}

  template<typename T, A<0> a> struct X<T, T, a> { static constexpr int n = 4; };
  static_assert(X<float, float, a>::n == 4);
}

namespace UnnamedBitfield {
  struct A {
    __INT32_TYPE__ : 32;
  };
  // Make sure we don't distinguish between the unnamed bit-field being
  // uninitialized and it being zeroed. Those are not distinct states
  // according to [temp.type]p2.
  //
  // FIXME: We shouldn't track a value for unnamed bit-fields, nor number
  // them when computing field indexes.
  template <A> struct X {};
  constexpr A a;
  using T = X<a>;
  using T = X<A{}>;
  using T = X<(A())>;
  // Once we support bit-casts involving bit-fields, this should be valid too.
  using T = X<__builtin_bit_cast(A, 0)>; // expected-error {{constant}} expected-note {{not yet supported}}
}

namespace Temporary {
  template<const int &> struct A {}; // expected-note {{template parameter is declared here}}
  A<0> a0; // expected-error {{conversion from 'int' to 'const int &' in converted constant expression would bind reference to a temporary}}

  A<(const int&)1> a1; // expected-error {{reference to temporary object is not allowed in a template argument}}
  A<(int&&)2> a2; // expected-error {{reference to temporary object is not allowed in a template argument}}

  // FIXME: There's really no good reason to reject these cases.
  int &&r3 = 3;
  const int &r4 = 4;
  A<r3> a3; // expected-error {{reference to temporary object is not allowed in a template argument}}
  A<r4> a4; // expected-error {{reference to temporary object is not allowed in a template argument}}

  struct X { int a[5]; };
  X &&x = X{};
  A<x.a[3]> a5; // expected-error {{reference to subobject of temporary object}}

  template<const int*> struct B {};
  B<&(int&)(int&&)0> b0; // expected-error {{pointer to temporary object}}
  B<&r3> b3; // expected-error {{pointer to temporary object}}
  B<&x.a[3]> b5; // expected-error {{pointer to subobject of temporary object}}

  struct C { const int *p[2]; };
  template<C> struct D {};
  D<C{nullptr, &r3}> d; // expected-error {{pointer to temporary object}}
}

namespace StringLiteral {
  template<decltype(auto)> struct Y {};
  Y<&"hello"> y1; // expected-error {{pointer to string literal}}
  Y<"hello"> y2; // expected-error {{reference to string literal}}
  Y<+"hello"> y3; // expected-error {{pointer to subobject of string literal}}
  Y<"hello"[2]> y4; // expected-error {{reference to subobject of string literal}}

  struct A { const char *p; };
  struct B { const char &r; };
  Y<A{"hello"}> y5; // expected-error {{pointer to subobject of string literal}}
  Y<B{"hello"[2]}> y6; // expected-error {{reference to subobject of string literal}}
}

namespace TypeInfo {
  template<decltype(auto)> struct Y {};
  Y<&typeid(int)> y1; // expected-error {{pointer to type_info object}}
  Y<typeid(int)> y2; // expected-error {{reference to type_info object}}

  struct A { const std::type_info *p; };
  struct B { const std::type_info &r; };
  Y<A{&typeid(int)}> y3; // expected-error {{pointer to type_info object}}
  Y<B{typeid(int)}> y4; // expected-error {{reference to type_info object}}
}

namespace Predefined {
  template<decltype(auto)> struct Y {};

  struct A { const char *p; };
  struct B { const char &r; };
  void f() {
    // decltype(__func__) is an array, which decays to a pointer parameter.
    Y<__func__>(); // expected-error {{pointer to subobject of predefined '__func__' variable}}
    Y<__PRETTY_FUNCTION__>(); // expected-error {{pointer to subobject}}
    Y<(__func__)>(); // expected-error {{reference to predefined '__func__' variable}}
    Y<&__func__>(); // expected-error {{pointer to predefined '__func__' variable}}
    Y<*&__func__>(); // expected-error {{reference to predefined '__func__' variable}}
    Y<A{__func__}>(); // expected-error {{pointer to subobject of predefined '__func__' variable}}
    Y<B{__func__[0]}>(); // expected-error {{reference to subobject of predefined '__func__' variable}}
  }
}

namespace DependentCTAD {
  template<auto> struct A {};
  template<template<typename> typename T, T V> void f(A<V>); // expected-note {{couldn't infer template argument 'T'}}
  template<typename T> struct B { constexpr B(T) {} };

  void g() {
    // PR50039: Note that we could in principle deduce T here, but the language
    // deduction rules don't support that.
    f(A<B(0)>()); // expected-error {{no matching function}}
    f<B>(A<B(0)>()); // OK
  }
}

namespace GH48731 {
template <int> using N = int;
struct X { template<typename T> void f(); };
template<int ...Is> decltype((X().f<N<Is>>(), ...)) x;
template<int ...Is> decltype(((new X())->f<N<Is>>(), ...)) y;

struct A {};
template<int> using Tfoo = A;
template<int ...Ns> void foo(A a) {
  (a.~Tfoo<Ns>(), ...);
}

struct B { operator int(); };
template<int> using Tbar = int;
template<int ...Ns> void bar(B b) {
  (b.operator Tbar<Ns>(), ...);
}
}

namespace ReportedRegression1 {
  const char kt[] = "dummy";

  template <class T, const char id[]>
    class SomeTempl { };

  template <const char id[]>
    class SomeTempl<int, id> {
      public:
        int exit_code() const { return 0; }
    };

  int use() {
    SomeTempl<int, kt> dummy;
    return dummy.exit_code();
  }
}

namespace ReportedRegression2 {
  const char str[] = "dummy";

  struct S {
    S operator+(const char*) const;
  };

  template <const char* in>
  void fn() {
    auto s = S{} + in;
  }

  void use() {
    fn<str>();
  }
}

namespace GH151531 {
struct w {
    int n;
};

template <const w *X> void f() { static_assert(X->n == 42); }

template <w X> void g() { f<&X>(); }

void test() {
    constexpr w X = {42};
    g<X>();
}
}

namespace GH215900 {
// A non-type template parameter of reference type bound to a subobject is
// represented as a ConstantExpr wrapping a source-less OpaqueValueExpr; the
// implicit conversion checks used to crash when walking into it.
struct S {
  static bool arr[2];
  bool b;
};
bool S::arr[2];
S s;

template <bool &Ref> int f() { return Ref; }
template <bool &Ref> int g() { int n = 0; n += Ref; return n; }

int test() { return f<S::arr[1]>() + g<S::arr[0]>() + f<s.b>(); }
}

namespace SubstitutedSubobject {
struct A { int x[2]; };
constexpr A a{};
int g(const int *, int);

// Each specialization declares a distinct friend template.
template <const int *P> struct S {
  template <class T> friend auto f(T t) -> decltype(g(P, t)) { return 0; }
};
S<&a.x[0]> s0;
S<&a.x[1]> s1;

template <const int *P> void is_first() {
  static_assert(P == &a.x[0]); // #is-first
}
template void is_first<&a.x[1]>(); // expected-error@#is-first {{static assertion failed due to requirement '&a.x[1] == &a.x[0]'}} \
                                   // expected-note {{in instantiation of function template specialization 'SubstitutedSubobject::is_first<&a.x[1]>' requested here}}

template <const int &R> void is_first_ref() {
  static_assert(&R == &a.x[0]); // #is-first-ref
}
template void is_first_ref<a.x[1]>(); // expected-error@#is-first-ref {{static assertion failed due to requirement '&a.x[1] == &a.x[0]'}} \
                                      // expected-note {{in instantiation of function template specialization 'SubstitutedSubobject::is_first_ref<a.x[1]>' requested here}}
}

namespace GH51052 {
template<typename T1, T1 ptr1> struct A; // expected-note {{template is declared here}}
template<typename T2, T2** ptr2> struct A<T2*, ptr2>;
// expected-error@-1 {{class template partial specialization is not more specialized than the primary template}}
} // namespace GH51052
