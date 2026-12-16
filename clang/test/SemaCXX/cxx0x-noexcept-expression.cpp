// RUN: %clang_cc1 -fsyntax-only -verify -std=c++2a %s -fexceptions -fcxx-exceptions -Wno-unevaluated-expression
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++2a %s -fexceptions -fcxx-exceptions -Wno-unevaluated-expression -fexperimental-new-constant-interpreter

namespace std {
struct type_info;
}

void f(); // expected-note {{possible target for call}}
void f(int); // expected-note {{possible target for call}}

void g() {
  bool b = noexcept(f); // expected-error {{reference to overloaded function could not be resolved; did you mean to call it with no arguments?}}
  bool b2 = noexcept(f(0));
}

struct S {
  void g(); // expected-note {{possible target for call}}
  void g(int); // expected-note {{possible target for call}}

  void h() {
    bool b = noexcept(this->g); // expected-error {{reference to non-static member function must be called; did you mean to call it with no arguments?}}
    bool b2 = noexcept(this->g(0));
  }
};

void stmt_expr() {
  static_assert(noexcept(({ 0; })));

  static_assert(!noexcept(({ throw 0; })));

  static_assert(noexcept(({
    try {
      throw 0;
    } catch (...) {
    }
    0;
  })));

  static_assert(!noexcept(({
    try {
      throw 0;
    } catch (...) {
      throw;
    }
    0;
  })));

  static_assert(!noexcept(({
    try {
      throw 0;
    } catch (int) {
    }
    0;
  })));

  static_assert(!noexcept(({
    if (false) throw 0;
  })));

  static_assert(noexcept(({
    if constexpr (false) throw 0;
  })));

  static_assert(!noexcept(({
    if constexpr (false) throw 0; else throw 1;
  })));

  static_assert(noexcept(({
    if constexpr (true) 0; else throw 1;
  })));
}

void vla(bool b) { // expected-note 5{{declared here}}
  static_assert(noexcept(static_cast<int(*)[true ? 41 : 42]>(0)), "");
  // FIXME: This can't actually throw, but we conservatively assume any VLA
  // type can throw for now.
  static_assert(!noexcept(static_cast<int(*)[b ? 41 : 42]>(0)), "");         // expected-warning {{variable length arrays in C++ are a Clang extension}} \
                                                                                expected-note {{function parameter 'b' with unknown value cannot be used in a constant expression}}
  static_assert(!noexcept(static_cast<int(*)[b ? throw : 42]>(0)), "");      // expected-warning {{variable length arrays in C++ are a Clang extension}} \
                                                                                expected-note {{function parameter 'b' with unknown value cannot be used in a constant expression}}
  static_assert(!noexcept(reinterpret_cast<int(*)[b ? throw : 42]>(0)), ""); // expected-warning {{variable length arrays in C++ are a Clang extension}} \
                                                                                expected-note {{function parameter 'b' with unknown value cannot be used in a constant expression}}
  static_assert(!noexcept((int(*)[b ? throw : 42])0), "");                   // expected-warning {{variable length arrays in C++ are a Clang extension}} \
                                                                                expected-note {{function parameter 'b' with unknown value cannot be used in a constant expression}}
  static_assert(!noexcept((int(*)[b ? throw : 42]){0}), "");                 // expected-warning {{variable length arrays in C++ are a Clang extension}} \
                                                                                expected-note {{function parameter 'b' with unknown value cannot be used in a constant expression}}
}

struct pr_44514 {
  // expected-error@+1{{value of type 'void' is not implicitly convertible to 'bool'}}
  void foo(void) const &noexcept(f());
};

namespace P1401 {
const int *ptr = nullptr;
void f() noexcept(sizeof(char[2])); // expected-error {{noexcept specifier argument evaluates to 2, which cannot be narrowed to type 'bool'}}
void g() noexcept(sizeof(char));
void h() noexcept(ptr);     // expected-error {{conversion from 'const int *' to 'bool' is not allowed in a converted constant expression}}
void i() noexcept(nullptr); // expected-error {{conversion from 'std::nullptr_t' to 'bool' is not allowed in a converted constant expression}}
void j() noexcept(0);
void k() noexcept(1);
void l() noexcept(2); // expected-error {{noexcept specifier argument evaluates to 2, which cannot be narrowed to type 'bool'}}
} // namespace P1401

namespace typeid_ {
template<bool NoexceptConstructor, bool NoexceptDestructor>
struct Polymorphic {
  Polymorphic() noexcept(NoexceptConstructor) {}
  virtual ~Polymorphic() noexcept(NoexceptDestructor) {}
};

static_assert(noexcept(typeid(Polymorphic<false, false>{})));  // Not evaluated (not glvalue)
static_assert(noexcept(typeid((Polymorphic<true, true>&&) Polymorphic<true, true>{})));
static_assert(!noexcept(typeid((Polymorphic<false, true>&&) Polymorphic<false, true>{})));
static_assert(!noexcept(typeid((Polymorphic<true, false>&&) Polymorphic<true, false>{})));
static_assert(!noexcept(typeid(*&(const Polymorphic<true, true>&) Polymorphic<true, true>{})));
static_assert(!noexcept(typeid(*&(const Polymorphic<false, true>&) Polymorphic<false, true>{})));
static_assert(!noexcept(typeid(*&(const Polymorphic<true, false>&) Polymorphic<true, false>{})));

template<bool B>
struct X {
  template<typename T> void f();
};
template<typename T>
void f1() {
  X<noexcept(typeid(*T{}))> dependent;
  // `dependent` should be type-dependent because the noexcept-expression should be value-dependent
  // (it is true if T is int*, false if T is Polymorphic<false, false>* for example)
  dependent.f<void>();  // This should need to be `.template f` to parse as a template
  // expected-error@-1 {{use 'template' keyword to treat 'f' as a dependent template name}}
}
template<typename... T>
void f2() {
  X<noexcept(typeid(*((static_cast<Polymorphic<false, false>*>(nullptr) && ... && T{}))))> dependent;
  // X<true> when T...[0] is a type with some operator&& which returns int*
  // X<false> when sizeof...(T) == 0
  dependent.f<void>();
  // expected-error@-1 {{use 'template' keyword to treat 'f' as a dependent template name}}
}
template<typename T>
void f3() {
  X<noexcept(typeid(*static_cast<T*>(nullptr)))> dependent;
  // X<true> when T is int, X<false> when T is Polymorphic<false, false>
  dependent.f<void>();
  // expected-error@-1 {{use 'template' keyword to treat 'f' as a dependent template name}}
}
template<typename T>
void f4() {
  X<noexcept(typeid(T))> not_dependent;
  not_dependent.non_existent();
  // expected-error@-1 {{no member named 'non_existent' in 'typeid_::X<true>'}}
}
template<typename T>
void f5() {
  X<noexcept(typeid(sizeof(sizeof(T))))> not_dependent;
  not_dependent.non_existent();
  // expected-error@-1 {{no member named 'non_existent' in 'typeid_::X<true>'}}
}
} // namespace typeid_

namespace GH97453 {

struct UnconstrainedCtor {
  int value_;

  template <typename T>
  constexpr UnconstrainedCtor(T value) noexcept(noexcept(value_ = value))
      : value_(static_cast<int>(value)) {}
};

UnconstrainedCtor U(42);

struct X {
  void ICE(int that) noexcept(noexcept([that]() {}));
};

} // namespace GH97453

namespace GH36907 {

void some_function() noexcept;

class V1 {
  void f() noexcept(noexcept(some_function()));
  decltype(&V1::f) f2;
};

class V2 {
  void f() noexcept(true);
  decltype(&V2::f) f2;
};

class V3 {
  void f() noexcept;
  decltype(&V3::f) f2;
};

} // namespace GH36907

namespace ArrayFiller {

struct PlacementTag {};
} // namespace ArrayFiller

void *operator new[](__SIZE_TYPE__, ArrayFiller::PlacementTag) noexcept;

namespace ArrayFiller {

struct ThrowCtor {
  ThrowCtor() noexcept(false);
  ThrowCtor(int) noexcept;
};

struct NoThrowCtor {
  NoThrowCtor() noexcept;
  NoThrowCtor(int) noexcept;
};

struct ArgDtor {
  ArgDtor() noexcept;
  ~ArgDtor() noexcept(false);
};

struct TakesTemp {
  TakesTemp(const ArgDtor & = ArgDtor()) noexcept;
  TakesTemp(int) noexcept;
};

struct DefaultArgThrow {
  DefaultArgThrow(int = (throw 1, 0)) noexcept;
  DefaultArgThrow(int, int) noexcept;
};

struct InnerNSDMIThrow {
  int x = (throw 1, 0);
};

template <typename T, unsigned N>
struct ArrayWrapper {
  T elems[N];
};

struct AggArr {
  ThrowCtor a[2];
};

struct AggNested {
  InnerNSDMIThrow a[2];
};

using Arr2 = ThrowCtor[2];
using Arr0 = ThrowCtor[0];
using Arr2x2 = ThrowCtor[2][2];
using Arr0x2 = ThrowCtor[0][2];
using Arr2x0 = ThrowCtor[2][0];
using NTArr2 = NoThrowCtor[2];
using TakesTempArr2 = TakesTemp[2];
using DefaultArgArr2 = DefaultArgThrow[2];
using ArrayOfAgg = ArrayWrapper<ThrowCtor, 2>[2];

// InitListExpr with empty/partial array initialization uses array_filler.
static_assert(noexcept(Arr2{})); // FIXME: array_filler is ignored
static_assert(noexcept(Arr2{1})); // FIXME: array_filler is ignored
static_assert(noexcept(Arr2{1, 2}));
static_assert(noexcept(NTArr2{}));
static_assert(noexcept(NTArr2{1}));

static_assert(noexcept(AggArr{})); // FIXME: array_filler is ignored
static_assert(noexcept(AggArr{{1}})); // FIXME: array_filler is ignored
static_assert(noexcept(AggArr{{1, 2}}));
static_assert(noexcept(ArrayWrapper<ThrowCtor, 2>{})); // FIXME: array_filler is ignored
static_assert(noexcept(ArrayWrapper<ThrowCtor, 2>{1})); // FIXME: array_filler is ignored
static_assert(noexcept(ArrayWrapper<ThrowCtor, 2>{1, 2}));

// Zero-length arrays have no array_filler and must remain noexcept.
static_assert(noexcept(Arr0{}));
static_assert(noexcept(Arr0x2{}));
static_assert(noexcept(Arr2x0{}));

// Multi-dimensional arrays have nested InitListExpr array_fillers.
static_assert(noexcept(Arr2x2{})); // FIXME: array_filler is ignored
static_assert(noexcept(Arr2x2{{1, 2}})); // FIXME: array_filler is ignored
static_assert(noexcept(Arr2x2{{1, 2}, {3}})); // FIXME: array_filler is ignored
static_assert(noexcept(Arr2x2{{1, 2}, {3, 4}}));

// Nested aggregate default member initializers inside array_filler.
static_assert(noexcept(AggNested{})); // FIXME: array_filler is ignored
static_assert(noexcept(AggNested{{{1}}})); // FIXME: array_filler is ignored
static_assert(noexcept(AggNested{{{1}, {2}}}));

// Throwing default arguments and temporary destructors inside array_filler.
static_assert(noexcept(TakesTempArr2{})); // FIXME: array_filler is ignored
static_assert(noexcept(TakesTempArr2{1})); // FIXME: array_filler is ignored
static_assert(noexcept(TakesTempArr2{1, 2}));
static_assert(noexcept(DefaultArgArr2{})); // FIXME: array_filler is ignored
static_assert(noexcept(DefaultArgArr2{{1, 2}})); // FIXME: array_filler is ignored
static_assert(noexcept(DefaultArgArr2{{1, 2}, {3, 4}}));

// C++20 CXXParenListInitExpr with array_filler.
static_assert(noexcept(Arr2(1))); // FIXME: array_filler is ignored
static_assert(noexcept(NTArr2(1)));
static_assert(__is_nothrow_constructible(Arr2, int)); // FIXME: array_filler is ignored
static_assert(__is_nothrow_constructible(Arr2, int, int));
static_assert(__is_nothrow_constructible(NTArr2, int));
static_assert(__is_nothrow_constructible(TakesTempArr2, int)); // FIXME: array_filler is ignored
static_assert(__is_nothrow_constructible(TakesTempArr2, int, int));
static_assert(__is_nothrow_constructible(ArrayOfAgg, ArrayWrapper<ThrowCtor, 2>)); // FIXME: array_filler is ignored
static_assert(__is_nothrow_constructible(ArrayOfAgg, ArrayWrapper<ThrowCtor, 2>,
                                         ArrayWrapper<ThrowCtor, 2>));

// C++20 compound requirements using canThrow().
static_assert(requires { { Arr2{} } noexcept; }); // FIXME: array_filler is ignored
static_assert(requires { { Arr2{1} } noexcept; }); // FIXME: array_filler is ignored
static_assert(requires { { Arr2{1, 2} } noexcept; });
static_assert(requires { { Arr2(1) } noexcept; }); // FIXME: array_filler is ignored
static_assert(requires { { NTArr2(1) } noexcept; });

// Unions reuse ArrayFillerOrUnionFieldInit for the initialized FieldDecl.
union UnionWithArray {
  ThrowCtor a[2];
  int y;
};
static_assert(noexcept(UnionWithArray{})); // FIXME: array_filler is ignored
static_assert(noexcept(UnionWithArray{{1}})); // FIXME: array_filler is ignored
static_assert(noexcept(UnionWithArray{{1, 2}}));
static_assert(noexcept(UnionWithArray{.y = 1}));

// DesignatedInitUpdateExpr uses NoInitExpr as array_filler.
struct Outer {
  ThrowCtor a[2];
  int y;
};
struct Wrap {
  Outer o;
};
Outer make_outer() noexcept;
static_assert(noexcept(Wrap{.o = make_outer(), .o.a[0] = 1}));
// expected-warning@-1 {{nested designators are a C99 extension}}
// expected-warning@-2 {{array designators are a C99 extension}}
// expected-warning@-3 {{initializer partially overrides prior initialization of this subobject}}
// expected-note@-4 {{previous initialization is here}}
static_assert(!noexcept(Wrap{.o = make_outer(), .o.a[0] = ThrowCtor()}));
// expected-warning@-1 {{nested designators are a C99 extension}}
// expected-warning@-2 {{array designators are a C99 extension}}
// expected-warning@-3 {{initializer partially overrides prior initialization of this subobject}}
// expected-note@-4 {{previous initialization is here}}

// Placement array new-expressions (constant, zero, and dynamic bounds).
void test_array_new(__SIZE_TYPE__ n) {
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[2]{})); // FIXME: array_filler is ignored
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[2]{1})); // FIXME: array_filler is ignored
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[2]{1, 2}));
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[0]{}));
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[n]{})); // FIXME: array_filler is ignored
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[n]{1})); // FIXME: array_filler is ignored
  static_assert(noexcept(new (PlacementTag{}) NoThrowCtor[n]{}));

  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[2](1))); // FIXME: array_filler is ignored
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[2](1, 2)));
  static_assert(noexcept(new (PlacementTag{}) ThrowCtor[n](1))); // FIXME: array_filler is ignored
  static_assert(noexcept(new (PlacementTag{}) NoThrowCtor[n](1)));
}

// Dependent contexts and template instantiations.
template <typename T, unsigned N>
constexpr bool dep_brace() {
  using A = T[N];
  return noexcept(A{});
}
static_assert(dep_brace<ThrowCtor, 2>()); // FIXME: array_filler is ignored
static_assert(dep_brace<ThrowCtor, 0>());
static_assert(dep_brace<NoThrowCtor, 2>());

template <typename T, unsigned N>
constexpr bool dep_paren() {
  using A = T[N];
  return noexcept(A(1));
}
static_assert(dep_paren<ThrowCtor, 2>()); // FIXME: array_filler is ignored
static_assert(dep_paren<ThrowCtor, 1>());
static_assert(dep_paren<NoThrowCtor, 2>());

template <unsigned N>
constexpr bool dep_new_brace() {
  return noexcept(new (PlacementTag{}) ThrowCtor[N]{});
}
static_assert(dep_new_brace<0>());
static_assert(dep_new_brace<2>()); // FIXME: array_filler is ignored

} // namespace ArrayFiller
