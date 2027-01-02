// RUN: %clang_cc1 -fsyntax-only -std=c++20 -DGH155320 -verify=gh155320 %s
// RUN: %clang_cc1 -fsyntax-only -std=c++20 -DTYPE_ERROR -verify=type %s
// RUN: %clang_cc1 -fsyntax-only -std=c++20 -DGH112915 -verify=gh112915 %s
// RUN: %clang_cc1 -fsyntax-only -std=c++20 -DGH154417 -verify=gh154417 %s

#ifdef FATAL_ERROR

template <class...> struct Voider { using type = void; };
template <class... Ts> using VoidT = typename Voider<Ts...>::type;

template <class T, class = void>
struct HasFoo { static constexpr bool value = false; };
template <class T>
struct HasFoo<T, VoidT<decltype(T::foo)>> {
  static constexpr bool value = true;
};

template <class T> inline constexpr bool TraitV = HasFoo<T>::value;

template <class T> struct S {
  S() noexcept(TraitV<T>) = default;
};

template <class T> struct S2 : S<T> {};

void test_fatal() {
  int value = UNDECLARED; // fatal-error {{use of undeclared identifier 'UNDECLARED'}}
  S2<int> s;
}

#endif

#ifdef GH154417

template <int> struct I; // gh154417-note {{template is declared here}}

template <class _Tp> struct J : _Tp {
  template <class T>
  J(T &&) noexcept(I<__is_constructible(_Tp, _Tp)>::i);
  // gh154417-error@-1 {{implicit instantiation of undefined template 'I<0>'}}
};

template <class T> struct K {
  J<T> __base_; // gh154417-note {{in instantiation of exception specification for 'J<J<S>>' requested here}}
};

struct S {
  S(S &);
};

I<__is_constructible(K<S>, K<S>)> *x;
// gh154417-note@-1 {{in evaluation of exception specification for 'K<S>::K' needed here}}

#endif

#ifdef GH155320

template <class> struct Trait; // gh155320-note {{template is declared here}}
template <class T>
constexpr bool TraitV = Trait<T>::value; // gh155320-error {{implicit instantiation of undefined template 'Trait<char>'}}
template <class T> struct S {
  S() noexcept(TraitV<T>) = default; // gh155320-note {{in instantiation of variable template specialization 'TraitV<char>' requested here}}
};
template <class T> struct S2 : S<T> {}; // gh155320-note {{in instantiation of exception specification for 'S' requested here}}
S2<char> s; // gh155320-note {{in evaluation of exception specification for 'S2<char>::S2' needed here}}

#endif

#ifdef TYPE_ERROR

Unknown InvalidDecl; // type-error {{unknown type name 'Unknown'}}
template <class T> struct S {
  S() noexcept(InvalidDecl) = default;
};
template <class T> struct S2 : S<T> {};

S2<int> s;

#endif

#ifdef GH112915

struct D { ~D() noexcept(A()); }; // gh112915-error {{use of undeclared identifier 'A'}}
struct S {
  ~S();
  struct X {
    friend S::~S();
  };
  D t;
};

#endif
