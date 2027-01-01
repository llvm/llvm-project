// RUN: %clang_cc1 -fsyntax-only -verify -std=c++23 %s

// For a call with explicit template arguments, Clang first deduces from the
// parameters that those arguments cannot change. A candidate that fails there
// is rejected without substituting the explicit arguments into it.

template <class T> struct Id { using type = T; };
template <class T> struct FromInt { FromInt(int); };
template <class T> struct Base {};
struct Derived : Base<int> {};
template <class... Ts> struct Pack {};
template <class T> struct Broken { typename T::type x; };

Derived d;

namespace non_deduced_parameter {
template <class U, class T = int> int f(FromInt<typename Id<T>::type>);
static_assert(__is_same(decltype(f<char>(5)), int));
}

namespace derived_to_base {
template <class U, class T> T f(Base<T> &);
static_assert(__is_same(decltype(f<char>(d)), int));
}

namespace forwarding_reference {
template <class U, class T> T f(T &&);
static_assert(__is_same(decltype(f<char>(d)), Derived &));
static_assert(__is_same(decltype(f<char>(Derived())), Derived));
}

namespace conflicting_parameters {
template <class U, class T> T f(Base<T> &, Base<T> &);
template <class U> char f(...);
Base<int> i;
Base<long> l;
static_assert(__is_same(decltype(f<char>(i, i)), int));
static_assert(__is_same(decltype(f<char>(i, l)), char));
}

namespace later_parameter_uses_explicit_argument {
template <class U, class T> U f(Base<T> &, U);
static_assert(__is_same(decltype(f<char>(d, 0)), char));
}

namespace parameter_uses_explicit_template_template_argument {
template <class T> using Alias = typename Id<T>::type;
template <template <class> class TT, class T = int> T f(FromInt<TT<T>>);
static_assert(__is_same(decltype(f<Alias>(5)), int));
}

namespace explicit_arguments_for_a_pack {
template <class... Ts, class T> Pack<Ts..., T> f(Base<T> &, Ts...);
static_assert(__is_same(decltype(f<long, char>(d, 1, 'c')), Pack<long, char, int>));
}

namespace leading_function_parameter_pack {
template <class U, class... Ts> Pack<U, Ts...> f(Ts..., U);
static_assert(__is_same(decltype(f<char>('a')), Pack<char>));
}

namespace overloaded_function_argument {
void g(int);
void g(double, double);
template <class U, class T> T f(void (*)(T));
static_assert(__is_same(decltype(f<char>(g)), int));
}

namespace braced_argument {
template <class U, class T> T f(Base<T>, U);
template <class U> U f(FromInt<int>, U);
static_assert(__is_same(decltype(f<char>({1}, 'c')), char));
}

namespace explicit_object_parameter {
struct S {
  template <class U, class Self> U f(this Self &&, Base<int> &);
};
static_assert(__is_same(decltype(S().f<char>(d)), char));
}

namespace member_function {
struct S {
  template <class U, class T> T f(Base<T> &);
  template <class U> char f(int);
};
static_assert(__is_same(decltype(S().f<char>(d)), int));
static_assert(__is_same(decltype(S().f<char>(0)), char));
}

namespace incomplete_argument_type {
// The first candidate fails in the substitution. Deducing from `p` first would
// instantiate `Broken<int>`, which is an error.
template <class U, class T> typename U::type f(Base<T> *);
template <class U> long f(void *);
Broken<int> *p;
static_assert(__is_same(decltype(incomplete_argument_type::f<char>(p)), long));
}

namespace std {
using size_t = decltype(sizeof(0));
template <class T> struct tuple_size;
template <size_t I, class T> struct tuple_element;
template <class... Ts> struct tuple {};
template <class A, class B> struct pair { A first; B second; };
template <class A, class B> struct tuple_size<pair<A, B>> { static constexpr size_t value = 2; };
template <class A, class B> struct tuple_element<0, pair<A, B>> { using type = A; };
template <class A, class B> struct tuple_element<1, pair<A, B>> { using type = B; };

template <size_t I, class... Ts> typename tuple_element<I, tuple<Ts...>>::type &get(tuple<Ts...> &);
template <size_t I, class A, class B> typename tuple_element<I, pair<A, B>>::type &get(pair<A, B> &);
template <size_t I, class A, class B> typename tuple_element<I, pair<A, B>>::type &&get(pair<A, B> &&);
template <class A, class B> A &get(pair<A, B> &);
}

namespace get_overloads {
std::pair<int, char> p;
static_assert(__is_same(decltype(std::get<1>(p)), char &));
static_assert(__is_same(decltype(std::get<1>(std::pair<int, char>())), char &&));
static_assert(__is_same(decltype(std::get<int>(p)), int &));

void structured_binding() {
  auto [a, b] = p;
  static_assert(__is_same(decltype(a), int));
  static_assert(__is_same(decltype(b), char));
}
}

namespace note_for_rejected_candidate {
template <int N, class T> void f(T *); // expected-note {{candidate template ignored: could not match 'T *' against 'int'}}
template <class U, class T> typename U::type g(T *); // expected-note {{candidate template ignored: could not match 'T *' against 'int'}}
void test() {
  f<int>(3); // expected-error {{no matching function for call to 'f'}}
  g<int>(3); // expected-error {{no matching function for call to 'g'}}
}
}

namespace no_substitution_into_rejected_candidate {
// Substituting into the first candidate would instantiate `Broken<int>`, which
// is an error.
template <class U, class T> decltype(Broken<U>().x) f(T *);
template <class U> void f(int);
void test() { f<int>(3); }
}
