// RUN: %clang_cc1 -std=c++20 -verify %s
// RUN: %clang_cc1 -std=c++20 -verify %s -triple powerpc64-ibm-aix

namespace GH57945 {
  template<typename T>
    concept c = true;

  template<typename>
    auto f = []() requires c<void> {
    };

  void g() {
      f<int>();
  };
}

namespace GH57945_2 {
  template<typename>
    concept c = true;

  template<typename T>
    auto f = [](auto... args) requires c<T>  {
    };

  template <typename T>
  auto f2 = [](auto... args)
    requires (sizeof...(args) > 0)
  {};

  void g() {
      f<void>();
      f2<void>(5.0);
  }
}

namespace GH57958 {
  template<class> concept C = true;
  template<int> constexpr bool v = [](C auto) { return true; }(0);
  int _ = v<0>;
}
namespace GH57958_2 {
  template<class> concept C = true;
  template<int> constexpr bool v = [](C auto...) { return true; }(0);
  int _ = v<0>;
}

namespace GH57971 {
  template<typename>
    concept any = true;

  template<typename>
    auto f = [](any auto) {
    };

  using function_ptr = void(*)(int);
  function_ptr ptr = f<void>;
}

namespace GH58368 {
using size_t = unsigned long;

template<size_t...Ts>
struct IdxSeq{};

template <class T, class... Ts>
concept NotLike = true;

template <size_t, class... Ts>
struct AnyExcept {
  template <NotLike<Ts...> T> operator T&() const;
  template <NotLike<Ts...> T> operator T&&() const;
};

template <class T>
  concept ConstructibleWithN = (requires {
                                []<size_t I, size_t... Idxs>
                                (IdxSeq<I, Idxs...>)
                                requires requires { T{AnyExcept<I, T>{}}; }
                                { }
                                (IdxSeq<1,2,3>{});
    });

struct Foo {
  int i;
  double j;
  char k;
};

static_assert(ConstructibleWithN<Foo>);

namespace GH56556 {

template <typename It>
inline constexpr It declare ();

template <typename It, template <typename> typename Template>
concept D = requires {
	{ [] <typename T1> (Template<T1> &) {}(declare<It &>()) };
};

template <typename T>
struct B {};

template <typename T>
struct Adapter;

template <D<B> T>
struct Adapter<T> {};

template struct Adapter<B<int>>;

} // namespace GH56556

namespace GH82849 {

template <class T>
concept C = requires(T t) {
  requires requires (T u) {
    []<class V>(V) {
      return requires(V v) {
        [](V w) {}(v);
      };
    }(t);
  };
};

template <class From>
struct Widget;

template <C F>
struct Widget<F> {
  static F create(F from) {
    return from;
  }
};

template <class>
bool foo() {
  return C<int>;
}

void bar() {
  // https://github.com/llvm/llvm-project/issues/49570#issuecomment-1664966972
  Widget<char>::create(0);
}

} // namespace GH82849

}

// GH60642 reported an assert being hit, make sure we don't assert.
namespace GH60642 {
template<auto Q> concept C = requires { Q.template operator()<float>(); };
template<class> concept D = true;
static_assert(C<[]<D>{}>);  // ok
template<class> concept E = C<[]<D>{}>;
static_assert(E<int>);  // previously Asserted.

// ensure we properly diagnose when "D" is false.
namespace DIsFalse {
template<auto Q> concept C = requires { Q.template operator()<float>(); }; // #GH60642-C
template<class> concept D = false;
static_assert(C<[]<D>{}>);
// expected-error@-1{{static assertion failed}}
// expected-note@-2{{does not satisfy 'C'}}
// expected-note@-5{{because 'Q.template operator()<float>()' would be invalid: no matching member function for call to 'operator()'}}
template<class> concept E = C<[]<D>{}>;
static_assert(E<int>);
// expected-error@-1{{static assertion failed}}
// expected-note@-2{{because 'int' does not satisfy 'E'}}
// expected-note@-4{{does not satisfy 'C'}}
// expected-note@#GH60642-C{{because 'Q.template operator()<float>()' would be invalid: no matching member function for call to 'operator()'}}
}
}

namespace ReturnTypeRequirementInLambda {
template <typename T>
concept C1 = true;

template <class T>
concept test = [] {
  return requires(T t) {
    { t } -> C1;
  };
}();

static_assert(test<int>);

template <typename T>
concept C2 = true;
struct S1 {
  int f1() { return 1; }
};

void foo() {
  auto make_caller = []<auto member> {
    return [](S1 *ps) {
      if constexpr (requires {
                      { (ps->*member)() } -> C2;
                    })
        ;
    };
  };

  auto caller = make_caller.operator()<&S1::f1>();
}
} // namespace ReturnTypeRequirementInLambda

namespace GH236286 {
template <class T, class U>
concept DecaysTo = __is_same(__decay(T), U);

template <class T, auto Constraint>
concept Satisfies = requires { Constraint.template operator()<T>(); };

static_assert(requires(int i) {
  { i } -> Satisfies<[]<DecaysTo<int>> {}>;
});
static_assert(!requires(int i) {
  { i } -> Satisfies<[]<DecaysTo<double>> {}>;
});
} // namespace GH236286

namespace LambdaTypeConstraintSubstitution {
template <class T, class U>
concept DecaysTo = __is_same(__decay(T), U);

template <class T, auto Constraint>
concept Satisfies = requires { Constraint.template operator()<T>(); };

template <class T, class Expected>
concept Matches = requires(T t) {
  { t } -> Satisfies<[]<class U> requires DecaysTo<Expected, int> {}>;
};

static_assert(Matches<int, int>);
static_assert(!Matches<int, double>);
} // namespace LambdaTypeConstraintSubstitution

namespace GH73418 {
void foo() {
  int x;
  [&x](auto) {
    return [](auto y) {
      return [](auto obj, auto... params)
        requires requires {
          sizeof...(params);
          [](auto... pack) {
            return sizeof...(pack);
          }(params...);
        }
      { return false; }(y);
    }(x);
  }(x);
}
} // namespace GH73418

namespace GH93821 {

template <class>
concept C = true;

template <class...>
concept D = []<C T = int>() { return true; }();

D auto x = 0;

} // namespace GH93821

namespace dependent_param_concept {
template <typename... Ts> void sink(Ts...) {}
void dependent_param() {
  auto L = [](auto... x) {
    return [](decltype(x)... y) {
      return [](int z)
        requires requires { sink(y..., z); }
      {};
    };
  };
  L(0, 1)(1, 2)(1);
}
} // namespace dependent_param_concept

namespace init_captures {
template <int N> struct V {};

void sink(V<0>, V<1>, V<2>, V<3>, V<4>) {}

void init_capture_pack() {
  auto L = [](auto... z) {
    return [=](auto... y) {
      return [... w = z, y...](auto)
        requires requires { sink(w..., y...); }
      {};
    };
  };
  L(V<0>{}, V<1>{}, V<2>{})(V<3>{}, V<4>{})(1);
}

void dependent_capture_packs() {
  auto L = [](auto... z) {
    return [... w = z](auto... y) {
      return [... c = w](auto)
        requires requires { sink(c..., y...); }
      {};
    };
  };
  L(V<0>{}, V<1>{}, V<2>{})(V<3>{}, V<4>{})(1);
}
} // namespace init_captures

namespace GH110721 {

template <int N> void connect() {
  int x = N, y = N;
  [x, y = y]()
    requires requires { x; }
  {}();
}

void foo() {
  connect<42>();
}

} // namespace GH110721

namespace GH123441 {

void test() {
  auto L = [](auto... x) {
    return [](decltype(x)... y)
      requires true
    {};
  };
  L(0, 1)(1, 2);
}

}

namespace GH128175 {

template <class> void f() {
  [i{0}] {
    [&] {
      [&] {
        []()
          requires true
        {}();
      }();
    }();
  }();
}

template void f<int>();

}

namespace GH133719 {

template <class T>
constexpr auto f{[] (auto arg) {
  return [a{arg}] {
      [] () requires true {}();
  };
}};

void foo() {
  f<int>(0);
}

}

namespace GH147772 {

template<int...>
struct seq {};

using arr = char[1];

struct foo {
	template<int... i>
	constexpr foo(seq<i...>) requires requires {
		arr { [](auto) requires(i, true) { return 0; }(i)... };
	} {}
};

constexpr auto bar = foo(seq<0>());
}

namespace GH200682 {

template <typename... Args> struct A {
  template <auto F> constexpr static bool B = F(42);
};

template <typename T>
concept c = true;

template <typename T>
concept d = false;

void f(auto &&...args)
  requires(
      A<decltype(args)...>::template B<[](auto x) { return c<decltype(x)>; }>);

template <class>
void g(auto &&...args)
  requires(
      A<decltype(args)...>::template B<[](auto x) { return c<decltype(x)>; }>);

void h(auto &&...args) // expected-note {{constraints not satisfied}}
  requires(
      A<decltype(args)...>::template B<[](auto x) { // expected-note {{evaluated to false}}
        return d<decltype(x)>;
      }>);

void main() {
  f();
  g<int>();

  h(42);
  // expected-error@-1 {{no matching}}
}

}

namespace GH147650 {
template <int> int b;
template <int b>
void f()
    requires requires { [] { (void)b; static_assert(b == 42); }; } {}
void test() {
    f<42>();
}
}

namespace GH199209 {

template <class T> auto declval() -> T &&;
struct Id {
  template <class T> using f = T;
};
template <class... Ts> concept Ok = (__is_same(Ts, Ts) && ...);
template <bool> struct I;
template <class F, class... Ts>
using minvoke = I<Ok<Ts...>>::template f<F>::template f<Ts...>;
template <> struct I<true> {
  template <template <class...> class F, class... Ts>
  using g = F<Ts...>;
  template <class F> using f = F;
};
template <template <class...> class F> struct Q {
  template <class... Ts> using f = I<Ok<Ts...>>::template g<F, Ts...>;
};
template <class S> concept has_env = requires { declval<S>().get_env(); };
struct Desc {
  template <class F> using f = minvoke<F, int>;
};
template <class... C> auto captures(C...) {
  return []<class Cv>(Cv) -> int requires Ok<minvoke<Cv, C>...> {};
}
template <class D> using captures_t = decltype(captures(declval<D>));
template <class D> struct Sexpr {
  minvoke<D, Q<captures_t>> impl;
  auto get_env() -> decltype(impl(Id()));
};
static_assert(has_env<Sexpr<Desc>>);

}

namespace GH193944 {

template<auto L, typename... Ts>
concept pass_a_concept_inside_a_lambda = requires { L.template operator()<Ts...>(); }; // #requires_pass_a_concept_inside_a_lambda

template<auto Pred, typename... Ts>
concept PredicateFor_bad = pass_a_concept_inside_a_lambda<[]<typename... Xs> // #pass_a_concept_inside_a_lambda
                                          requires(__is_same(decltype(Pred.template operator()<Xs>()), bool) and ...)
                                      {},
                                      Ts...>;

template<auto Pred, typename... Ts>
    requires PredicateFor_bad<Pred, Ts...> // #PredicateFor_bad
constexpr const unsigned count_if_v_bad =
        [] { return (Pred.template operator()<Ts>() + ... + 0); }();

constexpr const auto L = []<typename T>
{ return __is_same(T, long); };

constexpr const auto L2 = []<typename T>
{ return 114514; };

static_assert(count_if_v_bad<L, double, int, long, void> == 1);

static_assert(count_if_v_bad<L2, double> == 1);
// expected-error@-1 {{constraints not satisfied}}
// expected-note@#PredicateFor_bad {{evaluated to false}}
// expected-note@#pass_a_concept_inside_a_lambda {{evaluated to false}}
// expected-note@#requires_pass_a_concept_inside_a_lambda {{no matching member function}}

template <typename ...Ts>
concept test = ((sizeof(Ts) < 2) && ...);

template<auto L, typename... Ts>
concept pass_a_concept_inside_a_lambda_2 = requires {
  L.template operator()<Ts...>(Ts()...);  // #requires_pass_a_concept_inside_a_lambda_2
};

template<auto Pred, typename... Ts>
concept PredicateFor_bad_2 = pass_a_concept_inside_a_lambda_2<[]<typename... Xs> // #pass_a_concept_inside_a_lambda_2
                                          requires(__is_same(decltype(Pred.template operator()<Xs>()), bool) and ...)
                                      (test auto...){},
                                      Ts...>;

template<auto Pred, typename... Ts>
    requires PredicateFor_bad_2<Pred, Ts...> // #PredicateFor_bad_2
constexpr const unsigned count_if_v_bad_2 = 111;

static_assert(count_if_v_bad_2<L, double> == 111);
// expected-error@-1 {{constraints not satisfied}}
// expected-note@#PredicateFor_bad_2 {{false}}
// expected-note@#pass_a_concept_inside_a_lambda_2 {{false}}
// expected-note@#requires_pass_a_concept_inside_a_lambda_2 {{no matching member function}}
static_assert(count_if_v_bad_2<L, char> == 111);

}

namespace GH91696 {
template <class> requires ([]<class... Ts> -> Ts {}()) void f();
// expected-error@-1 {{declaration type contains unexpanded parameter pack 'Ts'}}
// expected-warning@-2 {{lambda without a parameter clause is a C++23 extension}}
// expected-note@-3 {{explicit instantiation refers here}}
template void f<void>();
// expected-error@-1 {{explicit instantiation of undefined function template 'f'}}
}

namespace CapturedParamInConstraint {
// Instantiating the generic lambda while checking the constraint maps 'f' to a
// copy of it, which the lambda's body must not name.
template <typename F>
constexpr auto negate(int, int v, F &f) {
  return [&](auto a) { return !f(a); }(v);
}

template <typename F>
  requires requires(F f) { negate(0, 1, f); }
constexpr bool run(F f) { return negate(0, 1, f); }

static_assert(run([](int i) { return i == 2; }));
}
