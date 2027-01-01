// RUN: %clang_cc1 -fsyntax-only -verify -std=c++11 %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 %s

namespace std {
template <bool, class = void> struct enable_if {};
template <class T> struct enable_if<true, T> { using type = T; };
template <bool B, class T = void>
using enable_if_t = typename enable_if<B, T>::type; // #enable_if_t
} // namespace std

template <class T> struct AlwaysTrue {
  static constexpr bool value = true;
};
template <class T> struct IsInt {
  static constexpr bool value = false;
};
template <> struct IsInt<int> {
  static constexpr bool value = true;
};

template <class T> T &&declval();

// Discarded enable_if SFINAE failures must not eagerly pretty-print the failed
// condition with canonical types. Clang represents QualType as a DAG, so a
// short chain of `auto`-composed combinators (parser combinators, matchers,
// std::bind, or expression templates) is tiny to type-check, but printing it
// unfolds the DAG into an O(k^N) tree. This is a compile-time/memory regression
// guard: these complete in milliseconds when deferred, and take seconds and
// hundreds of MB to GBs of RAM if formatted eagerly.
namespace combinator_dag {
struct ParserBase {};
template <class T> struct IsParser {
  static constexpr bool value = __is_base_of(ParserBase, T);
};
struct Lit : ParserBase {
  explicit Lit(char);
};
template <class A, class B> struct Seq : ParserBase {};
template <class A, class B> struct Alt : ParserBase {};

// Template-parameter enable_if_t (CheckTemplateIdType): each `>>` rejects two
// of the three overloads.
template <class A, class B,
          std::enable_if_t<IsParser<A>::value && IsParser<B>::value, int> = 0>
Seq<A, B> operator>>(A, B);
template <class A, class B,
          std::enable_if_t<IsParser<A>::value && !IsParser<B>::value, int> = 0>
Seq<A, Lit> operator>>(A, B);
template <class A, class B,
          std::enable_if_t<!IsParser<A>::value && IsParser<B>::value, int> = 0>
Seq<Lit, B> operator>>(A, B);

// Return-type `typename enable_if<...>::type` (CheckTypenameType).
template <class A, class B>
typename std::enable_if<IsParser<A>::value && IsParser<B>::value,
                        Alt<A, B>>::type
operator|(A, B);
template <class A, class B>
typename std::enable_if<IsParser<A>::value && !IsParser<B>::value,
                        Alt<A, Lit>>::type
operator|(A, B);

// Constructor overload resolution (e.g. std::optional-style converting ctors)
// and __is_constructible (outer SFINAETrap without TemplateDeductionInfo,
// inner trap with TemplateDeductionInfo).
struct InPlace {};
template <class T> struct IsInPlace {
  static constexpr bool value = false;
};
template <> struct IsInPlace<InPlace> {
  static constexpr bool value = true;
};
template <class T> struct Box {
  template <class Tag, std::enable_if_t<IsInPlace<Tag>::value, int> = 0>
  Box(Tag);
  template <class U,
            typename std::enable_if<!IsInPlace<U>::value, int>::type = 0>
  Box(const U &);
};

struct CtorOnlyInt {
  template <class T, typename std::enable_if<IsInt<T>::value, int>::type = 0>
  CtorOnlyInt(const T &);
  template <class T, std::enable_if_t<IsInt<T>::value, long> = 0>
  CtorOnlyInt(T *);
};

// Direct SFINAETrap without TemplateDeductionInfo (1-arg __builtin_common_type
// checks BaseTemplate<T, T> under SFINAETrap(S, /*ForValidityCheck=*/true)).
template <class T> struct TypeIdentity {
  using type = T;
};
struct EmptyType {};
template <class T, class U>
using CommonEnableIf = typename std::enable_if<IsInt<T>::value, U>::type;

// Expression SFINAE with no viable inner candidate: overload-resolution notes
// are discarded by the enclosing SFINAETrap and must not format the deferred
// enable_if diagnostic.
template <class T, std::enable_if_t<IsInt<T>::value, int> = 0>
int no_viable_alias(const T &);

template <class T, typename std::enable_if<IsInt<T>::value, int>::type = 0>
int no_viable_typename(const T &);

template <class T, std::enable_if_t<IsInt<T>::value, int> = 0>
bool operator<(const T &, const T &);

template <class T, class = void> struct CanCallAlias {
  static constexpr bool value = false;
};
template <class T>
struct CanCallAlias<T, decltype(void(no_viable_alias(declval<const T &>())))> {
  static constexpr bool value = true;
};

template <class T, class = void> struct CanCallTypename {
  static constexpr bool value = false;
};
template <class T>
struct CanCallTypename<
    T, decltype(void(no_viable_typename(declval<const T &>())))> {
  static constexpr bool value = true;
};

template <class T, class = void> struct CanLess {
  static constexpr bool value = false;
};
template <class T>
struct CanLess<T, decltype(void(declval<const T &>() < declval<const T &>()))> {
  static constexpr bool value = true;
};

#if __cplusplus >= 202002L
template <class T>
concept ReqCall = requires(const T &t) { no_viable_alias(t); };
#endif

void test() {
  Lit ch('a');
  auto ident = ch | (ch >> ch);
  auto qname = ident | (ident >> '.' >> ident);
  auto atom = qname | ('(' >> qname >> ')') | ('[' >> qname >> ']');
  auto unary = atom | ('-' >> atom) | ('!' >> atom);
  auto mul = unary | (unary >> '*' >> unary) | (unary >> '/' >> unary);
  auto add = mul | (mul >> '+' >> mul) | (mul >> '-' >> mul);
  auto cmp = add | (add >> '<' >> add) | (add >> '=' >> add);
  auto band = cmp | (cmp >> '&' >> cmp);
  auto bxor = band | (band >> '^' >> band);
  auto bor = bxor | (bxor >> '|' >> bxor);
  auto land = bor | (bor >> '&' >> bor);
  auto expr = land | (land >> '?' >> land >> ':' >> land);

  using Expr = decltype(expr);
  Box<Expr> boxed(expr);
  (void)boxed;

  static_assert(!__is_constructible(CtorOnlyInt, const Expr &), "");
  static_assert(!__is_constructible(CtorOnlyInt, Expr *), "");
  static_assert(
      __is_same(
          __builtin_common_type<CommonEnableIf, TypeIdentity, EmptyType, Expr>,
          EmptyType),
      "");
  static_assert(!CanCallAlias<Expr>::value, "");
  static_assert(!CanCallTypename<Expr>::value, "");
  static_assert(!CanLess<Expr>::value, "");
#if __cplusplus >= 202002L
  static_assert(!ReqCall<Expr>);
#endif
}
} // namespace combinator_dag

// Return-type enable_if_t overloads invoked across distinct wrappers.
namespace GH38701 {
template <class...> struct Tuple {};
template <int N> struct Nest {
  using Prev = typename Nest<N - 1>::type;
  using type = Tuple<Prev, Prev, Prev, Prev>;
};
template <> struct Nest<0> {
  using type = int;
};
template <int I, class T> struct Wrapped {};
template <class T> std::enable_if_t<IsInt<T>::value, int> dispatch(T);
template <class T> std::enable_if_t<!IsInt<T>::value, int> dispatch(T);

int test() {
  using Big = typename Nest<10>::type;
  return dispatch(Wrapped<0, Big>{}) + dispatch(Wrapped<1, Big>{});
}
} // namespace GH38701

// Default template arguments that repeat T (e.g. subrange<I, S = I>, policy
// wrappers, or container allocators/comparators) also form a canonical type DAG
// once PrintAsCanonical expands them.
namespace GH235703 {
template <class T, class U = T> struct Node {};

template <int N> struct Nest {
  using type = Node<typename Nest<N - 1>::type>;
};
template <> struct Nest<0> {
  using type = int;
};
using Deep = typename Nest<24>::type;

template <class T, std::enable_if_t<(sizeof(T) == 0), int> = 0>
int accept_alias(T);
int accept_alias(...);

template <class T, typename std::enable_if<(sizeof(T) == 0), int>::type = 0>
int accept_typename(T);
int accept_typename(...);

int test() {
  return GH235703::accept_alias(Deep{}) + GH235703::accept_typename(Deep{});
}
} // namespace GH235703

// When a diagnostic is actually emitted, the deferred condition is narrowed to
// the failing conjunction term and printed with canonicalized, expanded
// template arguments and single quotes.
using CharAlias = char;

namespace emitted_overload {
// expected-note@+3 {{candidate template ignored: requirement 'IsInt<char>::value' was not satisfied [with T = char]}}
template <class T,
          std::enable_if_t<AlwaysTrue<T>::value && IsInt<T>::value, int> = 0>
void via_alias(T);

// expected-note@+4 {{candidate template ignored: requirement 'IsInt<char>::value' was not satisfied [with T = char]}}
template <class T,
          typename std::enable_if<AlwaysTrue<T>::value && IsInt<T>::value,
                                  int>::type = 0>
void via_typename(T);

void test() {
  via_alias('x');    // expected-error {{no matching function}}
  via_typename('x'); // expected-error {{no matching function}}
}
} // namespace emitted_overload

namespace emitted_explicit_arg {
// expected-note@+4 {{candidate template ignored: failed requirement 'IsInt<char>::value'; 'enable_if' cannot be used to disable this declaration for template parameter 'N'}}
template <class T,
          typename std::enable_if<AlwaysTrue<T>::value && IsInt<T>::value,
                                  int>::type N>
void via_typename();

// expected-note@+3 {{candidate template ignored: failed requirement 'IsInt<char>::value'; 'enable_if' cannot be used to disable this declaration for template parameter 'N'}}
template <class T,
          std::enable_if_t<AlwaysTrue<T>::value && IsInt<T>::value, int> N>
void via_alias();

void test() {
  via_typename<CharAlias, 0>(); // expected-error {{no matching function}}
  via_alias<CharAlias, 0>();    // expected-error {{no matching function}}
}
} // namespace emitted_explicit_arg

namespace emitted_static_assert {
static_assert(AlwaysTrue<CharAlias>::value && IsInt<CharAlias>::value, "msg");
// expected-error@-1 {{static assertion failed due to requirement 'IsInt<char>::value': msg}}
} // namespace emitted_static_assert

#if __cplusplus >= 202002L
namespace emitted_concepts {
template <class T>
concept HasTypename = requires {
  typename std::enable_if<AlwaysTrue<T>::value &&
                          IsInt<T>::value>::type; // #has_typename
};

template <class T>
concept HasAlias = requires {
  typename std::enable_if_t<AlwaysTrue<T>::value && IsInt<T>::value>;
};

template <class T>
concept AtomicTypename =
    typename std::enable_if<AlwaysTrue<T>::value &&
                            IsInt<T>::value, bool>::type(true); // #atomic_tn

template <class T>
concept AtomicAlias =
    std::enable_if_t<AlwaysTrue<T>::value && IsInt<T>::value, bool>(true);

static_assert(HasTypename<CharAlias>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'CharAlias' (aka 'char') does not satisfy 'HasTypename'}}
// expected-note@#has_typename {{because 'typename std::enable_if<AlwaysTrue<T>::value && IsInt<T>::value>::type' would be invalid: failed requirement 'IsInt<char>::value'; 'enable_if' cannot be used to disable this declaration}}

static_assert(HasAlias<CharAlias>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'CharAlias' (aka 'char') does not satisfy 'HasAlias'}}
// expected-note@#enable_if_t {{because 'typename std::enable_if_t<AlwaysTrue<T>::value && IsInt<T>::value>' would be invalid: failed requirement 'IsInt<char>::value'; 'enable_if' cannot be used to disable this declaration}}

static_assert(AtomicTypename<CharAlias>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'CharAlias' (aka 'char') does not satisfy 'AtomicTypename'}}
// expected-note@#atomic_tn {{because substituted constraint expression is ill-formed: failed requirement 'IsInt<char>::value'; 'enable_if' cannot be used to disable this declaration}}

static_assert(AtomicAlias<CharAlias>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'CharAlias' (aka 'char') does not satisfy 'AtomicAlias'}}
// expected-note@#enable_if_t {{because substituted constraint expression is ill-formed: failed requirement 'IsInt<char>::value'; 'enable_if' cannot be used to disable this declaration}}
} // namespace emitted_concepts
#endif
