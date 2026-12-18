// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 -include %s %s
// RUN: %clang_cc1 -emit-pch -std=c++20 -o %t.pch %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++20 -include-pch %t.pch %s

#ifndef HEADER_INCLUDED
#define HEADER_INCLUDED

template <class A, class B> struct Pair {};
template <class T, class U> concept Same = __is_same(T, U);

template <class T>
concept ReqType = requires { typename T::nonexistent; };

template <class T>
concept ReqAdd = requires(const T &a, const T &b) { a + b; };

template <class T>
concept ReqMember = requires(const T &a) { a.nonexistent(); };

template <class T>
concept ReqRet = requires(const T &a) {
  { a } -> Same<typename T::nonexistent>;
};

template <class T>
concept ReqParam = requires(typename T::nonexistent x) { x; };

template <class T>
concept Atomic = sizeof(typename T::nonexistent) > 0;

template <class T>
concept Nested = requires {
  requires sizeof(typename T::nonexistent) > 0;
};

template <class T>
concept Disj = ReqType<T> || Atomic<T>;

// Exercises ak_std_string (template argument bindings text) and
// areSFINAENotesDiscarded (dropped notes from DiagnoseUnsatisfiedConstraint
// when Box<T> fails inside a requires-expression's SFINAETrap).
template <class T>
  requires Atomic<T>
struct Box {};
template <class T>
concept ReqBox = requires { typename Box<T>; };

// Exercises ak_c_string ("[]" in err_ovl_ambiguous_oper_binary).
struct AmbigSub {
  void operator[](long);
  void operator[](double);
};
template <class T>
concept ReqSub = requires(T &s) { s[0]; };

// Wrap each failing concept in a non-dependent compound requirement inside a
// dependent static_assert. Unlike a bare ConceptSpecializationExpr (which
// TreeTransform always rebuilds), TransformExprRequirement reuses a
// non-dependent ExprRequirement as-is, so RUN 2 serializes the deferred
// diagnostics into the PCH and RUN 3 diagnoses the deserialized records.
using Small = Pair<int, char>;
template <class T> struct PchCheckReqType {
  static_assert(requires { { Small() } -> ReqType; } && sizeof(T) > 0);
};
template <class T> struct PchCheckAtomic {
  static_assert(requires { { Small() } -> Atomic; } && sizeof(T) > 0);
};
template <class T> struct PchCheckNested {
  static_assert(requires { { Small() } -> Nested; } && sizeof(T) > 0);
};

#else // HEADER_INCLUDED

// Discarded concept and requires-expression substitution failures must not
// eagerly stringify diagnostics containing huge substituted types. This is a
// compile-time/memory regression guard: depth 22 completes in milliseconds when
// deferred, and would take many seconds and hundreds of MiB if formatted
// eagerly.
namespace deep_discarded {
// Use a TU-local template so the -include-pch run does not hit unrelated
// O(2^N) PCH specialization hashing in TemplateArgumentHasher.
template <class A, class B> struct LocalPair {};
template <int N> struct Nest {
  using prev = typename Nest<N - 1>::type;
  using type = LocalPair<prev, prev>;
};
template <> struct Nest<0> {
  using type = int;
};
using Deep = typename Nest<22>::type;

static_assert(!ReqType<Deep>);
static_assert(!ReqAdd<Deep>);
static_assert(!ReqMember<Deep>);
static_assert(!ReqRet<Deep>);
static_assert(!ReqParam<Deep>);
static_assert(!Atomic<Deep>);
static_assert(!Nested<Deep>);
static_assert(!Disj<Deep>);

// Constrained candidate discarded in favor of a viable overload.
template <class T>
  requires ReqType<T>
int pick(const T &);
int pick(...);
int call_pick(const Deep &d) { return pick(d); }

// Disjunction whose second branch succeeds discards the first branch's failure.
template <class T>
concept DisjOk = Atomic<T> || true;
static_assert(DisjOk<Deep>);

// Discarded ak_std_string (Box<Small>) and ak_c_string (AmbigSub) failures.
static_assert(!ReqBox<Small>);
static_assert(!ReqSub<AmbigSub>);
} // namespace deep_discarded

// When a constraint failure is actually diagnosed, the deferred diagnostic is
// formatted on demand (including cached and PCH-round-tripped records).
namespace emitted {
static_assert(ReqType<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'ReqType'}}
// expected-note@12 {{because 'typename T::nonexistent' would be invalid: no type named 'nonexistent' in 'Pair<int, char>'}}

static_assert(ReqAdd<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'ReqAdd'}}
// expected-note@15 {{because 'a + b' would be invalid: invalid operands to binary expression ('const Small' (aka 'const Pair<int, char>') and 'const Small')}}

static_assert(ReqRet<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'ReqRet'}}
// expected-note@22 {{because 'Same<expr-type, typename T::nonexistent>' would be invalid: no type named 'nonexistent' in 'Pair<int, char>'}}

static_assert(ReqParam<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'ReqParam'}}
// expected-note@26 {{because 'x' would be invalid: no type named 'nonexistent' in 'Pair<int, char>'}}

static_assert(Atomic<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'Atomic'}}
// expected-note@29 {{because substituted constraint expression is ill-formed: no type named 'nonexistent' in 'Pair<int, char>'}}

static_assert(Nested<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'Nested'}}
// expected-note@33 {{because 'sizeof(typename T::nonexistent) > 0' would be invalid: no type named 'nonexistent' in 'Pair<int, char>'}}

static_assert(ReqBox<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'ReqBox'}}
// expected-note@46 {{because 'typename Box<T>' would be invalid: constraints not satisfied for class template 'Box' [with T = Small]}}

static_assert(ReqSub<AmbigSub>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'AmbigSub' does not satisfy 'ReqSub'}}
// expected-note@54 {{because 's[0]' would be invalid: use of overloaded operator '[]' is ambiguous (with operand types 'AmbigSub' and 'int')}}

// Repeated diagnosis of a cached failed constraint still emits the note.
static_assert(Atomic<Small>);
// expected-error@-1 {{static assertion failed}}
// expected-note@-2 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'Atomic'}}
// expected-note@29 {{because substituted constraint expression is ill-formed: no type named 'nonexistent' in 'Pair<int, char>'}}

// Instantiate the PCH-defined templates to diagnose deserialized records.
PchCheckReqType<int> pch_req_type;
// expected-note@-1 {{in instantiation of template class 'PchCheckReqType<int>' requested here}}
// expected-error@63 {{static assertion failed}}
// expected-note@63 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'ReqType'}}
// expected-note@12 {{because 'typename T::nonexistent' would be invalid: no type named 'nonexistent' in 'Pair<int, char>'}}

PchCheckAtomic<int> pch_atomic;
// expected-note@-1 {{in instantiation of template class 'PchCheckAtomic<int>' requested here}}
// expected-error@66 {{static assertion failed}}
// expected-note@66 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'Atomic'}}
// expected-note@29 {{because substituted constraint expression is ill-formed: no type named 'nonexistent' in 'Pair<int, char>'}}

PchCheckNested<int> pch_nested;
// expected-note@-1 {{in instantiation of template class 'PchCheckNested<int>' requested here}}
// expected-error@69 {{static assertion failed}}
// expected-note@69 {{because 'Small' (aka 'Pair<int, char>') does not satisfy 'Nested'}}
// expected-note@33 {{because 'sizeof(typename T::nonexistent) > 0' would be invalid: no type named 'nonexistent' in 'Pair<int, char>'}}
} // namespace emitted

#endif // HEADER_INCLUDED
