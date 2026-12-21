// RUN: %clang_cc1 -std=c++26 -freflection -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++26 -freflection -fsyntax-only -verify %s -fexperimental-new-constant-interpreter

using info = decltype(^^int);
consteval bool is_type(info r) { return __builtin_meta_is_type(r); }
inline void *operator new(decltype(sizeof(0)), void *p) noexcept { return p; }

info null;
info r = ^^int;                 // expected-error {{non-constexpr variable 'r' cannot be initialized with a consteval-only value}}
                                // expected-note@-1 {{a reflection is a consteval-only value}}
constexpr info cr = ^^int;      // #cr
static_assert(is_type(cr));
bool b = is_type(^^int);        // The reflection does not escape the immediate invocation.

struct S {
  static constexpr info sr = ^^int;
  info m;
};
S s1{};
S s2{^^int};                    // expected-error {{non-constexpr variable 's2' cannot be initialized with a consteval-only value}}
                                // expected-note@-1 {{a reflection is a consteval-only value}}

template <class T> constexpr info refl() { return ^^int; } // #refl
static_assert(refl<void>() == ^^int);

template <info R> constexpr bool check() { return R == ^^int; }
static_assert(check<^^int>());
template <info R> bool check_runtime() { return R == info{}; } // expected-error {{cannot use template parameter 'R' holding a consteval-only value outside of an immediate function context}} \
                                                               // expected-note {{a reflection is a consteval-only value}}
bool c1 = check_runtime<info{}>();
bool c2 = check_runtime<^^int>();  // expected-note {{in instantiation of function template specialization}}
template <info R> constexpr bool is_null_reflection() { return R == info{}; } // #is_null_reflection
auto c3 = &is_null_reflection<^^int>; // expected-error {{non-constexpr variable 'c3' cannot be initialized with a consteval-only value}}
                                      // expected-note@#is_null_reflection {{the address of immediate function 'is_null_reflection<^^int>' is a consteval-only value}}
                                      // expected-note@#is_null_reflection {{'is_null_reflection<^^int>' is an immediate function because its body uses 'R', which holds a consteval-only value}}
consteval info id(info r) { return r; }
template <info R> bool nested() { return is_type(id(R)) && is_type(R); }
bool c4 = nested<^^int>();
template <info R> bool single() { return is_type(R); }
bool c8 = single<^^int>();
bool single_reflection() { return is_type(^^int); }
template <info R> constexpr bool escalates(int x) { // #escalates
  static_assert(R != info{});
  info y = R; // #escalates-use
  return x;
}
auto c5 = &escalates<^^int>; // expected-error {{non-constexpr variable 'c5' cannot be initialized with a consteval-only value}}
                             // expected-note@#escalates {{the address of immediate function 'escalates<^^int>' is a consteval-only value}}
                             // expected-note@#escalates-use {{'escalates<^^int>' is an immediate function because its body uses 'R', which holds a consteval-only value}}
template <info R> constexpr bool checked(int x) {
  static_assert(R != info{});
  return x;
}
auto c6 = &checked<^^int>;
template <class T> constexpr bool reflects(int x) { // #reflects
  static_assert(^^int != info{});
  info y = ^^int; // #reflects-use
  return x;
}
auto c7 = &reflects<int>; // expected-error {{non-constexpr variable 'c7' cannot be initialized with a consteval-only value}}
                          // expected-note@#reflects {{the address of immediate function 'reflects<int>' is a consteval-only value}}
                          // expected-note@#reflects-use {{'reflects<int>' is an immediate function because its body contains a reflection}}

template <class T> constexpr bool variable_template = sizeof(T) && ^^int == ^^int;
static_assert(variable_template<int>);
struct VT {
  template <class T> static constexpr bool member = sizeof(T) && ^^int == ^^int;
};
static_assert(VT::member<int>);

struct Bytes { unsigned char b[sizeof(info)]; };
constexpr Bytes bc = __builtin_bit_cast(Bytes, info{}); // expected-error {{constexpr variable 'bc' must be initialized by a constant expression}}
                                                        // expected-note@-1 {{bit_cast from a reflection type is not allowed in a constant expression}}

info runtime(info a) {
  info x{};
  bool z = a == x;
  auto y = ^^int;               // expected-error {{reflection cannot be used outside of an immediate function context}}
  auto v = cr;                  // expected-error {{cannot use variable 'cr' holding a consteval-only value outside of an immediate function context}}
                                // expected-note@#cr {{declared here}}
                                // expected-note@#cr {{a reflection is a consteval-only value}}
  auto w = refl<int>();         // expected-error {{call to immediate function 'refl<int>' produces a consteval-only value outside of an immediate function context}}
                                // expected-note@#refl {{'refl<int>' is an immediate function because its body contains a reflection}}
                                // expected-note@-2 {{a reflection is a consteval-only value}}
  constexpr info l = ^^int;
  static_assert(l == cr);
  return x;
}

consteval info immediate() {
  info x = ^^int;
  return x;
}

namespace parameters {
constexpr bool is_null_constexpr(info r) { return r == info(); }
consteval bool is_null_consteval(info r) { return r == info(); }
void g() {
  bool from_var = is_null_constexpr(cr);          // expected-error {{cannot use variable 'cr' holding a consteval-only value outside of an immediate function context}}
                                                  // expected-note@#cr {{declared here}}
                                                  // expected-note@#cr {{a reflection is a consteval-only value}}
  bool from_var_ok = is_null_consteval(cr);
  bool from_refl = is_null_constexpr(^^char);     // expected-error {{reflection cannot be used outside of an immediate function context}}
  bool from_refl_ok = is_null_consteval(^^char);
}
} // namespace parameters

namespace default_initializers {
// Diagnosed because of the use in f().
constexpr bool is_null(info r = ^^int) { return r == info(); } // expected-error {{reflection cannot be used outside of an immediate function context}}
bool f() { return is_null(); }
consteval bool g() { return is_null(); }

struct A { info r = ^^int; }; // #A
void h() { A a; } // expected-error {{call to immediate function 'default_initializers::A::A' produces a consteval-only value outside of an immediate function context}}
                  // expected-note@#A {{'A' is an immediate constructor because the default initializer of 'r' contains a reflection}}
                  // expected-note@-2 {{a reflection is a consteval-only value}}
consteval bool k() { A a; return a.r == ^^int; }
} // namespace default_initializers

namespace members {
struct Box { info contents; };
constexpr Box original = {^^double};
constexpr Box copy = original;
constexpr Box from_lambda = [] { return original; }();
static_assert((copy.contents == ^^double) && (from_lambda.contents == ^^double));
constexpr const Box &bound = Box{^^float};

struct Probe {
  info target;
  template <int N> constexpr int weight() const { return N; }
  template <int N> constexpr bool targets_double() const { return N && target == ^^double; } // #targets_double
};
auto weight_ptr = &Probe::weight<1>;
auto targets_ptr = &Probe::targets_double<1>; // expected-error {{non-constexpr variable 'targets_ptr' cannot be initialized with a consteval-only value}}
                                              // expected-note@#targets_double {{the address of immediate function 'targets_double<1>' is a consteval-only value}}
                                              // expected-note@#targets_double {{'targets_double<1>' is an immediate function because its body contains a reflection}}
constexpr auto targets_cptr = &Probe::targets_double<1>;
} // namespace members

namespace globals {
union Storage {
  int count;
  info refl;
};
Storage with_count{.count = 1};
Storage with_null{.refl = info()};
Storage with_type{.refl = ^^int};  // expected-error {{non-constexpr variable 'with_type' cannot be initialized with a consteval-only value}}
                                   // expected-note@-1 {{a reflection is a consteval-only value}}
} // namespace globals

namespace pointers {
constexpr info kinds[] = {^^int, ^^char}; // #kinds
constexpr const info *kinds_end = kinds + 2;
const info *runtime_end = kinds_end;         // expected-error {{non-constexpr variable 'runtime_end' cannot be initialized with a consteval-only value}}
                                             // expected-note@#kinds {{the address of 'kinds' is a consteval-only value}}
} // namespace pointers

namespace subobjects {
struct Entry { info type; int weight; };
constexpr Entry entry = {^^long, 3}; // #entry
constexpr const int &weight_ref = entry.weight;
const int &weight_rt_ref = entry.weight;        // expected-error {{non-constexpr variable 'weight_rt_ref' cannot be initialized with a consteval-only value}}
                                                // expected-note@#entry {{the address of 'entry' is a consteval-only value}}
int weight_copy = entry.weight;                 // Constant initialization.
int read_weight() {
  // The id-expression entry is an immediate constant expression, even though
  // the value read is not consteval-only.
  return entry.weight; // expected-error {{cannot use variable 'entry' holding a consteval-only value outside of an immediate function context}}
                       // expected-note@#entry {{declared here}}
                       // expected-note@#entry {{a reflection is a consteval-only value}}
}
constexpr auto [entry_type, entry_weight] = Entry{^^long, 3}; // #bindings
int read_binding() { return entry_weight; } // expected-error {{cannot use variable '[entry_type, entry_weight]' holding a consteval-only value outside of an immediate function context}}
                                            // expected-note@#bindings {{declared here}}
                                            // expected-note@#bindings {{a reflection is a consteval-only value}}
} // namespace subobjects

namespace example1 {
// C++26 [expr.const.const] Example 1, continued
template <auto V> struct C {};
auto d = ^^int;       // expected-error {{non-constexpr variable 'd' cannot be initialized with a consteval-only value}}
                      // expected-note@-1 {{a reflection is a consteval-only value}}
auto e = C<^^char>();
} // namespace example1

namespace example2 {
// C++26 [expr.const.const] Example 2, removed by P4101R1: Derived is no longer a
// consteval-only type.
struct Base {};
struct Derived : Base { info r; };
consteval const Base &fn(const Derived &derived) { return derived; }
constexpr Derived obj{.r = ^^int};
constexpr const Derived &d = obj;
constexpr const Base &b = fn(obj);
} // namespace example2

namespace example3 {
// C++26 [expr.const.imm] Example 3
consteval info refl() { return ^^int; }
template <auto F>
constexpr void ex() { // #ex
  auto x = F(); // #ex-call
}
// FIXME: The reason should be that F() is an immediate constant expression;
// calls through a pointer to an immediate function are not treated as
// immediate invocations.
auto p = &ex<refl>; // expected-error {{non-constexpr variable 'p' cannot be initialized with a consteval-only value}}
                    // expected-note@#ex {{the address of immediate function 'ex<&example3::refl>' is a consteval-only value}}
                    // expected-note@#ex-call {{'ex<&example3::refl>' is an immediate function because its body evaluates the address of a consteval function 'refl'}}
} // namespace example3

namespace section4 {
// P4101R1 section 4
constexpr info r = ^^int;         // #section4-r
const info *p = &r;               // expected-error {{non-constexpr variable 'p' cannot be initialized with a consteval-only value}}
                                  // expected-note@#section4-r {{the address of 'r' is a consteval-only value}}
constexpr const info *q = &r;

template <class T> struct span {
  T *data;
  decltype(sizeof(0)) size;
  template <decltype(sizeof(0)) N>
  constexpr span(T (&a)[N]) : data(a), size(N) {}
};
constexpr info arr[] = {^^int, ^^char};
constexpr span<const info> s = arr;

const void *vp = (const void *)&r; // expected-error {{non-constexpr variable 'vp' cannot be initialized with a consteval-only value}}
                                   // expected-note@#section4-r {{the address of 'r' is a consteval-only value}}
} // namespace section4

namespace section4_1 {
// P4101R1 section 4.1
struct S;
void f(S *);
struct S { info x; };
} // namespace section4_1

namespace section4_2 {
// P4101R1 section 4.2
struct S { info r; };
info a;
S b;
void normal() {
  info c;
  S d;
}

constexpr info r = ^^int; // #section4_2-r
void normal2() {
  a = info();
  a = ^^int;              // expected-error {{reflection cannot be used outside of an immediate function context}}
  a = r;                  // expected-error {{cannot use variable 'r' holding a consteval-only value outside of an immediate function context}}
                          // expected-note@#section4_2-r {{declared here}}
                          // expected-note@#section4_2-r {{a reflection is a consteval-only value}}
  (void)(a == a);         // expected-warning {{self-comparison always evaluates to true}}
  (void)(a == ^^int);     // expected-error {{reflection cannot be used outside of an immediate function context}}
  (void)(a == r);         // expected-error {{cannot use variable 'r' holding a consteval-only value outside of an immediate function context}}
                          // expected-note@#section4_2-r {{declared here}}
                          // expected-note@#section4_2-r {{a reflection is a consteval-only value}}
  new (&a) info();
  new (&a) info(^^int);   // expected-error {{reflection cannot be used outside of an immediate function context}}
  (void)S{};
  (void)S{.r = {}};
  (void)S{.r = ^^int};    // expected-error {{reflection cannot be used outside of an immediate function context}}
}
} // namespace section4_2

namespace section4_3 {
// P4101R1 section 4.3
info null;
info type = ^^int;         // expected-error {{non-constexpr variable 'type' cannot be initialized with a consteval-only value}}
                           // expected-note@-1 {{a reflection is a consteval-only value}}
void f(info) {}
info g(info r) { return r; }
constexpr info r = ^^int;  // #section4_3-r
const info *p = &r;        // expected-error {{non-constexpr variable 'p' cannot be initialized with a consteval-only value}}
                           // expected-note@#section4_3-r {{the address of 'r' is a consteval-only value}}

template <class T, class U> struct variant {
  union {
    T t;
    U u;
  };
  int index;
  constexpr variant(T t) : t(t), index(0) {}
  constexpr variant(U u) : u(u), index(1) {}
};
auto v = variant<info, int>(42);
struct C { const info *p; };
auto c = C{.p = nullptr};
} // namespace section4_3
