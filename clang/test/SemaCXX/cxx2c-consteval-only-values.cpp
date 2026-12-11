// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -std=c++2c -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++2c -fsyntax-only -verify %s -fexperimental-new-constant-interpreter

consteval int plus1(int x) { return x + 1; } // #plus1
template <auto V> struct C {};

namespace example1 {
// C++26 [expr.const.const] Example 1
auto a = plus1;           // expected-error {{non-constexpr variable 'a' cannot be initialized with a consteval-only value}}
                          // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
constexpr auto b = plus1;
auto c = C<plus1>();
static_assert(b(1) == 2);
} // namespace example1

namespace example4 {
// C++26 [expr.const.imm] Example 4
consteval int id(int x) { return x; }
template <auto F>
constexpr auto apply_to(int i) { return F(i); } // #apply_to
// FIXME: The reason should be that F(i) is not a constant expression; calls
// through a pointer to an immediate function are not treated as immediate
// invocations.
auto p = &apply_to<id>; // expected-error {{non-constexpr variable 'p' cannot be initialized with a consteval-only value}}
                        // expected-note@#apply_to {{the address of immediate function 'apply_to<&example4::id>' is a consteval-only value}}
                        // expected-note@#apply_to {{'apply_to<&example4::id>' is an immediate function because its body evaluates the address of a consteval function 'id'}}
} // namespace example4

namespace section4_2 {
// P4101R1 section 4.2
consteval auto f() -> void {} // #section4_2-f
auto g() -> void {}
void (*p)();
auto normal_func() -> void {
  (void)(p == p);  // expected-warning {{self-comparison always evaluates to true}}
  (void)(p == &f); // expected-error {{cannot take address of consteval function 'f' outside of an immediate invocation}}
                   // expected-note@#section4_2-f {{declared here}}
  p = &g;
  p = &f;          // expected-error {{cannot take address of consteval function 'f' outside of an immediate invocation}}
                   // expected-note@#section4_2-f {{declared here}}
}
} // namespace section4_2

namespace immediate_objects {
constexpr auto p = &plus1;               // #p
constexpr auto const *q = &p;
auto const *r = &p;                      // expected-error {{non-constexpr variable 'r' cannot be initialized with a consteval-only value}}
                                         // expected-note@#p {{the address of 'p' is a consteval-only value}}
static_assert((*q)(1) == 2);

constexpr int (*null)(int) = nullptr;
int (*n)(int) = null;
struct S { int (*fp)(int); };
S s1 = {};
S s2 = {plus1};                          // expected-error {{non-constexpr variable 's2' cannot be initialized with a consteval-only value}}
                                         // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}

struct Node { const Node *next; int (*fp)(int); };
extern const Node n2;
constexpr Node n1 = {&n2, nullptr}; // #n1
constexpr Node n2 = {&n1, plus1};   // #n2
int use_n1() { return n1.next->fp(1); }  // expected-error {{cannot use variable 'n1' holding a consteval-only value outside of an immediate function context}}
                                         // expected-note@#n1 {{declared here}}
                                         // expected-note@#n2 {{the address of 'n2' is a consteval-only value}}

extern const Node n4;
constexpr Node n3 = {&n4, nullptr}; // #n3
int early() { return n3.next ? 1 : 0; }
constexpr Node n4 = {&n3, plus1};   // #n4
int late() { return n3.next->fp(1); } // expected-error {{cannot use variable 'n3' holding a consteval-only value outside of an immediate function context}}
                                      // expected-note@#n3 {{declared here}}
                                      // expected-note@#n4 {{the address of 'n4' is a consteval-only value}}

consteval auto get() { return plus1; }
constexpr const auto &t = get(); // #t
static_assert(t(1) == 2);
int use_t() { return t(1); } // expected-error {{cannot use variable 't' holding a consteval-only value outside of an immediate function context}}
                             // expected-note@#t {{declared here}}
                             // expected-note@#t {{the address of this temporary object is a consteval-only value}}
} // namespace immediate_objects

namespace references {
const auto &cr = plus1;     // expected-error {{non-constexpr variable 'cr' cannot be initialized with a consteval-only value}}
                            // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
constexpr auto &ok = plus1;
int f() { return ok(1); }   // expected-error {{cannot use variable 'ok' holding a consteval-only value outside of an immediate function context}}
                            // expected-note@-2 {{declared here}}
                            // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
} // namespace references

namespace immediate_invocations {
consteval auto pick() { return plus1; }
constexpr auto picked = pick();
consteval int apply41(int (*fn)(int)) { return fn(41); }

void f() {
  auto direct = pick();           // expected-error {{call to consteval function 'immediate_invocations::pick' produces a consteval-only value outside of an immediate function context}}
                                  // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
  int nested = apply41(pick());   // pick() is a subexpression of an immediate invocation.
  int through = apply41(picked);
  constexpr auto local = pick();
  static_assert(local(1) == 2);
}
} // namespace immediate_invocations

namespace member_pointers {
struct A {
  consteval int f() const { return 42; } // #A_f
};
constexpr auto pm = &A::f;
static_assert((A{}.*pm)() == 42);
auto bad = &A::f;          // expected-error {{non-constexpr variable 'bad' cannot be initialized with a consteval-only value}}
                           // expected-note@#A_f {{the address of consteval function 'f' is a consteval-only value}}
} // namespace member_pointers

namespace static_members {
struct S {
  static constexpr auto p = plus1; // #S_p
  static constexpr int v = p(1);
};
static_assert(S::p(1) == 2);
int f(S s) { return s.p(1); }      // expected-error {{cannot use variable 'p' holding a consteval-only value outside of an immediate function context}}
                                   // expected-note@#S_p {{declared here}}
                                   // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
template <class T> constexpr int member_use(T s) { return s.p(1); } // #member_use
static_assert(member_use(S{}) == 2);
auto mu = &member_use<S>; // expected-error {{non-constexpr variable 'mu' cannot be initialized with a consteval-only value}}
                          // expected-note@#member_use {{the address of immediate function 'member_use<static_members::S>' is a consteval-only value}}
consteval int call(int (*fp)(int)) { return fp(1); }
int nested(S s) { return call(s.p) + call(s.p); }
} // namespace static_members

namespace template_parameter_objects {
struct S { int (*fp)(int); };
template <S V> constexpr int call(int x) { return V.fp(x); }
template <S V> int call_runtime() { return V.fp(1); } // expected-error {{cannot use template parameter object}}
                                                      // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
static_assert(call<S{plus1}>(1) == 2);
int x = call_runtime<S{plus1}>(); // expected-note {{in instantiation of function template specialization}}
int y = call_runtime<S{nullptr}>();
template <S V> constexpr const S *addr = &V;
auto pa = addr<S{plus1}>; // expected-error {{non-constexpr variable 'pa' cannot be initialized with a consteval-only value}}
                          // expected-note@-1 {{the address of '<template param S{&plus1}>' is a consteval-only value}}
} // namespace template_parameter_objects

namespace substituted_values {
constexpr int (*fns[2])(int) = {plus1, plus1}; // #fns
template <int (*const *P)(int)> int deref() { return (*P)(1); } // expected-error {{cannot use template parameter 'P' holding a consteval-only value outside of an immediate function context}}
                                                                // expected-note@#fns {{the address of 'fns' is a consteval-only value}}
int a = deref<&fns[1]>(); // expected-note {{in instantiation of function template specialization}}

struct Base { consteval int twice(int x) const { return 2 * x; } };
struct Derived : Base {};
template <int (Derived::*M)(int) const> constexpr int call_mp() { return (Derived{}.*M)(21); } // #call_mp
static_assert(call_mp<static_cast<int (Derived::*)(int) const>(&Base::twice)>() == 42);
auto c = &call_mp<static_cast<int (Derived::*)(int) const>(&Base::twice)>; // expected-error {{non-constexpr variable 'c' cannot be initialized with a consteval-only value}}
                                                                           // expected-note@#call_mp {{the address of immediate function 'call_mp<&Base::twice>' is a consteval-only value}}
                                                                           // expected-note@#call_mp {{'call_mp<&Base::twice>' is an immediate function because its body uses 'M', which holds a consteval-only value}}
} // namespace substituted_values

namespace templates {
template <auto Fn> struct Holder { static constexpr auto stored = Fn; };
template <auto Value> constexpr auto copy_of = Value;
struct Callback { int (*fn)(int); };
constexpr auto from_member = Holder<plus1>::stored;
auto from_member_rt = Holder<plus1>::stored;                  // expected-error {{non-constexpr variable 'from_member_rt' cannot be initialized with a consteval-only value}}
                                                              // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
constexpr Callback from_variable = copy_of<Callback{plus1}>;
Callback from_variable_rt = copy_of<Callback{plus1}>;         // expected-error {{non-constexpr variable 'from_variable_rt' cannot be initialized with a consteval-only value}}
                                                              // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
static_assert(from_member(1) == 2 && from_variable.fn(2) == 3);

template <auto Fn> struct Apply {
  static int at_runtime(int v) { return Fn(v); } // expected-error {{cannot take address of consteval function 'plus1' outside of an immediate invocation}}
                                                 // expected-note@#plus1 {{declared here}}
  static constexpr int escalating(int v) { return Fn(v); } // #escalating
};
int applied = Apply<plus1>::at_runtime(1); // expected-note {{in instantiation of member function}}
auto escalating_rt = Apply<plus1>::escalating; // expected-error {{non-constexpr variable 'escalating_rt' cannot be initialized with a consteval-only value}}
                                               // expected-note@#escalating {{the address of immediate function 'escalating' is a consteval-only value}}
                                               // expected-note@#escalating {{'escalating' is an immediate function because its body evaluates the address of a consteval function 'plus1'}}
} // namespace templates

namespace escalation {
constexpr auto p = plus1;
template <class T> constexpr int use(T x) { return p(x); } // #use
int a = use(1);
int b(int x) {
  return use(x); // expected-error {{call to immediate function 'escalation::use<int>' is not a constant expression}}
                 // expected-note@#use {{'use<int>' is an immediate function because its body uses 'p', which holds a consteval-only value}}
                 // expected-note@-2 {{function parameter 'x' with unknown value cannot be used in a constant expression}}
                 // expected-note@-4 {{declared here}}
}

consteval auto get() { return plus1; }
template <class T> constexpr auto get_tpl() { return get(); } // #get_tpl
void c() {
  auto c = get_tpl<int>(); // expected-error {{call to immediate function 'escalation::get_tpl<int>' produces a consteval-only value outside of an immediate function context}}
                           // expected-note@#get_tpl {{'get_tpl<int>' is an immediate function because its body contains a call to a consteval function 'get' that produces a consteval-only value}}
                           // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}
}
auto c2 = get_tpl<int>(); // expected-error {{non-constexpr variable 'c2' cannot be initialized with a consteval-only value}}
                          // expected-note@#plus1 {{the address of consteval function 'plus1' is a consteval-only value}}

struct Holder {
  int (*fp)(int);
  consteval Holder(int (*p)(int)) : fp(p) {}
};
template <class T> constexpr auto make() { return Holder(plus1); } // #make
auto pm = &make<int>;    // expected-error {{non-constexpr variable 'pm' cannot be initialized with a consteval-only value}}
                         // expected-note@#make {{the address of immediate function 'make<int>' is a consteval-only value}}
                         // expected-note@#make {{'make<int>' is an immediate function because its body contains a call to a consteval constructor 'Holder' that produces a consteval-only value}}

auto lambda = [](int x) { return p(x); }; // The call operator escalates.
int e = lambda(1);

template <class T> constexpr int local(T x) {
  constexpr auto lp = plus1; // lp declares an immediate object; its
                             // initializer is an immediate function context.
  return x;
}
int f(int x) { return local(x); } // local<int> is not immediate.
} // namespace escalation

namespace constexpr_initializers {
template <class T> constexpr int value_dependent() {
  constexpr auto p = sizeof(T) ? plus1 : nullptr;
  return p(1);
}
static_assert(value_dependent<int>() == 2);

template <class T> constexpr int type_dependent() {
  constexpr T p = plus1;
  return p(1);
}
static_assert(type_dependent<int (*)(int)>() == 2);

template <class T> constexpr auto variable_template = static_cast<T>(plus1);
static_assert(variable_template<int (*)(int)>(1) == 2);

constexpr auto invalid = plus1 + 1; // expected-error {{arithmetic on a pointer to the function type 'int (int)'}} \
                                    // expected-error {{cannot take address of consteval function 'plus1' outside of an immediate invocation}}
                                    // expected-note@#plus1 {{declared here}}
} // namespace constexpr_initializers

namespace visit {
// P4101R1 section 4.4.1
template <class T, decltype(sizeof(0)) N> struct array {
  T elems[N];
  constexpr const T &operator[](decltype(sizeof(0)) i) const { return elems[i]; }
};
template <class T, class... U> array(T, U...) -> array<T, 1 + sizeof...(U)>;

template <class T, class U>
struct Variant {
    union {
        T t;
        U u;
    };
    int index;

    constexpr Variant(T t) : t(t), index(0) { }
    constexpr Variant(U u) : u(u), index(1) { }

    template <int I> requires (I < 2)
    constexpr auto get() const -> auto const& {
        if constexpr (I == 0) return t;
        else if constexpr (I == 1) return u;
    }
};

template <class R, class F, class V0, class V1>
struct binary_vtable_impl {
    template <int I, int J>
    static constexpr auto visit(F&& f, V0 const& v0, V1 const& v1) -> R {
        return f(v0.template get<I>(), v1.template get<J>());
    }

    static constexpr auto get_array() {
        return array{
            array{
                &visit<0, 0>,
                &visit<0, 1>
            },
            array{
                &visit<1, 0>,
                &visit<1, 1>
            }
        };
    }

    static constexpr array fptrs = get_array();
};

template <class R, class F, class V0, class V1>
constexpr auto visit(F&& f, V0 const& v0, V1 const& v1) -> R {
    using Impl = binary_vtable_impl<R, F, V0, V1>;
    return Impl::fptrs[v0.index][v1.index]((F&&)f, v0, v1);
}

consteval auto func(const Variant<int, long>& v1, const Variant<int, long>& v2) {
    return visit<int>([](auto x, auto y) consteval { return x + y; }, v1, v2);
}

static_assert(func(Variant<int, long>{42}, Variant<int, long>{1729}) == 1771);
int runtime(const Variant<int, long> &v1, const Variant<int, long> &v2) {
  return visit<int>([](auto x, auto y) { return x + y; }, v1, v2);
}
} // namespace visit

namespace not_fn {
// P4101R1 section 4.4.2
template <class F> struct not_fn_object {
  F f;
  constexpr bool operator()() const { return !f(); }
};
template <class F> constexpr not_fn_object<F> not_fn(F f) { return {f}; }
template <auto F> struct not_fn_constant {
  constexpr bool operator()() const { return !F(); }
};
template <auto F> constexpr not_fn_constant<F> not_fn() { return {}; }

consteval auto always_false() -> bool { return false; }

static_assert(not_fn(always_false)());
static_assert(not_fn<always_false>()());
} // namespace not_fn

namespace if_consteval {
constexpr auto p = plus1;
constexpr int f(int x) {
  if consteval {
    return p(x);
  }
  return x;
}
int g(int x) { return f(x); } // f is not an immediate function.
} // namespace if_consteval
