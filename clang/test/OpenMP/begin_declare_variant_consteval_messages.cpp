// RUN: %clang_cc1 -triple x86_64-unknown-unknown -fopenmp -std=c++20 -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -fopenmp-simd -std=c++20 -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -fopenmp -std=c++23 -verify %s

// Calls to consteval functions defined in an `omp begin declare variant` region
// are dispatched to the variant and diagnosed like the same code without the
// pragma (namespace control).
namespace control {
struct S {
  int *p = new int(42); // expected-note {{heap allocation performed here}}
  consteval S foo() const { return S{}; }
};

consteval const S &bar(const S &&s) { return s; }

void baz() {
  constexpr S s{nullptr};
  {
    S s1 = S().foo(); // expected-error {{call to consteval function 'control::S::foo' is not a constant expression}} \
                      // expected-note {{pointer to heap-allocated object is not a constant expression}}
  }
  {
    S s2 = bar(S()); // expected-error {{call to consteval function 'control::bar' is not a constant expression}} \
                     // expected-note {{reference to temporary is not a constant expression}} \
                     // expected-note {{temporary created here}}
  }
}
} // namespace control

consteval int declared_before();
int plain_before();

// GH231182: the region is intentionally not closed.
#pragma omp begin declare variant match(implementation = {vendor(llvm)})

struct S {
  int *p = new int(42); // expected-note {{heap allocation performed here}}
  consteval S foo() const { return S{}; }
};

consteval const S &bar(const S &&s) { return s; }

void baz() {
  constexpr S s{nullptr};
  {
    S s1 = S().foo(); // expected-error {{call to consteval function 'S::foo' is not a constant expression}} \
                      // expected-note {{pointer to heap-allocated object is not a constant expression}}
  }
  {
    S s2 = bar(S()); // expected-error {{call to consteval function 'bar' is not a constant expression}} \
                     // expected-note {{reference to temporary is not a constant expression}} \
                     // expected-note {{temporary created here}}
  }
}

namespace nested {
struct S {
  int *p = new int(42); // expected-note 2 {{allocation performed here was not deallocated}}
};
consteval S make() { return S{}; }
consteval int use(const S &s) { return s.p ? 1 : 0; }
consteval int id(int x) { return x; }

void test() {
  int k1 = use(make()); // expected-error {{call to consteval function 'nested::use' is not a constant expression}}
  int k2 = id(id(1));
  int k3 = id(use(make())); // expected-error {{call to consteval function 'nested::id' is not a constant expression}}
}
} // namespace nested

consteval int declared_before() { return 2; }
consteval int plain_before() { int *p = new int(1); return *p; } // expected-note {{allocation performed here was not deallocated}}

namespace mixed {
consteval int k(int x) { return x; }
int g() { return k(plain_before()); } // expected-error {{call to consteval function 'mixed::k' is not a constant expression}}
} // namespace mixed

namespace valid {
consteval int f() { return 1; }
int g() { return f(); }
int h() { return declared_before(); }

struct D {
  int v;
  constexpr ~D() {}
};
consteval int get(const D &d) { return d.v; }
int cleanups() { return get(D{3}); }

struct L {
  int v;
  constexpr ~L() {}
};
consteval L mkl() { return {2}; }
int class_ret() { return mkl().v; }

int with_default(int x = f()) { return x; }
struct N {
  int v = f();
};
int defaults() { return with_default() + N{}.v; }

int unevaluated() { return sizeof(decltype(f())) + noexcept(f()); }
} // namespace valid

#if __cplusplus >= 202302L
namespace cxx23 {
consteval int f() { return 1; }
constexpr int g() {
  if consteval {
    return f();
  } else {
    return 0;
  }
}
static_assert(g() == 1);
int (*p)() = +[] { return f(); };
} // namespace cxx23
#endif
