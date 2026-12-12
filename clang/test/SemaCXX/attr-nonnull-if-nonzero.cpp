// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s -fexperimental-new-constant-interpreter

#if !__has_cpp_attribute(gnu::nonnull_if_nonzero)
#error "expected gnu::nonnull_if_nonzero to be supported"
#endif

typedef __SIZE_TYPE__ size_t;
enum class Scoped { Zero, One };

struct S {
  S(void *p, size_t n) __attribute__((nonnull_if_nonzero(2, 3)));

  static void s(void *p, size_t n) __attribute__((nonnull_if_nonzero(1, 2)));

  void m(void *p, size_t n) __attribute__((nonnull_if_nonzero(2, 3)));
  [[gnu::nonnull_if_nonzero(2, 3)]] void operator()(void *p, size_t n);

  void this1(void *p, size_t n) __attribute__((nonnull_if_nonzero(1, 3))); // expected-error {{'nonnull_if_nonzero' attribute is invalid for the implicit this argument}}
  void this2(void *p, size_t n) __attribute__((nonnull_if_nonzero(2, 1))); // expected-error {{'nonnull_if_nonzero' attribute is invalid for the implicit this argument}}
  void bounds(void *p, size_t n) __attribute__((nonnull_if_nonzero(2, 4))); // expected-error {{'nonnull_if_nonzero' attribute parameter 2 is out of bounds}}

  void m3(void *p, size_t n, size_t m) __attribute__((nonnull_if_nonzero(2, 3, 4)));
  void this3(void *p, size_t n, size_t m) __attribute__((nonnull_if_nonzero(2, 3, 1))); // expected-error {{'nonnull_if_nonzero' attribute is invalid for the implicit this argument}}
  void bounds3(void *p, size_t n, size_t m) __attribute__((nonnull_if_nonzero(2, 3, 5))); // expected-error {{'nonnull_if_nonzero' attribute parameter 3 is out of bounds}}

  void explicit1(this S &self, void *p, size_t n) __attribute__((nonnull_if_nonzero(2, 3)));
  void explicit2(this S &self, void *p, size_t n) __attribute__((nonnull_if_nonzero(3, 2))); // expected-error {{'nonnull_if_nonzero' attribute only applies to pointer arguments}}
};

void by_scoped_enum(void *p, Scoped n) __attribute__((nonnull_if_nonzero(1, 2)));
void by_reference(int *const &p, size_t n) __attribute__((nonnull_if_nonzero(1, 2)));
void not_pointer1(decltype(nullptr) p, size_t n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute only applies to pointer arguments}}
void not_pointer2(int S::*p, size_t n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute only applies to pointer arguments}}
void not_integer1(void *p, bool n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer2(void *p, const size_t &n) __attribute__((nonnull_if_nonzero(1, 2))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void not_integer3(void *p, size_t n, bool m) __attribute__((nonnull_if_nonzero(1, 2, 3))); // expected-error {{'nonnull_if_nonzero' attribute argument may only refer to a function parameter of integer type}}
void defaulted(void *p = nullptr, size_t n = 4) __attribute__((nonnull_if_nonzero(1, 2)));
void defaulted3(void *p = nullptr, size_t n = 4, size_t m = 0) __attribute__((nonnull_if_nonzero(1, 2, 3)));

constexpr size_t Four = 4;

void test(S &s, void *p) {
  S s1(nullptr, 0);
  S s2(nullptr, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  S s3(p, 1);

  S::s(nullptr, 0);
  S::s(nullptr, Four); // expected-warning {{null passed to a callee that requires a non-null argument}}
  s.m(nullptr, 0);
  s.m(0, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  s.m(p, 1);
  s.m3(nullptr, 0, 1);
  s.m3(nullptr, 1, 0);
  s.m3(nullptr, 1, Four); // expected-warning {{null passed to a callee that requires a non-null argument}}
  s.m3(p, 1, 1);
  s(nullptr, 0);
  s(nullptr, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  s.explicit1(nullptr, 0);
  s.explicit1(nullptr, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}

  by_scoped_enum(nullptr, Scoped::Zero);
  by_scoped_enum(nullptr, Scoped::One); // expected-warning {{null passed to a callee that requires a non-null argument}}
  by_reference(nullptr, 0);
  by_reference(nullptr, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}

  defaulted(); // expected-warning {{null passed to a callee that requires a non-null argument}}
  defaulted(nullptr, 0);
  defaulted(p);
  defaulted3();
  defaulted3(nullptr, 4, 4); // expected-warning {{null passed to a callee that requires a non-null argument}}
}

template <typename T>
void typed(T *p, size_t n) __attribute__((nonnull_if_nonzero(1, 2)));
template <typename P, typename N>
void dependent(P p, N n) __attribute__((nonnull_if_nonzero(1, 2)));
template <typename P, typename N, typename M>
void dependent3(P p, N n, M m) __attribute__((nonnull_if_nonzero(1, 2, 3)));
template <typename... Ns>
void pack(void *p, Ns... ns) __attribute__((nonnull_if_nonzero(1, 2)));
template <typename... Ns>
void pack3(void *p, int n, Ns... ns) __attribute__((nonnull_if_nonzero(1, 2, 3)));
template <typename T>
void not_dependent(T t, int p, size_t n) __attribute__((nonnull_if_nonzero(2, 3))); // expected-error {{'nonnull_if_nonzero' attribute only applies to pointer arguments}}

template <int N>
void by_template_argument() {
  typed<int>(nullptr, N); // expected-warning {{null passed to a callee that requires a non-null argument}}
  dependent3<int *, int, int>(nullptr, 1, N); // expected-warning {{null passed to a callee that requires a non-null argument}}
}

void test_templates(int *ip) {
  typed<int>(nullptr, 0);
  typed<int>(nullptr, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  typed(ip, 1);

  dependent<int *, int>(nullptr, 0);
  dependent<int *, int>(nullptr, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  dependent(ip, 1);
  dependent(0, 1);
  dependent(nullptr, 1);
  dependent<int *, double>(nullptr, 1.0);
  dependent<int *, bool>(nullptr, true);

  dependent3<int *, int, long>(nullptr, 1, 0);
  dependent3<int *, int, long>(nullptr, 0, 1);
  dependent3<int *, int, long>(nullptr, 1, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  dependent3(ip, 1, 1);
  dependent3<int *, int, bool>(nullptr, 1, true);
  dependent3<int *, double, int>(nullptr, 1.0, 1);

  pack(nullptr);
  pack(nullptr, 0);
  pack(nullptr, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}
  pack3(nullptr, 1);
  pack3(nullptr, 1, 0);
  pack3(nullptr, 1, 1); // expected-warning {{null passed to a callee that requires a non-null argument}}

  by_template_argument<0>();
  by_template_argument<4>(); // expected-note {{in instantiation of function template specialization 'by_template_argument<4>' requested here}}
}

constexpr int in_constant(const void *p, int n) __attribute__((nonnull_if_nonzero(1, 2)));
constexpr int in_constant(const void *p, int n) { return n; }
static_assert(in_constant(nullptr, 1) == 1);
constexpr int Constant = in_constant(nullptr, 1);
int not_constant() { return in_constant(nullptr, 1); } // expected-warning {{null passed to a callee that requires a non-null argument}}
