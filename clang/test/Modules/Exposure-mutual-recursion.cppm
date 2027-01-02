// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify -DB_FIRST %s

export module M;
static void local() {}

// Checking b first can cache a negative result for b<0> while a<0> is
// still being checked. Both calls below should warn in either order.
#ifdef B_FIRST
template <int> inline void b();
template <int> inline void a();
#else
template <int> inline void a();
template <int> inline void b();
#endif

template <int N> inline void a() {
  if (N)
    b<0>();
  local();
}

template <int> inline void b() { a<0>(); }

inline void use() {
  a<0>(); // expected-warning {{TU local entity 'a<0>' is exposed}}
  b<0>(); // expected-warning {{TU local entity 'b<0>' is exposed}}
}
