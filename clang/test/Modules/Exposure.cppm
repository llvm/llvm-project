// RUN: %clang_cc1 -std=c++20 %s -verify -fsyntax-only
export module M;
namespace {
class TULocalClass {};
}

template <typename T>
class Templ {};

class C {
    TULocalClass foo() { return TULocalClass(); } // expected-warning {{TU local entity 'TULocalClass' is exposed}}
private:
    TULocalClass Member; // expected-warning {{TU local entity 'TULocalClass' is exposed}}
};

static inline void its() {}
template<int> void g() { its(); }

void f0() {
    g<1>();
}

inline void f1() {
    g<1>(); // expected-warning {{TU local entity 'g<1>' is exposed}}
}

template <int> void recurse();
inline void before() {
    recurse<0>(); // expected-warning {{TU local entity 'recurse<0>' is exposed}}
}

// Each specialization leads back to the same template body. Without caching
// the exposure, the checker visits every permutation of these calls.
template <int N> void recurse() {
    if constexpr (N == 0) {
        recurse<1>();
        recurse<2>();
        recurse<3>();
        recurse<4>();
        recurse<5>();
        recurse<6>();
        recurse<7>();
        recurse<8>();
        recurse<9>();
    }
    its();
}

inline void after() {
    recurse<0>(); // expected-warning {{TU local entity 'recurse<0>' is exposed}}
    recurse<1>(); // expected-warning {{TU local entity 'recurse<1>' is exposed}}
}
