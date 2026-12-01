// RUN: %clang_cc1 -std=c++98 -fsyntax-only -verify -Wc++11-compat %s

#define ID(x) x
#define DISCARD(x)
#define EXPAND_AND_DISCARD(x) DISCARD(x)

#define constexpr const
constexpr int x = 0;
#undef constexpr

#define constexpr constexpr
int constexpr; // expected-warning {{'constexpr' is a keyword in C++11}}
namespace repeated {
int constexpr; // already diagnosed in this TU
}
#undef constexpr

#define NOEXCEPT noexcept
EXPAND_AND_DISCARD(NOEXCEPT)
int ID(NOEXCEPT); // expected-warning {{'noexcept' is a keyword in C++11}}

int ID(alignas); // expected-warning {{'alignas' is a keyword in C++11}}
