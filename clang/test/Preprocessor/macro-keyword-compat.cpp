// RUN: split-file %s %t
// RUN: %clang_cc1 -std=c++98 -fsyntax-only -verify -Wc++11-compat -isystem %t %t/main.cpp

//--- main.cpp
#include <system.h>

#define ID(x) x
#define DISCARD(x)
#define EXPAND_AND_DISCARD(x) DISCARD(x)

#define CONSTEXPR constexpr
namespace system_macro {
int SYSTEM_CONSTEXPR;
}
int CONSTEXPR; // expected-warning {{'constexpr' is a keyword in C++11}}
namespace repeated {
int constexpr; // already diagnosed in this TU
}

#define NOEXCEPT noexcept
EXPAND_AND_DISCARD(NOEXCEPT)
int ID(NOEXCEPT); // expected-warning {{'noexcept' is a keyword in C++11}}

int ID(alignas); // expected-warning {{'alignas' is a keyword in C++11}}

//--- system.h
#define SYSTEM_CONSTEXPR constexpr
