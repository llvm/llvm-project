// RUN: %clang_cc1 -E -Wc++-keyword -verify %s -o /dev/null
// RUN: %clang_cc1 -E -std=c++98 -Wc++11-compat -verify %s -o /dev/null
// RUN: %clang_cc1 -E -std=c++17 -Wc++20-compat -verify %s -o /dev/null
// RUN: %clang_cc1 -E -std=c17 -Wc23-compat -verify %s -o /dev/null

// expected-no-diagnostics

// GH252081
        .intel_syntax noprefix
        .global f
f:
        and     eax, eax
        or      eax, eax
        xor     eax, eax
        not     eax

// GH142775
# requires
        je      f               # requires extra registers
        ret                     # constexpr
