// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -verify -fsyntax-only %s

[[clang::oracle_function]] long a; // expected-error {{'clang::oracle_function' attribute only applies to non-member functions and static member functions}}

[[clang::oracle_function]] long t1(void) {}; // expected-error {{'oracle_function' cannot be applied to a function with external linkage}}

[[clang::oracle_function(2)]] long t2(void) {} // expected-error {{'clang::oracle_function' attribute takes no arguments}}

[[clang::oracle_function]] static long t3() {} // expected-error {{'oracle_function' cannot be applied to a function with no prototype}}

[[clang::oracle_function]] static long t4(int a, ...) {} // expected-error {{'oracle_function' cannot be applied to a variadic function}}

[[clang::oracle_function]] static void* t5(void) {} // expected-error {{'oracle_function' can only be applied to functions that return a 64-bit integer}}

[[clang::oracle_function]] static long t6(void) {}

[[clang::oracle_function]] static _BitInt(64) t7(void) {}
