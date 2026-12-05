// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++17 -fsyntax-only -fsycl-is-host -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++17 -fsyntax-only -fsycl-is-device -verify %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++20 -fsyntax-only -fsycl-is-host -verify %s
// RUN: %clang_cc1 -triple spirv64-unknown-unknown -std=c++20 -fsyntax-only -fsycl-is-device -verify %s

// These tests validate parsing of the sycl_reified_kernel_parameter
// attribute.


////////////////////////////////////////////////////////////////////////////////
// Valid declarations.
////////////////////////////////////////////////////////////////////////////////

struct [[clang::sycl_reified_kernel_parameter]] ok1;

struct [[clang::sycl_reified_kernel_parameter()]] ok2;


////////////////////////////////////////////////////////////////////////////////
// Invalid declarations.
////////////////////////////////////////////////////////////////////////////////

// expected-error@+1 {{'clang::sycl_reified_kernel_parameter' attribute takes no arguments}}
struct [[clang::sycl_reified_kernel_parameter(1)]] bad1;

// expected-error@+1 {{'clang::sycl_reified_kernel_parameter' attribute takes no arguments}}
struct [[clang::sycl_reified_kernel_parameter("2")]] bad2;

// expected-error@+1 {{expected '(' for function-style cast or type construction}}
struct [[clang::sycl_reified_kernel_parameter(int,)]] bad3;

// expected-error@+1 {{expected '(' for function-style cast or type construction}}
struct [[clang::sycl_reified_kernel_parameter(int, 4)]] bad4;

// expected-error@+1 {{use of undeclared identifier 'X'}}
struct [[clang::sycl_reified_kernel_parameter(X)]] bad5;

// expected-note@+1 {{declared here}}
struct B6;
// expected-error@+1 {{'B6' does not refer to a value}}
struct [[clang::sycl_reified_kernel_parameter(B6)]] bad6;

constexpr int b7 = 7;
// expected-error@+1 {{'clang::sycl_reified_kernel_parameter' attribute takes no arguments}}
struct [[clang::sycl_reified_kernel_parameter(b7)]] bad7;
