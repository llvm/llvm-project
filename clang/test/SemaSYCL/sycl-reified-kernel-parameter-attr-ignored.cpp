// RUN: %clang_cc1 -triple x86_64-linux-gnu -std=c++17 -fsyntax-only -verify %s

// These tests validate that the sycl_reified_kernel_parameter attribute is
// ignored when SYCL support is not enabled.

// expected-warning@+1 {{'clang::sycl_reified_kernel_parameter' attribute ignored}}
struct [[clang::sycl_reified_kernel_parameter]] ok1 {};

// expected-warning@+2 {{'clang::sycl_reified_kernel_parameter' attribute ignored}}
template<typename>
struct [[clang::sycl_reified_kernel_parameter]] ok2 {};
