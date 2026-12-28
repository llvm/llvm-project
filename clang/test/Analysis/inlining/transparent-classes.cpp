// DEFINE: %{analyze} = %clang_analyze_cc1 -std=c++20 %s \
// DEFINE:   -analyzer-checker=core,debug.ExprInspection \
// DEFINE:   -analyzer-config eagerly-assume=false

// RUN: %{analyze} -verify=span-inlined,vector-opaque,mylib-opaque

// The other inlining policies still apply.
// RUN: %{analyze} -analyzer-config c++-stdlib-inlining=false \
// RUN:   -verify=span-opaque,vector-opaque,mylib-opaque
// RUN: %{analyze} -analyzer-config c++-template-inlining=false \
// RUN:   -verify=span-opaque,vector-opaque,mylib-opaque

// RUN: %{analyze} -analyzer-config c++-container-inlining=true \
// RUN:   -verify=span-inlined,vector-inlined,mylib-inlined

#include "../Inputs/system-header-simulator-cxx-transparent.h"

void clang_analyzer_eval(bool);

void test(std::span<int> s, std::vector<int> v, mylib::span<int> m) {
  clang_analyzer_eval(s.get() == 42);
  // span-inlined-warning@-1 {{TRUE}} span-opaque-warning@-1 {{UNKNOWN}}
  clang_analyzer_eval(v.get() == 42);
  // vector-inlined-warning@-1 {{TRUE}} vector-opaque-warning@-1 {{UNKNOWN}}
  clang_analyzer_eval(m.get() == 42);
  // mylib-inlined-warning@-1 {{TRUE}} mylib-opaque-warning@-1 {{UNKNOWN}}
}
