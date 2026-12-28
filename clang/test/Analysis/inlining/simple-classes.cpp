// DEFINE: %{analyze} = %clang_analyze_cc1 %s \
// DEFINE:   -analyzer-checker=core,debug.ExprInspection \
// DEFINE:   -analyzer-config eagerly-assume=false

// RUN: %{analyze} -verify=std-inlined,vector-opaque,mylib-opaque

// The other inlining policies still apply.
// RUN: %{analyze} -analyzer-config c++-stdlib-inlining=false \
// RUN:   -verify=std-opaque,vector-opaque,mylib-opaque
// RUN: %{analyze} -analyzer-config c++-template-inlining=false \
// RUN:   -verify=std-opaque,vector-opaque,mylib-opaque

// Setting the option replaces the default list.
// RUN: %{analyze} -analyzer-config "c++-simple-classes=::mylib::span" \
// RUN:   -verify=std-opaque,vector-opaque,mylib-inlined
// RUN: %{analyze} -analyzer-config "c++-simple-classes=std::vector; ::other::span" \
// RUN:   -verify=std-opaque,vector-inlined,vector-reported,mylib-opaque
// RUN: %{analyze} -analyzer-config "c++-simple-classes=;" \
// RUN:   -verify=std-opaque,vector-opaque,mylib-opaque

// Other containers are inlined, but reports inside them stay suppressed.
// RUN: %{analyze} -analyzer-config c++-container-inlining=true \
// RUN:   -verify=std-inlined,vector-inlined,mylib-inlined

#include "../Inputs/system-header-simulator-cxx-simple-classes.h"

void clang_analyzer_eval(bool);

void test(std::span<int> s, std::array<int, 1> a,
          std::basic_string_view<char> sv, std::initializer_list<int> il,
          std::vector<int> v, mylib::span<int> m) {
  clang_analyzer_eval(s.get() == 42);
  // std-inlined-warning@-1 {{TRUE}} std-opaque-warning@-1 {{UNKNOWN}}
  clang_analyzer_eval(a.get() == 42);
  // std-inlined-warning@-1 {{TRUE}} std-opaque-warning@-1 {{UNKNOWN}}
  clang_analyzer_eval(sv.get() == 42);
  // std-inlined-warning@-1 {{TRUE}} std-opaque-warning@-1 {{UNKNOWN}}
  clang_analyzer_eval(il.get() == 42);
  // std-inlined-warning@-1 {{TRUE}} std-opaque-warning@-1 {{UNKNOWN}}
  clang_analyzer_eval(v.get() == 42);
  // vector-inlined-warning@-1 {{TRUE}} vector-opaque-warning@-1 {{UNKNOWN}}
  clang_analyzer_eval(m.get() == 42);
  // mylib-inlined-warning@-1 {{TRUE}} mylib-opaque-warning@-1 {{UNKNOWN}}
}

int span_null_deref(std::span<int> s) { return s.deref(nullptr); }
// std-inlined-warning@#span_deref {{Dereference of null pointer}}

int vector_null_deref(std::vector<int> v) { return v.deref(nullptr); }
// vector-reported-warning@#vector_deref {{Dereference of null pointer}}

int mylib_null_deref(mylib::span<int> m) { return m.deref(nullptr); }
// mylib-inlined-warning@#mylib_deref {{Dereference of null pointer}}
