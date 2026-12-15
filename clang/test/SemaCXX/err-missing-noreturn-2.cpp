// RUN: %clang_cc1 -fsyntax-only -verify %s -Wmissing-noreturn -Wreturn-type
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -emit-cir -triple x86_64-unknown-linux-gnu -fclangir-analysis-warnings=return-type -verify %s -Wmissing-noreturn -Wreturn-type -o /dev/null %}
// expected-no-diagnostics

namespace GH63009 {
struct S1 {
  [[noreturn]] S1();
};

int foo();

int test_1() {
  S1 s1;
  foo();
}
}
