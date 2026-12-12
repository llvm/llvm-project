// RUN: %clang_cc1 -fsyntax-only -verify %s -Wmissing-noreturn -Wreturn-type -Werror=return-type
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -emit-cir -triple x86_64-unknown-linux-gnu -fclangir-analysis-warnings=return-type -verify %s -Wmissing-noreturn -Wreturn-type -Werror=return-type -o /dev/null %}

struct rdar8875247 {
  ~rdar8875247 ();
};

int rdar8875247_test() {
  rdar8875247 f;
} // expected-error{{non-void function does not return a value}}
