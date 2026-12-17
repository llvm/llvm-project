// RUN: %clang_cc1 -Wreturn-type -std=c99 -fsyntax-only -verify=c99 %s
// RUN: %clang_cc1 -Wreturn-type -std=c90 -fsyntax-only -verify=c90 %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -emit-cir -triple x86_64-unknown-linux-gnu -fclangir-analysis-warnings=return-type -Wreturn-type -std=c99 -verify=c99 %s -o /dev/null %}
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -emit-cir -triple x86_64-unknown-linux-gnu -fclangir-analysis-warnings=return-type -Wreturn-type -std=c90 -verify=c90 %s -o /dev/null %}

int foo(void) { return; } // c99-error {{non-void function 'foo' should return a value}}
                          // c90-error@-1 {{non-void function 'foo' should return a value}}
