// RUN: %clang_cc1 -Wno-error=return-type -std=c++23 -fsyntax-only -Wimplicit-fallthrough -Wconsumed -verify=expected,cfg %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -emit-cir -triple x86_64-unknown-linux-gnu -fclangir-analysis-warnings=return-type -DCIR -Wno-error=return-type -std=c++23 -Wimplicit-fallthrough -Wconsumed -verify %s -o /dev/null %}

// TODO(cir): CIRGen does not emit constexpr and consteval functions, nor lambdas
// only used in unevaluated operands, so they are not checked.
constexpr int f() { } // cfg-warning {{non-void function does not return a value}}
static_assert(__is_same(decltype([] constexpr -> int { }( )), int)); // cfg-warning {{non-void lambda does not return a value}}

consteval int g() { } // cfg-warning {{non-void function does not return a value}}
static_assert(__is_same(decltype([] consteval -> int { }( )), int)); // cfg-warning {{non-void lambda does not return a value}}

namespace GH116485 {
int h() {
    if consteval { }
} // expected-warning {{non-void function does not return a value}}

void i(int x) {
  if consteval {
  }
  switch (x) {
  case 1:
    i(1);
  case 2: // expected-warning {{unannotated fall-through between switch labels}} \
          // expected-note {{insert 'break;' to avoid fall-through}}
    break;
  }
}

// TODO(cir): CIRGen does not emit j(), as k is constant-initialized.
constexpr bool j()  {
    if !consteval { return true; }
} // cfg-warning {{non-void function does not return a value in all control paths}} \
  // cfg-note {{control reached end of constexpr function}}

bool k = j();
// ClangIR does not generate code for a translation unit with errors.
#ifndef CIR
constinit bool l = j(); // expected-error {{variable does not have a constant initializer}} \
                        // expected-note {{required by 'constinit' specifier here}} \
                        // expected-note {{in call to 'j()'}}
#endif

}

namespace GH117385 {
void f() {
  if consteval {
  }
}
}
