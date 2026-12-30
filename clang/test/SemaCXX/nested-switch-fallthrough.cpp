// RUN: %clang_cc1 -fsyntax-only -verify -std=c++11 -Wimplicit-fallthrough %s

void nested_switch_fallthrough(int a, int b, int x) {
  switch (a) {
  case 1:
    switch (b) {
    case 2:
      x++;
      [[clang::fallthrough]]; // expected-error {{fallthrough annotation does not directly precede switch label}}
    }
  case 3: // expected-warning {{unannotated fall-through between switch labels}} \
          // expected-note {{insert '[[clang::fallthrough]];' to silence this warning}} \
          // expected-note {{insert 'break;' to avoid fall-through}}
    x++;
  }
}
