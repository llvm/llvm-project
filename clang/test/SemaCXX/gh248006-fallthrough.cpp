// RUN: %clang_cc1 -fsyntax-only -verify -std=c++11 -Wimplicit-fallthrough -Wunreachable-code-fallthrough %s

// expected-no-diagnostics

namespace GH248006 {
int f(int a) {
  int b = ({
    int c = 0;
    switch (a) {
    case 1:
      c = 1;
      [[clang::fallthrough]];
    case 2:
      c += 2;
    }
    c;
  });
  switch (a) {
  case 1:
    b++;
    [[clang::fallthrough]];
  default:
    b++;
  }
  return b;
}
} // namespace GH248006
