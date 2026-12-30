// RUN: %clang_cc1 -fsyntax-only -verify -std=c++2c -Wimplicit-fallthrough %s

// expected-no-diagnostics

int f(int a) {
  template for (auto e : {1, 2}) {
    switch (e) {
    case 1:
      a++;
      [[fallthrough]];
    default:
      a++;
    }
  }
  switch (a) {
  case 1:
    a++;
    [[fallthrough]];
  default:
    a++;
  }
  return a;
}
