// RUN: %clang_cc1 -fsyntax-only -verify -std=c23 -Wimplicit-fallthrough %s

// expected-no-diagnostics

int GH248006(int a) {
  int b = ({
    int c = 0;
    switch (a) {
    case 1:
      c = 1;
      [[fallthrough]];
    case 2:
      c += 2;
    }
    c;
  });
  switch (a) {
  case 1:
    b++;
    [[fallthrough]];
  default:
    b++;
  }
  return b;
}
