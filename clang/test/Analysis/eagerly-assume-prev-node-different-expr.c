// RUN: %clang_analyze_cc1 \
// RUN:   -analyzer-checker=core,optin.taint.GenericTaint,debug.TaintTest \
// RUN:   -verify %s

int scanf(const char *restrict, ...);
void f(void) {
  int x;
  scanf("%d", &x);
  int b = x < 10; // expected-warning {{tainted}} expected-warning {{tainted}}
  int c = !x; // expected-warning {{tainted}} expected-warning {{tainted}}
  (void)b; (void)c;
}
