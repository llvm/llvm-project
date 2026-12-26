// RUN: %clang -std=c17 %s -o %t && %run %t
/// Test __isoc23_* for glibc 2.38+.
// RUN: %clang -std=c23 %s -o %t && %run %t
/// Repeat with IEEE binary128 long double (__isoc99_*ieee128 and
/// __isoc23_*ieee128).
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang -mabi=ieeelongdouble -std=c17 %s -o %t.ieee && %run %t.ieee %}
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang -mabi=ieeelongdouble -std=c23 %s -o %t.ieee && %run %t.ieee %}

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>

int test_vsscanf(const char *buf, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int ret = vsscanf(buf, fmt, ap);
  va_end(ap);
  return ret;
}

int main(int argc, char **argv) {
  int x, y;
  assert(sscanf("42", "%d", &x) == 1);
  assert(x == 42);
  assert(test_vsscanf("42", "%d", &y) == 1);
  assert(y == 42);
  return 0;
}
