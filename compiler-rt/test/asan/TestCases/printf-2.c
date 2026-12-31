// RUN: %clang_asan -O2 %s -o %t
// We need replace_str=0, intercept_strlen=0 and replace_intrin=0 to avoid
// reporting errors in strlen() and memcpy() called by printf().
// RUN: %env_asan_opts=replace_str=0:intercept_strlen=0:replace_intrin=0:check_printf=1 not %run %t 2>&1 | FileCheck --check-prefix=CHECK-ON %s
// RUN: %env_asan_opts=replace_str=0:intercept_strlen=0:replace_intrin=0:check_printf=0 %run %t 2>&1 | FileCheck --check-prefix=CHECK-OFF %s
// RUN: %env_asan_opts=replace_str=0:intercept_strlen=0:replace_intrin=0 not %run %t 2>&1 | FileCheck --check-prefix=CHECK-ON %s
/// Repeat with IEEE binary128 long double, where printf goes to __printfieee128.
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang_asan -mabi=ieeelongdouble -O2 %s -o %t.ieee %}
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %env_asan_opts=replace_str=0:intercept_strlen=0:replace_intrin=0:check_printf=1 \
// RUN:     not %run %t.ieee 2>&1 | FileCheck --check-prefix=CHECK-ON %s %}
/// A 16-byte aligned long double argument must be skipped correctly before a
/// %s argument.
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang_asan -mabi=ieeelongdouble -O2 -DLONG_DOUBLE %s -o %t.ieee.ld %}
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %env_asan_opts=replace_str=0:intercept_strlen=0:replace_intrin=0:check_printf=1 \
// RUN:     not %run %t.ieee.ld 2>&1 | FileCheck --check-prefix=CHECK-LD %s %}
/// Same for a %n argument following the long double.
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang_asan -mabi=ieeelongdouble -O2 -DLONG_DOUBLE_N %s -o %t.ieee.ldn %}
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %env_asan_opts=replace_str=0:intercept_strlen=0:replace_intrin=0:check_printf=1 \
// RUN:     not %run %t.ieee.ldn 2>&1 | FileCheck --check-prefix=CHECK-LDN %s %}
// FIXME: printf is not intercepted on Windows yet.
// XFAIL: target={{.*windows-(msvc.*|gnu)}}

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main() {
  volatile char c = '0';
  volatile int x = 12;
  volatile float f = 1.239;
  volatile char s[] = "34";
  char *p = strdup((const char *)s);
  free(p);
#ifdef LONG_DOUBLE
  volatile long double ld = 1.5L;
  printf("%Lf %s\n", ld, p);
  // CHECK-LD: heap-use-after-free
  // CHECK-LD-NOT: 1.500000 34
#elif defined(LONG_DOUBLE_N)
  volatile long double ld = 1.5L;
  int *n = (int *)malloc(sizeof(int));
  free(n);
  printf("%Lf%n\n", ld, n);
  // CHECK-LDN: heap-use-after-free
#else
  printf("%c %d %.3f %s\n", c, x, f, p);
  // Check that %s is sanitized.
  // CHECK-ON: heap-use-after-free
  // CHECK-ON-NOT: 0 12 1.239 34
  // CHECK-OFF: 0 12 1.239
#endif
  return 0;
}
