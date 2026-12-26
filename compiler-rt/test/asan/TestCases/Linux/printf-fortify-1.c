// RUN: %clang -fPIC -shared -O2 -D_FORTIFY_SOURCE=2 -D_DSO %s -o %t.so
// RUN: %clang_asan -o %t %t.so %s
// RUN: not %run %t 2>&1 | FileCheck %s
/// Repeat with IEEE binary128 long double, where the fortified call goes to
/// __sprintf_chkieee128.
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang -mabi=ieeelongdouble -fPIC -shared -O2 -D_FORTIFY_SOURCE=2 \
// RUN:     -D_DSO %s -o %t.ieee.so %}
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang_asan -mabi=ieeelongdouble -o %t.ieee %t.ieee.so %s %}
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   not %run %t.ieee 2>&1 | FileCheck %s %}
// REQUIRES: glibc-2.27
#ifdef _DSO
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
__attribute__((noinline)) int foo() {
  char *write_buffer = (char *)malloc(1);
  // CHECK: AddressSanitizer: heap-buffer-overflow
  sprintf(write_buffer, "%s_%s", "one", "two");
  return write_buffer[0];
}
#else
extern int foo();
int main() { return foo(); }
#endif
