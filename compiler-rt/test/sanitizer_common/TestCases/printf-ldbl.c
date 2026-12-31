// RUN: %clang %s -o %t && %run %t 2>&1
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang -mabi=ieeelongdouble %s -o %t.ieee && %run %t.ieee 2>&1 %}

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
  char buf[20];
  long double ld = 4.0;
  snprintf(buf, sizeof buf, "%Lf %d", ld, 123);
  assert(!strcmp(buf, "4.000000 123"));
  snprintf(buf, sizeof buf, "%Lf %s", ld, "abc");
  assert(!strcmp(buf, "4.000000 abc"));
  return 0;
}
