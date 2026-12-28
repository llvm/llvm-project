// RUN: %clang %s -o %t && %run %t 2>&1
/// Repeat with IEEE binary128 long double, where asprintf goes to
/// __asprintfieee128 and vasprintf to __vasprintfieee128. The leading %d
/// makes the long double need a padding slot, and the %s after it checks that
/// the long double argument is skipped with the right alignment.
// RUN: %if target={{powerpc64le.*}} && glibc-2.32 && !ppc-ieee128-default %{ \
// RUN:   %clang -mabi=ieeelongdouble %s -o %t.ieee && %run %t.ieee 2>&1 %}

#define _GNU_SOURCE
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int call_vasprintf(char **out, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int res = vasprintf(out, fmt, ap);
  va_end(ap);
  return res;
}

int main(int argc, char **argv) {
  long double ld = 4.0;
  char *out = NULL;

  assert(asprintf(&out, "%d %Lf %s", 1, ld, "abc") == 14);
  assert(!strcmp(out, "1 4.000000 abc"));
  free(out);

  out = NULL;
  assert(call_vasprintf(&out, "%d %Lf %s", 1, ld, "abc") == 14);
  assert(!strcmp(out, "1 4.000000 abc"));
  free(out);
  return 0;
}
