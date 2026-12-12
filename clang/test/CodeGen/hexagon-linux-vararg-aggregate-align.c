// REQUIRES: hexagon-registered-target
// RUN: %clang_cc1 -emit-llvm -triple hexagon-unknown-linux-musl %s -o - | FileCheck %s
#include <stdarg.h>

struct pair {
  int x;
  int y;
};

// Call being modeled: f(0, 0, 0, 0, 0, 0, 0, p, 3) with p = {1, 2}
//   a..f = r0..r5, all named, so there is no register save area
//   g    = named int, the last named argument, on the stack at S+0 (4 bytes)
//   p    = variadic struct pair, byval with natural alignment 4, at S+4..11
//   3    = variadic int at S+12
//
// The overflow pointer starts at S+4, right after g. There is no register save
// area, so cur and end are not used.
//
// After the fix: va_arg aligns the overflow pointer to the struct's natural
// alignment (4), so it reads p at S+4.
//
//   high addresses
//   S+12    3 (variadic int)
//   S+8     p.y = 2
//   S+4     p.x = 1                                <- overflow (after the fix)
//   S+0     g = 0 (named, stack)
//           ----------- S = caller's SP at the call -----------
//
// Before the fix: the overflow pointer was rounded up to 8, to S+8, so va_arg
// read {2, 3}.
//
//   high addresses
//   S+12    3 (variadic int)
//   S+8     p.y = 2                                <- overflow (before the fix)
//   S+4     p.x = 1                                (skipped)
//   S+0     g = 0 (named, stack)
//
// The register path still aligns to 8, and an 8-byte scalar read from the
// overflow area still aligns to 8.

// CHECK-LABEL: define dso_local i32 @read_pair(
// CHECK-COUNT-1: and i32 {{.*}}, -8
// CHECK-NOT: and i32 {{.*}}, -8
int read_pair(int a, int b, int c, int d, int e, int f, int g, ...) {
  va_list ap;
  va_start(ap, g);
  struct pair p = va_arg(ap, struct pair);
  va_end(ap);
  return p.x;
}

// CHECK-LABEL: define dso_local i64 @read_ll(
// CHECK-COUNT-2: and i32 {{.*}}, -8
// CHECK-NOT: and i32 {{.*}}, -8
long long read_ll(int a, ...) {
  va_list ap;
  va_start(ap, a);
  long long v = va_arg(ap, long long);
  va_end(ap);
  return v;
}
