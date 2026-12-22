// Enabling a location of a disabled breakpoint must not create a breakpoint
// site. Deleting the breakpoint would leave the location in the site, and the
// next hit of that site would use the deleted breakpoint.

// RUN: %clang_host -g -O0 %s -o %t
// RUN: %lldb -b %t \
// RUN:       -o "breakpoint set -n foo" \
// RUN:       -o "breakpoint set -n main" \
// RUN:       -o "run" \
// RUN:       -o "breakpoint disable 1" \
// RUN:       -o "breakpoint enable 1.1" \
// RUN:       -o "breakpoint list 1" \
// RUN:       -o "breakpoint delete 1" \
// RUN:       -o "continue" | FileCheck %s

// CHECK: 1.1: {{.*}} unresolved, hit count = 0
// CHECK: 1 breakpoints deleted
// CHECK: Process {{[0-9]+}} exited with status = 0

void foo(void) {}

int main(void) {
  foo();
  return 0;
}
