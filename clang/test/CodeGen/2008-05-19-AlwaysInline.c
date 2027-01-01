// RUN: %clang_cc1 %s -emit-llvm -o - | FileCheck %s

// CHECK-NOT: sabrina
// CHECK-LABEL: @bar(
// CHECK-NEXT: entry:
// CHECK-NEXT: add nsw i32 13, 68
// CHECK-NEXT: ret i32
// CHECK-NOT: sabrina

static inline int sabrina (void) __attribute__((always_inline));
static inline int sabrina (void)
{
  return 13;
}
int bar (void)
{
  return sabrina () + 68;
}
