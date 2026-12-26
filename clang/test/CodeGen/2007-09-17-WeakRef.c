// RUN: %clang_cc1 -O1 -emit-llvm %s -o - | FileCheck %s

// CHECK-LABEL: @active(
// CHECK: icmp ne ptr @B, null
// CHECK: declare extern_weak {{.*}}void @B()

// PR1678

extern void B (void);
static __typeof(B) A __attribute__ ((__weakref__("B")));
int active (void)
{
  static void *const p = __extension__ (void *) &A;
  return p != 0;
}
