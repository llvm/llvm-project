// RUN: %clang_cc1 -triple i386-unknown-unknown -emit-llvm -o - %s | FileCheck %s

// CHECK: @g1 = global ptr @f0, align 4
// CHECK-NEXT: @g0 = internal global %struct.s0 { i32 3 }, align 4
// CHECK-NOT: @g0 =
// CHECK-LABEL: define internal i32 @f0(
// CHECK: load i32, ptr @g0, align 4

struct s0 {
  int a;
};

static struct s0 g0;

static int f0(void) {
  return g0.a;
}

static struct s0 g0 = {3};

void *g1 = f0;
