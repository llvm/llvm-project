// RUN: %clang_cc1 -fopenacc -triple x86_64-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s

void g(int);

// A goto inside a compute construct routes through a slot in its region, not
// in the host function.
void in_parallel(int x) {
#pragma acc parallel
  {
    if (x)
      goto l;
    g(1);
  l:
    g(2);
  }
}

// CHECK-LABEL: cir.func {{.*}} @in_parallel
// CHECK-NOT:     goto_dest_slot
// CHECK:         acc.parallel {
// CHECK-NEXT:      cir.alloca "__goto_dest_slot" {{.*}} goto_dest_slot
// CHECK-NOT:     cir.goto
// CHECK:         acc.yield

void in_parallel_loop(int n) {
#pragma acc parallel loop
  for (int i = 0; i < n; ++i) {
    if (i == 3)
      goto l;
    g(i);
  l:
    g(-i);
  }
}

// CHECK-LABEL: cir.func {{.*}} @in_parallel_loop
// CHECK-NOT:     goto_dest_slot
// CHECK:         acc.parallel combined(loop) {
// CHECK-NEXT:      cir.alloca "__goto_dest_slot" {{.*}} goto_dest_slot
// CHECK:           acc.loop combined(parallel)
// CHECK-NOT:     cir.goto
// CHECK:         acc.yield
