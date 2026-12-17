// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

// Gotos out of statement expressions in a loop condition, a loop step and a
// conditional operator become structured exits, so no goto is left for the
// solver.

int out_of_condition(int x) {
  while (({ if (x > 5) goto out; x < 10; }))
    x++;
  return x;
out:
  return -1;
}

// CIR-LABEL: cir.func {{.*}} @out_of_condition
// CIR:         cir.while {
// CIR:           cir.const #false
// CIR:           cir.condition
// CIR-NOT:     cir.goto
// CIR:         cir.return

// LLVM-LABEL: define {{.*}} i32 @out_of_condition
// LLVM:         %[[GT:.*]] = icmp sgt i32 %{{.*}}, 5
// LLVM-NEXT:    br i1 %[[GT]], label %[[GOTO:.*]], label
// LLVM:       [[GOTO]]:
// LLVM-NEXT:    br label %[[OUT:.*]]
// LLVM:       [[OUT]]:
// LLVM-NEXT:    store i32 -1
// LLVM-NOT:   switch
// LLVM:       }

// OGCG-LABEL: define {{.*}} i32 @out_of_condition
// OGCG:         %[[GT:.*]] = icmp sgt i32 %{{.*}}, 5
// OGCG-NEXT:    br i1 %[[GT]], label %if.then, label %if.end
// OGCG:       if.then:
// OGCG-NEXT:    br label %out
// OGCG:       out:
// OGCG-NEXT:    store i32 -1

int out_of_step(int x) {
  int n = 0;
  for (; x < 10; ({ if (x == 3) goto out; x++; }))
    n++;
  return n;
out:
  return -n;
}

// CIR-LABEL: cir.func {{.*}} @out_of_step
// CIR:         cir.for : cond {
// CIR:           cir.const #false
// CIR:           cir.condition
// CIR:         } step {
// CIR-NOT:     cir.goto
// CIR:         cir.return

// The goto's way out merges with the loop's back edge, whose branch keeps its
// loop metadata, so a dispatch on the slot stays at the condition.
// LLVM-LABEL: define {{.*}} i32 @out_of_step
// LLVM:         icmp eq i32 %{{.*}}, 3
// LLVM:         switch i32
// LLVM:         sub nsw i32 0
// LLVM:       }

int out_of_conditional(int x) {
  int r = x ? ({ if (x > 3) goto out; 1; }) : 2;
  return r;
out:
  return 0;
}

// CIR-LABEL: cir.func {{.*}} @out_of_conditional
// CIR:         cir.ternary
// CIR:           cir.const #cir.poison : !s32i
// CIR-NOT:     cir.goto
// CIR:         cir.return

// LLVM-LABEL: define {{.*}} i32 @out_of_conditional
// LLVM-NOT:   switch
// LLVM:         store i32 0
// LLVM:       }
