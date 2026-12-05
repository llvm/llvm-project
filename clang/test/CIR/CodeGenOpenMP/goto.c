// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM

void g(int);

// A goto inside a parallel region routes through a slot in that region,
// which the dispatch fold then removes.
void in_parallel(int x) {
#pragma omp parallel
  {
    if (x)
      goto l;
    g(1);
  l:
    g(2);
  }
}

// CIR-LABEL: cir.func {{.*}} @in_parallel
// CIR:         omp.parallel {
// CIR-NEXT:      cir.alloca "__goto_dest_slot" {{.*}} goto_dest_slot
// CIR-NOT:     cir.goto
// CIR:         omp.terminator

// LLVM-LABEL: define internal void @in_parallel..omp_par
// LLVM:         %[[C:.*]] = icmp ne i32 %{{.*}}, 0
// LLVM-NEXT:    br i1 %[[C]], label %[[GOTO:.*]], label %[[NORMAL:.*]]
// LLVM:       [[NORMAL]]:
// LLVM-NEXT:    call void @g(i32 noundef 1)
// LLVM-NEXT:    br label %[[L:.*]]
// LLVM:       [[L]]:
// LLVM-NEXT:    call void @g(i32 noundef 2)
// LLVM:       [[GOTO]]:
// LLVM-NEXT:    br label %[[L]]
// LLVM-NOT:   switch
// LLVM:       }
