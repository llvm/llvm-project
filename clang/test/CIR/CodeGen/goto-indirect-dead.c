// REQUIRES: x86-registered-target
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-obj %s -o %t.o

// The computed goto is dead once `if (1) continue;` folds, so nothing branches
// to the label stubs next to its indirect branch. The address of each label
// must still name a block that normal execution reaches; LLVM deletes a block
// without predecessors, and the label differences could not be emitted.
int dead_computed_goto(int x, int k) {
  static const int O[] = {&&a - &&c, &&b - &&c, &&c - &&c};
  for (int i = 0; i < 2; ++i) {
    if (x) {
    a:
    b:
      k++;
    }
  c:
    k += 2;
    if (1)
      continue;
    goto *(&&c + O[x]);
  }
  return k;
}

// LLVM: @dead_computed_goto.O = internal constant [3 x i32] [i32 trunc (i64 sub (i64 ptrtoint (ptr blockaddress(@dead_computed_goto, %[[A:[0-9]+]]) to i64), i64 ptrtoint (ptr blockaddress(@dead_computed_goto, %[[C:[0-9]+]]) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr blockaddress(@dead_computed_goto, %[[B:[0-9]+]]) to i64)

// LLVM-LABEL: define {{.*}} @dead_computed_goto
// LLVM-NOT:   indirectbr
// LLVM:         br i1 %{{.*}}, label %[[A]], label %[[C]]
// LLVM:       [[A]]:
// LLVM-NEXT:    br label %[[B]]
// LLVM:       [[B]]:
// LLVM-NEXT:    load i32
// LLVM-NEXT:    add nsw i32 %{{.*}}, 1
// LLVM:       [[C]]:
// LLVM-NEXT:    load i32
// LLVM-NEXT:    add nsw i32 %{{.*}}, 2
