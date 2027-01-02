; RUN: opt -disable-output -mtriple riscv64 -mattr=+v -passes=loop-vectorize %s

; A conditional scalable tuple load must not crash dereferenceability analysis.
define void @conditional_tuple_load(ptr noundef %src, ptr %dst, i1 %cond, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %latch ]
  br i1 %cond, label %then, label %latch

then:
  %tuple = load target("riscv.vector.tuple", <vscale x 8 x i8>, 4), ptr %src, align 4
  store target("riscv.vector.tuple", <vscale x 8 x i8>, 4) %tuple, ptr %dst, align 4
  br label %latch

latch:
  %next = add nuw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
