; RUN: opt -mtriple=riscv64 -mattr=+v -p loop-vectorize -pass-remarks-analysis=loop-vectorize \
; RUN:   -disable-output %s 2>&1 | FileCheck %s --check-prefix=REMARKS

define i32 @blend_i128(ptr %src, i64 %n, i1 %c) {
; REMARKS: Recipe with invalid costs prevented vectorization at VF=(vscale x 1, vscale x 2, vscale x 4): zext
; REMARKS-NEXT: Recipe with invalid costs prevented vectorization at VF=(vscale x 1, vscale x 2, vscale x 4)
; REMARKS-NEXT: Recipe with invalid costs prevented vectorization at VF=(vscale x 1, vscale x 2, vscale x 4): icmp
entry:
  br label %loop.header

loop.header:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop.latch ]
  %red = phi i32 [ 0, %entry ], [ %red.next, %loop.latch ]
  br i1 %c, label %loop.latch, label %if.then

if.then:
  %gep = getelementptr inbounds i8, ptr %src, i64 %iv
  %l = load i8, ptr %gep, align 1
  %ext = zext i8 %l to i128
  br label %loop.latch

loop.latch:
  %p = phi i128 [ %ext, %if.then ], [ 0, %loop.header ]
  %cmp = icmp slt i128 0, %p
  %sel = select i1 %cmp, i32 1, i32 0
  %red.next = or i32 %red, %sel
  %iv.next = add nuw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop.header

exit:
  ret i32 %red.next
}
