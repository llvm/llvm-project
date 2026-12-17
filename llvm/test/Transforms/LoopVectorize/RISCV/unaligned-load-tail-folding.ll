; RUN: opt -mtriple=riscv64 -mattr=+v -passes=loop-vectorize -S < %s | FileCheck %s

; Check that an align 1 load with a runtime trip count vectorizes with EVL
; tail folding. The resulting vp.load retains its alignment for RVV lowering.
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"

define i64 @map_sum(ptr %data, i64 %count) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sum = phi i64 [ 0, %entry ], [ %add, %loop ]
  %gep = getelementptr i64, ptr %data, i64 %i
  %w = load i64, ptr %gep, align 1
  %shr = lshr i64 %w, 13
  %xor = xor i64 %shr, %w
  %shl = shl i64 %w, 7
  %t = add i64 %xor, %shl
  %add = add i64 %sum, %t
  %inc = add i64 %i, 1
  %ec = icmp eq i64 %inc, %count
  br i1 %ec, label %exit, label %loop

exit:
  %lcssa = phi i64 [ %add, %loop ]
  ret i64 %lcssa
}

; CHECK: call <vscale x 2 x i64> @llvm.vp.load.nxv2i64.p0(ptr align 1 {{.*}}, <vscale x 2 x i1> splat (i1 true), i32 %{{.*}})
