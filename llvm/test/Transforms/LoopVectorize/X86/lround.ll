; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64 -S | FileCheck %s --check-prefix=SSE2
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64-v3 -S | FileCheck %s --check-prefix=AVX2
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mcpu=znver5 -S | FileCheck %s --check-prefix=AVX512

; SSE2-LABEL: @lround_i32_f32(
; SSE2: vector.body:
; SSE2: call <4 x i32> @llvm.lround.v4i32.v4f32
; AVX2-LABEL: @lround_i32_f32(
; AVX2: vector.body:
; AVX2: call <8 x i32> @llvm.lround.v8i32.v8f32
; AVX512-LABEL: @lround_i32_f32(
; AVX512: vector.body:
; AVX512: call <16 x i32> @llvm.lround.v16i32.v16f32
define void @lround_i32_f32(ptr noalias %y, ptr noalias %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %px = getelementptr inbounds float, ptr %x, i64 %i
  %v = load float, ptr %px, align 4
  %r = call i32 @llvm.lround.i32.f32(float %v)
  %py = getelementptr inbounds i32, ptr %y, i64 %i
  store i32 %r, ptr %py, align 4
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.next, %n
  br i1 %c, label %exit, label %loop

exit:
  ret void
}

; AVX512-LABEL: @lround_i64_f64(
; AVX512: vector.body:
; AVX512: call <8 x i64> @llvm.lround.v8i64.v8f64
define void @lround_i64_f64(ptr noalias %y, ptr noalias %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %px = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %px, align 8
  %r = call i64 @llvm.lround.i64.f64(double %v)
  %py = getelementptr inbounds i64, ptr %y, i64 %i
  store i64 %r, ptr %py, align 8
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.next, %n
  br i1 %c, label %exit, label %loop

exit:
  ret void
}

declare i32 @llvm.lround.i32.f32(float)
declare i64 @llvm.lround.i64.f64(double)
