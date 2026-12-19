; RUN: opt %loadNPMPolly '-passes=polly-custom<ast>' \
; RUN:   -plugin-arg=Polly,-polly-print-ast -plugin-arg=Polly,-polly-parallel \
; RUN:   -plugin-arg=Polly,-polly-num-threads=24 -disable-output < %s \
; RUN:   | FileCheck %s --check-prefix=COLLAPSE2 --implicit-check-not='#pragma omp parallel for'
; RUN: opt %loadNPMPolly '-passes=polly-custom<ast>' \
; RUN:   -plugin-arg=Polly,-polly-print-ast -plugin-arg=Polly,-polly-parallel \
; RUN:   -plugin-arg=Polly,-polly-parallel-force -plugin-arg=Polly,-polly-num-threads=24 \
; RUN:   -disable-output < %s \
; RUN:   | FileCheck %s --check-prefix=COLLAPSE3 --implicit-check-not='#pragma omp parallel for'
; RUN: opt %loadNPMPolly '-passes=polly-custom<ast>' \
; RUN:   -plugin-arg=Polly,-polly-print-ast -plugin-arg=Polly,-polly-parallel \
; RUN:   -plugin-arg=Polly,-polly-parallel-force -plugin-arg=Polly,-polly-num-threads=3 \
; RUN:   -disable-output < %s \
; RUN:   | FileCheck %s --check-prefix=NO-COLLAPSE --implicit-check-not='collapse('

; Print the selected collapse depth on the outer loop's OpenMP pragma.
; Three threads can use the outer loop alone.
;
; void print_collapse(int out[3][4][2]) {
;   for (int i = 0; i < 3; ++i)
;     for (int j = 0; j < 4; ++j)
;       for (int k = 0; k < 2; ++k)
;         out[i][j][k] = 0;
; }
;
; COLLAPSE2: #pragma omp parallel for collapse(2)
; COLLAPSE2-NEXT: for (int c0 = 0;
; COLLAPSE3: #pragma omp parallel for collapse(3)
; COLLAPSE3-NEXT: for (int c0 = 0;
; NO-COLLAPSE: #pragma omp parallel for{{$}}
; NO-COLLAPSE-NEXT: for (int c0 = 0;

target datalayout = "e-m:e-i64:64-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @print_collapse(ptr %out) {
entry:
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %i.next, %outer.latch ]
  br label %middle

middle:
  %j = phi i64 [ 0, %outer ], [ %j.next, %middle.latch ]
  br label %inner

inner:
  %k = phi i64 [ 0, %middle ], [ %k.next, %inner ]
  %dst = getelementptr inbounds [4 x [2 x i32]], ptr %out, i64 %i, i64 %j, i64 %k
  store i32 0, ptr %dst, align 4
  %k.next = add nuw nsw i64 %k, 1
  %k.done = icmp eq i64 %k.next, 2
  br i1 %k.done, label %middle.latch, label %inner

middle.latch:
  %j.next = add nuw nsw i64 %j, 1
  %j.done = icmp eq i64 %j.next, 4
  br i1 %j.done, label %outer.latch, label %middle

outer.latch:
  %i.next = add nuw nsw i64 %i, 1
  %i.done = icmp eq i64 %i.next, 3
  br i1 %i.done, label %exit, label %outer

exit:
  ret void
}
