; RUN: opt %loadNPMPolly -plugin-arg=Polly,-polly-process-unprofitable -plugin-arg=Polly,-polly-stmt-granularity=auto '-passes=polly-custom<scops>' -plugin-arg=Polly,-polly-print-scops -disable-output < %s 2>&1 | FileCheck %s --check-prefixes=CHECK,AUTO
; RUN: opt %loadNPMPolly -plugin-arg=Polly,-polly-process-unprofitable -plugin-arg=Polly,-polly-stmt-granularity=scalar-indep '-passes=polly-custom<scops>' -plugin-arg=Polly,-polly-print-scops -disable-output < %s 2>&1 | FileCheck %s --check-prefixes=CHECK,SPLIT
;
; -polly-optimize-for-vectorization selects 'auto' unless a granularity is
; given explicitly.
; RUN: opt %loadNPMPolly -plugin-arg=Polly,-polly-optimize-for-vectorization '-passes=polly-custom<scops>' -plugin-arg=Polly,-polly-print-scops -disable-output < %s 2>&1 | FileCheck %s --check-prefixes=CHECK,AUTO
; RUN: opt %loadNPMPolly -plugin-arg=Polly,-polly-optimize-for-vectorization -plugin-arg=Polly,-polly-stmt-granularity=scalar-indep '-passes=polly-custom<scops>' -plugin-arg=Polly,-polly-print-scops -disable-output < %s 2>&1 | FileCheck %s --check-prefixes=CHECK,SPLIT
;
; RUN: opt %loadNPMPolly -plugin-arg=Polly,-polly-process-unprofitable -plugin-arg=Polly,-polly-stmt-granularity=auto '-passes=polly-custom<scops>' -pass-remarks-analysis=polly-scops -disable-output < %s 2>&1 | FileCheck %s --check-prefix=REMARK
;
; -polly-stmt-granularity=auto uses the scalar-indep statements, but keeps a
; basic block as a single statement (like -polly-stmt-granularity=bb) if no two
; of those statements can access the same memory in different iterations of
; the loop. Splitting such a block cannot enable a useful loop distribution and
; only lets the scheduler fission the loop (e.g. turning the unit-stride copy
; below into four strided loops).
;
; void copy4(int n, int *restrict out, int *restrict in) {
;   for (int i = 0; i < n; i += 4) {
;     out[i] = in[i]; out[i+1] = in[i+1]; out[i+2] = in[i+2]; out[i+3] = in[i+3];
;   }
; }
;
; Loop-carried dependences between the statements keep the split:
;
; void backward(int n, int *restrict a, int *restrict b, int *restrict c,
;               int *restrict d) {
;   for (int i = 1; i < n; i++) { a[i] = a[i] + b[i] + c[i-1]; c[i] = c[i] * d[i]; }
; }
; void forward(int n, int *restrict a, int *restrict b, int *restrict c) {
;   for (int i = 1; i < n; i++) { a[i] = b[i] + 1; c[i] = a[i-1] * 3; }
; }
;
; Accesses of different size that partially overlap across iterations (the
; short load reads half of a[i-1]) keep the split as well:
;
; void mixed(int n, int *restrict a, int *restrict b, short *restrict c) {
;   short *s = (short *)a;
;   for (int i = 1; i < n; i++) { c[i] = s[2*i - 1] * 3; a[i] = b[i] + 1; }
; }

; CHECK-LABEL: Function: copy4
; CHECK:       Statements {
; CHECK-NEXT:    Stmt_for_body
; SPLIT:         Stmt_for_body_b
; SPLIT:         Stmt_for_body_c
; SPLIT:         Stmt_for_body_d
; AUTO-NOT:      Stmt_for_body_b

; CHECK-LABEL: Function: backward
; CHECK:       Statements {
; CHECK-NEXT:    Stmt_for_body
; CHECK:         Stmt_for_body_b

; CHECK-LABEL: Function: forward
; CHECK:       Statements {
; CHECK-NEXT:    Stmt_for_body
; CHECK:         Stmt_for_body_b

; CHECK-LABEL: Function: mixed
; CHECK:       Statements {
; CHECK-NEXT:    Stmt_for_body
; CHECK:         Stmt_for_body_b

; REMARK: remark: <unknown>:0:0: auto statement granularity: kept basic block as one statement instead of {{[0-9]+}} (no loop-carried overlap between them)
; REMARK: remark: <unknown>:0:0: auto statement granularity: split basic block into {{[0-9]+}} statements (accesses in different statements may overlap across iterations: load from %arrayidx4 / store to %2)
; REMARK: remark: <unknown>:0:0: auto statement granularity: split basic block into {{[0-9]+}} statements (accesses in different statements may overlap across iterations: store to %arrayidx2 / load from %arrayidx4)
; REMARK: remark: <unknown>:0:0: auto statement granularity: split basic block into {{[0-9]+}} statements (accesses in different statements may overlap across iterations: load from %arrayidx / store to %arrayidx8)

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32"

define void @copy4(i32 noundef %n, ptr noalias nofree noundef writeonly captures(none) %out, ptr noalias nofree noundef readonly captures(none) %in) {
entry:
  %cmp36 = icmp sgt i32 %n, 0
  br i1 %cmp36, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  %0 = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body, %for.body.preheader
  %indvars.iv = phi i64 [ 0, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %in, i64 %indvars.iv
  %1 = load i32, ptr %arrayidx, align 4
  %arrayidx2 = getelementptr inbounds nuw [4 x i8], ptr %out, i64 %indvars.iv
  store i32 %1, ptr %arrayidx2, align 4
  %2 = or disjoint i64 %indvars.iv, 1
  %arrayidx4 = getelementptr inbounds nuw [4 x i8], ptr %in, i64 %2
  %3 = load i32, ptr %arrayidx4, align 4
  %arrayidx7 = getelementptr inbounds nuw [4 x i8], ptr %out, i64 %2
  store i32 %3, ptr %arrayidx7, align 4
  %4 = or disjoint i64 %indvars.iv, 2
  %arrayidx10 = getelementptr inbounds nuw [4 x i8], ptr %in, i64 %4
  %5 = load i32, ptr %arrayidx10, align 4
  %arrayidx13 = getelementptr inbounds nuw [4 x i8], ptr %out, i64 %4
  store i32 %5, ptr %arrayidx13, align 4
  %6 = or disjoint i64 %indvars.iv, 3
  %arrayidx16 = getelementptr inbounds nuw [4 x i8], ptr %in, i64 %6
  %7 = load i32, ptr %arrayidx16, align 4
  %arrayidx19 = getelementptr inbounds nuw [4 x i8], ptr %out, i64 %6
  store i32 %7, ptr %arrayidx19, align 4
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 4
  %cmp = icmp samesign ult i64 %indvars.iv.next, %0
  br i1 %cmp, label %for.body, label %for.cond.cleanup
}

define void @backward(i32 noundef %n, ptr noalias nofree noundef captures(none) %a, ptr noalias nofree noundef readonly captures(none) %b, ptr noalias nofree noundef captures(none) %c, ptr noalias nofree noundef readonly captures(none) %d) {
entry:
  %cmp25 = icmp sgt i32 %n, 1
  br i1 %cmp25, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body, %for.body.preheader
  %indvars.iv = phi i64 [ 1, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %indvars.iv
  %0 = load i32, ptr %arrayidx, align 4
  %arrayidx2 = getelementptr inbounds nuw [4 x i8], ptr %b, i64 %indvars.iv
  %1 = load i32, ptr %arrayidx2, align 4
  %add = add nsw i32 %1, %0
  %2 = getelementptr [4 x i8], ptr %c, i64 %indvars.iv
  %arrayidx4 = getelementptr i8, ptr %2, i64 -4
  %3 = load i32, ptr %arrayidx4, align 4
  %add5 = add nsw i32 %add, %3
  store i32 %add5, ptr %arrayidx, align 4
  %4 = load i32, ptr %2, align 4
  %arrayidx11 = getelementptr inbounds nuw [4 x i8], ptr %d, i64 %indvars.iv
  %5 = load i32, ptr %arrayidx11, align 4
  %mul = mul nsw i32 %5, %4
  store i32 %mul, ptr %2, align 4
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

define void @forward(i32 noundef %n, ptr noalias nofree noundef captures(none) %a, ptr noalias nofree noundef readonly captures(none) %b, ptr noalias nofree noundef writeonly captures(none) %c) {
entry:
  %cmp13 = icmp sgt i32 %n, 1
  br i1 %cmp13, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body, %for.body.preheader
  %indvars.iv = phi i64 [ 1, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %b, i64 %indvars.iv
  %0 = load i32, ptr %arrayidx, align 4
  %add = add nsw i32 %0, 1
  %arrayidx2 = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %indvars.iv
  store i32 %add, ptr %arrayidx2, align 4
  %arrayidx4 = getelementptr i8, ptr %arrayidx2, i64 -4
  %1 = load i32, ptr %arrayidx4, align 4
  %mul = mul nsw i32 %1, 3
  %arrayidx6 = getelementptr inbounds nuw [4 x i8], ptr %c, i64 %indvars.iv
  store i32 %mul, ptr %arrayidx6, align 4
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

define void @mixed(i32 noundef %n, ptr noalias nofree noundef captures(none) %a, ptr noalias nofree noundef readonly captures(none) %b, ptr noalias nofree noundef writeonly captures(none) %c) {
entry:
  %cmp15 = icmp sgt i32 %n, 1
  br i1 %cmp15, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body, %for.body.preheader
  %indvars.iv = phi i64 [ 1, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %.idx = shl i64 %indvars.iv, 2
  %0 = getelementptr i8, ptr %a, i64 %.idx
  %arrayidx = getelementptr i8, ptr %0, i64 -2
  %1 = load i16, ptr %arrayidx, align 2
  %mul1 = mul i16 %1, 3
  %arrayidx4 = getelementptr inbounds nuw [2 x i8], ptr %c, i64 %indvars.iv
  store i16 %mul1, ptr %arrayidx4, align 2
  %arrayidx6 = getelementptr inbounds nuw [4 x i8], ptr %b, i64 %indvars.iv
  %2 = load i32, ptr %arrayidx6, align 4
  %add = add nsw i32 %2, 1
  %arrayidx8 = getelementptr inbounds nuw [4 x i8], ptr %a, i64 %indvars.iv
  store i32 %add, ptr %arrayidx8, align 4
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}
