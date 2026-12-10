; RUN: opt -passes="loop-idiom" -loop-idiom-force-memset-pattern-intrinsic < %s -S | FileCheck %s

; Enzyme type annotations on loads/stores/mem intrinsics are preserved as
; "enzyme_truetype" on the formed mem intrinsic.

declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)
declare void @llvm.memset.p0.i64(ptr writeonly, i8, i64, i1 immarg)

; A memcpy of doubles, typed by "enzyme_type".
define void @memcpy_type(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @memcpy_type(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 256, i1 false), !enzyme_truetype [[DOUBLE:![0-9]+]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sp = getelementptr inbounds double, ptr %src, i64 %i
  %v = load double, ptr %sp, align 8, !enzyme_type !0
  %dp = getelementptr inbounds double, ptr %dst, i64 %i
  store double %v, ptr %dp, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 32
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; A memset of doubles with an unknown trip count.
define void @memset_truetype(ptr %dst, i64 %n) {
; CHECK-LABEL: @memset_truetype(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 %{{.*}}, i1 false), !enzyme_truetype [[DOUBLE]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %dp = getelementptr inbounds double, ptr %dst, i64 %i
  store double 0.0, ptr %dp, align 8, !enzyme_truetype !2
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; A memset of doubles typed by "enzyme_stored_type".
define void @memset_stored_type(ptr %dst, i64 %n) {
; CHECK-LABEL: @memset_stored_type(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 %{{.*}}, i1 false), !enzyme_truetype [[DOUBLE]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %dp = getelementptr inbounds double, ptr %dst, i64 %i
  store double 0.0, ptr %dp, align 8, !enzyme_stored_type !0
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; A {double, integer} layout, repeated over a known size.
define void @memcpy_mixed(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @memcpy_mixed(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 16 %dst, ptr align 16 %src, i64 64, i1 false), !enzyme_truetype [[MIXED:![0-9]+]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sp = getelementptr inbounds i128, ptr %src, i64 %i
  %v = load i128, ptr %sp, align 16, !enzyme_truetype !3
  %dp = getelementptr inbounds i128, ptr %dst, i64 %i
  store i128 %v, ptr %dp, align 16, !enzyme_truetype !3
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 4
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; The same with an unknown size: dropped.
define void @memcpy_mixed_unknown(ptr noalias %dst, ptr noalias %src, i64 %n) {
; CHECK-LABEL: @memcpy_mixed_unknown(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 16 %dst, ptr align 16 %src, i64 %{{.*}}, i1 false){{$}}
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sp = getelementptr inbounds i128, ptr %src, i64 %i
  %v = load i128, ptr %sp, align 16, !enzyme_truetype !3
  %dp = getelementptr inbounds i128, ptr %dst, i64 %i
  store i128 %v, ptr %dp, align 16
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Conflicting annotations: dropped.
define void @memcpy_conflict(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @memcpy_conflict(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 256, i1 false){{$}}
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sp = getelementptr inbounds i64, ptr %src, i64 %i
  %v = load i64, ptr %sp, align 8, !enzyme_type !0
  %dp = getelementptr inbounds i64, ptr %dst, i64 %i
  store i64 %v, ptr %dp, align 8, !enzyme_truetype !4
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 32
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Adjacent stores of the same type in a loop, with an unknown trip count.
define void @memset_adjacent_uniform(ptr %dst, i64 %n) {
; CHECK-LABEL: @memset_adjacent_uniform(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 %{{.*}}, i1 false), !enzyme_truetype [[DOUBLE]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p0 = getelementptr inbounds { double, double }, ptr %dst, i64 %i, i32 0
  store double 0.0, ptr %p0, align 8, !enzyme_truetype !2
  %p1 = getelementptr inbounds { double, double }, ptr %dst, i64 %i, i32 1
  store double 0.0, ptr %p1, align 8, !enzyme_truetype !2
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Adjacent stores of {double, i64} in a loop with a known trip count.
define void @memset_adjacent_mixed(ptr %dst) {
; CHECK-LABEL: @memset_adjacent_mixed(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 64, i1 false), !enzyme_truetype [[MIXED]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p0 = getelementptr inbounds { double, i64 }, ptr %dst, i64 %i, i32 0
  store double 0.0, ptr %p0, align 8, !enzyme_truetype !2
  %p1 = getelementptr inbounds { double, i64 }, ptr %dst, i64 %i, i32 1
  store i64 0, ptr %p1, align 8, !enzyme_truetype !4
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 4
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Adjacent stores where one store is unannotated: dropped.
define void @memset_adjacent_partial(ptr %dst) {
; CHECK-LABEL: @memset_adjacent_partial(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 64, i1 false){{$}}
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p0 = getelementptr inbounds { double, i64 }, ptr %dst, i64 %i, i32 0
  store double 0.0, ptr %p0, align 8, !enzyme_truetype !2
  %p1 = getelementptr inbounds { double, i64 }, ptr %dst, i64 %i, i32 1
  store i64 0, ptr %p1, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 4
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Overlapping load/store forming memmove preserves !enzyme_truetype.
define void @memmove_truetype(ptr %out) {
; CHECK-LABEL: @memmove_truetype(
; CHECK: call void @llvm.memmove.p0.p0.i64(ptr align 8 %out, ptr align 8 %src, i64 256, i1 false), !enzyme_truetype [[DOUBLE]]
entry:
  %src = getelementptr double, ptr %out, i32 16
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sp = getelementptr inbounds double, ptr %src, i64 %i
  %v = load double, ptr %sp, align 8, !enzyme_type !0
  %dp = getelementptr inbounds double, ptr %out, i64 %i
  store double %v, ptr %dp, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 32
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Promoting a strided memcpy inside a loop repeats its mixed layout.
define void @loop_memcpy_mixed(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @loop_memcpy_mixed(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 64, i1 false), !enzyme_truetype [[MIXED]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sp = getelementptr inbounds [16 x i8], ptr %src, i64 %i
  %dp = getelementptr inbounds [16 x i8], ptr %dst, i64 %i
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dp, ptr align 8 %sp, i64 16, i1 false), !enzyme_truetype !3
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 4
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; Promoting a strided memset inside a loop preserves uniform layout for unknown n.
define void @loop_memset_uniform(ptr %dst, i64 %n) {
; CHECK-LABEL: @loop_memset_uniform(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 %{{.*}}, i1 false), !enzyme_truetype [[DOUBLE]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %dp = getelementptr inbounds [16 x i8], ptr %dst, i64 %i
  call void @llvm.memset.p0.i64(ptr align 8 %dp, i8 0, i64 16, i1 false), !enzyme_truetype !2
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; A memset.pattern of non-zero doubles preserves !enzyme_truetype.
define void @memset_pattern_truetype(ptr %dst, i64 %n) {
; CHECK-LABEL: @memset_pattern_truetype(
; CHECK: call void @llvm.experimental.memset.pattern.p0.f64.i64(ptr align 8 %dst, double 3.141590e+00, i64 %{{.*}}, i1 false), !enzyme_truetype [[DOUBLE]]
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %dp = getelementptr inbounds double, ptr %dst, i64 %i
  store double 3.14159e+00, ptr %dp, align 8, !enzyme_truetype !2
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

; CHECK-DAG: [[DOUBLE]] = !{!"Float@double", i64 0}
; CHECK-DAG: [[MIXED]] = !{!"Float@double", i64 0, !"Integer", i64 8, !"Float@double", i64 16, !"Integer", i64 24, !"Float@double", i64 32, !"Integer", i64 40, !"Float@double", i64 48, !"Integer", i64 56}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Float@double"}
!2 = !{!"Float@double", i64 0}
!3 = !{!"Float@double", i64 0, !"Integer", i64 8}
!4 = !{!"Integer", i64 0}
