; RUN: opt -mtriple=hexagon -mcpu=hexagonv73 --enable-hexagon-scalar-vectorization \
; RUN:     -passes=loop-vectorize -S < %s | FileCheck %s --check-prefix=SCALAR-SIMD
; RUN: opt -mtriple=hexagon -mcpu=hexagonv73 -mattr=+hvxv73,+hvx-length128b \
; RUN:     --enable-hexagon-scalar-vectorization -hexagon-autohvx \
; RUN:     -passes=loop-vectorize -S < %s | FileCheck %s --check-prefix=HVX

; The scalar core's vector datapath is one 64-bit register pair, so the
; scalar-SIMD path only claims vector types that fit a single pair.  A wider
; type legalizes into several pairs whose lanes have to be assembled and which
; spill, so getArithmeticInstrCost keeps those unrepresentable.
;
; This matters on HVX targets too: isTypeForHVX is false for everything below
; the width HVX widens, not just for what fits a register pair, so without the
; bound a type like <8 x i32> would fall to the scalar path and appear as a tail
; beside the HVX main loop.

; SCALAR-SIMD-LABEL: @add_i32(
; SCALAR-SIMD:     add {{.*}}<2 x i32>
; SCALAR-SIMD-NOT: add {{.*}}<4 x i32>
; SCALAR-SIMD-NOT: add {{.*}}<8 x i32>

; HVX-LABEL: @add_i32(
; HVX:     add {{.*}}<32 x i32>
; HVX-NOT: add {{.*}}<4 x i32>
; HVX-NOT: add {{.*}}<8 x i32>

define void @add_i32(ptr noalias %c, ptr noalias %a, ptr noalias %b, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %pa = getelementptr inbounds i32, ptr %a, i32 %iv
  %pb = getelementptr inbounds i32, ptr %b, i32 %iv
  %pc = getelementptr inbounds i32, ptr %c, i32 %iv
  %va = load i32, ptr %pa, align 4
  %vb = load i32, ptr %pb, align 4
  %s = add nsw i32 %va, %vb
  store i32 %s, ptr %pc, align 4
  %iv.next = add nuw nsw i32 %iv, 1
  %done = icmp eq i32 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; SCALAR-SIMD-LABEL: @dot_i32(
; SCALAR-SIMD:     mul {{.*}}<2 x i32>
; SCALAR-SIMD-NOT: mul {{.*}}<4 x i32>
; SCALAR-SIMD-NOT: mul {{.*}}<8 x i32>

; HVX-LABEL: @dot_i32(
; HVX:     mul {{.*}}<32 x i32>
; HVX-NOT: mul {{.*}}<4 x i32>
; HVX-NOT: mul {{.*}}<8 x i32>

define i32 @dot_i32(ptr noalias %a, ptr noalias %b, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %add, %loop ]
  %pa = getelementptr inbounds i32, ptr %a, i32 %iv
  %pb = getelementptr inbounds i32, ptr %b, i32 %iv
  %va = load i32, ptr %pa, align 4
  %vb = load i32, ptr %pb, align 4
  %m = mul nsw i32 %va, %vb
  %add = add nsw i32 %acc, %m
  %iv.next = add nuw nsw i32 %iv, 1
  %done = icmp eq i32 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %res = phi i32 [ 0, %entry ], [ %add, %loop ]
  ret i32 %res
}
