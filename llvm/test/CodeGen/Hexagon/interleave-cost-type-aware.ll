; RUN: opt -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio \
; RUN:     --enable-hexagon-scalar-vectorization \
; RUN:     -passes='loop-vectorize' -debug-only=loop-vectorize \
; RUN:     -disable-output %s 2>&1 | FileCheck %s

; REQUIRES: asserts

; getInterleavedMemoryOpCost's lane-assembly penalty for a factor-N group is
; type-aware: v2i32/v2f32 elements get a cheap ISA-derived cost (each member
; deinterleaves via one register-half extract-and-combine, confirmed on real
; codegen to be 1-2 register copies -- see the v4i32/v4f32 case in
; getShuffleCost), while narrower element types pay a flat
; Factor * ((NumElts - 1) + NumElts / 2) term because their repack
; is a genuine multi-instruction scalar-load-and-pack sequence (confirmed on
; real codegen to run into memuh/insert/combine chains).

; A v4i16-element (narrow) factor-2 interleave over two source arrays -- a
; two-tap FIR filter.  The flat term must still hold
; this at VF=1: vectorizing pays for scalar-load-and-pack overhead that is
; not worth it.
; CHECK-LABEL: LV: Found a loop:
; CHECK: LV: Selecting VF: 1.
define i32 @fir2(ptr noalias readonly %in, ptr noalias readonly %B, i32 %d) {
entry:
  %cmp22 = icmp sgt i32 %d, 0
  br i1 %cmp22, label %for.body, label %for.cond.cleanup

for.cond.cleanup:
  %acc.0.lcssa = phi i32 [ 0, %entry ], [ %add11, %for.body ]
  ret i32 %acc.0.lcssa

for.body:
  %arrayidx.phi = phi ptr [ %arrayidx.inc, %for.body ], [ %in, %entry ]
  %arrayidx1.phi = phi ptr [ %arrayidx1.inc, %for.body ], [ %B, %entry ]
  %j.024 = phi i32 [ %add12, %for.body ], [ 0, %entry ]
  %acc.023 = phi i32 [ %add11, %for.body ], [ 0, %entry ]
  %0 = load i16, ptr %arrayidx.phi, align 2
  %conv = sext i16 %0 to i32
  %1 = load i16, ptr %arrayidx1.phi, align 2
  %conv2 = sext i16 %1 to i32
  %mul = mul nsw i32 %conv2, %conv
  %add = add nsw i32 %mul, %acc.023
  %sub4 = xor i32 %j.024, -1
  %arrayidx5 = getelementptr inbounds [2 x i8], ptr %in, i32 %sub4
  %2 = load i16, ptr %arrayidx5, align 2
  %conv6 = sext i16 %2 to i32
  %arrayidx8 = getelementptr inbounds nuw i8, ptr %arrayidx1.phi, i32 2
  %3 = load i16, ptr %arrayidx8, align 2
  %conv9 = sext i16 %3 to i32
  %mul10 = mul nsw i32 %conv9, %conv6
  %add11 = add nsw i32 %add, %mul10
  %add12 = add nuw nsw i32 %j.024, 2
  %cmp = icmp slt i32 %add12, %d
  %arrayidx.inc = getelementptr i8, ptr %arrayidx.phi, i32 -4
  %arrayidx1.inc = getelementptr i8, ptr %arrayidx1.phi, i32 4
  br i1 %cmp, label %for.body, label %for.cond.cleanup
}

; A v4i32-element (word) factor-2 interleave over a single source array
; (a sum of squares, x[i]*x[i] + x[i+1]*x[i+1]).  Each deinterleave
; is a cheap register-half extract, so the group's total cost is low enough
; to vectorize.
; CHECK-LABEL: LV: Found a loop:
; CHECK: LV: Selecting VF: 2.
define i32 @sum_i32_interleave(ptr noalias readonly %x, i32 %len) {
entry:
  %sub = add nsw i32 %len, -1
  %cmp19 = icmp sgt i32 %len, 1
  br i1 %cmp19, label %for.body, label %for.cond.cleanup

for.cond.cleanup:
  %nrg.0.lcssa = phi i32 [ 0, %entry ], [ %add7, %for.body ]
  ret i32 %nrg.0.lcssa

for.body:
  %arrayidx.phi = phi ptr [ %arrayidx.inc, %for.body ], [ %x, %entry ]
  %i.021 = phi i32 [ %add8, %for.body ], [ 0, %entry ]
  %nrg.020 = phi i32 [ %add7, %for.body ], [ 0, %entry ]
  %0 = load i32, ptr %arrayidx.phi, align 4
  %mul = mul nsw i32 %0, %0
  %add = add nsw i32 %mul, %nrg.020
  %arrayidx3 = getelementptr inbounds nuw i8, ptr %arrayidx.phi, i32 4
  %1 = load i32, ptr %arrayidx3, align 4
  %mul6 = mul nsw i32 %1, %1
  %add7 = add nsw i32 %add, %mul6
  %add8 = add nuw nsw i32 %i.021, 2
  %cmp = icmp slt i32 %add8, %sub
  %arrayidx.inc = getelementptr i8, ptr %arrayidx.phi, i32 8
  br i1 %cmp, label %for.body, label %for.cond.cleanup
}

; A narrow (i16) factor-2 interleave, to pin the *magnitude* of the
; lane-assembly term rather than just its presence.  The group is two align-2
; i16 loads per lane: (3 - log2(2)) per load, plus
; Factor * ((NumElts - 1) + NumElts / 2) to pack the lanes.  At VF 2
; (<4 x i16>) that is 4 * 2 + 2 * (3 + 2) = 18; without the NumElts / 2
; insert-high term it would be 14.
; CHECK-LABEL: LV: Found a loop: body
; CHECK: LV: Memory widening: InterleaveCost = 18,
define i32 @narrow_interleave_flip(ptr noalias readonly %a, i32 %n) {
entry:
  %c = icmp sgt i32 %n, 0
  br i1 %c, label %body, label %exit

exit:
  %r = phi i32 [ 0, %entry ], [ %acc.next, %body ]
  ret i32 %r

body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %body ]
  %acc = phi i32 [ 0, %entry ], [ %acc.next, %body ]
  %i2 = shl i32 %i, 1
  %p0 = getelementptr i16, ptr %a, i32 %i2
  %v0 = load i16, ptr %p0, align 2
  %e0 = sext i16 %v0 to i32
  %o = or disjoint i32 %i2, 1
  %p1 = getelementptr i16, ptr %a, i32 %o
  %v1 = load i16, ptr %p1, align 2
  %e1 = sext i16 %v1 to i32
  %m0 = mul i32 %e0, %e1
  %acc.next = add i32 %acc, %m0
  %i.next = add i32 %i, 1
  %cmp = icmp slt i32 %i.next, %n
  br i1 %cmp, label %body, label %exit
}
