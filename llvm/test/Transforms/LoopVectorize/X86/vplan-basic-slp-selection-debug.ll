; REQUIRES: asserts
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx -enable-vplan-basic-slp -debug-only=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=SELECTED
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=4 -debug-only=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=UNROLLED
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -enable-vplan-basic-slp -debug-only=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx -debug-only=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=OFF

; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx -enable-vplan-basic-slp -pass-remarks=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=REMARK
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -enable-vplan-basic-slp -pass-remarks=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=REMARK-VEC
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx -enable-vplan-basic-slp -vplan-print-after=VPlanTransforms::basicSLP,VPlanTransforms::materializeSLPLeftovers -vplan-verify-each -disable-output < %s 2>&1 | FileCheck %s --check-prefix=PASSES

; A packed plan keeps VF=1, so "Selecting VF: 1" alone cannot tell it apart
; from the plain scalar plan. The debug output has to say which plan won:
;
;   SELECTED   the SLP plan wins the cost comparison against interleaving.
;   UNROLLED   the same, with the body pre-unrolled, so the prebuilt UF shows.
;   REJECTED   a wider target makes the widened loop cheaper than the packed
;              one: the vector plan is selected and the SLP candidate is
;              reported as not selected.
;   OFF        without -enable-vplan-basic-slp there is no SLP candidate, so
;              nothing about SLP may be printed.

;   REMARK     the optimization remark says the loop was packed by SLP.
;   REMARK-VEC the same remark is not changed for a plan that was not packed.
;   PASSES     the SLP steps run through the usual pass wrapper, so they can be
;              printed and verified like any other VPlan transform.

; REMARK:     remark: {{.*}}vectorized loop (vectorization width: 1, interleaved count: 1) using VPlan SLP packing
; REMARK-VEC: remark: {{.*}}vectorized loop (vectorization width: 8, interleaved count: 1){{$}}

; PASSES:      VPlan for loop in 'packed_beats_interleaving' after VPlanTransforms::basicSLP
; PASSES-NEXT:  VPlan 'Initial SLP VPlan for VF={1},UF>=1' {
; PASSES:       VPlan for loop in 'packed_beats_interleaving' after VPlanTransforms::materializeSLPLeftovers
; PASSES-NEXT:  VPlan 'Initial SLP VPlan for VF={1},UF>=1' {

; SELECTED:      LV: Selecting VF: 1.
; SELECTED-NEXT: LV: Selecting SLP plan (prebuilt UF=1).
; SELECTED:      Executing best plan with VF=1, UF=1 (SLP plan, prebuilt UF=1)

; UNROLLED:      LV: Selecting VF: 1.
; UNROLLED-NEXT: LV: Selecting SLP plan (prebuilt UF=4).
; UNROLLED:      Executing best plan with VF=1, UF=4 (SLP plan, prebuilt UF=4)

; REJECTED-NOT:  Selecting SLP plan
; REJECTED:      LV: Selecting VF: 8.
; REJECTED-NEXT: LV: SLP plan not selected.
; REJECTED:      Executing best plan with VF=8, UF=1{{$}}

; OFF-NOT: SLP plan
; OFF:     LV: Selecting VF:
; OFF-NOT: SLP plan

define void @packed_beats_interleaving(ptr noalias %a, ptr noalias %b, float %s, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %o = shl nsw i64 %i, 2
  %ap0 = getelementptr inbounds float, ptr %a, i64 %o
  %bp0 = getelementptr inbounds float, ptr %b, i64 %o
  %o1 = or disjoint i64 %o, 1
  %ap1 = getelementptr inbounds float, ptr %a, i64 %o1
  %bp1 = getelementptr inbounds float, ptr %b, i64 %o1
  %o2 = or disjoint i64 %o, 2
  %ap2 = getelementptr inbounds float, ptr %a, i64 %o2
  %bp2 = getelementptr inbounds float, ptr %b, i64 %o2
  %o3 = or disjoint i64 %o, 3
  %ap3 = getelementptr inbounds float, ptr %a, i64 %o3
  %bp3 = getelementptr inbounds float, ptr %b, i64 %o3
  %v0 = load float, ptr %bp0, align 16
  %v1 = load float, ptr %bp1, align 4
  %v2 = load float, ptr %bp2, align 8
  %v3 = load float, ptr %bp3, align 4
  %r0 = fmul float %v0, %s
  %r1 = fmul float %v1, %s
  %r2 = fmul float %v2, %s
  %r3 = fmul float %v3, %s
  store float %r0, ptr %ap0, align 16
  store float %r1, ptr %ap1, align 4
  store float %r2, ptr %ap2, align 8
  store float %r3, ptr %ap3, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
