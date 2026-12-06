; REQUIRES: asserts

; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx -enable-vplan-basic-slp -debug-only=loop-vectorize -pass-remarks=loop-vectorize -disable-output %s 2>&1 | FileCheck %s

; BasicSLP runs on VPlan0, whose body is one VPInstruction per original
; instruction. After the transform the four loads, four fmuls and four stores
; are three packed recipes carrying width 4, which is independent of the plan's
; VF. The splat of %s becomes a buildvector, since a loop-invariant operand is
; not a bundle of lanes, and is hoisted into the vector preheader. What packing
; did not take is left as a replicate recipe apiece.
;
; The cost lines show why this matters: the packed plan is priced by the VPlan
; cost model at scalar VF, and it undercuts every plan that widens the same loop
; across iterations, all of which need stride-4 interleave groups.

; CHECK-LABEL: VPlan 'Initial SLP VPlan for VF={1},UF>=1' {
; CHECK:       vector.ph:
; CHECK-NEXT:    EMIT vp<[[SPLAT:%.+]]> = buildvector ir<%s>, ir<%s>, ir<%s>, ir<%s> (width 4)
; CHECK:       vector.body:
; CHECK-NEXT:    EMIT-SCALAR ir<%i> = phi [ ir<0>, vector.ph ], [ ir<%i.next>, vector.body ]
; CHECK-NEXT:    CLONE ir<%o> = shl nsw ir<%i>, ir<2>
; CHECK-NEXT:    CLONE ir<%ap0> = getelementptr inbounds ir<%a>, ir<%o>
; CHECK-NEXT:    CLONE ir<%bp0> = getelementptr inbounds ir<%b>, ir<%o>
; CHECK-NEXT:    WIDEN ir<%v0> = load ir<%bp0>, align 16 (width 4)
; CHECK-NEXT:    WIDEN ir<%r0> = fmul ir<%v0>, vp<[[SPLAT]]> (width 4)
; CHECK-NEXT:    WIDEN store ir<%ap0>, ir<%r0>, align 16 (width 4)
; CHECK-NEXT:    CLONE ir<%i.next> = add nuw nsw ir<%i>, ir<1>
; CHECK-NEXT:    EMIT vp<%index.next> = add nuw

; CHECK:      LV: Scalar loop costs: 18.
; CHECK:      Cost of 1 for VF 1: WIDEN ir<%v0> = load ir<%bp0>, align 16 (width 4)
; CHECK-NEXT: Cost of 1 for VF 1: WIDEN ir<%r0> = fmul ir<%v0>, vp<{{%.+}}> (width 4)
; CHECK-NEXT: Cost of 1 for VF 1: WIDEN store ir<%ap0>, ir<%r0>, align 16 (width 4)
; CHECK:      Cost for VF 1: 7 (Estimated cost per lane: 7)
; CHECK:      Cost for VF 2: 33 (Estimated cost per lane: 16.5)
; CHECK:      Cost for VF 4: 67 (Estimated cost per lane: 16.8)
; CHECK:      Cost for VF 8: 139 (Estimated cost per lane: 17.4)
; CHECK:      LV: Selecting VF: 1.
; CHECK:      remark: {{.*}} vectorized loop (vectorization width: 1, interleaved count: 1)

define void @strided_block(ptr noalias %a, ptr noalias %b, float %s, i64 %n) {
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
