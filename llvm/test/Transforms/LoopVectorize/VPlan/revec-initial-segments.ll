; RUN: opt -passes=loop-vectorize -vectorize-vector-loops \
; RUN:   -force-vector-interleave=1 -force-vector-width="vscale x 1" -disable-output -vplan-verify-each \
; RUN:   -vplan-print-before=VPlanTransforms::dropPoisonGeneratingRecipes %s 2>&1 | FileCheck %s
; RUN: opt -passes=loop-vectorize -vectorize-vector-loops \
; RUN:   -force-vector-interleave=1 -force-vector-width="vscale x 2" -disable-output -vplan-verify-each \
; RUN:   -vplan-print-before=VPlanTransforms::dropPoisonGeneratingRecipes %s 2>&1 | FileCheck %s

; Check how uniform vectors are handled in VPlan:
; - livein vectors get an explicit repeat-segment
; - liveout vectors get an explicit extract-last-segment
; - uniform vectors in the loop become a REPLICATE-SEGMENT

; CHECK-LABEL: VPlan for loop in 'segments' before VPlanTransforms::dropPoisonGeneratingRecipes
; CHECK: vector.ph:
; CHECK:   repeat-segment ir<%input>, ir<4>
; CHECK: vector.body:
; CHECK:   REPLICATE-SEGMENT ir<%v> = load
; CHECK: middle.block:
; CHECK:   extract-last-segment {{.*}} to <4 x i32>

define <4 x i32> @segments(ptr noalias %dst, ptr noalias %src, <4 x i32> %input, i64 %n) {
entry:
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %v = load <4 x i32>, ptr %src, align 16
  %sum = add <4 x i32> %input, %v
  %p = getelementptr <4 x i32>, ptr %dst, i64 %iv
  store <4 x i32> %sum, ptr %p, align 16
  %next = add nuw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  %result = phi <4 x i32> [ %sum, %loop ]
  ret <4 x i32> %result
}
