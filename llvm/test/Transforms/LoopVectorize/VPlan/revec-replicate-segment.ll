; RUN: opt -passes=loop-vectorize -vectorize-vector-loops -disable-output \
; RUN:     -force-vector-width=1 -force-vector-interleave=2 -vplan-verify-each \
; RUN:     -vplan-print-before=VPlanTransforms::dropPoisonGeneratingRecipes < %s 2>&1 | FileCheck %s
; RUN: opt -passes=loop-vectorize -vectorize-vector-loops -disable-output \
; RUN:     -force-vector-width="vscale x 1" -force-vector-interleave=1 -vplan-verify-each \
; RUN:     -vplan-print-before=VPlanTransforms::dropPoisonGeneratingRecipes < %s 2>&1 | FileCheck %s --check-prefix=WIDEN
; RUN: opt -passes=loop-vectorize -vectorize-vector-loops -disable-output \
; RUN:     -force-vector-width="vscale x 2" -force-vector-interleave=1 -vplan-verify-each \
; RUN:     -vplan-print-before=VPlanTransforms::dropPoisonGeneratingRecipes < %s 2>&1 | FileCheck %s --check-prefix=WIDEN

; Use segment replication at VF=1 and widening at vector VFs.

; CHECK-LABEL: VPlan for loop in 'replicate_segment' before VPlanTransforms::dropPoisonGeneratingRecipes
; CHECK: VPlan 'Initial VPlan for VF={1},UF>=1'
; CHECK: CLONE ir<%s> = getelementptr
; CHECK-NEXT: REPLICATE-SEGMENT ir<%v> = load ir<%s>
; CHECK-NEXT: REPLICATE-SEGMENT ir<%sum> = add ir<%v>,
; CHECK-NEXT: REPLICATE-SEGMENT ir<%ext> = sext ir<%sum>
; CHECK-NEXT: CLONE ir<%d> = getelementptr
; CHECK-NEXT: REPLICATE-SEGMENT store ir<%ext>, ir<%d>

; WIDEN-LABEL: VPlan for loop in 'replicate_segment' before VPlanTransforms::dropPoisonGeneratingRecipes
; WIDEN: WIDEN ir<%v> = load
; WIDEN-NEXT: WIDEN ir<%sum> = add ir<%v>,
; WIDEN-NEXT: WIDEN-CAST ir<%ext> = sext ir<%sum> to i64
; WIDEN: WIDEN store {{.*}}, ir<%ext>, align 16

define void @replicate_segment(ptr noalias %dst, ptr noalias %src) {
entry:
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = getelementptr <4 x i32>, ptr %src, i64 %iv
  %v = load <4 x i32>, ptr %s, align 16
  %sum = add <4 x i32> %v, <i32 1, i32 2, i32 3, i32 4>
  %ext = sext <4 x i32> %sum to <4 x i64>
  %d = getelementptr <4 x i64>, ptr %dst, i64 %iv
  store <4 x i64> %ext, ptr %d, align 16
  %next = add nuw i64 %iv, 1
  %done = icmp eq i64 %next, 1024
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
