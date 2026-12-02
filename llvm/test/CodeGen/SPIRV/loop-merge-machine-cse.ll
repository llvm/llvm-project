; RUN: llc -verify-machineinstrs -O2 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; MachineCSE hoists the `or` into the loop header, but not past the OpLoopMerge.

; CHECK:      OpPhi
; CHECK-NOT:  OpLabel
; CHECK:      OpBitwiseOr
; CHECK-NOT:  OpLabel
; CHECK:      OpLoopMerge %[[#]] %[[#]] DontUnroll
; CHECK-NEXT: OpBranchConditional

define spir_kernel void @k(i1 %c, ptr addrspace(1) %out) {
entry:
  br label %header

exit:
  %r = or i64 %i, 1
  store i64 %r, ptr addrspace(1) %out
  ret void

header:
  %i = phi i64 [ %i.next, %latch ], [ 0, %entry ]
  br i1 %c, label %latch, label %exit

latch:
  %i.next = or i64 %i, 1
  br label %header, !llvm.loop !0
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}
