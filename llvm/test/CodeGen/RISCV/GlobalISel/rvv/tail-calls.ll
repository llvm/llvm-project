; RUN: llc -mtriple=riscv64 -mattr=+v -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=riscv32 -mattr=+v -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s

declare void @scalar_callee()
declare riscv_vector_cc void @vector_cc_callee()

; A riscv_vector_cc caller preserves v1-v7 and v24-v31, so it must not
; tail-call a scalar ccc callee that clobbers all vector registers.
define riscv_vector_cc void @vector_cc_caller_scalar_callee() nounwind {
; CHECK-LABEL: vector_cc_caller_scalar_callee:
; CHECK:         call scalar_callee
; CHECK:         ret
entry:
  tail call void @scalar_callee()
  ret void
}

; A riscv_vector_cc caller can tail-call another riscv_vector_cc callee.
define riscv_vector_cc void @vector_cc_caller_vector_cc_callee() nounwind {
; CHECK-LABEL: vector_cc_caller_vector_cc_callee:
; CHECK-NOT:     call vector_cc_callee
; CHECK:         tail vector_cc_callee
; CHECK-NOT:     ret
entry:
  tail call riscv_vector_cc void @vector_cc_callee()
  ret void
}

; A plain ccc caller taking a scalable vector does not preserve v1-v7 or
; v24-v31, so it can tail-call a scalar ccc callee (matching SelectionDAG).
define void @ccc_vec_caller_scalar_callee(<vscale x 2 x i32> %v) nounwind {
; CHECK-LABEL: ccc_vec_caller_scalar_callee:
; CHECK-NOT:     call scalar_callee
; CHECK:         tail scalar_callee
; CHECK-NOT:     ret
entry:
  tail call void @scalar_callee()
  ret void
}
