; REQUIRES: asserts
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs \
; RUN:     -precompute-phys-liveness -stop-after=si-lower-sgpr-spills \
; RUN:     -o - %s | FileCheck %s

; Make sure there's no verifier error from stale regunit live ranges of the
; physical VGPR used to spill callee-saved SGPRs.

declare void @ext()

; CHECK-LABEL: name: f
; CHECK: [[LANE:\$vgpr[0-9]+]] = SI_SPILL_S32_TO_VGPR $sgpr30, 0, [[LANE]],
; CHECK: [[LANE]] = SI_SPILL_S32_TO_VGPR killed $sgpr31, 1, [[LANE]],
; CHECK: $sgpr30 = SI_RESTORE_S32_FROM_VGPR [[LANE]], 0
; CHECK: $sgpr31 = SI_RESTORE_S32_FROM_VGPR [[LANE]], 1
define void @f() {
  call void @ext()
  ret void
}
