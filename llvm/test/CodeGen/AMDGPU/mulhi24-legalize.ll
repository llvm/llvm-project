; REQUIRES: asserts
; RUN: llc -mtriple=amdgpu9.00 -global-isel=0 -debug-only=legalizedag -o /dev/null < %s 2>&1 | FileCheck %s

; Plain operands let the intrinsics reach operation legalization.

define i32 @mulhi_i24(i32 %x, i32 %y) {
; CHECK: replacing: {{.*}} = llvm.amdgcn.mulhi.i24
; CHECK-NEXT: with: {{.*}} = AMDGPUISD::MULHI_I24
  %result = call i32 @llvm.amdgcn.mulhi.i24(i32 %x, i32 %y)
  ret i32 %result
}

define i32 @mulhi_u24(i32 %x, i32 %y) {
; CHECK: replacing: {{.*}} = llvm.amdgcn.mulhi.u24
; CHECK-NEXT: with: {{.*}} = AMDGPUISD::MULHI_U24
  %result = call i32 @llvm.amdgcn.mulhi.u24(i32 %x, i32 %y)
  ret i32 %result
}
