; RUN: not llc -global-isel=0 -mtriple=amdgpu9.0a -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=1 -global-isel-abort=0 -mtriple=amdgpu9.0a -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=0 -mtriple=amdgpu9.42 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=1 -global-isel-abort=0 -mtriple=amdgpu9.42 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=0 -mtriple=amdgpu9.50 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=1 -global-isel-abort=0 -mtriple=amdgpu9.50 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=0 -mtriple=amdgpu12.50 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=1 -global-isel-abort=0 -mtriple=amdgpu12.50 -filetype=null < %s 2>&1 | FileCheck %s

; CHECK: error: {{.*}} llvm.amdgcn.exp requires target feature 'export-insts'
define amdgpu_ps void @test_exp(float %x) {
  call void @llvm.amdgcn.exp.f32(i32 0, i32 15, float %x, float %x, float %x, float %x, i1 true, i1 false)
  ret void
}
