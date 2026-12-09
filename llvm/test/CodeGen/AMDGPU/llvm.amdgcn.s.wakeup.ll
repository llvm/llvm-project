; RUN: llc -mtriple=amdgpu8.02 -global-isel=0 < %s | FileCheck %s --check-prefixes=CHECK,GFX8
; RUN: llc -mtriple=amdgpu8.02 -global-isel=1 < %s | FileCheck %s --check-prefixes=CHECK,GFX8
; RUN: llc -mtriple=amdgpu13.10 -global-isel=0 < %s | FileCheck %s --check-prefixes=CHECK,GFX13
; RUN: llc -mtriple=amdgpu13.10 -global-isel=1 < %s | FileCheck %s --check-prefixes=CHECK,GFX13
; RUN: not llc -mtriple=amdgpu7.00 -filetype=null < %s 2>&1 | FileCheck %s --check-prefix=ERR

; ERR: llvm.amdgcn.s.wakeup requires target feature 'gfx8-insts'

define amdgpu_kernel void @wakeup() {
; CHECK-LABEL: wakeup:
; GFX8:  s_wakeup{{$}}
; GFX13: s_wakeup 0{{$}}
  call void @llvm.amdgcn.s.wakeup(i32 0)
  ret void
}
