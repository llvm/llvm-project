; RUN: not opt -S -mtriple=amdgpu-amdhsa -si-annotate-control-flow -disable-output < %s 2>&1 | FileCheck %s

; SIAnnotateControlFlow expects divergent control flow to have been
; structurized. Here the divergent branch in %b is in a loop and its second
; successor has already been visited, which makes it look like the latch, but
; that successor is not the loop header.

; CHECK: LLVM ERROR: cannot annotate unstructured control flow in 'unstructured_loop'

define amdgpu_ps void @unstructured_loop(i32 inreg %uniform, i32 %divergent, ptr addrspace(1) %p) {
entry:
  br label %header

header:
  %uc = icmp eq i32 %uniform, 0
  br i1 %uc, label %a, label %b

a:
  br label %join

b:
  %dc = icmp eq i32 %divergent, 0
  br i1 %dc, label %body, label %join

body:
  store volatile i32 0, ptr addrspace(1) %p
  br label %join

join:
  %lc = icmp ugt i32 %uniform, 1
  br i1 %lc, label %header, label %exit

exit:
  ret void
}
