; RUN: not opt -S -mtriple=amdgpu-amdhsa -si-annotate-control-flow -disable-output < %s 2>&1 | FileCheck %s

; SIAnnotateControlFlow expects divergent control flow to have been
; structurized. Here the two sides of the divergent branch in %body only meet
; again in %join, where the control flow opened by the branch in %entry should
; be closed, so that never happens.

; CHECK: LLVM ERROR: cannot annotate unstructured control flow in 'unstructured_unclosed'

define amdgpu_ps void @unstructured_unclosed(i32 %divergent0, i32 %divergent1, ptr addrspace(1) %p) {
entry:
  %dc0 = icmp eq i32 %divergent0, 0
  br i1 %dc0, label %body, label %join

body:
  %dc1 = icmp eq i32 %divergent1, 0
  br i1 %dc1, label %x, label %y

x:
  store volatile i32 0, ptr addrspace(1) %p
  br label %join

y:
  store volatile i32 1, ptr addrspace(1) %p
  br label %join

join:
  ret void
}
