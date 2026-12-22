; RUN: not opt -S -mtriple=amdgpu-amdhsa -si-annotate-control-flow -disable-output < %s 2>&1 | FileCheck %s

; SIAnnotateControlFlow expects divergent control flow to have been
; structurized. Here the second successor of the divergent branch in %b has
; already been visited by way of %a, but the branch is not in a loop.

; CHECK: LLVM ERROR: cannot annotate unstructured control flow in 'unstructured_visited'

define amdgpu_ps void @unstructured_visited(i32 inreg %uniform, i32 %divergent, ptr addrspace(1) %p) {
entry:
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
  ret void
}
