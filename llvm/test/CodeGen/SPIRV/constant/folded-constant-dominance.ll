; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; Both adds fold to 3 in sibling blocks, so neither copy dominates the other.

; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#C3:]] = OpConstant %[[#I32]] 3
; CHECK: OpPhi %[[#I32]] %[[#C3]] %[[#]] %[[#C3]] %[[#]]

define spir_kernel void @sibling(ptr addrspace(1) %p, i1 %c) {
entry:
  br i1 %c, label %a, label %b
a:
  %x = add i32 1, 2
  br label %exit
b:
  %y = add i32 2, 1
  br label %exit
exit:
  %r = phi i32 [ %x, %a ], [ %y, %b ]
  store i32 %r, ptr addrspace(1) %p
  ret void
}
