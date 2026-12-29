; RUN: llc -O0 -mtriple=spirv64-unknown-unknown < %s | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown -filetype=obj < %s  | spirv-val %}

@bar_alias = alias void (), ptr addrspace(4) @bar

define spir_func void @bar() addrspace(4) {
; CHECK:         %[[#BAR:]] = OpFunction %[[#VOID:]] None %[[#FN_TY:]] ; -- Begin function bar
; CHECK-NEXT:    %[[#]] = OpLabel
; CHECK-NEXT:    OpReturn
; CHECK-NEXT:    OpFunctionEnd
entry:
  ret void
}

define spir_kernel void @kernel() addrspace(4) {
entry:
; CHECK: %[[#]] = OpFunction %[[#VOID]] None %[[#FN_TY]]              ; -- Begin function kernel
; CHECK-NEXT: %[[#]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#VOID]] %[[#BAR]]
  call spir_func addrspace(4) void @bar_alias()
  ret void
}
