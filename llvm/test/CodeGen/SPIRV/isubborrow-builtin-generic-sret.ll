; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#uint:]] = OpTypeInt 32
; CHECK-DAG: %[[#i32struct:]] = OpTypeStruct %[[#uint]] %[[#uint]]
; CHECK-DAG: %[[#ptr_Function:]] = OpTypePointer Function %[[#i32struct]]
; CHECK-DAG: %[[#ptr_Generic:]] = OpTypePointer Generic %[[#i32struct]]

%struct.anon = type { i32, i32 }

define spir_func void @test_builtin_isubborrow_anon(i32 %a, i32 %b) {
  entry:
  %0 = alloca %struct.anon
  %1 = addrspacecast ptr %0 to ptr addrspace(4)
  call spir_func void @_Z18__spirv_ISubBorrowIiiE4anonIT_T0_ES1_S2_(ptr addrspace(4) sret(%struct.anon) align 4 %1, i32 %a, i32 %b)
  ret void
}
; CHECK:     %[[#a:]] = OpFunctionParameter %[[#uint]]
; CHECK:     %[[#b:]] = OpFunctionParameter %[[#uint]]
; CHECK:     %[[#var:]] = OpVariable %[[#ptr_Function]] Function
; CHECK:     %[[#cast:]] = OpPtrCastToGeneric %[[#ptr_Generic]] %[[#var]]
; CHECK:     %[[#res:]] = OpISubBorrow %[[#i32struct]] %[[#a]] %[[#b]]
; CHECK:     OpStore %[[#cast]] %[[#res]]

declare void @_Z18__spirv_ISubBorrowIiiE4anonIT_T0_ES1_S2_(ptr addrspace(4) sret(%struct.anon) align 4, i32, i32)
