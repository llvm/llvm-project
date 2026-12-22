; Adapted from Khronos Translator test suite: test/iaddcarry_builtin.ll

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK-SPIRV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv-unknown-vulkan-compute %s -o - | FileCheck %s --check-prefix=CHECK-SPIRV
;; TODO: Enable Vulkan spirv-val once test_builtin_iaddcarry_anon no longer uses
;; an addrspace(4) sret pointer; generic pointers require the Kernel-only
;; GenericPointer capability and are rejected by Vulkan validation.
; RUNx: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan-compute %s -o - -filetype=obj | spirv-val %}

%i8struct = type {i8, i8}
%i16struct = type {i16, i16}
%i32struct = type {i32, i32}
%i64struct = type {i64, i64}
%vecstruct = type {<4 x i32>, <4 x i32>}

; CHECK-SPIRV-DAG:                     %[[#uchar:]] = OpTypeInt 8
; CHECK-SPIRV-DAG:                    %[[#ushort:]] = OpTypeInt 16
; CHECK-SPIRV-DAG:                      %[[#uint:]] = OpTypeInt 32
; CHECK-SPIRV-DAG:                     %[[#ulong:]] = OpTypeInt 64
; CHECK-SPIRV-DAG:                      %[[#void:]] = OpTypeVoid
; CHECK-SPIRV-DAG:                  %[[#i8struct:]] = OpTypeStruct %[[#uchar]] %[[#uchar]]
; CHECK-SPIRV-DAG:    %[[#_ptr_Function_i8struct:]] = OpTypePointer Function %[[#i8struct]]
; CHECK-SPIRV-DAG:                 %[[#i16struct:]] = OpTypeStruct %[[#ushort]] %[[#ushort]]
; CHECK-SPIRV-DAG:   %[[#_ptr_Function_i16struct:]] = OpTypePointer Function %[[#i16struct]]
; CHECK-SPIRV-DAG:                 %[[#i32struct:]] = OpTypeStruct %[[#uint]] %[[#uint]]
; CHECK-SPIRV-DAG:   %[[#_ptr_Function_i32struct:]] = OpTypePointer Function %[[#i32struct]]
; CHECK-SPIRV-DAG:                 %[[#i64struct:]] = OpTypeStruct %[[#ulong]] %[[#ulong]]
; CHECK-SPIRV-DAG:   %[[#_ptr_Function_i64struct:]] = OpTypePointer Function %[[#i64struct]]
; CHECK-SPIRV-DAG:                    %[[#v4uint:]] = OpTypeVector %[[#uint]] 4
; CHECK-SPIRV-DAG:                 %[[#vecstruct:]] = OpTypeStruct %[[#v4uint]] %[[#v4uint]]
; CHECK-SPIRV-DAG:   %[[#_ptr_Function_vecstruct:]] = OpTypePointer Function %[[#vecstruct]]
; CHECK-SPIRV-DAG:    %[[#_ptr_Generic_i32struct:]] = OpTypePointer Generic %[[#i32struct]]

define spir_func void @test_builtin_iaddcarrycc(i8 %a, i8 %b) {
  entry:
  %0 = alloca %i8struct
  call void @_Z17__spirv_IAddCarrycc(ptr sret (%i8struct) %0, i8 %a, i8 %b)
  ret void
}
; CHECK-SPIRV:           %[[#a:]] = OpFunctionParameter %[[#uchar]]
; CHECK-SPIRV:           %[[#b:]] = OpFunctionParameter %[[#uchar]]
; CHECK-SPIRV:       %[[#entry:]] = OpLabel
; CHECK-SPIRV:      %[[#var_11:]] = OpVariable %[[#_ptr_Function_i8struct]] Function
; CHECK-SPIRV:      %[[#var_12:]] = OpIAddCarry %[[#i8struct]] %[[#a]] %[[#b]]
; CHECK-SPIRV:                               OpStore %[[#var_11]] %[[#var_12]] 
; CHECK-SPIRV:                               OpReturn
; CHECK-SPIRV:                               OpFunctionEnd

define spir_func void @test_builtin_iaddcarryss(i16 %a, i16 %b) {
  entry:
  %0 = alloca %i16struct
  call void @_Z17__spirv_IAddCarryss(ptr sret (%i16struct) %0, i16 %a, i16 %b)
  ret void
}
; CHECK-SPIRV:         %[[#a_0:]] = OpFunctionParameter %[[#ushort]]
; CHECK-SPIRV:         %[[#b_0:]] = OpFunctionParameter %[[#ushort]]
; CHECK-SPIRV:     %[[#entry_0:]] = OpLabel
; CHECK-SPIRV:      %[[#var_21:]] = OpVariable %[[#_ptr_Function_i16struct]] Function
; CHECK-SPIRV:      %[[#var_22:]] = OpIAddCarry %[[#i16struct]] %[[#a_0]] %[[#b_0]]
; CHECK-SPIRV:                               OpStore %[[#var_21]] %[[#var_22]] 
; CHECK-SPIRV:                               OpReturn
; CHECK-SPIRV:                               OpFunctionEnd

define spir_func void @test_builtin_iaddcarryii(i32 %a, i32 %b) {
  entry:
  %0 = alloca %i32struct
  call void @_Z17__spirv_IAddCarryii(ptr sret (%i32struct) %0, i32 %a, i32 %b)
  ret void
}
; CHECK-SPIRV:         %[[#a_1:]] = OpFunctionParameter %[[#uint]]
; CHECK-SPIRV:         %[[#b_1:]] = OpFunctionParameter %[[#uint]]
; CHECK-SPIRV:     %[[#entry_1:]] = OpLabel
; CHECK-SPIRV:      %[[#var_31:]] = OpVariable %[[#_ptr_Function_i32struct]] Function
; CHECK-SPIRV:      %[[#var_32:]] = OpIAddCarry %[[#i32struct]] %[[#a_1]] %[[#b_1]]
; CHECK-SPIRV:                               OpStore %[[#var_31]] %[[#var_32]] 
; CHECK-SPIRV:                               OpReturn
; CHECK-SPIRV:                               OpFunctionEnd

define spir_func void @test_builtin_iaddcarryll(i64 %a, i64 %b) {
  entry:
  %0 = alloca %i64struct
  call void @_Z17__spirv_IAddCarryll(ptr sret (%i64struct) %0, i64 %a, i64 %b)
  ret void
}
; CHECK-SPIRV:         %[[#a_2:]] = OpFunctionParameter %[[#ulong]]
; CHECK-SPIRV:         %[[#b_2:]] = OpFunctionParameter %[[#ulong]]
; CHECK-SPIRV:     %[[#entry_2:]] = OpLabel
; CHECK-SPIRV:      %[[#var_41:]] = OpVariable %[[#_ptr_Function_i64struct]] Function
; CHECK-SPIRV:      %[[#var_42:]] = OpIAddCarry %[[#i64struct]] %[[#a_2]] %[[#b_2]]
; CHECK-SPIRV:                               OpStore %[[#var_41]] %[[#var_42]] 
; CHECK-SPIRV:                               OpReturn
; CHECK-SPIRV:                               OpFunctionEnd

define spir_func void @test_builtin_iaddcarryDv4_xS_(<4 x i32> %a, <4 x i32> %b) {
  entry:
  %0 = alloca %vecstruct
  call void @_Z17__spirv_IAddCarryDv4_iS_(ptr sret (%vecstruct) %0, <4 x i32> %a, <4 x i32> %b)
  ret void
}
; CHECK-SPIRV:         %[[#a_3:]] = OpFunctionParameter %[[#v4uint]]
; CHECK-SPIRV:         %[[#b_3:]] = OpFunctionParameter %[[#v4uint]]
; CHECK-SPIRV:     %[[#entry_3:]] = OpLabel
; CHECK-SPIRV:      %[[#var_51:]] = OpVariable %[[#_ptr_Function_vecstruct]] Function
; CHECK-SPIRV:      %[[#var_52:]] = OpIAddCarry %[[#vecstruct]] %[[#a_3]] %[[#b_3]]
; CHECK-SPIRV:                               OpStore %[[#var_51]] %[[#var_52]] 
; CHECK-SPIRV:                               OpReturn
; CHECK-SPIRV:                               OpFunctionEnd

%struct.anon = type { i32, i32 }

define spir_func void @test_builtin_iaddcarry_anon(i32 %a, i32 %b) {
  entry:
  %0 = alloca %struct.anon
  %1 = addrspacecast ptr %0 to ptr addrspace(4)
  call spir_func void @_Z17__spirv_IAddCarryIiiE4anonIT_T0_ES1_S2_(ptr addrspace(4) sret(%struct.anon) align 4 %1, i32 %a, i32 %b)
  ret void
}
; CHECK-SPIRV:        %[[#a_4:]] = OpFunctionParameter %[[#uint]]
; CHECK-SPIRV:        %[[#b_4:]] = OpFunctionParameter %[[#uint]]
; CHECK-SPIRV:    %[[#entry_4:]] = OpLabel
; CHECK-SPIRV:     %[[#var_59:]] = OpVariable %[[#_ptr_Function_i32struct]] Function
; CHECK-SPIRV:     %[[#var_61:]] = OpPtrCastToGeneric %[[#_ptr_Generic_i32struct]] %[[#var_59]]
; CHECK-SPIRV:     %[[#var_62:]] = OpIAddCarry %[[#i32struct]] %[[#a_4]] %[[#b_4]]
; CHECK-SPIRV:                              OpStore %[[#var_61]] %[[#var_62]]

declare void @_Z17__spirv_IAddCarryIiiE4anonIT_T0_ES1_S2_(ptr addrspace(4) sret(%struct.anon) align 4, i32, i32)
declare void @_Z17__spirv_IAddCarrycc(ptr sret(%i8struct), i8, i8)
declare void @_Z17__spirv_IAddCarryss(ptr sret(%i16struct), i16, i16)
declare void @_Z17__spirv_IAddCarryii(ptr sret(%i32struct), i32, i32)
declare void @_Z17__spirv_IAddCarryll(ptr sret(%i64struct), i64, i64)
declare void @_Z17__spirv_IAddCarryDv4_iS_(ptr sret (%vecstruct), <4 x i32>, <4 x i32>)
