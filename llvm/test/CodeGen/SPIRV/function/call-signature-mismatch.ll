; RUN: llc -O0 -mtriple=spirv64 %s -o - | FileCheck %s

; CHECK-DAG: OpName [[AS_INT:%[0-9]+]] "as_int"
; CHECK-DAG: OpName [[AS_PTR:%[0-9]+]] "as_ptr"
; CHECK-DAG: OpName [[AS_PRIVATE:%[0-9]+]] "as_private"
; CHECK-DAG: OpName [[AS_BITS:%[0-9]+]] "as_bits"
; CHECK-DAG: OpName [[TEST:%[0-9]+]] "test"
; CHECK-DAG: OpName [[NULL_CALLER:%[0-9]+]] "null_caller"
; CHECK-DAG: [[INT:%[0-9]+]] = OpTypeInt 64 0
; CHECK-DAG: [[BYTE:%[0-9]+]] = OpTypeInt 8 0
; CHECK-DAG: [[GEN:%[0-9]+]] = OpTypePointer Generic [[BYTE]]
; CHECK-DAG: [[FUNC_PTR:%[0-9]+]] = OpTypePointer Function [[BYTE]]
; EXPECTED-DAG: [[NULL:%[0-9]+]] = OpConstantNull [[FUNC_PTR]]
; CHECK-DAG:    [[NULL:%[0-9]+]] = OpConstantNull [[GEN]]
; FIXME: A null generic argument needs conversion to a Function pointer.
; CHECK: [[TEST]] = OpFunction
; CHECK: [[P:%[0-9]+]] = OpFunctionParameter [[GEN]]
; CHECK: [[I:%[0-9]+]] = OpFunctionParameter [[INT]]

; EXPECTED: [[BITS:%[0-9]+]] = OpConvertPtrToU [[INT]] [[P]]
; EXPECTED: [[A:%[0-9]+]] = OpFunctionCall [[INT]] [[AS_INT]] [[BITS]]
; CHECK:    [[A:%[0-9]+]] = OpFunctionCall [[INT]] [[AS_INT]] [[P]]
; EXPECTED: [[PTR:%[0-9]+]] = OpConvertUToPtr [[GEN]] [[I]]
; EXPECTED: [[B:%[0-9]+]] = OpFunctionCall [[GEN]] [[AS_PTR]] [[PTR]]
; CHECK:    [[B:%[0-9]+]] = OpFunctionCall [[GEN]] [[AS_PTR]] [[I]]
; EXPECTED: [[PRIVATE:%[0-9]+]] = OpGenericCastToPtr [[FUNC_PTR]] [[P]]
; EXPECTED: [[C:%[0-9]+]] = OpFunctionCall [[FUNC_PTR]] [[AS_PRIVATE]] [[PRIVATE]]
; CHECK:    [[C:%[0-9]+]] = OpFunctionCall [[FUNC_PTR]] [[AS_PRIVATE]] [[P]]
; EXPECTED: [[RETURN_BITS:%[0-9]+]] = OpConvertPtrToU [[INT]] [[B]]
; EXPECTED: [[RETURNED:%[0-9]+]] = OpFunctionCall [[GEN]] [[AS_BITS]] [[RETURN_BITS]]
; CHECK:    [[RETURNED:%[0-9]+]] = OpFunctionCall [[GEN]] [[AS_BITS]] [[B]]
; FIXME: Arguments are not converted to the callee's parameter types.
; CHECK: OpStore {{%[0-9]+}} [[A]]
; CHECK: OpStore {{%[0-9]+}} [[B]]
; CHECK: OpStore {{%[0-9]+}} [[C]]
; CHECK: OpStore {{%[0-9]+}} [[RETURNED]]

define spir_func i64 @as_int(i64 %x) { ret i64 %x }
define spir_func ptr addrspace(4) @as_ptr(ptr addrspace(4) %x) { ret ptr addrspace(4) %x }
define spir_func ptr @as_private(ptr %x) { ret ptr %x }
define spir_func ptr addrspace(4) @as_bits(i64 %x) {
  %p = inttoptr i64 %x to ptr addrspace(4)
  ret ptr addrspace(4) %p
}
define spir_kernel void @test(ptr addrspace(4) %p, i64 %i, ptr addrspace(1) %out) {
  %a = call spir_func i64 @as_int(ptr addrspace(4) nonnull align 8 %p)
  %b = call spir_func ptr addrspace(4) @as_ptr(i64 %i)
  %c = call spir_func ptr @as_private(ptr addrspace(4) %p)
  %with_returned = call spir_func ptr addrspace(4) @as_bits(ptr addrspace(4) returned %b)
  store i64 %a, ptr addrspace(1) %out
  store ptr addrspace(4) %b, ptr addrspace(1) %out
  store ptr %c, ptr addrspace(1) %out
  store ptr addrspace(4) %with_returned, ptr addrspace(1) %out
  ret void
}

; CHECK: [[NULL_CALLER]] = OpFunction
; CHECK: [[NULL_RESULT:%[0-9]+]] = OpFunctionCall [[FUNC_PTR]] [[AS_PRIVATE]] [[NULL]]
; CHECK: OpStore {{%[0-9]+}} [[NULL_RESULT]]
define spir_func void @null_caller(ptr addrspace(1) %out) {
  %result = call spir_func ptr @as_private(ptr addrspace(4) null)
  store ptr %result, ptr addrspace(1) %out
  ret void
}
