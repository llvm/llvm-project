; RUN: llc -O0 -mtriple=spirv64 --spirv-ext=+SPV_INTEL_function_pointers %s -o - | FileCheck %s

; CHECK-DAG:    OpName {{%[0-9]+}} "callee"
; CHECK-DAG: OpName [[CALLEE:%[0-9]+]] "callee"
; CHECK-DAG: OpName [[CALLER:%[0-9]+]] "caller"
; CHECK-DAG: OpName [[LOOKUP:%[0-9]+]] "lookup"
; CHECK-DAG: OpName [[LOOKUP_CALLER:%[0-9]+]] "lookup_caller"
; CHECK-DAG: [[BYTE:%[0-9]+]] = OpTypeInt 8 0
; CHECK-DAG: [[GEN:%[0-9]+]] = OpTypePointer Generic [[BYTE]]
; CHECK-DAG: [[CODE:%[0-9]+]] = OpTypePointer CodeSectionINTEL [[BYTE]]
; CHECK: [[CALLER]] = OpFunction
; CHECK: [[P:%[0-9]+]] = OpFunctionParameter [[GEN]]
; EXPECTED: [[CAST:%[0-9]+]] = OpGenericCastToPtr [[CODE]] [[P]]
; EXPECTED: OpFunctionCall {{%[0-9]+}} [[CALLEE]] [[CAST]]
; CHECK:    OpFunctionCall {{%[0-9]+}} [[CALLEE]] [[P]]
; FIXME: The generic pointer is passed for a CodeSectionINTEL parameter.

declare spir_func void @callee(ptr addrspace(9))

define spir_func void @caller(ptr addrspace(4) %p) {
  call spir_func void @callee(ptr addrspace(4) %p)
  ret void
}

; CHECK: [[LOOKUP_CALLER]] = OpFunction
; CHECK: [[Q:%[0-9]+]] = OpFunctionParameter [[GEN]]
; EXPECTED: [[LOOKUP_ARG:%[0-9]+]] = OpGenericCastToPtr [[CODE]] [[Q]]
; EXPECTED: [[RESULT:%[0-9]+]] = OpFunctionCall [[CODE]] [[LOOKUP]] [[LOOKUP_ARG]]
; CHECK:    [[RESULT:%[0-9]+]] = OpFunctionCall [[CODE]] [[LOOKUP]] [[Q]]
; EXPECTED: [[BACK:%[0-9]+]] = OpPtrCastToGeneric [[GEN]] [[RESULT]]
; EXPECTED: OpStore {{%[0-9]+}} [[BACK]]
; CHECK:    OpStore {{%[0-9]+}} [[RESULT]]
; FIXME: Convert the argument to CodeSectionINTEL and the result back to Generic.

declare spir_func ptr addrspace(9) @lookup(ptr addrspace(9))

define spir_func void @lookup_caller(ptr addrspace(4) %p, ptr addrspace(1) %out) {
  %result = call spir_func ptr addrspace(4) @lookup(ptr addrspace(4) %p)
  store ptr addrspace(4) %result, ptr addrspace(1) %out
  ret void
}
