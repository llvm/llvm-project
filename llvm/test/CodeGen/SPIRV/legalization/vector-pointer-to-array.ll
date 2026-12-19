; RUN: llc -irparser-canonicalize-geps=false -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefixes=CHECK,CORE
; RUN: llc -irparser-canonicalize-geps=false -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector %s -o - | FileCheck %s --check-prefixes=CHECK,EXT
; RUN: %if spirv-tools %{ llc -irparser-canonicalize-geps=false -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -irparser-canonicalize-geps=false -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector %s -o - -filetype=obj | spirv-val %}

; Without SPV_EXT_long_vector, a pointer to <9 x i32> is a pointer to an array
; and the vector is accessed one element at a time. <9 x i32> occupies 64 bytes,
; so the array has 16 elements to keep the distance between two consecutive
; vectors. Only the first 9 elements are ever accessed.

; CHECK-DAG: OpName %[[#tmp:]] "tmp"
; CHECK-DAG: OpDecorate %[[#tmp]] Alignment 64

; CHECK-DAG: %[[#int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#long:]] = OpTypeInt 64 0
; CHECK-DAG: %[[#long_1:]] = OpConstant %[[#long]] 1{{$}}
; CHECK-DAG: %[[#ptr_int:]] = OpTypePointer CrossWorkgroup %[[#int]]

; CORE-DAG: %[[#c16:]] = OpConstant %[[#int]] 16{{$}}
; CORE-DAG: %[[#arr:]] = OpTypeArray %[[#int]] %[[#c16]]
; CORE-DAG: %[[#ptr_vec:]] = OpTypePointer CrossWorkgroup %[[#arr]]
; CORE-DAG: %[[#ptr_func_vec:]] = OpTypePointer Function %[[#arr]]
; CORE-DAG: %[[#ptr_func_int:]] = OpTypePointer Function %[[#int]]
; CORE-DAG: %[[#c0:]] = OpConstantNull %[[#int]]
; CORE-DAG: %[[#c1:]] = OpConstant %[[#int]] 1{{$}}
; CORE-DAG: %[[#c2:]] = OpConstant %[[#int]] 2{{$}}
; CORE-DAG: %[[#c3:]] = OpConstant %[[#int]] 3{{$}}
; CORE-DAG: %[[#c4:]] = OpConstant %[[#int]] 4{{$}}
; CORE-DAG: %[[#c5:]] = OpConstant %[[#int]] 5{{$}}
; CORE-DAG: %[[#c6:]] = OpConstant %[[#int]] 6{{$}}
; CORE-DAG: %[[#c7:]] = OpConstant %[[#int]] 7{{$}}
; CORE-DAG: %[[#c8:]] = OpConstant %[[#int]] 8{{$}}

; EXT-DAG: %[[#c9:]] = OpConstant %[[#int]] 9{{$}}
; EXT-DAG: %[[#vec:]] = OpTypeVectorIdEXT %[[#int]] %[[#c9]]
; EXT-DAG: %[[#ptr_vec:]] = OpTypePointer CrossWorkgroup %[[#vec]]
; EXT-DAG: %[[#ptr_func_vec:]] = OpTypePointer Function %[[#vec]]

; Stepping to the next vector steps over one whole array.
define spir_kernel void @gep_constant(ptr addrspace(1) %in, ptr addrspace(1) %out) {
; CHECK-LABEL: Begin function gep_constant
; CHECK:      %[[#in:]] = OpFunctionParameter %[[#ptr_vec]]
; CHECK:      %[[#next:]] = OpPtrAccessChain %[[#ptr_vec]] %[[#in]] %[[#long_1]]
; CORE-NEXT:  %[[#elt:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#next]] %[[#c0]] %[[#c8]]
; CORE-NEXT:  %[[#val:]] = OpLoad %[[#int]] %[[#elt]] Aligned 4
; EXT-NEXT:   %[[#v:]] = OpLoad %[[#vec]] %[[#next]] Aligned 4
; EXT-NEXT:   %[[#val:]] = OpCompositeExtract %[[#int]] %[[#v]] 8
; CHECK-NEXT: OpStore %[[#]] %[[#val]] Aligned 4
  %p = getelementptr <9 x i32>, ptr addrspace(1) %in, i64 1
  %v = load <9 x i32>, ptr addrspace(1) %p, align 4
  %e = extractelement <9 x i32> %v, i32 8
  store i32 %e, ptr addrspace(1) %out, align 4
  ret void
}

define spir_kernel void @gep_dynamic(ptr addrspace(1) %in, i64 %i, ptr addrspace(1) %out) {
; CHECK-LABEL: Begin function gep_dynamic
; CHECK:      %[[#in:]] = OpFunctionParameter %[[#ptr_vec]]
; CHECK-NEXT: %[[#i:]] = OpFunctionParameter %[[#long]]
; CHECK:      %[[#next:]] = OpPtrAccessChain %[[#ptr_vec]] %[[#in]] %[[#i]]
; CORE-NEXT:  %[[#elt:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#next]] %[[#c0]] %[[#c8]]
; CORE-NEXT:  %[[#val:]] = OpLoad %[[#int]] %[[#elt]] Aligned 4
; EXT-NEXT:   %[[#v:]] = OpLoad %[[#vec]] %[[#next]] Aligned 4
; EXT-NEXT:   %[[#val:]] = OpCompositeExtract %[[#int]] %[[#v]] 8
; CHECK-NEXT: OpStore %[[#]] %[[#val]] Aligned 4
  %p = getelementptr <9 x i32>, ptr addrspace(1) %in, i64 %i
  %v = load <9 x i32>, ptr addrspace(1) %p, align 4
  %e = extractelement <9 x i32> %v, i32 8
  store i32 %e, ptr addrspace(1) %out, align 4
  ret void
}

; A copy accesses elements 0 to 8 and nothing else.
define spir_kernel void @copy(ptr addrspace(1) %src, ptr addrspace(1) %dst) {
; CHECK-LABEL: Begin function copy
; CHECK:      %[[#src:]] = OpFunctionParameter %[[#ptr_vec]]
; CHECK-NEXT: %[[#dst:]] = OpFunctionParameter %[[#ptr_vec]]
; CHECK-NEXT: OpLabel
; CORE-NEXT:  %[[#s0:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c0]]
; CORE-NEXT:  %[[#v0:]] = OpLoad %[[#int]] %[[#s0]] Aligned 4
; CORE-NEXT:  %[[#s1:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c1]]
; CORE-NEXT:  %[[#v1:]] = OpLoad %[[#int]] %[[#s1]] Aligned 4
; CORE-NEXT:  %[[#s2:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c2]]
; CORE-NEXT:  %[[#v2:]] = OpLoad %[[#int]] %[[#s2]] Aligned 4
; CORE-NEXT:  %[[#s3:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c3]]
; CORE-NEXT:  %[[#v3:]] = OpLoad %[[#int]] %[[#s3]] Aligned 4
; CORE-NEXT:  %[[#s4:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c4]]
; CORE-NEXT:  %[[#v4:]] = OpLoad %[[#int]] %[[#s4]] Aligned 4
; CORE-NEXT:  %[[#s5:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c5]]
; CORE-NEXT:  %[[#v5:]] = OpLoad %[[#int]] %[[#s5]] Aligned 4
; CORE-NEXT:  %[[#s6:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c6]]
; CORE-NEXT:  %[[#v6:]] = OpLoad %[[#int]] %[[#s6]] Aligned 4
; CORE-NEXT:  %[[#s7:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c7]]
; CORE-NEXT:  %[[#v7:]] = OpLoad %[[#int]] %[[#s7]] Aligned 4
; CORE-NEXT:  %[[#s8:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#src]] %[[#c0]] %[[#c8]]
; CORE-NEXT:  %[[#v8:]] = OpLoad %[[#int]] %[[#s8]] Aligned 4
; CORE-NEXT:  %[[#d0:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c0]]
; CORE-NEXT:  OpStore %[[#d0]] %[[#v0]] Aligned 4
; CORE-NEXT:  %[[#d1:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c1]]
; CORE-NEXT:  OpStore %[[#d1]] %[[#v1]] Aligned 4
; CORE-NEXT:  %[[#d2:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c2]]
; CORE-NEXT:  OpStore %[[#d2]] %[[#v2]] Aligned 4
; CORE-NEXT:  %[[#d3:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c3]]
; CORE-NEXT:  OpStore %[[#d3]] %[[#v3]] Aligned 4
; CORE-NEXT:  %[[#d4:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c4]]
; CORE-NEXT:  OpStore %[[#d4]] %[[#v4]] Aligned 4
; CORE-NEXT:  %[[#d5:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c5]]
; CORE-NEXT:  OpStore %[[#d5]] %[[#v5]] Aligned 4
; CORE-NEXT:  %[[#d6:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c6]]
; CORE-NEXT:  OpStore %[[#d6]] %[[#v6]] Aligned 4
; CORE-NEXT:  %[[#d7:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c7]]
; CORE-NEXT:  OpStore %[[#d7]] %[[#v7]] Aligned 4
; CORE-NEXT:  %[[#d8:]] = OpInBoundsPtrAccessChain %[[#ptr_int]] %[[#dst]] %[[#c0]] %[[#c8]]
; CORE-NEXT:  OpStore %[[#d8]] %[[#v8]] Aligned 4
; EXT-NEXT:   %[[#v:]] = OpLoad %[[#vec]] %[[#src]] Aligned 4
; EXT-NEXT:   OpStore %[[#dst]] %[[#v]] Aligned 4
; CHECK-NEXT: OpReturn
  %v = load <9 x i32>, ptr addrspace(1) %src, align 4
  store <9 x i32> %v, ptr addrspace(1) %dst, align 4
  ret void
}

; Every element access of a volatile access is volatile.
define spir_kernel void @copy_volatile(ptr addrspace(1) %src, ptr addrspace(1) %dst) {
; CHECK-LABEL: Begin function copy_volatile
; CORE-COUNT-9: OpLoad %[[#int]] %[[#]] Volatile|Aligned 4
; CORE-COUNT-9: OpStore %[[#]] %[[#]] Volatile|Aligned 4
; CORE-NEXT:    OpReturn
; EXT:          %[[#v:]] = OpLoad %[[#vec]] %[[#]] Volatile|Aligned 4
; EXT-NEXT:     OpStore %[[#]] %[[#v]] Volatile|Aligned 4
  %v = load volatile <9 x i32>, ptr addrspace(1) %src, align 4
  store volatile <9 x i32> %v, ptr addrspace(1) %dst, align 4
  ret void
}

; A stack slot keeps the size and the alignment of the vector.
define spir_kernel void @stack(ptr addrspace(1) %src, ptr addrspace(1) %out) {
; CHECK-LABEL: Begin function stack
; CHECK:      %[[#tmp]] = OpVariable %[[#ptr_func_vec]] Function
; CORE:       %[[#t0:]] = OpInBoundsPtrAccessChain %[[#ptr_func_int]] %[[#tmp]] %[[#c0]] %[[#c0]]
; CORE-NEXT:  OpStore %[[#t0]] %[[#]] Aligned 64
; CORE:       %[[#t8:]] = OpInBoundsPtrAccessChain %[[#ptr_func_int]] %[[#tmp]] %[[#c0]] %[[#c8]]
; CORE-NEXT:  OpStore %[[#t8]] %[[#]] Aligned 32
; CORE-NEXT:  %[[#l8:]] = OpInBoundsPtrAccessChain %[[#ptr_func_int]] %[[#tmp]] %[[#c0]] %[[#c8]]
; CORE-NEXT:  %[[#val:]] = OpLoad %[[#int]] %[[#l8]] Aligned 32
; EXT:        OpStore %[[#tmp]] %[[#]] Aligned 64
; EXT-NEXT:   %[[#v:]] = OpLoad %[[#vec]] %[[#tmp]] Aligned 64
; EXT-NEXT:   %[[#val:]] = OpCompositeExtract %[[#int]] %[[#v]] 8
; CHECK-NEXT: OpStore %[[#]] %[[#val]] Aligned 4
  %tmp = alloca <9 x i32>
  %v = load <9 x i32>, ptr addrspace(1) %src, align 4
  store <9 x i32> %v, ptr %tmp
  %w = load <9 x i32>, ptr %tmp
  %e = extractelement <9 x i32> %w, i32 8
  store i32 %e, ptr addrspace(1) %out, align 4
  ret void
}
