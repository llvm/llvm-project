; RUN: llc -O0 -mtriple=spirv-unknown-vulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; Shaders only have vectors of up to 4 elements, so a pointer to <8 x float> is
; a pointer to an array and the vector is copied one element at a time.

; CHECK-DAG: OpName %[[#in:]] "in"
; CHECK-DAG: OpName %[[#out:]] "out"
; CHECK-DAG: %[[#float:]] = OpTypeFloat 32
; CHECK-DAG: %[[#int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#c8:]] = OpConstant %[[#int]] 8{{$}}
; CHECK-DAG: %[[#arr:]] = OpTypeArray %[[#float]] %[[#c8]]
; CHECK-DAG: %[[#ptr_arr:]] = OpTypePointer Workgroup %[[#arr]]
; CHECK-DAG: %[[#ptr_float:]] = OpTypePointer Workgroup %[[#float]]
; CHECK-DAG: %[[#c0:]] = OpConstant %[[#int]] 0{{$}}
; CHECK-DAG: %[[#c1:]] = OpConstant %[[#int]] 1{{$}}
; CHECK-DAG: %[[#c2:]] = OpConstant %[[#int]] 2{{$}}
; CHECK-DAG: %[[#c3:]] = OpConstant %[[#int]] 3{{$}}
; CHECK-DAG: %[[#c4:]] = OpConstant %[[#int]] 4{{$}}
; CHECK-DAG: %[[#c5:]] = OpConstant %[[#int]] 5{{$}}
; CHECK-DAG: %[[#c6:]] = OpConstant %[[#int]] 6{{$}}
; CHECK-DAG: %[[#c7:]] = OpConstant %[[#int]] 7{{$}}
; CHECK-DAG: %[[#in]] = OpVariable %[[#ptr_arr]] Workgroup
; CHECK-DAG: %[[#out]] = OpVariable %[[#ptr_arr]] Workgroup

@in = external hidden addrspace(3) global <8 x float>, align 4
@out = external hidden addrspace(3) global <8 x float>, align 4

define void @main() #0 {
; CHECK:      OpLabel
; CHECK-NEXT: %[[#s0:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c0]]
; CHECK-NEXT: %[[#v0:]] = OpLoad %[[#float]] %[[#s0]]
; CHECK-NEXT: %[[#s1:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c1]]
; CHECK-NEXT: %[[#v1:]] = OpLoad %[[#float]] %[[#s1]]
; CHECK-NEXT: %[[#s2:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c2]]
; CHECK-NEXT: %[[#v2:]] = OpLoad %[[#float]] %[[#s2]]
; CHECK-NEXT: %[[#s3:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c3]]
; CHECK-NEXT: %[[#v3:]] = OpLoad %[[#float]] %[[#s3]]
; CHECK-NEXT: %[[#s4:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c4]]
; CHECK-NEXT: %[[#v4:]] = OpLoad %[[#float]] %[[#s4]]
; CHECK-NEXT: %[[#s5:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c5]]
; CHECK-NEXT: %[[#v5:]] = OpLoad %[[#float]] %[[#s5]]
; CHECK-NEXT: %[[#s6:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c6]]
; CHECK-NEXT: %[[#v6:]] = OpLoad %[[#float]] %[[#s6]]
; CHECK-NEXT: %[[#s7:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#in]] %[[#c7]]
; CHECK-NEXT: %[[#v7:]] = OpLoad %[[#float]] %[[#s7]]
; CHECK-NEXT: %[[#d0:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c0]]
; CHECK-NEXT: OpStore %[[#d0]] %[[#v0]]
; CHECK-NEXT: %[[#d1:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c1]]
; CHECK-NEXT: OpStore %[[#d1]] %[[#v1]]
; CHECK-NEXT: %[[#d2:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c2]]
; CHECK-NEXT: OpStore %[[#d2]] %[[#v2]]
; CHECK-NEXT: %[[#d3:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c3]]
; CHECK-NEXT: OpStore %[[#d3]] %[[#v3]]
; CHECK-NEXT: %[[#d4:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c4]]
; CHECK-NEXT: OpStore %[[#d4]] %[[#v4]]
; CHECK-NEXT: %[[#d5:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c5]]
; CHECK-NEXT: OpStore %[[#d5]] %[[#v5]]
; CHECK-NEXT: %[[#d6:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c6]]
; CHECK-NEXT: OpStore %[[#d6]] %[[#v6]]
; CHECK-NEXT: %[[#d7:]] = OpInBoundsAccessChain %[[#ptr_float]] %[[#out]] %[[#c7]]
; CHECK-NEXT: OpStore %[[#d7]] %[[#v7]]
; CHECK-NEXT: OpReturn
  %v = load <8 x float>, ptr addrspace(3) @in, align 4
  store <8 x float> %v, ptr addrspace(3) @out, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
