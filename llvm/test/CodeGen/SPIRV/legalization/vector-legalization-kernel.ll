; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefixes=CHECK,CORE
; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector %s -o - | FileCheck %s --check-prefixes=CHECK,EXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector %s -o - -filetype=obj | spirv-val %}

; EXT-DAG: OpCapability LongVectorEXT
; EXT-DAG: OpExtension "SPV_EXT_long_vector"

; CHECK-DAG: OpName %[[#test_int32_double_conversion:]] "test_int32_double_conversion"
; CHECK-DAG: %[[#int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#v8i32:]] = OpTypeVector %[[#int]] 8
; CHECK-DAG: %[[#v4i32:]] = OpTypeVector %[[#int]] 4
; CHECK-DAG: %[[#ptr_func_v8i32:]] = OpTypePointer Function %[[#v8i32]]

; CHECK-DAG: OpName %[[#test_v3f64_conversion:]] "test_v3f64_conversion"
; CHECK-DAG: %[[#double:]] = OpTypeFloat 64
; CHECK-DAG: %[[#v3f64:]] = OpTypeVector %[[#double]] 3
; CHECK-DAG: %[[#ptr_func_v3f64:]] = OpTypePointer Function %[[#v3f64]]
; CORE-DAG: %[[#v4f64:]] = OpTypeVector %[[#double]] 4
; EXT-DAG: %[[#c6:]] = OpConstant %[[#int]] 6
; EXT-DAG: %[[#v6i32:]] = OpTypeVectorIdEXT %[[#int]] %[[#c6]]
; EXT-DAG: %[[#v3i32:]] = OpTypeVector %[[#int]] 3

; CHECK-DAG: OpName %[[#test_float_shuffle:]] "test_float_shuffle"
; CHECK-DAG: %[[#float:]] = OpTypeFloat 32
; CHECK-DAG: %[[#v4f32:]] = OpTypeVector %[[#float]] 4
; CORE-DAG: %[[#v8f32:]] = OpTypeVector %[[#float]] 8
; CORE-DAG: %[[#undef_v4f32:]] = OpUndef %[[#v4f32]]
; EXT-DAG: %[[#v6f32:]] = OpTypeVectorIdEXT %[[#float]] %[[#c6]]

; CHECK-DAG: OpName %[[#test_int_shuffle:]] "test_int_shuffle"
; CORE-DAG: %[[#undef_v4i32:]] = OpUndef %[[#v4i32]]

; CHECK-DAG: OpName %[[#test_bool_shuffle:]] "test_bool_shuffle"
; CHECK-DAG: %[[#bool:]] = OpTypeBool
; CHECK-DAG: %[[#v4bool:]] = OpTypeVector %[[#bool]] 4
; CORE-DAG: %[[#v8bool:]] = OpTypeVector %[[#bool]] 8
; CORE-DAG: %[[#undef_v4bool:]] = OpUndef %[[#v4bool]]
; EXT-DAG: %[[#v6bool:]] = OpTypeVectorIdEXT %[[#bool]] %[[#c6]]

; CHECK-DAG: OpName %[[#test_load_v9i32:]] "test_load_v9i32"
; CORE-DAG: %[[#c16:]] = OpConstant %[[#int]] 16{{$}}
; CORE-DAG: %[[#arr16i32:]] = OpTypeArray %[[#int]] %[[#c16]]
; CORE-DAG: %[[#ptr_cwg_arr16i32:]] = OpTypePointer CrossWorkgroup %[[#arr16i32]]
; CORE-DAG: %[[#c0:]] = OpConstantNull %[[#int]]
; CORE-DAG: %[[#c8:]] = OpConstant %[[#int]] 8{{$}}
; EXT-DAG: %[[#c9:]] = OpConstant %[[#int]] 9{{$}}
; EXT-DAG: %[[#v9i32:]] = OpTypeVectorIdEXT %[[#int]] %[[#c9]]
; EXT-DAG: %[[#ptr_cwg_v9i32:]] = OpTypePointer CrossWorkgroup %[[#v9i32]]
; CHECK-DAG: %[[#ptr_cwg_i32:]] = OpTypePointer CrossWorkgroup %[[#int]]

define spir_kernel void @test_int32_double_conversion(ptr %G_vec) {
; CHECK: %[[#test_int32_double_conversion]] = OpFunction
; CHECK: %[[#param:]] = OpFunctionParameter %[[#ptr_func_v8i32]]
entry:
  ; CHECK: %[[#LOAD:]] = OpLoad %[[#v8i32]] %[[#param]]
  ; CHECK: %[[#SHUF1:]] = OpVectorShuffle %[[#v4i32]] %[[#LOAD]] %[[#]] 0 2 4 6
  ; CHECK: %[[#SHUF2:]] = OpVectorShuffle %[[#v4i32]] %[[#LOAD]] %[[#]] 1 3 5 7
  ; CHECK: %[[#SHUF3:]] = OpVectorShuffle %[[#v8i32]] %[[#SHUF1]] %[[#SHUF2]] 0 4 1 5 2 6 3 7
  ; CHECK: OpStore %[[#param]] %[[#SHUF3]]

  %0 = load <8 x i32>, ptr %G_vec
  %1 = shufflevector <8 x i32> %0, <8 x i32> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %2 = shufflevector <8 x i32> %0, <8 x i32> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %3 = shufflevector <4 x i32> %1, <4 x i32> %2, <8 x i32> <i32 0, i32 4, i32 1, i32 5, i32 2, i32 6, i32 3, i32 7>
  store <8 x i32> %3, ptr %G_vec
  ret void
}

define spir_kernel void @test_v3f64_conversion(ptr %G_vec) {
; CHECK: %[[#test_v3f64_conversion]] = OpFunction
; CHECK: %[[#param_v3f64:]] = OpFunctionParameter %[[#ptr_func_v3f64]]
entry:
  ; CHECK: %[[#LOAD:]] = OpLoad %[[#v3f64]] %[[#param_v3f64]]
  %0 = load <3 x double>, ptr %G_vec

  ; The 6-element vector is not legal without SPV_EXT_long_vector. It gets expanded to 8.
  ; CORE: %[[#EXTRACT1:]] = OpCompositeExtract %[[#double]] %[[#LOAD]] 0
  ; CORE: %[[#EXTRACT2:]] = OpCompositeExtract %[[#double]] %[[#LOAD]] 1
  ; CORE: %[[#EXTRACT3:]] = OpCompositeExtract %[[#double]] %[[#LOAD]] 2
  ; CORE: %[[#CONSTRUCT1:]] = OpCompositeConstruct %[[#v4f64]] %[[#EXTRACT1]] %[[#EXTRACT2]] %[[#EXTRACT3]] %[[#]]
  ; CORE: %[[#BITCAST1:]] = OpBitcast %[[#v8i32]] %[[#CONSTRUCT1]]
  ; EXT: %[[#BITCAST1:]] = OpBitcast %[[#v6i32]] %[[#LOAD]]
  %1 = bitcast <3 x double> %0 to <6 x i32>

  ; CORE: %[[#SHUFFLE1:]] = OpVectorShuffle %[[#v8i32]] %[[#BITCAST1]] %[[#]] 0 2 4 0xFFFFFFFF 0xFFFFFFFF 0xFFFFFFFF 0xFFFFFFFF 0xFFFFFFFF
  ; EXT: %[[#SHUFFLE1:]] = OpVectorShuffle %[[#v3i32]] %[[#BITCAST1]] %[[#]] 0 2 4
  %2 = shufflevector <6 x i32> %1, <6 x i32> poison, <3 x i32> <i32 0, i32 2, i32 4>

  ; CORE: %[[#SHUFFLE2:]] = OpVectorShuffle %[[#v8i32]] %[[#BITCAST1]] %[[#]] 1 3 5 0xFFFFFFFF 0xFFFFFFFF 0xFFFFFFFF 0xFFFFFFFF 0xFFFFFFFF
  ; EXT: %[[#SHUFFLE2:]] = OpVectorShuffle %[[#v3i32]] %[[#BITCAST1]] %[[#]] 1 3 5
  %3 = shufflevector <6 x i32> %1, <6 x i32> poison, <3 x i32> <i32 1, i32 3, i32 5>

  ; CORE: %[[#SHUFFLE3:]] = OpVectorShuffle %[[#v8i32]] %[[#SHUFFLE1]] %[[#SHUFFLE2]] 0 8 1 9 2 10 0xFFFFFFFF 0xFFFFFFFF
  ; EXT: %[[#SHUFFLE3:]] = OpVectorShuffle %[[#v6i32]] %[[#SHUFFLE1]] %[[#SHUFFLE2]] 0 3 1 4 2 5
  %4 = shufflevector <3 x i32> %2, <3 x i32> %3, <6 x i32> <i32 0, i32 3, i32 1, i32 4, i32 2, i32 5>

  ; CORE: %[[#BITCAST2:]] = OpBitcast %[[#v4f64]] %[[#SHUFFLE3]]
  ; CORE: %[[#EXTRACT10:]] = OpCompositeExtract %[[#double]] %[[#BITCAST2]] 0
  ; CORE: %[[#EXTRACT11:]] = OpCompositeExtract %[[#double]] %[[#BITCAST2]] 1
  ; CORE: %[[#EXTRACT12:]] = OpCompositeExtract %[[#double]] %[[#BITCAST2]] 2
  ; CORE: %[[#CONSTRUCT3:]] = OpCompositeConstruct %[[#v3f64]] %[[#EXTRACT10]] %[[#EXTRACT11]] %[[#EXTRACT12]]
  ; EXT: %[[#CONSTRUCT3:]] = OpBitcast %[[#v3f64]] %[[#SHUFFLE3]]
  %5 = bitcast <6 x i32> %4 to <3 x double>
  
  ; CHECK: OpStore %[[#param_v3f64]] %[[#CONSTRUCT3]]
  store <3 x double> %5, ptr %G_vec
  ret void
}

define spir_kernel void @test_float_shuffle(ptr %G_vec) {
; CHECK: %[[#test_float_shuffle]] = OpFunction
entry:
  ; CHECK: %[[#LOAD:]] = OpLoad %[[#v4f32]]
  ; CORE: OpCompositeConstruct %[[#v8f32]] %[[#LOAD]] %[[#undef_v4f32]]
  ; EXT: OpVectorShuffle %[[#v6f32]] %[[#LOAD]] %[[#LOAD]] 0 1 2 3 4 5
  %0 = load <4 x float>, ptr %G_vec
  %1 = shufflevector <4 x float> %0, <4 x float> %0, <6 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5>
  %2 = shufflevector <6 x float> %1, <6 x float> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 5>
  store <4 x float> %2, ptr %G_vec
  ret void
}

define spir_kernel void @test_int_shuffle(ptr %G_vec) {
; CHECK: %[[#test_int_shuffle]] = OpFunction
entry:
  ; CHECK: %[[#LOAD:]] = OpLoad %[[#v4i32]]
  ; CORE: OpCompositeConstruct %[[#v8i32]] %[[#LOAD]] %[[#undef_v4i32]]
  ; EXT: OpVectorShuffle %[[#v6i32]] %[[#LOAD]] %[[#LOAD]] 0 1 2 3 4 5
  %0 = load <4 x i32>, ptr %G_vec
  %1 = shufflevector <4 x i32> %0, <4 x i32> %0, <6 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5>
  %2 = shufflevector <6 x i32> %1, <6 x i32> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 5>
  store <4 x i32> %2, ptr %G_vec
  ret void
}

define spir_kernel void @test_bool_shuffle(ptr %G_vec) {
; CHECK: %[[#test_bool_shuffle]] = OpFunction
entry:
  ; CHECK: %[[#CMP:]] = OpIEqual %[[#v4bool]]
  ; CORE: OpCompositeConstruct %[[#v8bool]] %[[#CMP]] %[[#undef_v4bool]]
  ; EXT: OpVectorShuffle %[[#v6bool]] %[[#CMP]] %[[#CMP]] 0 1 2 3 4 5
  %0 = load <4 x i32>, ptr %G_vec
  %1 = icmp eq <4 x i32> %0, zeroinitializer
  %2 = shufflevector <4 x i1> %1, <4 x i1> %1, <6 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5>
  %3 = shufflevector <6 x i1> %2, <6 x i1> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 5>
  %4 = select <4 x i1> %3, <4 x i32> %0, <4 x i32> zeroinitializer
  store <4 x i32> %4, ptr %G_vec
  ret void
}

define spir_kernel void @test_load_v9i32(ptr addrspace(1) %in, ptr addrspace(1) %out) {
; CHECK: %[[#test_load_v9i32]] = OpFunction
; CORE: %[[#in_param:]] = OpFunctionParameter %[[#ptr_cwg_arr16i32]]
; EXT: %[[#in_param:]] = OpFunctionParameter %[[#ptr_cwg_v9i32]]
; CHECK: %[[#out_param:]] = OpFunctionParameter %[[#ptr_cwg_i32]]
entry:
  ; CORE: %[[#gep0:]] = OpInBoundsPtrAccessChain %[[#ptr_cwg_i32]] %[[#in_param]] %[[#c0]] %[[#c0]]
  ; CORE: %[[#val0:]] = OpLoad %[[#int]] %[[#gep0]] Aligned 4
  ; CORE: %[[#gep8:]] = OpInBoundsPtrAccessChain %[[#ptr_cwg_i32]] %[[#in_param]] %[[#c0]] %[[#c8]]
  ; CORE: %[[#val8:]] = OpLoad %[[#int]] %[[#gep8]] Aligned 4
  ; EXT: %[[#vec:]] = OpLoad %[[#v9i32]] %[[#in_param]] Aligned 4
  ; EXT: %[[#val0:]] = OpCompositeExtract %[[#int]] %[[#vec]] 0
  ; EXT: %[[#val8:]] = OpCompositeExtract %[[#int]] %[[#vec]] 8
  ; CHECK: %[[#sum:]] = OpIAdd %[[#int]] %[[#val0]] %[[#val8]]
  ; CHECK: OpStore %[[#out_param]] %[[#sum]] Aligned 4
  %v = load <9 x i32>, ptr addrspace(1) %in, align 4
  %e0 = extractelement <9 x i32> %v, i32 0
  %e8 = extractelement <9 x i32> %v, i32 8
  %sum = add i32 %e0, %e8
  store i32 %sum, ptr addrspace(1) %out, align 4
  ret void
}
