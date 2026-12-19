; RUN: llc -irparser-canonicalize-geps=false -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -irparser-canonicalize-geps=false -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-DAG: %[[#uint:]] = OpTypeInt 32 0

%A = type {
  i32,
  i32
}
; CHECK-DAG:    %[[#A:]] = OpTypeStruct %[[#uint]] %[[#uint]]

%B = type {
  %A,
  i32,
  %A
}
; CHECK-DAG:    %[[#B:]] = OpTypeStruct %[[#A]] %[[#uint]] %[[#A]]

; CHECK-DAG: %[[#uint_0:]] = OpConstant %[[#uint]] 0
; CHECK-DAG: %[[#uint_1:]] = OpConstant %[[#uint]] 1
; CHECK-DAG: %[[#uint_2:]] = OpConstant %[[#uint]] 2

; CHECK-DAG: %[[#ptr_uint:]] = OpTypePointer Function %[[#uint]]
; CHECK-DAG:    %[[#ptr_A:]] = OpTypePointer Function %[[#A]]
; CHECK-DAG:    %[[#ptr_B:]] = OpTypePointer Function %[[#B]]

define internal i32 @load_B_0(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpAccessChain %[[#ptr_A]] %[[#tmp]] %[[#uint_0]]
  %res = getelementptr %B, ptr %base, i32 0, i32 0
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_inbounds_B_0(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpInBoundsAccessChain %[[#ptr_A]] %[[#tmp]] %[[#uint_0]]
  %res = getelementptr inbounds %B, ptr %base, i32 0, i32 0
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_B_1(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpAccessChain %[[#ptr_uint]] %[[#tmp]] %[[#uint_1]]
  %res = getelementptr %B, ptr %base, i32 0, i32 1
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_inbounds_B_1(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpInBoundsAccessChain %[[#ptr_uint]] %[[#tmp]] %[[#uint_1]]
  %res = getelementptr inbounds %B, ptr %base, i32 0, i32 1
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_B_2(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpAccessChain %[[#ptr_A]] %[[#tmp]] %[[#uint_2]]
  %res = getelementptr %B, ptr %base, i32 0, i32 2
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_inbounds_B_2(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpInBoundsAccessChain %[[#ptr_A]] %[[#tmp]] %[[#uint_2]]
  %res = getelementptr inbounds %B, ptr %base, i32 0, i32 2
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_B_2_1(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpAccessChain %[[#ptr_uint]] %[[#tmp]] %[[#uint_2]] %[[#uint_1]]
  %res = getelementptr %B, ptr %base, i32 0, i32 2, i32 1
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_inbounds_B_2_1(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#]] = OpInBoundsAccessChain %[[#ptr_uint]] %[[#tmp]] %[[#uint_2]] %[[#uint_1]]
  %res = getelementptr inbounds %B, ptr %base, i32 0, i32 2, i32 1
  %val = load i32, ptr %res
  ret i32 %val
}

define internal i32 @load_B_2_A_1(ptr %base) {
; CHECK: %[[#tmp:]] = OpFunctionParameter %[[#ptr_B]]
; CHECK: %[[#x:]] = OpAccessChain %[[#ptr_A]] %[[#tmp]] %[[#uint_2]]
; CHECK:   %[[#]] = OpAccessChain %[[#ptr_uint]] %[[#x]] %[[#uint_1]]
  %x = getelementptr %B, ptr %base, i32 0, i32 2
  %res = getelementptr %A, ptr %x, i32 0, i32 1
  %val = load i32, ptr %res
  ret i32 %val
}

define void @main() #1 {
entry:
  %0 = alloca %B, align 4
; CHECK: %[[#tmp:]] = OpVariable %[[#ptr_B]] Function

  %1 = call i32 @load_B_0(ptr %0)
  %2 = call i32 @load_inbounds_B_0(ptr %0)
  %3 = call i32 @load_B_1(ptr %0)
  %4 = call i32 @load_inbounds_B_1(ptr %0)
  %5 = call i32 @load_B_2(ptr %0)
  %6 = call i32 @load_inbounds_B_2(ptr %0)
  %7 = call i32 @load_B_2_1(ptr %0)
  %8 = call i32 @load_inbounds_B_2_1(ptr %0)
  %10 = call i32 @load_B_2_A_1(ptr %0)

  ret void
}

attributes #1 = { "hlsl.numthreads"="4,8,16" "hlsl.shader"="compute" }
