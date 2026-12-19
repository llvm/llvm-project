// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip --split-input-file %s | FileCheck %s

// RUN: %if spirv-tools %{ rm -rf %t %}
// RUN: %if spirv-tools %{ mkdir %t %}
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv --split-input-file --spirv-save-validation-files-with-prefix=%t/module %s %}
// RUN: %if spirv-tools %{ spirv-val %t %}

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage, Bfloat16ConversionINTEL, Int16], [SPV_INTEL_bfloat16_conversion]> {
  // CHECK-LABEL: @f32_to_bf16
  spirv.func @f32_to_bf16(%arg0 : f32) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.ConvertFToBF16 {{%.*}} : f32 to i16
    %0 = spirv.INTEL.ConvertFToBF16 %arg0 : f32 to i16
    spirv.Return
  }

  // CHECK-LABEL: @f32_to_bf16_vec
  spirv.func @f32_to_bf16_vec(%arg0 : vector<2xf32>) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.ConvertFToBF16 {{%.*}} : vector<2xf32> to vector<2xi16>
    %0 = spirv.INTEL.ConvertFToBF16 %arg0 : vector<2xf32> to vector<2xi16>
    spirv.Return
  }

  // CHECK-LABEL: @bf16_to_f32
  spirv.func @bf16_to_f32(%arg0 : i16) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.ConvertBF16ToF {{%.*}} : i16 to f32
    %0 = spirv.INTEL.ConvertBF16ToF %arg0 : i16 to f32
    spirv.Return
  }

  // CHECK-LABEL: @bf16_to_f32_vec
  spirv.func @bf16_to_f32_vec(%arg0 : vector<2xi16>) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.ConvertBF16ToF {{%.*}} : vector<2xi16> to vector<2xf32>
    %0 = spirv.INTEL.ConvertBF16ToF %arg0 : vector<2xi16> to vector<2xf32>
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.INTEL.RoundFToTF32
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage, TensorFloat32RoundingINTEL], [SPV_INTEL_tensor_float32_conversion]> {
  // CHECK-LABEL: @f32_to_tf32
  spirv.func @f32_to_tf32(%arg0 : f32) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.RoundFToTF32 {{%.*}} : f32 to f32
    %1 = spirv.INTEL.RoundFToTF32 %arg0 : f32 to f32
    spirv.Return
  }

  // CHECK-LABEL: @f32_to_tf32_vec
  spirv.func @f32_to_tf32_vec(%arg0 : vector<2xf32>) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.RoundFToTF32 {{%.*}} : vector<2xf32> to vector<2xf32>
    %1 = spirv.INTEL.RoundFToTF32 %arg0 : vector<2xf32> to vector<2xf32>
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.INTEL.MaskedGather / MaskedScatter
//===----------------------------------------------------------------------===//

spirv.module Physical64 OpenCL requires #spirv.vce<v1.0, [Kernel, Addresses, Linkage, MaskedGatherScatterINTEL], [SPV_INTEL_masked_gather_scatter]> {
  // CHECK-LABEL: @masked_gather_f32
  spirv.func @masked_gather_f32(
      %ptrs : vector<4x!spirv.ptr<f32, CrossWorkgroup>>,
      %alignment : i32,
      %mask : vector<4xi1>,
      %fill : vector<4xf32>) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.MaskedGather {{%.*}}, {{%.*}}, {{%.*}}, {{%.*}} : vector<4x!spirv.ptr<f32, CrossWorkgroup>>, i32, vector<4xi1>, vector<4xf32> -> vector<4xf32>
    %0 = spirv.INTEL.MaskedGather %ptrs, %alignment, %mask, %fill
         : vector<4x!spirv.ptr<f32, CrossWorkgroup>>, i32,
           vector<4xi1>, vector<4xf32> -> vector<4xf32>
    spirv.Return
  }

  // CHECK-LABEL: @masked_gather_i32
  spirv.func @masked_gather_i32(
      %ptrs : vector<4x!spirv.ptr<i32, CrossWorkgroup>>,
      %alignment : i32,
      %mask : vector<4xi1>,
      %fill : vector<4xi32>) "None" {
    // CHECK: {{%.*}} = spirv.INTEL.MaskedGather {{%.*}}, {{%.*}}, {{%.*}}, {{%.*}} : vector<4x!spirv.ptr<i32, CrossWorkgroup>>, i32, vector<4xi1>, vector<4xi32> -> vector<4xi32>
    %0 = spirv.INTEL.MaskedGather %ptrs, %alignment, %mask, %fill
         : vector<4x!spirv.ptr<i32, CrossWorkgroup>>, i32,
           vector<4xi1>, vector<4xi32> -> vector<4xi32>
    spirv.Return
  }

  // CHECK-LABEL: @masked_scatter_f32
  spirv.func @masked_scatter_f32(
      %ptrs : vector<4x!spirv.ptr<f32, CrossWorkgroup>>,
      %alignment : i32,
      %mask : vector<4xi1>,
      %values : vector<4xf32>) "None" {
    // CHECK: spirv.INTEL.MaskedScatter {{%.*}}, {{%.*}}, {{%.*}}, {{%.*}} : vector<4x!spirv.ptr<f32, CrossWorkgroup>>, i32, vector<4xi1>, vector<4xf32>
    spirv.INTEL.MaskedScatter %ptrs, %alignment, %mask, %values
         : vector<4x!spirv.ptr<f32, CrossWorkgroup>>, i32,
           vector<4xi1>, vector<4xf32>
    spirv.Return
  }

  // CHECK-LABEL: @masked_scatter_i32
  spirv.func @masked_scatter_i32(
      %ptrs : vector<4x!spirv.ptr<i32, CrossWorkgroup>>,
      %alignment : i32,
      %mask : vector<4xi1>,
      %values : vector<4xi32>) "None" {
    // CHECK: spirv.INTEL.MaskedScatter {{%.*}}, {{%.*}}, {{%.*}}, {{%.*}} : vector<4x!spirv.ptr<i32, CrossWorkgroup>>, i32, vector<4xi1>, vector<4xi32>
    spirv.INTEL.MaskedScatter %ptrs, %alignment, %mask, %values
         : vector<4x!spirv.ptr<i32, CrossWorkgroup>>, i32,
           vector<4xi1>, vector<4xi32>
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Function pointer type
//===----------------------------------------------------------------------===//

spirv.module Physical64 OpenCL requires #spirv.vce<v1.0, [Kernel, Addresses, Linkage, FunctionPointersINTEL], [SPV_INTEL_function_pointers]> {
  // CHECK-LABEL: @function_pointer_type
  // CHECK-SAME: !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, {{%.*}}: !spirv.ptr<() -> (), Function>
  spirv.func @function_pointer_type(%arg0 : !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, %arg1 : !spirv.ptr<() -> (), Function>) "None" {
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.INTEL.ConstantFunctionPointer
//===----------------------------------------------------------------------===//

spirv.module Physical64 OpenCL requires #spirv.vce<v1.0, [Kernel, Addresses, Linkage, FunctionPointersINTEL, UntypedPointersKHR], [SPV_INTEL_function_pointers, SPV_KHR_untyped_pointers]> {
  spirv.func @callee(%arg0 : i32, %arg1 : f32) -> i32 "None" {
    spirv.ReturnValue %arg0 : i32
  }

  spirv.func @use(%arg0 : !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, %arg1 : !spirv.ptr<() -> (), CodeSectionINTEL>, %arg2 : !spirv.untyped_ptr<CodeSectionINTEL>) "None" {
    spirv.Return
  }

  // CHECK-LABEL: @constant_function_pointer
  spirv.func @constant_function_pointer() "None" {
    // CHECK: [[FP:%.*]] = spirv.INTEL.ConstantFunctionPointer @callee : !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>
    // CHECK: [[VFP:%.*]] = spirv.INTEL.ConstantFunctionPointer @void_callee : !spirv.ptr<() -> (), CodeSectionINTEL>
    // CHECK: [[UFP:%.*]] = spirv.INTEL.ConstantFunctionPointer @callee : !spirv.untyped_ptr<CodeSectionINTEL>
    // CHECK: spirv.FunctionCall @use([[FP]], [[VFP]], [[UFP]])
    %0 = spirv.INTEL.ConstantFunctionPointer @callee : !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>
    %1 = spirv.INTEL.ConstantFunctionPointer @void_callee : !spirv.ptr<() -> (), CodeSectionINTEL>
    %2 = spirv.INTEL.ConstantFunctionPointer @callee : !spirv.untyped_ptr<CodeSectionINTEL>
    spirv.FunctionCall @use(%0, %1, %2) : (!spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, !spirv.ptr<() -> (), CodeSectionINTEL>, !spirv.untyped_ptr<CodeSectionINTEL>) -> ()
    spirv.Return
  }

  // Defined after its use to cover the forward reference.
  spirv.func @void_callee() "None" {
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.INTEL.FunctionPointerCall
//===----------------------------------------------------------------------===//

spirv.module Physical64 OpenCL requires #spirv.vce<v1.0, [Kernel, Addresses, Linkage, FunctionPointersINTEL], [SPV_INTEL_function_pointers]> {
  // CHECK-LABEL: @function_pointer_call
  // CHECK-SAME: ([[FP:%.*]]: !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, [[VFP:%.*]]: !spirv.ptr<() -> (), CodeSectionINTEL>, [[ARG0:%.*]]: i32, [[ARG1:%.*]]: f32)
  spirv.func @function_pointer_call(%fp : !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, %vfp : !spirv.ptr<() -> (), CodeSectionINTEL>, %arg0 : i32, %arg1 : f32) -> i32 "None" {
    // CHECK: [[RES:%.*]] = spirv.INTEL.FunctionPointerCall [[FP]]([[ARG0]], [[ARG1]]) : !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, (i32, f32) -> i32
    %0 = spirv.INTEL.FunctionPointerCall %fp(%arg0, %arg1) : !spirv.ptr<(i32, f32) -> i32, CodeSectionINTEL>, (i32, f32) -> i32
    // CHECK: spirv.INTEL.FunctionPointerCall [[VFP]]() : !spirv.ptr<() -> (), CodeSectionINTEL>, () -> ()
    spirv.INTEL.FunctionPointerCall %vfp() : !spirv.ptr<() -> (), CodeSectionINTEL>, () -> ()
    // CHECK: spirv.ReturnValue [[RES]] : i32
    spirv.ReturnValue %0 : i32
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.INTEL.SplitBarrier
//===----------------------------------------------------------------------===//

// CHECK: spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage, SplitBarrierINTEL], [SPV_INTEL_split_barrier]>
spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage, SplitBarrierINTEL], [SPV_INTEL_split_barrier]> {
  // CHECK-LABEL: @split_barrier
  spirv.func @split_barrier() "None" {
    // CHECK: spirv.INTEL.ControlBarrierArrive <Workgroup> <Device> <Acquire|UniformMemory>
    spirv.INTEL.ControlBarrierArrive <Workgroup> <Device> <Acquire|UniformMemory>
    // CHECK: spirv.INTEL.ControlBarrierWait <Workgroup> <Device> <Acquire|UniformMemory>
    spirv.INTEL.ControlBarrierWait <Workgroup> <Device> <Acquire|UniformMemory>
    spirv.Return
  }
}
