// RUN: mlir-opt --spirv-update-vce --split-input-file --verify-diagnostics %s | FileCheck %s

//===----------------------------------------------------------------------===//
// Version
//===----------------------------------------------------------------------===//

// Test deducing minimal version.
// spirv.IAdd is available from v1.0.

// CHECK: requires #spirv.vce<v1.0, [Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader], []>, #spirv.resource_limits<>>
} {
  spirv.func @iadd(%val : i32) -> i32 "None" {
    %0 = spirv.IAdd %val, %val: i32
    spirv.ReturnValue %0: i32
  }
}

// Test deducing minimal version.
// spirv.GroupNonUniformBallot is available since v1.3.

// CHECK: requires #spirv.vce<v1.3, [GroupNonUniformBallot, Shader, GroupNonUniform, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, GroupNonUniformBallot], []>, #spirv.resource_limits<>>
} {
  spirv.func @group_non_uniform_ballot(%predicate : i1) -> vector<4xi32> "None" {
    %0 = spirv.GroupNonUniformBallot <Subgroup> %predicate : vector<4xi32>
    spirv.ReturnValue %0: vector<4xi32>
  }
}

// CHECK: requires #spirv.vce<v1.4, [Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.6, [Shader], []>, #spirv.resource_limits<>>
} {
  spirv.func @select_with_scalar_condition(%predicate : i1, %a: vector<2xf32>, %b: vector<2xf32>) -> vector<2xf32> "None" {
    %0 = spirv.Select %predicate, %a, %b : i1, vector<2xf32>
    spirv.ReturnValue %0: vector<2xf32>
  }
}

// Nontemporal image operand is available since v1.6.

// CHECK: requires #spirv.vce<v1.6, [Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.6, [Shader], []>, #spirv.resource_limits<>>
} {
  spirv.func @image_read_nontemporal(%img : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba8>, %coord : vector<2xsi32>) -> vector<4xf32> "None" {
    %0 = spirv.ImageRead %img, %coord ["Nontemporal"] : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba8>, vector<2xsi32> -> vector<4xf32>
    spirv.ReturnValue %0 : vector<4xf32>
  }
}

// -----

// Test rejecting an op whose max version is below what the target
// environment allows.
// spirv.AtomicCompareExchangeWeak is only available up to v1.3.

spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.6, [Kernel], []>, #spirv.resource_limits<>>
} {
  spirv.func @atomic_compare_exchange_weak(%ptr : !spirv.ptr<i32, Workgroup>, %value : i32, %comparator : i32) -> i32 "None" {
    // expected-error @+1 {{'spirv.AtomicCompareExchangeWeak' is missing after version v1.3 but target environment is v1.6}}
    %0 = spirv.AtomicCompareExchangeWeak <Workgroup> <Acquire> <None> %ptr, %value, %comparator : !spirv.ptr<i32, Workgroup>
    spirv.ReturnValue %0 : i32
  }
}

// -----

//===----------------------------------------------------------------------===//
// Capability
//===----------------------------------------------------------------------===//

// Test minimal capabilities.

// CHECK: requires #spirv.vce<v1.0, [Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, Float16, Float64, Int16, Int64, VariablePointers], []>, #spirv.resource_limits<>>
} {
  spirv.func @iadd(%val : i32) -> i32 "None" {
    %0 = spirv.IAdd %val, %val: i32
    spirv.ReturnValue %0: i32
  }
}

// Test Physical Storage Buffers are deduced correctly.

// CHECK: spirv.module PhysicalStorageBuffer64 GLSL450 requires #spirv.vce<v1.0, [PhysicalStorageBufferAddresses, Shader, Matrix], [SPV_EXT_physical_storage_buffer]>
spirv.module PhysicalStorageBuffer64 GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [PhysicalStorageBufferAddresses], [SPV_EXT_physical_storage_buffer]>, #spirv.resource_limits<>>
} {
  spirv.func @physical_ptr(%val : !spirv.ptr<f32, PhysicalStorageBuffer> { spirv.decoration = #spirv.decoration<Aliased> }) "None" {
    spirv.Return
  }
}

// Test deducing implied capability.
// AtomicStorage implies Shader.

// CHECK: requires #spirv.vce<v1.0, [Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [AtomicStorage], []>, #spirv.resource_limits<>>
} {
  spirv.func @iadd(%val : i32) -> i32 "None" {
    %0 = spirv.IAdd %val, %val: i32
    spirv.ReturnValue %0: i32
  }
}

// Test selecting the capability available in the target environment.
// spirv.GroupNonUniform op itself can be enabled via any of
// * GroupNonUniformArithmetic
// * GroupNonUniformClustered
// * GroupNonUniformPartitionedNV
// Its 'Reduce' group operation can be enabled via any of
// * Kernel
// * GroupNonUniformArithmetic
// * GroupNonUniformBallot

// CHECK: requires #spirv.vce<v1.3, [GroupNonUniformArithmetic, Shader, GroupNonUniform, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, GroupNonUniformArithmetic], []>, #spirv.resource_limits<>>
} {
  spirv.func @group_non_uniform_iadd(%val : i32) -> i32 "None" {
    %0 = spirv.GroupNonUniformIAdd <Subgroup> <Reduce> %val : i32 -> i32
    spirv.ReturnValue %0: i32
  }
}

// CHECK: requires #spirv.vce<v1.3, [GroupNonUniformClustered, GroupNonUniformBallot, Shader, GroupNonUniform, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, GroupNonUniformClustered, GroupNonUniformBallot], []>, #spirv.resource_limits<>>
} {
  spirv.func @group_non_uniform_iadd(%val : i32) -> i32 "None" {
    %0 = spirv.GroupNonUniformIAdd <Subgroup> <Reduce> %val : i32 -> i32
    spirv.ReturnValue %0: i32
  }
}

// Test type required capabilities

// Using 8-bit integers in non-interface storage class requires Int8.
// CHECK: requires #spirv.vce<v1.0, [Int8, Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, Int8], []>, #spirv.resource_limits<>>
} {
  spirv.func @iadd_function(%val : i8) -> i8 "None" {
    %0 = spirv.IAdd %val, %val : i8
    spirv.ReturnValue %0: i8
  }
}

// Using 16-bit floats in non-interface storage class requires Float16.
// CHECK: requires #spirv.vce<v1.0, [Float16, Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, Float16], []>, #spirv.resource_limits<>>
} {
  spirv.func @fadd_function(%val : f16) -> f16 "None" {
    %0 = spirv.FAdd %val, %val : f16
    spirv.ReturnValue %0: f16
  }
}

// Using 16-element vectors requires Vector16.
// CHECK: requires #spirv.vce<v1.0, [Vector16, Shader, Kernel, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, Vector16], []>, #spirv.resource_limits<>>
} {
  spirv.func @iadd_v16_function(%val : vector<16xi32>) -> vector<16xi32> "None" {
    %0 = spirv.IAdd %val, %val : vector<16xi32>
    spirv.ReturnValue %0: vector<16xi32>
  }
}

// CHECK: requires #spirv.vce<v1.0, [Int64, Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, Int64], []>, #spirv.resource_limits<>>
} {
  spirv.SpecConstant @sc_i64 = 1 : i64
}

// CHECK: requires #spirv.vce<v1.0, [Vector16, Shader, Kernel, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, Vector16], []>, #spirv.resource_limits<>>
} {
  spirv.SpecConstant @sc = 1 : i32
  spirv.SpecConstantComposite @scc (@sc, @sc, @sc, @sc, @sc, @sc, @sc, @sc) : vector<8xi32>
}

// CHECK: requires #spirv.vce<v1.0, [ReplicatedCompositesEXT, Vector16, Shader, Kernel, Matrix], [SPV_EXT_replicated_composites]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, Vector16, ReplicatedCompositesEXT], [SPV_EXT_replicated_composites]>, #spirv.resource_limits<>>
} {
  spirv.SpecConstant @sc = 1 : i32
  spirv.EXT.SpecConstantCompositeReplicate @scc (@sc) : vector<8xi32>
}

//===----------------------------------------------------------------------===//
// Extension
//===----------------------------------------------------------------------===//

// Test deducing minimal extensions.
// spirv.KHR.SubgroupBallot requires the SPV_KHR_shader_ballot extension.

// CHECK: requires #spirv.vce<v1.0, [SubgroupBallotKHR, Shader, Matrix], [SPV_KHR_shader_ballot]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, SubgroupBallotKHR],
             [SPV_KHR_shader_ballot, SPV_KHR_shader_clock, SPV_KHR_variable_pointers]>, #spirv.resource_limits<>>
} {
  spirv.func @subgroup_ballot(%predicate : i1) -> vector<4xi32> "None" {
    %0 = spirv.KHR.SubgroupBallot %predicate: vector<4xi32>
    spirv.ReturnValue %0: vector<4xi32>
  }
}

// Test deducing implied extension.
// Vulkan memory model requires SPV_KHR_vulkan_memory_model, which is enabled
// implicitly by v1.5.

// CHECK: requires #spirv.vce<v1.5, [VulkanMemoryModel], [SPV_KHR_vulkan_memory_model]>
spirv.module Logical Vulkan attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, VulkanMemoryModel], []>, #spirv.resource_limits<>>
} {
  spirv.func @iadd(%val : i32) -> i32 "None" {
    %0 = spirv.IAdd %val, %val: i32
    spirv.ReturnValue %0: i32
  }
}

// Test type required extensions

// Using 8-bit integers in interface storage class requires additional
// extensions and capabilities.
// CHECK: requires #spirv.vce<v1.0, [StorageBuffer16BitAccess, Shader, Int16, Matrix], [SPV_KHR_16bit_storage, SPV_KHR_storage_buffer_storage_class]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.3, [Shader, StorageBuffer16BitAccess, Int16], []>, #spirv.resource_limits<>>
} {
  spirv.func @iadd_storage_buffer(%ptr : !spirv.ptr<i16, StorageBuffer>) -> i16 "None" {
    %0 = spirv.Load "StorageBuffer" %ptr : i16
    %1 = spirv.IAdd %0, %0 : i16
    spirv.ReturnValue %1: i16
  }
}

// Complicated nested types
// * Buffer requires ImageBuffer or SampledBuffer.
// * Rg32f requires StorageImageExtendedFormats.
// CHECK: requires #spirv.vce<v1.0, [UniformAndStorageBuffer8BitAccess, StorageUniform16, Int64, Shader, ImageBuffer, StorageImageExtendedFormats, StorageBuffer8BitAccess, StorageBuffer16BitAccess, Matrix, SampledBuffer], [SPV_KHR_8bit_storage, SPV_KHR_16bit_storage]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, UniformAndStorageBuffer8BitAccess, StorageBuffer16BitAccess, StorageUniform16, Int16, Int64, ImageBuffer, StorageImageExtendedFormats], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @data : !spirv.ptr<!spirv.struct<(i8 [0], f16 [2], i64 [4])>, Uniform>
  spirv.GlobalVariable @img  : !spirv.ptr<!spirv.image<f32, Buffer, NoDepth, NonArrayed, SingleSampled, SamplerUnknown, Rg32f>, UniformConstant>
}

// Using bfloat16 requires BFloat16TypeKHR capability and SPV_KHR_bfloat16 extension.
// CHECK: requires #spirv.vce<v1.0, [StorageBuffer16BitAccess, Shader, BFloat16TypeKHR, Matrix], [SPV_KHR_bfloat16, SPV_KHR_16bit_storage, SPV_KHR_storage_buffer_storage_class]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, StorageBuffer16BitAccess, BFloat16TypeKHR], [SPV_KHR_bfloat16, SPV_KHR_16bit_storage, SPV_KHR_storage_buffer_storage_class]>,
    #spirv.resource_limits<>
  >
} {
  spirv.func @load_bf16(%ptr : !spirv.ptr<bf16, StorageBuffer>) -> bf16 "None" {
    %val = spirv.Load "StorageBuffer" %ptr : bf16
    spirv.ReturnValue %val : bf16
  }
}

// Cooperative matrix with bf16 component type
// CHECK: requires #spirv.vce<v1.6, [BFloat16TypeKHR, CooperativeMatrixKHR, BFloat16CooperativeMatrixKHR, Shader, Matrix], [SPV_KHR_bfloat16, SPV_KHR_cooperative_matrix]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.6, [Shader, CooperativeMatrixKHR, BFloat16TypeKHR, BFloat16CooperativeMatrixKHR], [SPV_KHR_cooperative_matrix, SPV_KHR_bfloat16]>,
    #spirv.resource_limits<>
  >
} {
  spirv.func @bf16_coopmatrix(%arg0: !spirv.coopmatrix<4x4xbf16, Subgroup, MatrixA>) -> !spirv.coopmatrix<4x4xbf16, Subgroup, MatrixA> "None" {
    spirv.ReturnValue %arg0 : !spirv.coopmatrix<4x4xbf16, Subgroup, MatrixA>
  }
}

// Cooperative matrix with f8E4M3FN component type
// CHECK: requires #spirv.vce<v1.6, [Float8EXT, CooperativeMatrixKHR, Float8CooperativeMatrixEXT, Shader, Matrix], [SPV_EXT_float8, SPV_KHR_cooperative_matrix]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.6, [Shader, CooperativeMatrixKHR, Float8EXT, Float8CooperativeMatrixEXT], [SPV_KHR_cooperative_matrix, SPV_EXT_float8]>,
    #spirv.resource_limits<>
  >
} {
  spirv.func @f8_coopmatrix(%arg0: !spirv.coopmatrix<4x4xf8E4M3FN, Subgroup, MatrixA>) -> !spirv.coopmatrix<4x4xf8E4M3FN, Subgroup, MatrixA> "None" {
    spirv.ReturnValue %arg0 : !spirv.coopmatrix<4x4xf8E4M3FN, Subgroup, MatrixA>
  }
}

// Cooperative matrix with f8E5M2 component type
// CHECK: requires #spirv.vce<v1.6, [Float8EXT, CooperativeMatrixKHR, Float8CooperativeMatrixEXT, Shader, Matrix], [SPV_EXT_float8, SPV_KHR_cooperative_matrix]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.6, [Shader, CooperativeMatrixKHR, Float8EXT, Float8CooperativeMatrixEXT], [SPV_KHR_cooperative_matrix, SPV_EXT_float8]>,
    #spirv.resource_limits<>
  >
} {
  spirv.func @f8_coopmatrix(%arg0: !spirv.coopmatrix<4x4xf8E5M2, Subgroup, MatrixA>) -> !spirv.coopmatrix<4x4xf8E5M2, Subgroup, MatrixA> "None" {
    spirv.ReturnValue %arg0 : !spirv.coopmatrix<4x4xf8E5M2, Subgroup, MatrixA>
  }
}

// CHECK: requires #spirv.vce<v1.0, [UntypedPointersKHR, Addresses, Kernel], [SPV_KHR_untyped_pointers]>
spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Kernel, Addresses, UntypedPointersKHR], [SPV_KHR_untyped_pointers]>,
    #spirv.resource_limits<>
  >
} {
  spirv.func @untyped_ptr(%arg0: !spirv.untyped_ptr<CrossWorkgroup>) "None" {
    spirv.Return
  }
}

// Data types of untyped variables contribute requirements.
// CHECK: requires #spirv.vce<v1.0, [Float16, UntypedPointersKHR, Addresses, Kernel], [SPV_KHR_untyped_pointers]>
spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Kernel, Addresses, Float16, UntypedPointersKHR], [SPV_KHR_untyped_pointers]>,
    #spirv.resource_limits<>
  >
} {
  spirv.GlobalVariable @var data_type(f16) : !spirv.untyped_ptr<Workgroup>
}

// Data type requirements use the variable storage class.
// CHECK: requires #spirv.vce<v1.0, [StorageBuffer16BitAccess, UntypedPointersKHR, Shader, Matrix], [SPV_KHR_16bit_storage, SPV_KHR_untyped_pointers, SPV_KHR_storage_buffer_storage_class]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, StorageBuffer16BitAccess, UntypedPointersKHR], [SPV_KHR_untyped_pointers, SPV_KHR_16bit_storage, SPV_KHR_storage_buffer_storage_class]>,
    #spirv.resource_limits<>
  >
} {
  spirv.GlobalVariable @var data_type(!spirv.struct<(f16 [0])>) : !spirv.untyped_ptr<StorageBuffer>
}

// CHECK: requires #spirv.vce<v1.5, [GraphARM, Int8, TensorsARM, Float16, VulkanMemoryModel], [SPV_ARM_graph, SPV_ARM_tensors, SPV_KHR_vulkan_memory_model]>
spirv.module Logical Vulkan attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [VulkanMemoryModel, GraphARM, TensorsARM, Float16], [SPV_ARM_tensors, SPV_ARM_graph]>,
    #spirv.resource_limits<>>
} {
  spirv.ARM.Graph @argmax(%arg0: !spirv.arm.tensor<14x19xi8>, %arg1 : !spirv.arm.tensor<1xf16>) -> !spirv.arm.tensor<14x19xi8> {
      spirv.ARM.GraphOutputs %arg0 : !spirv.arm.tensor<14x19xi8>
  }
}

// Check that `bind(set, binding)` on spirv.GlobalVariable deduces the Shader
// capability (DescriptorSet and Binding decorations require Shader per the spec).
// CHECK: requires #spirv.vce<v1.5, [Shader, VulkanMemoryModel, Matrix], [SPV_KHR_vulkan_memory_model]>
spirv.module Logical Vulkan attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, VulkanMemoryModel], [SPV_KHR_vulkan_memory_model]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @var bind(0, 0) : !spirv.ptr<!spirv.struct<(i32 [0])>, UniformConstant>
}

// Check that extension and capability queries handle recursive types.
// CHECK: requires #spirv.vce<v1.0, [Shader, Addresses, Matrix], [SPV_KHR_storage_buffer_storage_class]>
spirv.module Physical64 GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.6, [Shader, Addresses], [SPV_KHR_storage_buffer_storage_class]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @recursive:
    !spirv.ptr<!spirv.struct<rec, (!spirv.ptr<!spirv.struct<rec>, StorageBuffer>)>, StorageBuffer>
}

// CHECK: requires #spirv.vce<v1.0, [FunctionPointersINTEL, Int8, Addresses, Kernel], [SPV_INTEL_function_pointers]>
spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Kernel, Addresses, Linkage, Int8, FunctionPointersINTEL], [SPV_INTEL_function_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @function_pointer_arg(%arg0: !spirv.ptr<(i8) -> i32, CodeSectionINTEL>) "None" {
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [FunctionPointersINTEL, Addresses, Kernel], [SPV_INTEL_function_pointers]>
spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Kernel, Addresses, Linkage, FunctionPointersINTEL], [SPV_INTEL_function_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @function_pointer_call(%arg0: !spirv.ptr<() -> (), Function>) "None" {
    spirv.INTEL.FunctionPointerCall %arg0() : !spirv.ptr<() -> (), Function>, () -> ()
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [FunctionPointersINTEL, Addresses, Kernel], [SPV_INTEL_function_pointers]>
spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Kernel, Addresses, Linkage, FunctionPointersINTEL], [SPV_INTEL_function_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @function_pointer_arg_function_storage(%arg0: !spirv.ptr<() -> (), Function>) "None" {
    spirv.Return
  }
}

// -----

spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Kernel, Addresses, Linkage], []>,
    #spirv.resource_limits<>>
} {
  // expected-error @+1 {{'spirv.func' requires at least one extension in [SPV_INTEL_function_pointers] but none allowed in target environment}}
  spirv.func @function_pointer_arg_no_ext(%arg0: !spirv.ptr<() -> (), Function>) "None" {
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// Image type capabilities
//===----------------------------------------------------------------------===//

// 2D + MultiSampled + NoSampler requires StorageImageMultisample.
// CHECK: requires #spirv.vce<v1.0, [Shader, StorageImageMultisample, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, StorageImageMultisample], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_2d_ms_storage bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, MultiSampled, NoSampler, Unknown>, UniformConstant>
}

// 2D + MultiSampled + Arrayed + NoSampler requires both StorageImageMultisample
// and ImageMSArray.
// CHECK: requires #spirv.vce<v1.0, [Shader, StorageImageMultisample, ImageMSArray, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, StorageImageMultisample, ImageMSArray], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_2d_ms_arrayed_storage bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, Arrayed, MultiSampled, NoSampler, Unknown>, UniformConstant>
}

// 2D + SingleSampled does not request multisample-related caps.
// CHECK: requires #spirv.vce<v1.0, [Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_2d_storage bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
}

// Cube without Arrayed requires Shader but not ImageCubeArray.
// CHECK: requires #spirv.vce<v1.0, [Shader, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_cube bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Cube, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>, UniformConstant>
}

// Cube + Arrayed requires ImageCubeArray (which transitively implies
// SampledCubeArray).
// CHECK: requires #spirv.vce<v1.0, [Shader, ImageCubeArray, Matrix, SampledCubeArray], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, ImageCubeArray], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_cube_arrayed bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Cube, NoDepth, Arrayed, SingleSampled, NeedSampler, Unknown>, UniformConstant>
}

// 1D + NoSampler requires Image1D directly (and pulls in Sampled1D as an
// implied capability, but the target_env need not list Sampled1D).
// CHECK: requires #spirv.vce<v1.0, [Shader, Image1D, Matrix, Sampled1D], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, Image1D], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_1d_storage bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Dim1D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
}

// 1D + NeedSampler requires Sampled1D.
// CHECK: requires #spirv.vce<v1.0, [Shader, Sampled1D, Matrix], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, Sampled1D], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_1d_sampled bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Dim1D, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>, UniformConstant>
}

// Buffer + NoSampler requires ImageBuffer (which transitively implies
// SampledBuffer).
// CHECK: requires #spirv.vce<v1.0, [Shader, ImageBuffer, Matrix, SampledBuffer], []>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, ImageBuffer], []>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_buffer_storage bind(0, 0) :
    !spirv.ptr<!spirv.image<f32, Buffer, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
}

// 64-bit integer sampled type requires Int64ImageEXT and the
// SPV_EXT_shader_image_int64 extension.
// CHECK: requires #spirv.vce<v1.0, [Shader, Int64ImageEXT, Int64, Matrix], [SPV_EXT_shader_image_int64]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, Int64, Int64ImageEXT], [SPV_EXT_shader_image_int64]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @img_2d_i64 bind(0, 0) :
    !spirv.ptr<!spirv.image<i64, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Unknown>, UniformConstant>
}

// CHECK: requires #spirv.vce<v1.0, [Linkage, Shader, Matrix], [SPV_KHR_linkonce_odr]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, Linkage], [SPV_KHR_linkonce_odr]>,
    #spirv.resource_limits<>>
} {
  spirv.func @linkonce_odr_fn() "None" attributes {
    linkage_attributes = #spirv.linkage_attributes<
      linkage_name = "linkonce_odr_fn",
      linkage_type = <LinkOnceODR>>
  } {
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [WeakLinkageAMD, Shader, Linkage, Matrix], [SPV_AMD_weak_linkage]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5, [Shader, WeakLinkageAMD], [SPV_AMD_weak_linkage]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @weak_var {
    linkage_attributes = #spirv.linkage_attributes<
      linkage_name = "weak_var",
      linkage_type = <Weak>>
  } : !spirv.ptr<i32, Private>
}

// Selecting between pointers into different buffers requires VariablePointers.
// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointers, Matrix, VariablePointersStorageBuffer], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @buf0 bind(0, 0) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.GlobalVariable @buf1 bind(0, 1) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.func @select_different(%cond : i1) "None" {
    %0 = spirv.mlir.addressof @buf0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %1 = spirv.mlir.addressof @buf1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %2 = spirv.Select %cond, %0, %1 : i1, !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.Return
  }
}

// Selecting between pointers into the same buffer requires only
// VariablePointersStorageBuffer.
// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointersStorageBuffer, Matrix], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @buf bind(0, 0) : !spirv.ptr<!spirv.struct<(f32 [0], f32 [4])>, StorageBuffer>
  spirv.func @select_same(%cond : i1) "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %0 = spirv.mlir.addressof @buf : !spirv.ptr<!spirv.struct<(f32 [0], f32 [4])>, StorageBuffer>
    %1 = spirv.AccessChain %0[%c0] : !spirv.ptr<!spirv.struct<(f32 [0], f32 [4])>, StorageBuffer>, i32 -> !spirv.ptr<f32, StorageBuffer>
    %2 = spirv.mlir.addressof @buf : !spirv.ptr<!spirv.struct<(f32 [0], f32 [4])>, StorageBuffer>
    %3 = spirv.AccessChain %2[%c1] : !spirv.ptr<!spirv.struct<(f32 [0], f32 [4])>, StorageBuffer>, i32 -> !spirv.ptr<f32, StorageBuffer>
    %4 = spirv.Select %cond, %1, %3 : i1, !spirv.ptr<f32, StorageBuffer>
    spirv.Return
  }
}

// Block arguments merging pointers into different buffers require
// VariablePointers.
// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointers, Matrix, VariablePointersStorageBuffer], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @buf0 bind(0, 0) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.GlobalVariable @buf1 bind(0, 1) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.func @phi_different(%cond : i1) "None" {
    %0 = spirv.mlir.addressof @buf0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %1 = spirv.mlir.addressof @buf1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.BranchConditional %cond, ^bb1, ^bb2
  ^bb1:
    spirv.Branch ^bb3(%0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>)
  ^bb2:
    spirv.Branch ^bb3(%1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>)
  ^bb3(%2 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>):
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [VariablePointers, Shader, VariablePointersStorageBuffer, Matrix], [SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @workgroup_ptr_variable() "None" {
    %0 = spirv.Variable : !spirv.ptr<!spirv.ptr<f32, Workgroup>, Function>
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointersStorageBuffer, Matrix], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @return_ptr(%arg0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>) -> !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer> "None" {
    spirv.ReturnValue %arg0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  }
}

// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointersStorageBuffer, Matrix], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @callee(%arg0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>) "None" {
    spirv.Return
  }
  spirv.func @pass_ptr(%arg0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>) "None" {
    spirv.FunctionCall @callee(%arg0) : (!spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>) -> ()
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.4, [VariablePointersStorageBuffer, Shader, Matrix], [SPV_KHR_variable_pointers, SPV_KHR_storage_buffer_storage_class]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.4, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @ptr_equal(%arg0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>, %arg1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>) -> i1 "None" {
    %0 = spirv.PtrEqual %arg0, %arg1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.ReturnValue %0 : i1
  }
}

// Physical addressing has no variable pointers.
// CHECK: requires #spirv.vce<v1.0, [Addresses, Kernel], []>
spirv.module Physical64 OpenCL attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Addresses, Kernel], []>, #spirv.resource_limits<>>
} {
  spirv.func @physical_select(%cond : i1, %arg0 : !spirv.ptr<f32, CrossWorkgroup>, %arg1 : !spirv.ptr<f32, CrossWorkgroup>) "None" {
    %0 = spirv.Select %cond, %arg0, %arg1 : i1, !spirv.ptr<f32, CrossWorkgroup>
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [VariablePointersStorageBuffer, Shader, Matrix], [SPV_KHR_variable_pointers, SPV_KHR_storage_buffer_storage_class]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @storage_buffer_ptr_global : !spirv.ptr<!spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>, Private>
}

// Elements of a descriptor array are separate buffers.
// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointers, Matrix, VariablePointersStorageBuffer], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @bufs bind(0, 0) : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>
  spirv.func @select_descriptor_array(%cond : i1) "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %0 = spirv.mlir.addressof @bufs : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>
    %1 = spirv.AccessChain %0[%c0] : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>, i32 -> !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %2 = spirv.AccessChain %0[%c1] : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>, i32 -> !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %3 = spirv.Select %cond, %1, %2 : i1, !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointers, Matrix, VariablePointersStorageBuffer], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @bufs bind(0, 0) : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>
  spirv.func @select_copied_descriptor_array(%cond : i1) "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %0 = spirv.mlir.addressof @bufs : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>
    %copy = spirv.CopyObject %0 : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>
    %1 = spirv.AccessChain %copy[%c0] : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>, i32 -> !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %2 = spirv.AccessChain %copy[%c1] : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>, i32 -> !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %3 = spirv.Select %cond, %1, %2 : i1, !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.Return
  }
}

// A loop-carried pointer stays in the same buffer.
// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointersStorageBuffer, Matrix], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @buf bind(0, 0) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.func @loop_phi(%cond : i1) "None" {
    %0 = spirv.mlir.addressof @buf : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.mlir.loop {
      spirv.Branch ^header(%0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>)
    ^header(%1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>):
      spirv.BranchConditional %cond, ^continue(%1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>), ^merge
    ^continue(%2 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>):
      spirv.Branch ^header(%2 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>)
    ^merge:
      spirv.mlir.merge
    }
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointersStorageBuffer, Matrix], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointersStorageBuffer], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @buf bind(0, 0) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.func @select_null(%cond : i1) "None" {
    %0 = spirv.mlir.addressof @buf : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %1 = spirv.Constant #spirv.null : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %2 = spirv.Select %cond, %0, %1 : i1, !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [VariablePointers, Shader, VariablePointersStorageBuffer, Matrix], [SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @wg : !spirv.ptr<!spirv.array<4 x f32>, Workgroup>
  spirv.func @callee(%arg0 : !spirv.ptr<f32, Workgroup>) "None" {
    spirv.Return
  }
  spirv.func @pass_workgroup_element() "None" {
    %c0 = spirv.Constant 0 : i32
    %0 = spirv.mlir.addressof @wg : !spirv.ptr<!spirv.array<4 x f32>, Workgroup>
    %1 = spirv.AccessChain %0[%c0] : !spirv.ptr<!spirv.array<4 x f32>, Workgroup>, i32 -> !spirv.ptr<f32, Workgroup>
    spirv.FunctionCall @callee(%1) : (!spirv.ptr<f32, Workgroup>) -> ()
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [Shader, VariablePointers, VariablePointersStorageBuffer, Matrix], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @bufs bind(0, 0) : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>
  spirv.func @select_ptr_access_chain_descriptor(%cond : i1) "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %0 = spirv.mlir.addressof @bufs : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>
    %1 = spirv.AccessChain %0[%c0] : !spirv.ptr<!spirv.array<2 x !spirv.struct<(f32 [0])>>, StorageBuffer>, i32 -> !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %2 = spirv.PtrAccessChain %1[%c1] : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>, i32 -> !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %3 = spirv.Select %cond, %1, %2 : i1, !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [VariablePointersStorageBuffer, Shader, Matrix], [SPV_KHR_variable_pointers]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @private_ptr_variable() "None" {
    %0 = spirv.Variable : !spirv.ptr<!spirv.ptr<f32, Private>, Function>
    spirv.Return
  }
}

// CHECK: requires #spirv.vce<v1.0, [VariablePointersStorageBuffer, Shader, Matrix], [SPV_KHR_variable_pointers, SPV_KHR_storage_buffer_storage_class]>
spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointers], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.func @null_ptr() "None" {
    %0 = spirv.Constant #spirv.null : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.Return
  }
}

// -----

spirv.module Logical GLSL450 attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader, VariablePointersStorageBuffer], [SPV_KHR_storage_buffer_storage_class, SPV_KHR_variable_pointers]>,
    #spirv.resource_limits<>>
} {
  spirv.GlobalVariable @buf0 bind(0, 0) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.GlobalVariable @buf1 bind(0, 1) : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
  spirv.func @select_different(%cond : i1) "None" {
    %0 = spirv.mlir.addressof @buf0 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    %1 = spirv.mlir.addressof @buf1 : !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    // expected-error @+1 {{'spirv.Select' requires at least one capability in [VariablePointers] but none allowed in target environment}}
    %2 = spirv.Select %cond, %0, %1 : i1, !spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>
    spirv.Return
  }
}
