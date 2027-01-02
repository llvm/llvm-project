// RUN: mlir-opt --split-input-file --convert-spirv-to-llvm --verify-diagnostics %s | FileCheck %s
// RUN: mlir-opt --split-input-file --convert-spirv-to-llvm='allow-pattern-rollback=0' --verify-diagnostics %s | FileCheck %s

//===----------------------------------------------------------------------===//
// Array type
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @array(!llvm.array<16 x f32>, !llvm.array<32 x vector<4xf32>>)
spirv.func @array(!spirv.array<16 x f32>, !spirv.array< 32 x vector<4xf32> >) "None"

// CHECK-LABEL: @array_with_64_bit_length(!llvm.array<4294967298 x i8>)
spirv.func @array_with_64_bit_length(!spirv.array<4294967298 x i8>) "None"

// CHECK-LABEL: @array_without_elements(!llvm.array<0 x f32>)
spirv.func @array_without_elements(!spirv.array<18446744073709551615 x f32>) "None"

// CHECK-LABEL: @array_with_natural_stride(!llvm.array<16 x f32>)
spirv.func @array_with_natural_stride(!spirv.array<16 x f32, stride=4>) "None"

// CHECK-LABEL: @array_of_strided_array(!llvm.array<3 x array<4 x f32>>)
spirv.func @array_of_strided_array(!spirv.array<3 x !spirv.array<4 x f32, stride=4>, stride=16>) "None"

//===----------------------------------------------------------------------===//
// Pointer type
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @pointer_scalar(!llvm.ptr, !llvm.ptr)
spirv.func @pointer_scalar(!spirv.ptr<i1, Uniform>, !spirv.ptr<f32, Private>) "None"

// CHECK-LABEL: @pointer_vector(!llvm.ptr)
spirv.func @pointer_vector(!spirv.ptr<vector<4xi32>, Function>) "None"

//===----------------------------------------------------------------------===//
// Runtime array type
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @runtime_array_vector(!llvm.array<0 x vector<4xf32>>)
spirv.func @runtime_array_vector(!spirv.rtarray< vector<4xf32> >) "None"

// CHECK-LABEL: @runtime_array_scalar(!llvm.array<0 x f32>)
spirv.func @runtime_array_scalar(!spirv.rtarray<f32>) "None"

//===----------------------------------------------------------------------===//
// Struct type
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @struct(!llvm.struct<(f64)>)
spirv.func @struct(!spirv.struct<(f64)>) "None"

// CHECK-LABEL: @struct_nested(!llvm.struct<(i32, struct<(i64, i32)>)>)
spirv.func @struct_nested(!spirv.struct<(i32, !spirv.struct<(i64, i32)>)>) "None"

// CHECK-LABEL: @struct_cpacked(!llvm.struct<packed (i8, i32)>)
spirv.func @struct_cpacked(!spirv.struct<(i8, i32), CPacked>) "None"

// CHECK-LABEL: @struct_with_natural_offset(!llvm.struct<(i8, i32)>)
spirv.func @struct_with_natural_offset(!spirv.struct<(i8[0], i32[4])>) "None"

// CHECK-LABEL: @struct_with_array_without_elements(!llvm.struct<(i8, array<0 x i8>)>)
spirv.func @struct_with_array_without_elements(!spirv.struct<(i8[0], !spirv.array<18446744073709551615 x i8, stride=1>[1])>) "None"

// CHECK-LABEL: @struct_with_vec3_natural_offset(!llvm.struct<(vector<3xf32>, vector<3xf32>)>)
spirv.func @struct_with_vec3_natural_offset(!spirv.struct<(vector<3xf32>[0], vector<3xf32>[16])>) "None"
