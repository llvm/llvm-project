// RUN: mlir-opt %s --convert-spirv-to-llvm --verify-diagnostics --split-input-file
// RUN: mlir-opt %s --convert-spirv-to-llvm='allow-pattern-rollback=0' --verify-diagnostics --split-input-file

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @array_with_unnatural_stride(%arg: !spirv.array<4 x f32, stride=8>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @array_of_vec3_with_unnatural_stride(%arg: !spirv.array<4 x vector<3xf32>, stride=12>) -> () "None" {
  spirv.Return
}

// -----

// The size of the inner array is 2^64 + 4 bytes.
// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @array_with_element_size_above_64_bits(%arg: !spirv.array<2 x !spirv.array<4611686018427387905 x f32>, stride=4>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @runtime_array_of_unconvertible_element(%arg: !spirv.rtarray<!spirv.array<4 x f32, stride=8>>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @struct_array_with_unnatural_stride(%arg: !spirv.struct<(!spirv.array<4 x f32, stride=8>)>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @struct_with_unnatural_offset(%arg: !spirv.struct<(i32[0], i32[8])>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @struct_with_vec3_unnatural_offset(%arg: !spirv.struct<(vector<3xf32>[0], f32[12])>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @struct_with_vec8_unnatural_offset(%arg: !spirv.struct<(f32[0], vector<8xf32>[16])>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @cpacked_struct_with_offset(%arg: !spirv.struct<(i8[0], i32[4]), CPacked>) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @struct_with_decorations(%arg: !spirv.struct<(f32 [RelaxedPrecision])>) -> () "None" {
  spirv.Return
}
