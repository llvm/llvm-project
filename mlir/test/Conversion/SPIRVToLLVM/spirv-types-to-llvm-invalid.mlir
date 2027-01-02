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

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @byval_struct_with_runtime_array(%arg: !spirv.ptr<!spirv.struct<(i32, !spirv.rtarray<i32>)>, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]}) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @byval_and_sret(%arg: !spirv.ptr<i32, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>, #spirv.function_parameter_attribute<Sret>]}) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @sret_with_result(%arg: !spirv.ptr<i32, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<Sret>]}, %val: i32) -> i32 "None" {
  spirv.ReturnValue %val : i32
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @byval_struct_with_pointer_vector_offset(%arg: !spirv.ptr<!spirv.struct<(vector<4x!spirv.ptr<i32, Function>> [0])>, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]}) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @byval_struct_with_sampler_array_offset(%arg: !spirv.ptr<!spirv.struct<(!spirv.array<2 x !spirv.sampler> [0])>, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]}) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @byval_struct_with_fp4_offset(%arg: !spirv.ptr<!spirv.struct<(f4E2M1FN [0], i8 [1])>, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]}) -> () "None" {
  spirv.Return
}

// -----

// expected-error@+1 {{failed to legalize operation 'spirv.func' that was explicitly marked illegal}}
spirv.func @sret_struct_with_inner_runtime_array_offset(%arg: !spirv.ptr<!spirv.struct<(!spirv.rtarray<i32> [0], i32 [4])>, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<Sret>]}) -> () "None" {
  spirv.Return
}

// -----

spirv.func @kernel_with_sret(%arg: !spirv.ptr<i32, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<Sret>]}) -> () "None" {
  spirv.Return
}
// expected-error@+1 {{failed to legalize operation 'spirv.EntryPoint' that was explicitly marked illegal}}
spirv.EntryPoint "Kernel" @kernel_with_sret
