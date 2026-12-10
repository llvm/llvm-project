// RUN: mlir-opt %s --convert-spirv-to-llvm --verify-diagnostics --split-input-file
// RUN: mlir-opt %s --convert-spirv-to-llvm='allow-pattern-rollback=0' --verify-diagnostics --split-input-file

//===----------------------------------------------------------------------===//
// spirv.CopyMemory
//===----------------------------------------------------------------------===//

// A runtime array has no static size, so there is no byte count for memcpy.
spirv.func @copy_memory_rtarray(%arg0: !spirv.ptr<!spirv.rtarray<f32>, StorageBuffer>, %arg1: !spirv.ptr<!spirv.rtarray<f32>, StorageBuffer>) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.CopyMemory' that was explicitly marked illegal}}
  spirv.CopyMemory "StorageBuffer" %arg0, "StorageBuffer" %arg1 : !spirv.rtarray<f32>
  spirv.Return
}

// -----

// A runtime array nested in a struct makes the whole struct unsized.
spirv.func @copy_memory_struct_with_rtarray(%arg0: !spirv.ptr<!spirv.struct<(i32, !spirv.rtarray<f32>)>, StorageBuffer>, %arg1: !spirv.ptr<!spirv.struct<(i32, !spirv.rtarray<f32>)>, StorageBuffer>) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.CopyMemory' that was explicitly marked illegal}}
  spirv.CopyMemory "StorageBuffer" %arg0, "StorageBuffer" %arg1 : !spirv.struct<(i32, !spirv.rtarray<f32>)>
  spirv.Return
}

// -----

// Memory-model flags have no llvm.intr.memcpy counterpart.
spirv.func @copy_memory_non_private_pointer(%arg0: !spirv.ptr<f32, StorageBuffer>, %arg1: !spirv.ptr<f32, StorageBuffer>) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.CopyMemory' that was explicitly marked illegal}}
  spirv.CopyMemory "StorageBuffer" %arg0, "StorageBuffer" %arg1 ["NonPrivatePointer"] : f32
  spirv.Return
}

// -----

// The Source mask is checked too, not only the Target mask.
spirv.func @copy_memory_unsupported_source_mask(%arg0: !spirv.ptr<f32, StorageBuffer>, %arg1: !spirv.ptr<f32, StorageBuffer>) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.CopyMemory' that was explicitly marked illegal}}
  spirv.CopyMemory "StorageBuffer" %arg0, "StorageBuffer" %arg1 ["Aligned", 4], ["NonPrivatePointer|MakePointerVisible"] : f32
  spirv.Return
}

// -----

spirv.module Logical GLSL450 {
  // expected-error@+1 {{failed to legalize operation 'spirv.GlobalVariable' that was explicitly marked illegal}}
  spirv.GlobalVariable @untyped_var data_type(f32) : !spirv.untyped_ptr<Private>
}

// -----

//===----------------------------------------------------------------------===//
// spirv.Load and spirv.Store
//===----------------------------------------------------------------------===//

// Memory-model flags have no llvm.load counterpart, even next to supported ones.
spirv.func @load_non_private_pointer(%arg0: !spirv.ptr<f32, StorageBuffer>) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.Load' that was explicitly marked illegal}}
  %0 = spirv.Load "StorageBuffer" %arg0 ["Aligned|NonPrivatePointer", 4] : f32
  spirv.Return
}

// -----

spirv.func @store_non_private_pointer(%arg0: !spirv.ptr<f32, StorageBuffer>, %arg1: f32) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.Store' that was explicitly marked illegal}}
  spirv.Store "StorageBuffer" %arg0, %arg1 ["Volatile|NonPrivatePointer"] : f32
  spirv.Return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.PtrDiff
//===----------------------------------------------------------------------===//

// A pointer ArrayStride decoration may override the element stride.
spirv.func @ptr_diff_storage_buffer(%arg0: !spirv.ptr<f32, StorageBuffer>, %arg1: !spirv.ptr<f32, StorageBuffer>) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.PtrDiff' that was explicitly marked illegal}}
  %0 = spirv.PtrDiff %arg0, %arg1 : !spirv.ptr<f32, StorageBuffer> -> i64
  spirv.Return
}

// -----

spirv.func @ptr_diff_rtarray(%arg0: !spirv.ptr<!spirv.rtarray<f32>, CrossWorkgroup>, %arg1: !spirv.ptr<!spirv.rtarray<f32>, CrossWorkgroup>) "None" {
  // expected-error@+1 {{failed to legalize operation 'spirv.PtrDiff' that was explicitly marked illegal}}
  %0 = spirv.PtrDiff %arg0, %arg1 : !spirv.ptr<!spirv.rtarray<f32>, CrossWorkgroup> -> i64
  spirv.Return
}
