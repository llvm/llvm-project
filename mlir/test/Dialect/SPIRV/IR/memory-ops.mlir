// RUN: mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

//===----------------------------------------------------------------------===//
// spirv.AccessChain
//===----------------------------------------------------------------------===//

func.func @access_chain_struct() -> () {
  %0 = spirv.Constant 1: i32
  %1 = spirv.Variable : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>
  // CHECK: spirv.AccessChain {{.*}}[{{.*}}, {{.*}}] : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4 x f32>)>, Function>
  %2 = spirv.AccessChain %1[%0, %0] : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>, i32, i32 -> !spirv.ptr<f32, Function>
  return
}

func.func @access_chain_struct_unsigned_index() -> () {
  %0 = spirv.Constant 1: ui32
  %1 = spirv.Variable : !spirv.ptr<!spirv.struct<(f32, i32)>, Function>
  // CHECK: spirv.AccessChain {{.*}}[{{.*}}] : !spirv.ptr<!spirv.struct<(f32, i32)>, Function>, ui32 -> !spirv.ptr<i32, Function>
  %2 = spirv.AccessChain %1[%0] : !spirv.ptr<!spirv.struct<(f32, i32)>, Function>, ui32 -> !spirv.ptr<i32, Function>
  return
}

func.func @access_chain_1D_array(%arg0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4xf32>, Function>
  // CHECK: spirv.AccessChain {{.*}}[{{.*}}] : !spirv.ptr<!spirv.array<4 x f32>, Function>
  %1 = spirv.AccessChain %0[%arg0] : !spirv.ptr<!spirv.array<4xf32>, Function>, i32 -> !spirv.ptr<f32, Function>
  return
}

func.func @access_chain_2D_array_1(%arg0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // CHECK: spirv.AccessChain {{.*}}[{{.*}}, {{.*}}] : !spirv.ptr<!spirv.array<4 x !spirv.array<4 x f32>>, Function>
  %1 = spirv.AccessChain %0[%arg0, %arg0] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>, i32, i32 -> !spirv.ptr<f32, Function>
  %2 = spirv.Load "Function" %1 ["Volatile"] : f32
  return
}

func.func @access_chain_2D_array_2(%arg0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // CHECK: spirv.AccessChain {{.*}}[{{.*}}] : !spirv.ptr<!spirv.array<4 x !spirv.array<4 x f32>>, Function>
  %1 = spirv.AccessChain %0[%arg0] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>, i32 -> !spirv.ptr<!spirv.array<4xf32>, Function>
  %2 = spirv.Load "Function" %1 ["Volatile"] : !spirv.array<4xf32>
  return
}

//===----------------------------------------------------------------------===//
// spirv.InBoundsAccessChain
//===----------------------------------------------------------------------===//

func.func @inbounds_access_chain(%arg0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4xf32>, Function>
  // CHECK: spirv.InBoundsAccessChain {{.*}}[{{.*}}] : !spirv.ptr<!spirv.array<4 x f32>, Function>
  %1 = spirv.InBoundsAccessChain %0[%arg0] : !spirv.ptr<!spirv.array<4xf32>, Function>, i32 -> !spirv.ptr<f32, Function>
  return
}

func.func @access_chain_rtarray(%arg0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.rtarray<f32>, Function>
  // CHECK: spirv.AccessChain {{.*}}[{{.*}}] : !spirv.ptr<!spirv.rtarray<f32>, Function>
  %1 = spirv.AccessChain %0[%arg0] : !spirv.ptr<!spirv.rtarray<f32>, Function>, i32 -> !spirv.ptr<f32, Function>
  %2 = spirv.Load "Function" %1 ["Volatile"] : f32
  return
}

// -----

func.func @access_chain_non_composite() -> () {
  %0 = spirv.Constant 1: i32
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{cannot extract from non-composite type 'f32' with index 0}}
  %2 = spirv.AccessChain %1[%0] : !spirv.ptr<f32, Function>, i32 -> !spirv.ptr<f32, Function>
  return
}

// -----

func.func @access_chain_no_indices(%index0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // expected-error @+1 {{custom op 'spirv.AccessChain' number of operands and types do not match: got 0 operands and 1 types}}
  %1 = spirv.AccessChain %0[] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>, i32 -> !spirv.ptr<f32, Function>
  return
}

// -----

func.func @access_chain_missing_comma(%index0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // expected-error @+1 {{expected ','}}
  %1 = spirv.AccessChain %0[%index0] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function> i32
  return
}

// -----

func.func @access_chain_invalid_indices_types_count(%index0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // expected-error @+1 {{custom op 'spirv.AccessChain' number of operands and types do not match: got 1 operands and 2 types}}
  %1 = spirv.AccessChain %0[%index0] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>, i32, i32 -> !spirv.ptr<!spirv.array<4xf32>, Function>
  return
}

// -----

func.func @access_chain_missing_indices_type(%index0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // expected-error @+1 {{custom op 'spirv.AccessChain' number of operands and types do not match: got 2 operands and 1 types}}
  %1 = spirv.AccessChain %0[%index0, %index0] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>, i32 -> !spirv.ptr<f32, Function>
  return
}

// -----

func.func @access_chain_invalid_type(%index0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  %1 = spirv.Load "Function" %0 ["Volatile"] : !spirv.array<4x!spirv.array<4xf32>>
  // expected-error @+1 {{'spirv.AccessChain' op operand #0 must be any SPIR-V pointer type, but got '!spirv.array<4 x !spirv.array<4 x f32>>'}}
  %2 = spirv.AccessChain %1[%index0] : !spirv.array<4x!spirv.array<4xf32>>, i32 -> f32
  return
}

// -----

func.func @access_chain_invalid_index_1(%index0 : i32) -> () {
   %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // expected-error @+1 {{expected SSA operand}}
  %1 = spirv.AccessChain %0[%index, 4] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>, i32, i32
  return
}

// -----

func.func @access_chain_invalid_index_2(%index0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>
  // expected-error @+1 {{index must be an integer spirv.Constant to access element of spirv.struct}}
  %1 = spirv.AccessChain %0[%index0, %index0] : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>, i32, i32 -> !spirv.ptr<f32, Function>
  return
}

// -----

func.func @access_chain_invalid_constant_type_1() -> () {
  %0 = arith.constant 1: i32
  %1 = spirv.Variable : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>
  // expected-error @+1 {{index must be an integer spirv.Constant to access element of spirv.struct, but provided arith.constant}}
  %2 = spirv.AccessChain %1[%0, %0] : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>, i32, i32 -> !spirv.ptr<f32, Function>
  return
}

// -----

func.func @access_chain_out_of_bounds() -> () {
  %index0 = "spirv.Constant"() { value = 12: i32} : () -> i32
  %0 = spirv.Variable : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>
  // expected-error @+1 {{'spirv.AccessChain' op index 12 out of bounds for '!spirv.struct<(f32, !spirv.array<4 x f32>)>'}}
  %1 = spirv.AccessChain %0[%index0, %index0] : !spirv.ptr<!spirv.struct<(f32, !spirv.array<4xf32>)>, Function>, i32, i32 -> !spirv.ptr<f32, Function>
  return
}

// -----

func.func @access_chain_out_of_bounds_i64() -> () {
  %index0 = spirv.Constant 4294967297: i64
  %0 = spirv.Variable : !spirv.ptr<!spirv.struct<(f32, i32)>, Function>
  // expected-error @+1 {{'spirv.AccessChain' op index 4294967297 out of bounds for '!spirv.struct<(f32, i32)>'}}
  %1 = spirv.AccessChain %0[%index0] : !spirv.ptr<!spirv.struct<(f32, i32)>, Function>, i64 -> !spirv.ptr<i32, Function>
  return
}

// -----

func.func @access_chain_out_of_bounds_ui32() -> () {
  %index0 = spirv.Constant 4294967295: ui32
  %0 = spirv.Variable : !spirv.ptr<!spirv.struct<(f32, i32)>, Function>
  // expected-error @+1 {{'spirv.AccessChain' op index -1 out of bounds for '!spirv.struct<(f32, i32)>'}}
  %1 = spirv.AccessChain %0[%index0] : !spirv.ptr<!spirv.struct<(f32, i32)>, Function>, ui32 -> !spirv.ptr<i32, Function>
  return
}

// -----

func.func @access_chain_invalid_accessing_type(%index0 : i32) -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>
  // expected-error @+1 {{cannot extract from non-composite type 'f32' with index 0}}
  %1 = spirv.AccessChain %0[%index0, %index0, %index0] : !spirv.ptr<!spirv.array<4x!spirv.array<4xf32>>, Function>, i32, i32, i32 -> !spirv.ptr<f32, Function>
  return
}
// -----

//===----------------------------------------------------------------------===//
// spirv.LoadOp
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @simple_load
func.func @simple_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load "Function" %{{.*}} : f32
  %1 = spirv.Load "Function" %0 : f32
  return
}

// CHECK-LABEL: @untyped_load
func.func @untyped_load(%arg0 : !spirv.untyped_ptr<Workgroup>) -> () {
  // CHECK: spirv.Load %{{.*}} ["Aligned", 4] : !spirv.untyped_ptr<Workgroup> -> f32
  %0 = spirv.Load %arg0 ["Aligned", 4] : !spirv.untyped_ptr<Workgroup> -> f32
  return
}

// CHECK-LABEL: @load_none_access
func.func @load_none_access() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load "Function" %{{.*}} ["None"] : f32
  %1 = spirv.Load "Function" %0 ["None"] : f32
  return
}

// CHECK-LABEL: @volatile_load
func.func @volatile_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load "Function" %{{.*}} ["Volatile"] : f32
  %1 = spirv.Load "Function" %0 ["Volatile"] : f32
  return
}

// CHECK-LABEL: @aligned_load
func.func @aligned_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load "Function" %{{.*}} ["Aligned", 4] : f32
  %1 = spirv.Load "Function" %0 ["Aligned", 4] : f32
  return
}

// CHECK-LABEL: @volatile_aligned_load
func.func @volatile_aligned_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load "Function" %{{.*}} ["Volatile|Aligned", 4] : f32
  %1 = spirv.Load "Function" %0 ["Volatile|Aligned", 4] : f32
  return
}

// CHECK-LABEL: @make_pointer_visible_load
func.func @make_pointer_visible_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load "Function" %{{.*}} ["MakePointerVisible|NonPrivatePointer"] : f32
  %1 = spirv.Load "Function" %0 ["MakePointerVisible|NonPrivatePointer"] : f32
  return
}

// -----

func.func @load_bad_operand() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op not compatible with memory operand 'MakePointerAvailable'}}
  %1 = spirv.Load "Function" %0 ["MakePointerAvailable|NonPrivatePointer"] : f32
  return
}

// -----

func.func @load_make_pointer_visible_missing_non_private() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op memory operand 'MakePointerAvailable' or 'MakePointerVisible' requires 'NonPrivatePointer' to also be specified}}
  %1 = spirv.Load "Function" %0 ["MakePointerVisible"] : f32
  return
}

// -----

// CHECK-LABEL: load_none_access
func.func @load_none_access() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load
  // CHECK-SAME: ["None"]
  %1 = "spirv.Load"(%0) {memory_access = #spirv.memory_access<None>} : (!spirv.ptr<f32, Function>) -> (f32)
  return
}

// CHECK-LABEL: volatile_load
func.func @volatile_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load
  // CHECK-SAME: ["Volatile"]
  %1 = "spirv.Load"(%0) {memory_access = #spirv.memory_access<Volatile>} : (!spirv.ptr<f32, Function>) -> (f32)
  return
}

// CHECK-LABEL: aligned_load
func.func @aligned_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load
  // CHECK-SAME: ["Aligned", 4]
  %1 = "spirv.Load"(%0) {memory_access = #spirv.memory_access<Aligned>, alignment = 4 : i32} : (!spirv.ptr<f32, Function>) -> (f32)
  return
}

// CHECK-LABEL: volatile_aligned_load
func.func @volatile_aligned_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Load
  // CHECK-SAME: ["Volatile|Aligned", 4]
  %1 = "spirv.Load"(%0) {memory_access = #spirv.memory_access<Volatile|Aligned>, alignment = 4 : i32} : (!spirv.ptr<f32, Function>) -> (f32)
  return
}

// -----

func.func @simple_load_missing_storageclass() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected spirv.untyped_ptr, but found 'f32'}}
  %1 = spirv.Load %0 : f32
  return
}

// -----

func.func @simple_load_missing_operand() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected SSA operand}}
  %1 = spirv.Load "Function" : f32
  return
}

// -----

func.func @simple_load_missing_rettype() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ':'}}
  %1 = spirv.Load "Function" %0
  return
}

// -----

func.func @volatile_load_missing_lbrace() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ':'}}
  %1 = spirv.Load "Function" %0 "Volatile"] : f32
  return
}

// -----

func.func @volatile_load_missing_rbrace() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ']'}}
  %1 = spirv.Load "Function" %0 ["Volatile"} : f32
  return
}

// -----

func.func @aligned_load_missing_alignment() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ','}}
  %1 = spirv.Load "Function" %0 ["Aligned"] : f32
  return
}

// -----

func.func @aligned_load_missing_comma() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ','}}
  %1 = spirv.Load "Function" %0 ["Aligned" 4] : f32
  return
}

// -----

func.func @load_incorrect_attributes() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ']'}}
  %1 = spirv.Load "Function" %0 ["Volatile", 4] : f32
  return
}

// -----

func.func @load_unknown_memory_access() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{custom op 'spirv.Load' invalid memory_access attribute specification: "Something"}}
  %1 = spirv.Load "Function" %0 ["Something"] : f32
  return
}

// -----

func.func @load_unknown_memory_access() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{custom op 'spirv.Load' invalid memory_access attribute specification: "Volatile|Something"}}
  %1 = spirv.Load "Function" %0 ["Volatile|Something"] : f32
  return
}

// -----

func.func @load_unknown_memory_access() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{failed to satisfy constraint: valid SPIR-V MemoryAccess}}
  %1 = "spirv.Load"(%0) {memory_access = 0x80000000 : i32} : (!spirv.ptr<f32, Function>) -> (f32)
  return
}

// -----

func.func @untyped_load_none(%arg0 : !spirv.untyped_ptr<Workgroup>) -> () {
  // expected-error @+1 {{cannot access a value of type 'none' through an untyped pointer}}
  %0 = spirv.Load %arg0 : !spirv.untyped_ptr<Workgroup> -> none
  return
}

// -----

func.func @aligned_load_incorrect_attributes() -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ']'}}
  %1 = spirv.Load "Function" %0 ["Aligned", 4, 23] : f32
  return
}

// -----

spirv.module Logical GLSL450 {
  spirv.GlobalVariable @var0 : !spirv.ptr<f32, Input>
  spirv.GlobalVariable @var1 : !spirv.ptr<!spirv.sampled_image<!spirv.image<f32, Dim2D, IsDepth, Arrayed, SingleSampled, NeedSampler, Unknown>>, UniformConstant>
  // CHECK-LABEL: @simple_load
  spirv.func @simple_load() -> () "None" {
    // CHECK: spirv.Load "Input" {{%.*}} : f32
    %0 = spirv.mlir.addressof @var0 : !spirv.ptr<f32, Input>
    %1 = spirv.Load "Input" %0 : f32
    %2 = spirv.mlir.addressof @var1 : !spirv.ptr<!spirv.sampled_image<!spirv.image<f32, Dim2D, IsDepth, Arrayed, SingleSampled, NeedSampler, Unknown>>, UniformConstant>
    // CHECK: spirv.Load "UniformConstant" {{%.*}} : !spirv.sampled_image
    %3 = spirv.Load "UniformConstant" %2 : !spirv.sampled_image<!spirv.image<f32, Dim2D, IsDepth, Arrayed, SingleSampled, NeedSampler, Unknown>>
    spirv.Return
  }
}

// -----

// CHECK-LABEL: @image_load
func.func @image_load() -> () {
  %0 = spirv.Variable : !spirv.ptr<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba8>, Function>
  // CHECK: spirv.Load "Function" %{{.*}} : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba8>
  %1 = spirv.Load "Function" %0 : !spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NoSampler, Rgba8>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.StoreOp
//===----------------------------------------------------------------------===//

func.func @simple_store(%arg0 : f32) -> () {
  // CHECK: %[[VAR:.*]] = spirv.Variable
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Store  "Function" %[[VAR]], %arg0 : f32
  spirv.Store  "Function" %0, %arg0 : f32
  return
}

// CHECK-LABEL: @untyped_store
func.func @untyped_store(%arg0 : !spirv.untyped_ptr<Workgroup>, %arg1 : f32) -> () {
  // CHECK: spirv.Store %arg0, %arg1 ["Volatile"] : !spirv.untyped_ptr<Workgroup>, f32
  spirv.Store %arg0, %arg1 ["Volatile"] : !spirv.untyped_ptr<Workgroup>, f32
  // CHECK: spirv.Store %arg0, %arg1 : !spirv.untyped_ptr<Workgroup>, f32 {foo}
  spirv.Store %arg0, %arg1 : !spirv.untyped_ptr<Workgroup>, f32 {foo}
  return
}

// CHECK-LABEL: @volatile_store
func.func @volatile_store(%arg0 : f32) -> () {
  // CHECK: %[[VAR:.*]] = spirv.Variable
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Store  "Function" %[[VAR]], %arg0 ["Volatile"] : f32
  spirv.Store  "Function" %0, %arg0 ["Volatile"] : f32
  return
}

// CHECK-LABEL: @aligned_store
func.func @aligned_store(%arg0 : f32) -> () {
  // CHECK: %[[VAR:.*]] = spirv.Variable
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Store  "Function" %[[VAR]], %arg0 ["Aligned", 4] : f32
  spirv.Store  "Function" %0, %arg0 ["Aligned", 4] : f32
  return
}

// CHECK-LABEL: @make_pointer_available_store
func.func @make_pointer_available_store(%arg0 : f32) -> () {
  // CHECK: %[[VAR:.*]] = spirv.Variable
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // CHECK: spirv.Store  "Function" %[[VAR]], %arg0 ["MakePointerAvailable|NonPrivatePointer"] : f32
  spirv.Store  "Function" %0, %arg0 ["MakePointerAvailable|NonPrivatePointer"] : f32
  return
}

// -----

func.func @store_bad_operand(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op not compatible with memory operand 'MakePointerVisible'}}
  spirv.Store  "Function" %0, %arg0 ["MakePointerVisible|NonPrivatePointer"] : f32
  return
}

// -----

func.func @store_make_pointer_available_missing_non_private(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op memory operand 'MakePointerAvailable' or 'MakePointerVisible' requires 'NonPrivatePointer' to also be specified}}
  spirv.Store  "Function" %0, %arg0 ["MakePointerAvailable"] : f32
  return
}

// -----

func.func @simple_store_missing_ptr_type(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected spirv.untyped_ptr, but found 'f32'}}
  spirv.Store  %0, %arg0 : f32
  return
}

// -----

func.func @untyped_store_none(%arg0 : !spirv.untyped_ptr<Workgroup>, %arg1 : none) -> () {
  // expected-error @+1 {{cannot access a value of type 'none' through an untyped pointer}}
  spirv.Store %arg0, %arg1 : !spirv.untyped_ptr<Workgroup>, none
  return
}

// -----

func.func @simple_store_missing_operand(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected operand}}
  spirv.Store  "Function" , %arg0 : f32
  return
}

// -----

func.func @simple_store_missing_operand(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{custom op 'spirv.Store' expected 2 operands}}
  spirv.Store  "Function" %0 : f32
  return
}

// -----

func.func @volatile_store_missing_lbrace(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ':'}}
  spirv.Store  "Function" %0, %arg0 "Volatile"] : f32
  return
}

// -----

func.func @volatile_store_missing_rbrace(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ']'}}
  spirv.Store "Function" %0, %arg0 ["Volatile"} : f32
  return
}

// -----

func.func @aligned_store_missing_alignment(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ','}}
  spirv.Store  "Function" %0, %arg0 ["Aligned"] : f32
  return
}

// -----

func.func @aligned_store_missing_comma(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ','}}
  spirv.Store  "Function" %0, %arg0 ["Aligned" 4] : f32
  return
}

// -----

func.func @load_incorrect_attributes(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ']'}}
  spirv.Store  "Function" %0, %arg0 ["Volatile", 4] : f32
  return
}

// -----

func.func @aligned_store_incorrect_attributes(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{expected ']'}}
  spirv.Store  "Function" %0, %arg0 ["Aligned", 4, 23] : f32
  return
}

// -----

spirv.module Logical GLSL450 {
  spirv.GlobalVariable @var0 : !spirv.ptr<f32, Input>
  spirv.func @simple_store(%arg0 : f32) -> () "None" {
    %0 = spirv.mlir.addressof @var0 : !spirv.ptr<f32, Input>
    // CHECK: spirv.Store  "Input" {{%.*}}, {{%.*}} : f32
    spirv.Store  "Input" %0, %arg0 : f32
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.Variable
//===----------------------------------------------------------------------===//

func.func @variable(%arg0: f32) -> () {
  // CHECK: spirv.Variable : !spirv.ptr<f32, Function>
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  return
}

// -----

func.func @variable_init_normal_constant() -> () {
  // CHECK: %[[cst:.*]] = spirv.Constant
  %0 = spirv.Constant 4.0 : f32
  // CHECK: spirv.Variable init(%[[cst]]) : !spirv.ptr<f32, Function>
  %1 = spirv.Variable init(%0) : !spirv.ptr<f32, Function>
  return
}

// -----

spirv.module Logical GLSL450 {
  spirv.GlobalVariable @global : !spirv.ptr<f32, Workgroup>
  spirv.func @variable_init_global_variable() -> () "None" {
    %0 = spirv.mlir.addressof @global : !spirv.ptr<f32, Workgroup>
    // CHECK: spirv.Variable init({{.*}}) : !spirv.ptr<!spirv.ptr<f32, Workgroup>, Function>
    %1 = spirv.Variable init(%0) : !spirv.ptr<!spirv.ptr<f32, Workgroup>, Function>
    spirv.Return
  }
}

// -----

spirv.module Logical GLSL450 {
  spirv.SpecConstant @sc = 42 : i32
  // CHECK-LABEL: @variable_init_spec_constant
  spirv.func @variable_init_spec_constant() -> () "None" {
    // CHECK: %[[SC:.*]] = spirv.mlir.referenceof @sc
    %0 = spirv.mlir.referenceof @sc : i32
    // CHECK: spirv.Variable init(%[[SC]]) : !spirv.ptr<i32, Function>
    %1 = spirv.Variable init(%0) : !spirv.ptr<i32, Function>
    spirv.Return
  }
}

// -----

func.func @variable_ptr_physical_buffer() -> () {
  %0 = spirv.Variable {aliased_pointer} :
    !spirv.ptr<!spirv.ptr<f32, PhysicalStorageBuffer>, Function>
  %1 = spirv.Variable {restrict_pointer} :
    !spirv.ptr<!spirv.ptr<f32, PhysicalStorageBuffer>, Function>
  return
}

// -----

func.func @variable_ptr_physical_buffer_no_decoration() -> () {
  // expected-error @+1 {{must be decorated either 'AliasedPointer' or 'RestrictPointer'}}
  %0 = spirv.Variable : !spirv.ptr<!spirv.ptr<f32, PhysicalStorageBuffer>, Function>
  return
}

// -----

func.func @variable_ptr_physical_buffer_two_alias_decorations() -> () {
  // expected-error @+1 {{must have exactly one aliasing decoration}}
  %0 = spirv.Variable {aliased_pointer, restrict_pointer} :
    !spirv.ptr<!spirv.ptr<f32, PhysicalStorageBuffer>, Function>
  return
}

// -----

func.func @variable_ptr_array_physical_buffer() -> () {
  %0 = spirv.Variable {aliased_pointer} :
    !spirv.ptr<!spirv.array<4x!spirv.ptr<f32, PhysicalStorageBuffer>>, Function>
  %1 = spirv.Variable {restrict_pointer} :
    !spirv.ptr<!spirv.array<4x!spirv.ptr<f32, PhysicalStorageBuffer>>, Function>
  return
}

// -----

func.func @variable_ptr_array_physical_buffer_no_decoration() -> () {
  // expected-error @+1 {{must be decorated either 'AliasedPointer' or 'RestrictPointer'}}
  %0 = spirv.Variable :
    !spirv.ptr<!spirv.array<4x!spirv.ptr<f32, PhysicalStorageBuffer>>, Function>
  return
}

// -----

func.func @variable_ptr_array_physical_buffer_two_alias_decorations() -> () {
  // expected-error @+1 {{must have exactly one aliasing decoration}}
  %0 = spirv.Variable {aliased_pointer, restrict_pointer} :
    !spirv.ptr<!spirv.array<4x!spirv.ptr<f32, PhysicalStorageBuffer>>, Function>
  return
}

// -----

func.func @variable_bind() -> () {
  // expected-error @+1 {{cannot have 'descriptor_set' attribute (only allowed in spirv.GlobalVariable)}}
  %0 = spirv.Variable bind(1, 2) : !spirv.ptr<f32, Function>
  return
}

// -----

func.func @variable_init_bind() -> () {
  %0 = spirv.Constant 4.0 : f32
  // expected-error @+1 {{cannot have 'binding' attribute (only allowed in spirv.GlobalVariable)}}
  %1 = spirv.Variable init(%0) {binding = 5 : i32} : !spirv.ptr<f32, Function>
  return
}

// -----

func.func @variable_builtin() -> () {
  // expected-error @+1 {{cannot have 'built_in' attribute (only allowed in spirv.GlobalVariable)}}
  %1 = spirv.Variable built_in("GlobalInvocationID") : !spirv.ptr<vector<3xi32>, Function>
  return
}

// -----

func.func @expect_ptr_result_type(%arg0: f32) -> () {
  // expected-error @+1 {{expected spirv.ptr type}}
  %0 = spirv.Variable : f32
  return
}

// -----

func.func @variable_init(%arg0: f32) -> () {
  // expected-error @+1 {{op initializer must be the result of a constant or spirv.GlobalVariable op}}
  %0 = spirv.Variable init(%arg0) : !spirv.ptr<f32, Function>
  return
}

// -----

func.func @cannot_be_generic_storage_class(%arg0: f32) -> () {
  // expected-error @+1 {{op can only be used to model function-level variables. Use spirv.GlobalVariable for module-level variables}}
  %0 = spirv.Variable : !spirv.ptr<f32, Generic>
  return
}

// -----

func.func @copy_memory_incompatible_ptrs() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<i32, Function>
  // expected-error @+1 {{both operands must be pointers to the same type}}
  "spirv.CopyMemory"(%0, %1) {} : (!spirv.ptr<f32, Function>, !spirv.ptr<i32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_invalid_maa() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{missing alignment value}}
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<Aligned>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_invalid_source_maa() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{invalid alignment specification with non-aligned memory access specification}}
  "spirv.CopyMemory"(%0, %1) {source_memory_access=#spirv.memory_access<Volatile>, memory_access=#spirv.memory_access<Aligned>, source_alignment=8 : i32, alignment=4 : i32} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_invalid_source_maa2() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{missing alignment value}}
  "spirv.CopyMemory"(%0, %1) {source_memory_access=#spirv.memory_access<Aligned>, memory_access=#spirv.memory_access<Aligned>, alignment=4 : i32} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_target_bad_operand() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op not compatible with memory operand 'MakePointerVisible'}}
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<MakePointerVisible|NonPrivatePointer>, source_memory_access=#spirv.memory_access<None>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_target_make_pointer_available_missing_non_private() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op memory operand 'MakePointerAvailable' or 'MakePointerVisible' requires 'NonPrivatePointer' to also be specified}}
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<MakePointerAvailable>, source_memory_access=#spirv.memory_access<None>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_source_bad_operand() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op not compatible with memory operand 'MakePointerAvailable'}}
  "spirv.CopyMemory"(%0, %1) {source_memory_access=#spirv.memory_access<MakePointerAvailable|NonPrivatePointer>, memory_access=#spirv.memory_access<None>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_source_make_pointer_visible_missing_non_private() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  // expected-error @+1 {{op memory operand 'MakePointerAvailable' or 'MakePointerVisible' requires 'NonPrivatePointer' to also be specified}}
  "spirv.CopyMemory"(%0, %1) {source_memory_access=#spirv.memory_access<MakePointerVisible>, memory_access=#spirv.memory_access<None>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()
  spirv.Return
}

// -----

func.func @copy_memory_print_maa() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>

  // CHECK: spirv.CopyMemory "Function" %{{.*}}, "Function" %{{.*}} ["Volatile"] : f32
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<Volatile>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()

  // CHECK: spirv.CopyMemory "Function" %{{.*}}, "Function" %{{.*}} ["Aligned", 4] : f32
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<Aligned>, alignment=4 : i32} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()

  // CHECK: spirv.CopyMemory "Function" %{{.*}}, "Function" %{{.*}} ["Aligned", 4], ["Volatile"] : f32
  "spirv.CopyMemory"(%0, %1) {source_memory_access=#spirv.memory_access<Volatile>, memory_access=#spirv.memory_access<Aligned>, alignment=4 : i32} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()

  // CHECK: spirv.CopyMemory "Function" %{{.*}}, "Function" %{{.*}} ["Aligned", 4], ["Aligned", 8] : f32
  "spirv.CopyMemory"(%0, %1) {source_memory_access=#spirv.memory_access<Aligned>, memory_access=#spirv.memory_access<Aligned>, source_alignment=8 : i32, alignment=4 : i32} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()

  // A lone mask applies to both operands, so it may carry MakePointerVisible,
  // MakePointerAvailable, or both. It must stay a lone mask when printed.
  // CHECK: spirv.CopyMemory "Function" %{{.*}}, "Function" %{{.*}} ["MakePointerVisible|NonPrivatePointer"] : f32
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<MakePointerVisible|NonPrivatePointer>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()

  // CHECK: spirv.CopyMemory "Function" %{{.*}}, "Function" %{{.*}} ["MakePointerAvailable|MakePointerVisible|NonPrivatePointer"] : f32
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<MakePointerAvailable|MakePointerVisible|NonPrivatePointer>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()

  // CHECK: spirv.CopyMemory "Function" %{{.*}}, "Function" %{{.*}} ["MakePointerAvailable|NonPrivatePointer"], ["MakePointerVisible|NonPrivatePointer"] : f32
  "spirv.CopyMemory"(%0, %1) {memory_access=#spirv.memory_access<MakePointerAvailable|NonPrivatePointer>, source_memory_access=#spirv.memory_access<MakePointerVisible|NonPrivatePointer>} : (!spirv.ptr<f32, Function>, !spirv.ptr<f32, Function>) -> ()

  spirv.Return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.PtrAccessChain
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func @ptr_access_chain1(
// CHECK-SAME:    %[[ARG0:.*]]: !spirv.ptr<f32, CrossWorkgroup>,
// CHECK-SAME:    %[[ARG1:.*]]: i64)
// CHECK: spirv.PtrAccessChain %[[ARG0]][%[[ARG1]]] : !spirv.ptr<f32, CrossWorkgroup>, i64
func.func @ptr_access_chain1(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1 : i64) -> () {
  %0 = spirv.PtrAccessChain %arg0[%arg1] : !spirv.ptr<f32, CrossWorkgroup>, i64 -> !spirv.ptr<f32, CrossWorkgroup>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.InBoundsPtrAccessChain
//===----------------------------------------------------------------------===//

// CHECK-LABEL:   func @inbounds_ptr_access_chain1(
// CHECK-SAME:    %[[ARG0:.*]]: !spirv.ptr<f32, CrossWorkgroup>,
// CHECK-SAME:    %[[ARG1:.*]]: i64)
// CHECK: spirv.InBoundsPtrAccessChain %[[ARG0]][%[[ARG1]]] : !spirv.ptr<f32, CrossWorkgroup>, i64
func.func @inbounds_ptr_access_chain1(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1 : i64) -> () {
  %0 = spirv.InBoundsPtrAccessChain %arg0[%arg1] : !spirv.ptr<f32, CrossWorkgroup>, i64 -> !spirv.ptr<f32, CrossWorkgroup>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.KHR.Untyped*AccessChain
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func @untyped_access_chain
func.func @untyped_access_chain(%arg0: !spirv.untyped_ptr<StorageBuffer>, %arg1: !spirv.ptr<!spirv.array<4 x f32>, Workgroup>, %arg2: i32, %arg3: i64) -> () {
  %c1 = spirv.Constant 1 : i32
  // CHECK: spirv.KHR.UntypedAccessChain base_type(!spirv.struct<(f32, !spirv.array<4 x f32>)>) %{{.*}}[%{{.*}}, %{{.*}}] : !spirv.untyped_ptr<StorageBuffer>, i32, i32 -> !spirv.untyped_ptr<StorageBuffer>
  %0 = spirv.KHR.UntypedAccessChain base_type(!spirv.struct<(f32, !spirv.array<4 x f32>)>) %arg0[%c1, %arg2] : !spirv.untyped_ptr<StorageBuffer>, i32, i32 -> !spirv.untyped_ptr<StorageBuffer>
  // CHECK: spirv.KHR.UntypedInBoundsAccessChain base_type(!spirv.array<4 x f32>) %{{.*}}[%{{.*}}] : !spirv.ptr<!spirv.array<4 x f32>, Workgroup>, i32 -> !spirv.untyped_ptr<Workgroup>
  %1 = spirv.KHR.UntypedInBoundsAccessChain base_type(!spirv.array<4 x f32>) %arg1[%arg2] : !spirv.ptr<!spirv.array<4 x f32>, Workgroup>, i32 -> !spirv.untyped_ptr<Workgroup>
  // CHECK: spirv.KHR.UntypedAccessChain base_type(f32) %{{.*}}[] : !spirv.untyped_ptr<StorageBuffer> -> !spirv.untyped_ptr<StorageBuffer>
  %2 = spirv.KHR.UntypedAccessChain base_type(f32) %arg0[] : !spirv.untyped_ptr<StorageBuffer> -> !spirv.untyped_ptr<StorageBuffer>
  // CHECK: spirv.KHR.UntypedPtrAccessChain base_type(!spirv.struct<(f32, i32)>) %{{.*}}[%{{.*}} %{{.*}}] : !spirv.untyped_ptr<StorageBuffer>, i64, i32 -> !spirv.untyped_ptr<StorageBuffer>
  %3 = spirv.KHR.UntypedPtrAccessChain base_type(!spirv.struct<(f32, i32)>) %arg0[%arg3 %c1] : !spirv.untyped_ptr<StorageBuffer>, i64, i32 -> !spirv.untyped_ptr<StorageBuffer>
  // CHECK: spirv.KHR.UntypedInBoundsPtrAccessChain base_type(f32) %{{.*}}[%{{.*}}] : !spirv.untyped_ptr<StorageBuffer>, i64 -> !spirv.untyped_ptr<StorageBuffer>
  %4 = spirv.KHR.UntypedInBoundsPtrAccessChain base_type(f32) %arg0[%arg3] : !spirv.untyped_ptr<StorageBuffer>, i64 -> !spirv.untyped_ptr<StorageBuffer>
  return
}

// -----

func.func @untyped_access_chain_pointer_base_type(%arg0: !spirv.untyped_ptr<StorageBuffer>) -> () {
  // expected-error @+1 {{base type must not be a pointer type}}
  %0 = spirv.KHR.UntypedAccessChain base_type(!spirv.untyped_ptr<StorageBuffer>) %arg0[] : !spirv.untyped_ptr<StorageBuffer> -> !spirv.untyped_ptr<StorageBuffer>
  return
}

// -----

func.func @untyped_access_chain_storage_class_mismatch(%arg0: !spirv.ptr<f32, Workgroup>) -> () {
  // expected-error @+1 {{result storage class 'StorageBuffer' must match base storage class 'Workgroup'}}
  %0 = spirv.KHR.UntypedAccessChain base_type(f32) %arg0[] : !spirv.ptr<f32, Workgroup> -> !spirv.untyped_ptr<StorageBuffer>
  return
}

// -----

func.func @untyped_access_chain_non_composite(%arg0: !spirv.untyped_ptr<StorageBuffer>, %arg1: i32) -> () {
  // expected-error @+1 {{'spirv.KHR.UntypedAccessChain' op cannot extract from non-composite type 'f32' with index 0}}
  %0 = spirv.KHR.UntypedAccessChain base_type(f32) %arg0[%arg1] : !spirv.untyped_ptr<StorageBuffer>, i32 -> !spirv.untyped_ptr<StorageBuffer>
  return
}

// -----

func.func @untyped_ptr_access_chain_struct_out_of_bounds(%arg0: !spirv.untyped_ptr<StorageBuffer>, %arg1: i64) -> () {
  %c2 = spirv.Constant 2 : i32
  // expected-error @+1 {{'spirv.KHR.UntypedPtrAccessChain' op index 2 out of bounds for '!spirv.struct<(f32, i32)>'}}
  %0 = spirv.KHR.UntypedPtrAccessChain base_type(!spirv.struct<(f32, i32)>) %arg0[%arg1 %c2] : !spirv.untyped_ptr<StorageBuffer>, i64, i32 -> !spirv.untyped_ptr<StorageBuffer>
  return
}

// -----

func.func @untyped_inbounds_access_chain_pointer_base_type(%arg0: !spirv.untyped_ptr<StorageBuffer>) -> () {
  // expected-error @+1 {{base type must not be a pointer type}}
  %0 = spirv.KHR.UntypedInBoundsAccessChain base_type(!spirv.ptr<f32, StorageBuffer>) %arg0[] : !spirv.untyped_ptr<StorageBuffer> -> !spirv.untyped_ptr<StorageBuffer>
  return
}

// -----

func.func @untyped_ptr_access_chain_void_base_type(%arg0: !spirv.untyped_ptr<CrossWorkgroup>, %arg1: i64) -> () {
  // expected-error @+1 {{base type cannot be void}}
  %0 = spirv.KHR.UntypedPtrAccessChain base_type(none) %arg0[%arg1] : !spirv.untyped_ptr<CrossWorkgroup>, i64 -> !spirv.untyped_ptr<CrossWorkgroup>
  return
}

// -----

func.func @untyped_access_chain_fp4_storage(%arg0: !spirv.untyped_ptr<StorageBuffer>, %arg1: i32) -> () {
  // expected-error @+1 {{FP4 and FP6 types require Function or Private storage}}
  %0 = spirv.KHR.UntypedAccessChain base_type(!spirv.array<4 x f4E2M1FN>) %arg0[%arg1] : !spirv.untyped_ptr<StorageBuffer>, i32 -> !spirv.untyped_ptr<StorageBuffer>
  return
}

// -----

//===----------------------------------------------------------------------===//
// spirv.PtrEqual
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func @ptr_equal
func.func @ptr_equal(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<f32, CrossWorkgroup>) -> i1 {
  // CHECK: spirv.PtrEqual %{{.*}}, %{{.*}} : !spirv.ptr<f32, CrossWorkgroup>
  %0 = spirv.PtrEqual %arg0, %arg1 : !spirv.ptr<f32, CrossWorkgroup>
  return %0 : i1
}

// -----

func.func @ptr_equal_type_mismatch(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<f32, Workgroup>) -> i1 {
  // expected-error @+1 {{failed to verify that all of {operand1, operand2} have same type}}
  %0 = "spirv.PtrEqual"(%arg0, %arg1) : (!spirv.ptr<f32, CrossWorkgroup>, !spirv.ptr<f32, Workgroup>) -> i1
  return %0 : i1
}

// -----

func.func @ptr_equal_non_ptr(%arg0: i32, %arg1: i32) -> i1 {
  // expected-error @+1 {{operand #0 must be any SPIR-V pointer type}}
  %0 = "spirv.PtrEqual"(%arg0, %arg1) : (i32, i32) -> i1
  return %0 : i1
}

// -----

func.func @ptr_equal_non_bool(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<f32, CrossWorkgroup>) -> i32 {
  // expected-error @+1 {{result #0 must be bool}}
  %0 = "spirv.PtrEqual"(%arg0, %arg1) : (!spirv.ptr<f32, CrossWorkgroup>, !spirv.ptr<f32, CrossWorkgroup>) -> i32
  return %0 : i32
}

// -----

//===----------------------------------------------------------------------===//
// spirv.PtrNotEqual
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func @ptr_not_equal
func.func @ptr_not_equal(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<f32, CrossWorkgroup>) -> i1 {
  // CHECK: spirv.PtrNotEqual %{{.*}}, %{{.*}} : !spirv.ptr<f32, CrossWorkgroup>
  %0 = spirv.PtrNotEqual %arg0, %arg1 : !spirv.ptr<f32, CrossWorkgroup>
  return %0 : i1
}

// -----

func.func @ptr_not_equal_type_mismatch(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<i32, CrossWorkgroup>) -> i1 {
  // expected-error @+1 {{failed to verify that all of {operand1, operand2} have same type}}
  %0 = "spirv.PtrNotEqual"(%arg0, %arg1) : (!spirv.ptr<f32, CrossWorkgroup>, !spirv.ptr<i32, CrossWorkgroup>) -> i1
  return %0 : i1
}

// -----

//===----------------------------------------------------------------------===//
// spirv.PtrDiff
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func @ptr_diff
func.func @ptr_diff(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<f32, CrossWorkgroup>) -> i32 {
  // CHECK: spirv.PtrDiff %{{.*}}, %{{.*}} : !spirv.ptr<f32, CrossWorkgroup> -> i32
  %0 = spirv.PtrDiff %arg0, %arg1 : !spirv.ptr<f32, CrossWorkgroup> -> i32
  return %0 : i32
}

// -----

func.func @ptr_diff_type_mismatch(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<i32, CrossWorkgroup>) -> i64 {
  // expected-error @+1 {{failed to verify that all of {operand1, operand2} have same type}}
  %0 = "spirv.PtrDiff"(%arg0, %arg1) : (!spirv.ptr<f32, CrossWorkgroup>, !spirv.ptr<i32, CrossWorkgroup>) -> i64
  return %0 : i64
}

// -----

func.func @ptr_diff_non_ptr(%arg0: i64, %arg1: i64) -> i64 {
  // expected-error @+1 {{operand #0 must be any SPIR-V pointer type}}
  %0 = "spirv.PtrDiff"(%arg0, %arg1) : (i64, i64) -> i64
  return %0 : i64
}

// -----

func.func @ptr_diff_non_integer(%arg0: !spirv.ptr<f32, CrossWorkgroup>, %arg1: !spirv.ptr<f32, CrossWorkgroup>) -> f32 {
  // expected-error @+1 {{result #0 must be 8/16/32/64-bit integer}}
  %0 = "spirv.PtrDiff"(%arg0, %arg1) : (!spirv.ptr<f32, CrossWorkgroup>, !spirv.ptr<f32, CrossWorkgroup>) -> f32
  return %0 : f32
}

// -----

//===----------------------------------------------------------------------===//
// spirv.ArrayLength
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func @array_length
func.func @array_length(%arg0: !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer>) -> i32 {
  // CHECK: spirv.ArrayLength %{{.*}}, 1 : !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer> -> i32
  %0 = spirv.ArrayLength %arg0, 1 : !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer> -> i32
  // CHECK: spirv.ArrayLength %{{.*}}, 1 : !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer> -> i64
  %1 = spirv.ArrayLength %arg0, 1 : !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer> -> i64
  return %0 : i32
}

// -----

func.func @array_length_non_struct(%arg0: !spirv.ptr<f32, StorageBuffer>) {
  // expected-error @+1 {{operand #0 must be pointer to struct type}}
  %0 = spirv.ArrayLength %arg0, 0 : !spirv.ptr<f32, StorageBuffer> -> i32
  return
}

// -----

func.func @array_length_no_rtarray(%arg0: !spirv.ptr<!spirv.struct<(f32, i32)>, StorageBuffer>) {
  // expected-error @+1 {{expected struct whose last member is a runtime array}}
  %0 = spirv.ArrayLength %arg0, 1 : !spirv.ptr<!spirv.struct<(f32, i32)>, StorageBuffer> -> i32
  return
}

// -----

func.func @array_length_wrong_member(%arg0: !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer>) {
  // expected-error @+1 {{array member index must be the last struct member (1), got 0}}
  %0 = spirv.ArrayLength %arg0, 0 : !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer> -> i32
  return
}

// -----

func.func @array_length_invalid_result(%arg0: !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer>) {
  // expected-error @+1 {{result #0 must be 32/64-bit signless/unsigned integer}}
  %0 = spirv.ArrayLength %arg0, 1 : !spirv.ptr<!spirv.struct<(f32, !spirv.rtarray<f32>)>, StorageBuffer> -> si32
  return
}
