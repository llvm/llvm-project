// RUN: mlir-opt --test-convert-to-spirv="run-signature-conversion=false run-vector-unrolling=false" --cse %s | FileCheck %s

module attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.4, [Shader, Int8], [SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>>
} {

// CHECK-LABEL: @load_store_float_rank_zero
//  CHECK-SAME: %[[ARG0:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<1 x f32, stride=4> [0])>, StorageBuffer>, %[[ARG1:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<1 x f32, stride=4> [0])>, StorageBuffer>
//       CHECK: %[[CST0:.*]] = spirv.Constant 0 : i32
//       CHECK: %[[AC0:.*]] = spirv.InBoundsAccessChain %[[ARG0]][%[[CST0]], %[[CST0]]] : !spirv.ptr<!spirv.struct<(!spirv.array<1 x f32, stride=4> [0])>, StorageBuffer>, i32, i32
//       CHECK: %[[LOAD:.*]] = spirv.Load "StorageBuffer" %[[AC0]] : f32
//       CHECK: %[[AC1:.*]] = spirv.InBoundsAccessChain %[[ARG1]][%[[CST0]], %[[CST0]]] : !spirv.ptr<!spirv.struct<(!spirv.array<1 x f32, stride=4> [0])>, StorageBuffer>, i32, i32
//       CHECK: spirv.Store "StorageBuffer" %[[AC1]], %[[LOAD]] : f32
//       CHECK: spirv.Return
func.func @load_store_float_rank_zero(%arg0: memref<f32>, %arg1: memref<f32>) {
  %0 = memref.load %arg0[] : memref<f32>
  memref.store %0, %arg1[] : memref<f32>
  return
}

// CHECK-LABEL: @load_store_int_rank_one
//  CHECK-SAME: %[[ARG0:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, StorageBuffer>, %[[ARG1:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, StorageBuffer>, %[[ARG2:.*]]: i32
//       CHECK: %[[CST0:.*]] = spirv.Constant 0 : i32
//       CHECK: %[[AC0:.*]] = spirv.InBoundsAccessChain %[[ARG0]][%[[CST0]], %[[ARG2]]] : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, StorageBuffer>, i32, i32
//       CHECK: %[[LOAD:.*]] = spirv.Load "StorageBuffer" %[[AC0]] : i32
//       CHECK: %[[AC1:.*]] = spirv.InBoundsAccessChain %[[ARG1]][%[[CST0]], %[[ARG2]]] : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, StorageBuffer>, i32, i32
//       CHECK: spirv.Store "StorageBuffer" %[[AC1]], %[[LOAD]] : i32
//       CHECK: spirv.Return
func.func @load_store_int_rank_one(%arg0: memref<4xi32>, %arg1: memref<4xi32>, %arg2 : index) {
  %0 = memref.load %arg0[%arg2] : memref<4xi32>
  memref.store %0, %arg1[%arg2] : memref<4xi32>
  return
}

// CHECK-LABEL: @load_store_larger_memref
//  CHECK-SAME: %[[ARG0:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<8 x i32, stride=4> [0])>, StorageBuffer>, %[[ARG1:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<8 x i32, stride=4> [0])>, StorageBuffer>, %[[ARG2:.*]]: i32
//       CHECK: %[[CST0:.*]] = spirv.Constant 0 : i32
//       CHECK: %[[AC0:.*]] = spirv.InBoundsAccessChain %[[ARG0]][%[[CST0]], %[[ARG2]]] : !spirv.ptr<!spirv.struct<(!spirv.array<8 x i32, stride=4> [0])>, StorageBuffer>, i32, i32
//       CHECK: %[[LOAD:.*]] = spirv.Load "StorageBuffer" %[[AC0]] : i32
//       CHECK: %[[AC1:.*]] = spirv.InBoundsAccessChain %[[ARG1]][%[[CST0]], %[[ARG2]]] : !spirv.ptr<!spirv.struct<(!spirv.array<8 x i32, stride=4> [0])>, StorageBuffer>, i32, i32
//       CHECK: spirv.Store "StorageBuffer" %[[AC1]], %[[LOAD]] : i32
//       CHECK: spirv.Return
func.func @load_store_larger_memref(%arg0: memref<8xi32>, %arg1: memref<8xi32>, %arg2 : index) {
  %0 = memref.load %arg0[%arg2] : memref<8xi32>
  memref.store %0, %arg1[%arg2] : memref<8xi32>
  return
}


// CHECK-LABEL: @load_store_vector
//  CHECK-SAME: %[[ARG0:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<1 x vector<4xi32>, stride=16> [0])>, StorageBuffer>, %[[ARG1:.*]]: !spirv.ptr<!spirv.struct<(!spirv.array<1 x vector<4xi32>, stride=16> [0])>, StorageBuffer>
//       CHECK: %[[CST0:.*]] = spirv.Constant 0 : i32
//       CHECK: %[[AC0:.*]] = spirv.InBoundsAccessChain %[[ARG0]][%[[CST0]], %[[CST0]]] : !spirv.ptr<!spirv.struct<(!spirv.array<1 x vector<4xi32>, stride=16> [0])>, StorageBuffer>, i32, i32
//       CHECK: %[[LOAD:.*]] = spirv.Load "StorageBuffer" %[[AC0]] : vector<4xi32>
//       CHECK: %[[AC1:.*]] = spirv.InBoundsAccessChain %[[ARG1]][%[[CST0]], %[[CST0]]] : !spirv.ptr<!spirv.struct<(!spirv.array<1 x vector<4xi32>, stride=16> [0])>, StorageBuffer>, i32, i32
//       CHECK: spirv.Store "StorageBuffer" %[[AC1]], %[[LOAD]] : vector<4xi32>
//       CHECK: spirv.Return
func.func @load_store_vector(%arg0: memref<vector<4xi32>>, %arg1: memref<vector<4xi32>>) {
  %0 = memref.load %arg0[] : memref<vector<4xi32>>
  memref.store %0, %arg1[] : memref<vector<4xi32>>
  return
}

// These memrefs have unit stride and zero offset, so index linearization
// folds back to the supplied index. Check that this does not add no-wrap
// flags to the earlier operation that computed the index, and that any
// existing flags are preserved.

// A valid index may be computed using unsigned wraparound. Folding index
// linearization must not add no-wrap flags to an existing addition.
// CHECK-LABEL: @signed_table_index(
//       CHECK: %[[OFFSET:.*]] = spirv.Constant 128 : i32
//       CHECK: %[[SIGNED:.*]] = spirv.SConvert {{.*}} : i8 to i32
//       CHECK: %[[INDEX:.*]] = spirv.IAdd %[[SIGNED]], %[[OFFSET]] : i32
//       CHECK: spirv.InBoundsAccessChain {{.*}}[%{{.*}}, %[[INDEX]]]
func.func @signed_table_index(%table: memref<256xf32>, %value: i8) {
  %c128 = arith.constant 128 : index
  %signed = arith.index_cast %value : i8 to index
  %index = arith.addi %signed, %c128 : index
  %result = memref.load %table[%index] : memref<256xf32>
  memref.store %result, %table[%index] : memref<256xf32>
  return
}

// Folding index linearization must not add no-wrap flags to an existing
// multiplication, which may rely on unsigned wraparound.
// CHECK-LABEL: @negated_index(
//       CHECK: %[[NEGATIVE_ONE:.*]] = spirv.Constant -1 : i32
//       CHECK: %[[INDEX:.*]] = spirv.IMul %{{.*}}, %[[NEGATIVE_ONE]] : i32
//       CHECK: spirv.InBoundsAccessChain {{.*}}[%{{.*}}, %[[INDEX]]]
func.func @negated_index(%table: memref<256xf32>, %value: index) {
  %minus_one = arith.constant -1 : index
  %index = arith.muli %value, %minus_one : index
  %result = memref.load %table[%index] : memref<256xf32>
  memref.store %result, %table[%index] : memref<256xf32>
  return
}

// Preserve an existing signed no-wrap flag without adding unsigned no-wrap.
// CHECK-LABEL: @signed_table_index_nsw(
//       CHECK: %[[OFFSET:.*]] = spirv.Constant 128 : i32
//       CHECK: %[[SIGNED:.*]] = spirv.SConvert {{.*}} : i8 to i32
//       CHECK: %[[INDEX:.*]] = spirv.IAdd %[[SIGNED]], %[[OFFSET]] {no_signed_wrap} : i32
//       CHECK: spirv.InBoundsAccessChain {{.*}}[%{{.*}}, %[[INDEX]]]
func.func @signed_table_index_nsw(%table: memref<256xf32>, %value: i8) {
  %c128 = arith.constant 128 : index
  %signed = arith.index_cast %value : i8 to index
  %index = arith.addi %signed, %c128 overflow<nsw> : index
  %result = memref.load %table[%index] : memref<256xf32>
  memref.store %result, %table[%index] : memref<256xf32>
  return
}

// Preserve an existing unsigned no-wrap flag without adding signed no-wrap.
// CHECK-LABEL: @unsigned_table_index_nuw(
//       CHECK: %[[OFFSET:.*]] = spirv.Constant 128 : i32
//       CHECK: %[[UNSIGNED:.*]] = spirv.UConvert {{.*}} : i8 to i32
//       CHECK: %[[INDEX:.*]] = spirv.IAdd %[[UNSIGNED]], %[[OFFSET]] {no_unsigned_wrap} : i32
//       CHECK: spirv.InBoundsAccessChain {{.*}}[%{{.*}}, %[[INDEX]]]
func.func @unsigned_table_index_nuw(%table: memref<512xf32>, %value: i8) {
  %c128 = arith.constant 128 : index
  %unsigned = arith.index_castui %value : i8 to index
  %index = arith.addi %unsigned, %c128 overflow<nuw> : index
  %result = memref.load %table[%index] : memref<512xf32>
  memref.store %result, %table[%index] : memref<512xf32>
  return
}

// The innermost stride is unit, so its multiplication folds to the supplied
// index. Preserve the unflagged user multiplication while keeping no-wrap
// flags on the remaining rank-2 linearization operations.
// CHECK-LABEL: @negated_inner_index_rank_two(
//       CHECK: %[[NEGATIVE_ONE:.*]] = spirv.Constant -1 : i32
//       CHECK: %[[INNER:.*]] = spirv.IMul %{{.*}}, %[[NEGATIVE_ONE]] : i32
//       CHECK: %[[STRIDE:.*]] = spirv.Constant 8 : i32
//       CHECK: %[[OUTER:.*]] = spirv.IMul %{{.*}}, %[[STRIDE]] {no_signed_wrap, no_unsigned_wrap} : i32
//       CHECK: %[[INDEX:.*]] = spirv.IAdd %[[INNER]], %[[OUTER]] {no_signed_wrap, no_unsigned_wrap} : i32
//       CHECK: spirv.InBoundsAccessChain {{.*}}[%{{.*}}, %[[INDEX]]]
func.func @negated_inner_index_rank_two(%table: memref<4x8xf32>, %i: index, %v: index) {
  %minus_one = arith.constant -1 : index
  %j = arith.muli %v, %minus_one : index
  %result = memref.load %table[%i, %j] : memref<4x8xf32>
  memref.store %result, %table[%i, %j] : memref<4x8xf32>
  return
}

} // end module
