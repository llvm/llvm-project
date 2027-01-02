// RUN: mlir-opt %s -convert-vector-to-llvm -split-input-file | FileCheck %s --check-prefixes=ALL,DEFAULT
// RUN: mlir-opt %s -convert-vector-to-llvm='enable-gep-inbounds-nuw=1' -split-input-file | FileCheck %s --check-prefixes=ALL,INBOUNDS

//===----------------------------------------------------------------------===//
// vector.load
//===----------------------------------------------------------------------===//

func.func @load(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<8xf32> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xf32>, vector<8xf32>
  return %0 : vector<8xf32>
}

// ALL-LABEL: func @load
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.load %[[GEP]] <alignment = 4> : !llvm.ptr -> vector<8xf32>

// -----

func.func @load_scalable(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<[8]xf32> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xf32>, vector<[8]xf32>
  return %0 : vector<[8]xf32>
}

// ALL-LABEL: func @load_scalable
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.load %[[GEP]] <alignment = 4> : !llvm.ptr -> vector<[8]xf32>

// -----

func.func @load_nontemporal(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<8xf32> {
  %0 = vector.load %memref[%i, %j] nontemporal = true : memref<200x100xf32>, vector<8xf32>
  return %0 : vector<8xf32>
}

// ALL-LABEL: func @load_nontemporal
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.load %[[GEP]] <alignment = 4, nontemporal> : !llvm.ptr -> vector<8xf32>

// -----

func.func @load_nontemporal_scalable(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<[8]xf32> {
  %0 = vector.load %memref[%i, %j] nontemporal = true : memref<200x100xf32>, vector<[8]xf32>
  return %0 : vector<[8]xf32>
}

// ALL-LABEL: func @load_nontemporal_scalable
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.load %[[GEP]] <alignment = 4, nontemporal> : !llvm.ptr -> vector<[8]xf32>

// -----

func.func @load_index(%memref : memref<200x100xindex>, %i : index, %j : index) -> vector<8xindex> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xindex>, vector<8xindex>
  return %0 : vector<8xindex>
}
// ALL-LABEL: func @load_index
// ALL: %[[T0:.*]] = llvm.load %{{.*}} <alignment = 8> : !llvm.ptr -> vector<8xi64>
// ALL: %[[T1:.*]] = builtin.unrealized_conversion_cast %[[T0]] : vector<8xi64> to vector<8xindex>
// ALL: return %[[T1]] : vector<8xindex>

// -----

func.func @load_index_scalable(%memref : memref<200x100xindex>, %i : index, %j : index) -> vector<[8]xindex> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xindex>, vector<[8]xindex>
  return %0 : vector<[8]xindex>
}
// ALL-LABEL: func @load_index_scalable
// ALL: %[[T0:.*]] = llvm.load %{{.*}} <alignment = 8> : !llvm.ptr -> vector<[8]xi64>
// ALL: %[[T1:.*]] = builtin.unrealized_conversion_cast %[[T0]] : vector<[8]xi64> to vector<[8]xindex>
// ALL: return %[[T1]] : vector<[8]xindex>

// -----

func.func @load_0d(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<f32> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xf32>, vector<f32>
  return %0 : vector<f32>
}

// ALL-LABEL: func @load_0d
// ALL: %[[J:.*]] = builtin.unrealized_conversion_cast %{{.*}} : index to i64
// ALL: %[[I:.*]] = builtin.unrealized_conversion_cast %{{.*}} : index to i64
// ALL: %[[CAST_MEMREF:.*]] = builtin.unrealized_conversion_cast %{{.*}} : memref<200x100xf32> to !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
// ALL: %[[REF:.*]] = llvm.extractvalue %[[CAST_MEMREF]][1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %[[I]], %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %[[J]]
// DEFAULT: %[[ADDR:.*]] = llvm.getelementptr %[[REF]][%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[ADDR:.*]] = llvm.getelementptr inbounds|nuw %[[REF]][%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: %[[LOAD:.*]] = llvm.load %[[ADDR]] <alignment = 4> : !llvm.ptr -> vector<1xf32>
// ALL: %[[RES:.*]] = builtin.unrealized_conversion_cast %[[LOAD]] : vector<1xf32> to vector<f32>
// ALL: return %[[RES]] : vector<f32>

// -----

func.func @load_1elem_non_unit_stride(%memref : memref<200x100xf32, strided<[300, 3]>>, %i : index, %j : index) -> vector<1xf32> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xf32, strided<[300, 3]>>, vector<1xf32>
  return %0 : vector<1xf32>
}

// ALL-LABEL: func @load_1elem_non_unit_stride
// ALL: %[[C3:.*]] = llvm.mlir.constant(3 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C3]]
// ALL: %[[ADD:.*]] = llvm.add %{{.*}}, %[[MUL]]
// DEFAULT: %[[ADDR:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[ADDR:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.load %[[ADDR]] <alignment = 4> : !llvm.ptr -> vector<1xf32>

// -----

func.func @masked_load_1elem_non_unit_stride(%memref : memref<200x100xf32, strided<[300, 3]>>, %i : index, %j : index, %mask : vector<1xi1>, %pass_thru : vector<1xf32>) -> vector<1xf32> {
  %0 = vector.maskedload %memref[%i, %j], %mask, %pass_thru : memref<200x100xf32, strided<[300, 3]>>, vector<1xi1>, vector<1xf32> into vector<1xf32>
  return %0 : vector<1xf32>
}

// ALL-LABEL: func @masked_load_1elem_non_unit_stride
// ALL: %[[C3:.*]] = llvm.mlir.constant(3 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C3]]
// ALL: %[[ADD:.*]] = llvm.add %{{.*}}, %[[MUL]]
// ALL: %[[ADDR:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.intr.masked.load(%[[ADDR]], %{{.*}}, %{{.*}}), alignment(4) : (!llvm.ptr, vector<1xi1>, vector<1xf32>) -> vector<1xf32>

// -----

func.func @load_with_alignment(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<8xf32> {
  %0 = vector.load %memref[%i, %j] alignment = 8 : memref<200x100xf32>, vector<8xf32>
  return %0 : vector<8xf32>
}

// ALL-LABEL: func @load_with_alignment
// ALL: llvm.load {{.*}} <alignment = 8> : !llvm.ptr -> vector<8xf32>

// -----

//===----------------------------------------------------------------------===//
// vector.store
//===----------------------------------------------------------------------===//

func.func @store(%memref : memref<200x100xf32>, %i : index, %j : index) {
  %val = arith.constant dense<11.0> : vector<4xf32>
  vector.store %val, %memref[%i, %j] : memref<200x100xf32>, vector<4xf32>
  return
}

// ALL-LABEL: func @store
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.store %{{.*}}, %[[GEP]] <alignment = 4> :  vector<4xf32>, !llvm.ptr

// -----

func.func @store_scalable(%memref : memref<200x100xf32>, %i : index, %j : index) {
  %val = arith.constant dense<11.0> : vector<[4]xf32>
  vector.store %val, %memref[%i, %j] : memref<200x100xf32>, vector<[4]xf32>
  return
}

// ALL-LABEL: func @store_scalable
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.store %{{.*}}, %[[GEP]] <alignment = 4> :  vector<[4]xf32>, !llvm.ptr

// -----

func.func @store_nontemporal(%memref : memref<200x100xf32>, %i : index, %j : index) {
  %val = arith.constant dense<11.0> : vector<4xf32>
  vector.store %val, %memref[%i, %j] nontemporal = true : memref<200x100xf32>, vector<4xf32>
  return
}

// ALL-LABEL: func @store_nontemporal
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.store %{{.*}}, %[[GEP]] <alignment = 4, nontemporal> :  vector<4xf32>, !llvm.ptr

// -----

func.func @store_nontemporal_scalable(%memref : memref<200x100xf32>, %i : index, %j : index) {
  %val = arith.constant dense<11.0> : vector<[4]xf32>
  vector.store %val, %memref[%i, %j] nontemporal = true : memref<200x100xf32>, vector<[4]xf32>
  return
}

// ALL-LABEL: func @store_nontemporal_scalable
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.store %{{.*}}, %[[GEP]] <alignment = 4, nontemporal> :  vector<[4]xf32>, !llvm.ptr

// -----

func.func @store_index(%memref : memref<200x100xindex>, %i : index, %j : index) {
  %val = arith.constant dense<11> : vector<4xindex>
  vector.store %val, %memref[%i, %j] : memref<200x100xindex>, vector<4xindex>
  return
}
// ALL-LABEL: func @store_index
// ALL: llvm.store %{{.*}}, %{{.*}} <alignment = 8> : vector<4xi64>, !llvm.ptr

// -----

func.func @store_index_scalable(%memref : memref<200x100xindex>, %i : index, %j : index) {
  %val = arith.constant dense<11> : vector<[4]xindex>
  vector.store %val, %memref[%i, %j] : memref<200x100xindex>, vector<[4]xindex>
  return
}
// ALL-LABEL: func @store_index_scalable
// ALL: llvm.store %{{.*}}, %{{.*}} <alignment = 8> : vector<[4]xi64>, !llvm.ptr

// -----

func.func @store_0d(%memref : memref<200x100xf32>, %i : index, %j : index) {
  %val = arith.constant dense<11.0> : vector<f32>
  vector.store %val, %memref[%i, %j] : memref<200x100xf32>, vector<f32>
  return
}

// ALL-LABEL: func @store_0d
// ALL: %[[J:.*]] = builtin.unrealized_conversion_cast %{{.*}} : index to i64
// ALL: %[[I:.*]] = builtin.unrealized_conversion_cast %{{.*}} : index to i64
// ALL: %[[CAST_MEMREF:.*]] = builtin.unrealized_conversion_cast %{{.*}} : memref<200x100xf32> to !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
// ALL: %[[CST:.*]] = arith.constant dense<1.100000e+01> : vector<f32>
// ALL: %[[VAL:.*]] = builtin.unrealized_conversion_cast %[[CST]] : vector<f32> to vector<1xf32>
// ALL: %[[REF:.*]] = llvm.extractvalue %[[CAST_MEMREF]][1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %[[I]], %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %[[J]]
// DEFAULT: %[[ADDR:.*]] = llvm.getelementptr %[[REF]][%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[ADDR:.*]] = llvm.getelementptr inbounds|nuw %[[REF]][%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.store %[[VAL]], %[[ADDR]] <alignment = 4> : vector<1xf32>, !llvm.ptr
// ALL: return

// -----

func.func @store_1elem_non_unit_stride(%memref : memref<200x100xf32, strided<[300, 3]>>, %i : index, %j : index, %val : vector<1xf32>) {
  vector.store %val, %memref[%i, %j] : memref<200x100xf32, strided<[300, 3]>>, vector<1xf32>
  return
}

// ALL-LABEL: func @store_1elem_non_unit_stride
// ALL: %[[C3:.*]] = llvm.mlir.constant(3 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C3]]
// ALL: %[[ADD:.*]] = llvm.add %{{.*}}, %[[MUL]]
// DEFAULT: %[[ADDR:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// INBOUNDS: %[[ADDR:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.store %{{.*}}, %[[ADDR]] <alignment = 4> : vector<1xf32>, !llvm.ptr

// -----

func.func @masked_store_1elem_non_unit_stride(%memref : memref<200x100xf32, strided<[300, 3]>>, %i : index, %j : index, %mask : vector<1xi1>, %val : vector<1xf32>) {
  vector.maskedstore %memref[%i, %j], %mask, %val : memref<200x100xf32, strided<[300, 3]>>, vector<1xi1>, vector<1xf32>
  return
}

// ALL-LABEL: func @masked_store_1elem_non_unit_stride
// ALL: %[[C3:.*]] = llvm.mlir.constant(3 : i64) : i64
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C3]]
// ALL: %[[ADD:.*]] = llvm.add %{{.*}}, %[[MUL]]
// ALL: %[[ADDR:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// ALL: llvm.intr.masked.store(%{{.*}}, %[[ADDR]], %{{.*}}), alignment(4) : vector<1xf32>, vector<1xi1> into !llvm.ptr

// -----

func.func @store_with_alignment(%memref : memref<200x100xf32>, %i : index, %j : index, %val : vector<4xf32>) {
  vector.store %val, %memref[%i, %j] alignment = 8 : memref<200x100xf32>, vector<4xf32>
  return
}

// ALL-LABEL: func @store_with_alignment
// ALL: llvm.store %{{.*}} <alignment = 8> :  vector<4xf32>, !llvm.ptr

// -----

// 32-bit data layout: index -> i32 in GEP arithmetic.

module attributes { dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32>> } {

func.func @load_32bit_index(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<8xf32> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xf32>, vector<8xf32>
  return %0 : vector<8xf32>
}

}

// ALL-LABEL: func @load_32bit_index
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i32) : i32
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i32) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i32) -> !llvm.ptr, f32
// ALL: llvm.load %[[GEP]] <alignment = 4> : !llvm.ptr -> vector<8xf32>

// -----

// With enable-gep-inbounds-nuw, the narrow i32 multiply and add carry
// nsw/nuw flags, enabling SCEV to form a clean 32-bit AddRec.

module attributes { dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32>> } {

func.func @load_32bit_index_nuw_mul(%memref : memref<200x100xf32>, %i : index, %j : index) -> vector<8xf32> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xf32>, vector<8xf32>
  return %0 : vector<8xf32>
}

}

// DEFAULT-LABEL: func @load_32bit_index_nuw_mul
// DEFAULT: llvm.mul %{{.*}}, %{{.*}} : i32
// DEFAULT: llvm.add %{{.*}}, %{{.*}} : i32
// DEFAULT: llvm.getelementptr %{{.*}} : (!llvm.ptr, i32) -> !llvm.ptr, f32

// INBOUNDS-LABEL: func @load_32bit_index_nuw_mul
// INBOUNDS: llvm.mul %{{.*}}, %{{.*}} overflow<nsw, nuw> : i32
// INBOUNDS: llvm.add %{{.*}}, %{{.*}} overflow<nsw, nuw> : i32
// INBOUNDS: llvm.getelementptr inbounds|nuw %{{.*}} : (!llvm.ptr, i32) -> !llvm.ptr, f32

// -----

// With enable-gep-inbounds-nuw, the narrow i32 multiply and add carry
// nsw/nuw flags, enabling SCEV to form a clean 32-bit AddRec.

module attributes { dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32>> } {

func.func @store_32bit_index(%memref : memref<200x100xf32>, %i : index, %j : index, %val : vector<8xf32>) {
  vector.store %val, %memref[%i, %j] : memref<200x100xf32>, vector<8xf32>
  return
}

}

// ALL-LABEL: func @store_32bit_index
// ALL: %[[C100:.*]] = llvm.mlir.constant(100 : i32) : i32
// ALL: %[[MUL:.*]] = llvm.mul %{{.*}}, %[[C100]]
// ALL: %[[ADD:.*]] = llvm.add %[[MUL]], %{{.*}}
// DEFAULT: %[[GEP:.*]] = llvm.getelementptr %{{.*}}[%[[ADD]]] : (!llvm.ptr, i32) -> !llvm.ptr, f32
// INBOUNDS: %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%[[ADD]]] : (!llvm.ptr, i32) -> !llvm.ptr, f32
// ALL: llvm.store %{{.*}}, %[[GEP]] <alignment = 4> : vector<8xf32>, !llvm.ptr

// -----

// Scalar i1 memref elements occupy one byte, whereas LLVM vector<...xi1> is
// bit-packed. Widen i1 vector data to i8 for memory accesses.

func.func @load_i1(%memref : memref<200x100xi1>, %i : index, %j : index) -> vector<8xi1> {
  %0 = vector.load %memref[%i, %j] : memref<200x100xi1>, vector<8xi1>
  return %0 : vector<8xi1>
}

// ALL-LABEL: func @load_i1
// ALL: %[[GEP:.*]] = llvm.getelementptr {{.*}} : (!llvm.ptr, i64) -> !llvm.ptr, i1
// ALL: %[[LOAD:.*]] = llvm.load %[[GEP]] <alignment = 1> : !llvm.ptr -> vector<8xi8>
// ALL: %[[TRUNC:.*]] = llvm.trunc %[[LOAD]] : vector<8xi8> to vector<8xi1>
// ALL: return %[[TRUNC]] : vector<8xi1>

// -----

func.func @store_i1(%memref : memref<200x100xi1>, %i : index, %j : index, %val : vector<4xi1>) {
  vector.store %val, %memref[%i, %j] : memref<200x100xi1>, vector<4xi1>
  return
}

// ALL-LABEL: func @store_i1
// ALL: %[[GEP:.*]] = llvm.getelementptr {{.*}} : (!llvm.ptr, i64) -> !llvm.ptr, i1
// ALL: %[[EXT:.*]] = llvm.zext %{{.*}} : vector<4xi1> to vector<4xi8>
// ALL: llvm.store %[[EXT]], %[[GEP]] <alignment = 1> : vector<4xi8>, !llvm.ptr

// -----

func.func @masked_load_i1(%memref : memref<?xi1>, %i : index, %mask : vector<8xi1>, %pass_thru : vector<8xi1>) -> vector<8xi1> {
  %0 = vector.maskedload %memref[%i], %mask, %pass_thru : memref<?xi1>, vector<8xi1>, vector<8xi1> into vector<8xi1>
  return %0 : vector<8xi1>
}

// ALL-LABEL: func @masked_load_i1
// ALL: %[[PT:.*]] = llvm.zext %{{.*}} : vector<8xi1> to vector<8xi8>
// ALL: %[[LOAD:.*]] = llvm.intr.masked.load(%{{.*}}, %{{.*}}, %[[PT]]), alignment(1) : (!llvm.ptr, vector<8xi1>, vector<8xi8>) -> vector<8xi8>
// ALL: %[[TRUNC:.*]] = llvm.trunc %[[LOAD]] : vector<8xi8> to vector<8xi1>
// ALL: return %[[TRUNC]] : vector<8xi1>

// -----

func.func @masked_store_i1(%memref : memref<?xi1>, %i : index, %mask : vector<8xi1>, %val : vector<8xi1>) {
  vector.maskedstore %memref[%i], %mask, %val : memref<?xi1>, vector<8xi1>, vector<8xi1>
  return
}

// ALL-LABEL: func @masked_store_i1
// ALL: %[[EXT:.*]] = llvm.zext %{{.*}} : vector<8xi1> to vector<8xi8>
// ALL: llvm.intr.masked.store(%[[EXT]], %{{.*}}, %{{.*}}), alignment(1) : vector<8xi8>, vector<8xi1> into !llvm.ptr

// -----

// A memref whose element type is itself a vector stores the vector value in
// its own representation, so no widening should occur.

func.func @load_vector_element_i1(%memref : memref<4xvector<2xi1>>) -> vector<2xi1> {
  %c0 = arith.constant 0 : index
  %0 = vector.load %memref[%c0] : memref<4xvector<2xi1>>, vector<2xi1>
  return %0 : vector<2xi1>
}

// ALL-LABEL: func @load_vector_element_i1
// ALL: llvm.load %{{.*}} : !llvm.ptr -> vector<2xi1>
// ALL-NOT: llvm.trunc
// ALL: return {{.*}} : vector<2xi1>
