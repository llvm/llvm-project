// RUN: fir-opt --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu lower-memref=true" --split-input-file %s | FileCheck %s
// RUN: not fir-opt --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" --split-input-file %s 2>&1 | FileCheck %s --check-prefix=DISABLED

// Test that memref dialect operations, as produced by fir-to-memref and
// lower-affine, are lowered together with the fir.convert ops that bridge
// !fir.ref and memref values when lower-memref is enabled.

// DISABLED: failed to legalize operation 'memref.load'

// CHECK-LABEL: llvm.func @load_scalar(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr) -> i32 {
// CHECK:         %[[ALIGNED:.*]] = llvm.extractvalue %{{.*}}[1] : !llvm.struct<(ptr, ptr, i64)>
// CHECK:         %[[VAL:.*]] = llvm.load %[[ALIGNED]] : !llvm.ptr -> i32
// CHECK:         llvm.return %[[VAL]] : i32
// CHECK-NOT:     memref.
func.func @load_scalar(%arg0: !fir.ref<i32>) -> i32 {
  %0 = fir.convert %arg0 : (!fir.ref<i32>) -> memref<i32>
  %1 = memref.load %0[] : memref<i32>
  return %1 : i32
}

// -----

// CHECK-LABEL: llvm.func @store_scalar(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr, %[[VAL:.*]]: f32) {
// CHECK:         %[[ALIGNED:.*]] = llvm.extractvalue %{{.*}}[1] : !llvm.struct<(ptr, ptr, i64)>
// CHECK:         llvm.store %[[VAL]], %[[ALIGNED]] : f32, !llvm.ptr
// CHECK-NOT:     memref.
func.func @store_scalar(%arg0: !fir.ref<f32>, %arg1: f32) {
  %0 = fir.convert %arg0 : (!fir.ref<f32>) -> memref<f32>
  memref.store %arg1, %0[] : memref<f32>
  return
}

// -----

// CHECK-LABEL: llvm.func @load_store_static_2d(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr, %[[I:.*]]: i64, %[[J:.*]]: i64) {
// CHECK:         %[[MUL0:.*]] = llvm.mul %[[I]], %{{.*}}
// CHECK:         %[[ADD0:.*]] = llvm.add %[[MUL0]], %[[J]]
// CHECK:         %[[SRC:.*]] = llvm.getelementptr {{.*}}[%[[ADD0]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK:         %[[VAL:.*]] = llvm.load %[[SRC]] : !llvm.ptr -> f32
// CHECK:         %[[MUL1:.*]] = llvm.mul %[[J]], %{{.*}}
// CHECK:         %[[ADD1:.*]] = llvm.add %[[MUL1]], %[[I]]
// CHECK:         %[[DST:.*]] = llvm.getelementptr {{.*}}[%[[ADD1]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK:         llvm.store %[[VAL]], %[[DST]] : f32, !llvm.ptr
// CHECK-NOT:     memref.
func.func @load_store_static_2d(%arg0: !fir.ref<!fir.array<4x8xf32>>, %i: index, %j: index) {
  %0 = fir.convert %arg0 : (!fir.ref<!fir.array<4x8xf32>>) -> memref<4x8xf32>
  %1 = memref.load %0[%i, %j] : memref<4x8xf32>
  memref.store %1, %0[%j, %i] : memref<4x8xf32>
  return
}

// -----

// Logical element types are stored as integers of the logical's kind size.

// CHECK-LABEL: llvm.func @load_logical4(
// CHECK:         %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i32
// CHECK:         %[[VAL:.*]] = llvm.load %[[GEP]] : !llvm.ptr -> i32
// CHECK:         llvm.return %[[VAL]] : i32
// CHECK-NOT:     memref.
func.func @load_logical4(%arg0: memref<10x!fir.logical<4>>, %idx: index) -> !fir.logical<4> {
  %val = memref.load %arg0[%idx] : memref<10x!fir.logical<4>>
  return %val : !fir.logical<4>
}

// -----

// CHECK-LABEL: llvm.func @store_logical1(
// CHECK:         %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK:         llvm.store %{{.*}}, %[[GEP]] : i8, !llvm.ptr
// CHECK:         llvm.return
// CHECK-NOT:     memref.
func.func @store_logical1(%arg0: memref<?x!fir.logical<1>>, %idx: index, %val: !fir.logical<1>) {
  memref.store %val, %arg0[%idx] : memref<?x!fir.logical<1>>
  return
}

// -----

// CHECK-LABEL: llvm.func @alloca_logical8(
// CHECK:         llvm.alloca %{{.*}} x i64
// CHECK:         llvm.store %{{.*}}, %{{.*}} : i64, !llvm.ptr
// CHECK:         %[[V:.*]] = llvm.load %{{.*}} : !llvm.ptr -> i64
// CHECK:         llvm.return %[[V]] : i64
// CHECK-NOT:     memref.
func.func @alloca_logical8(%val: !fir.logical<8>) -> !fir.logical<8> {
  %a = memref.alloca() : memref<!fir.logical<8>>
  memref.store %val, %a[] : memref<!fir.logical<8>>
  %v = memref.load %a[] : memref<!fir.logical<8>>
  return %v : !fir.logical<8>
}

// -----

// CHECK-LABEL: llvm.func @convert_ref_to_memref_logical4(
// CHECK:         %[[GEP:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i32
// CHECK:         %[[V:.*]] = llvm.load %[[GEP]] : !llvm.ptr -> i32
// CHECK:         llvm.return %[[V]] : i32
// CHECK-NOT:     memref.
func.func @convert_ref_to_memref_logical4(%arg0: !fir.ref<!fir.array<4x!fir.logical<4>>>, %idx: index) -> !fir.logical<4> {
  %m = fir.convert %arg0 : (!fir.ref<!fir.array<4x!fir.logical<4>>>) -> memref<4x!fir.logical<4>>
  %v = memref.load %m[%idx] : memref<4x!fir.logical<4>>
  return %v : !fir.logical<4>
}

// -----

// CHECK-LABEL: llvm.func @convert_memref_to_ref_logical4(
// CHECK:         %[[PTR:.*]] = llvm.extractvalue %{{.*}}[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
// CHECK:         %[[OFF:.*]] = llvm.extractvalue %{{.*}}[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
// CHECK:         %[[GEP:.*]] = llvm.getelementptr %[[PTR]][%[[OFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, i32
// CHECK:         llvm.return %[[GEP]] : !llvm.ptr
// CHECK-NOT:     memref.
func.func @convert_memref_to_ref_logical4(%arg0: memref<4x!fir.logical<4>>) -> !fir.ref<!fir.array<4x!fir.logical<4>>> {
  %r = fir.convert %arg0 : (memref<4x!fir.logical<4>>) -> !fir.ref<!fir.array<4x!fir.logical<4>>>
  return %r : !fir.ref<!fir.array<4x!fir.logical<4>>>
}

// -----

// CHECK-LABEL: llvm.func @load_store_2d_logical2(
// CHECK:         %[[GEP0:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i16
// CHECK:         %[[V:.*]] = llvm.load %[[GEP0]] : !llvm.ptr -> i16
// CHECK:         %[[GEP1:.*]] = llvm.getelementptr inbounds|nuw %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i16
// CHECK:         llvm.store %[[V]], %[[GEP1]] : i16, !llvm.ptr
// CHECK:         llvm.return
// CHECK-NOT:     memref.
func.func @load_store_2d_logical2(%src: memref<4x8x!fir.logical<2>>, %dst: memref<4x8x!fir.logical<2>>, %i: index, %j: index) {
  %v = memref.load %src[%i, %j] : memref<4x8x!fir.logical<2>>
  memref.store %v, %dst[%i, %j] : memref<4x8x!fir.logical<2>>
  return
}

// -----

// Logical operations on loaded logical values are normalized to i1 and the
// result is stored back as the integer storage type.

// CHECK-LABEL: llvm.func @logical_and_memref(
// CHECK:         %[[LHS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> i32
// CHECK:         %[[RHS:.*]] = llvm.load %{{.*}} : !llvm.ptr -> i32
// CHECK:         %[[L1:.*]] = llvm.icmp "ne" %[[LHS]], %{{.*}} : i32
// CHECK:         %[[R1:.*]] = llvm.icmp "ne" %[[RHS]], %{{.*}} : i32
// CHECK:         %[[AND1:.*]] = llvm.and %[[L1]], %[[R1]] : i1
// CHECK:         %[[RES:.*]] = llvm.zext %[[AND1]] : i1 to i32
// CHECK:         llvm.store %[[RES]], %{{.*}} : i32, !llvm.ptr
// CHECK:         llvm.return
// CHECK-NOT:     memref.
func.func @logical_and_memref(%a: memref<10x!fir.logical<4>>, %b: memref<10x!fir.logical<4>>, %c: memref<10x!fir.logical<4>>, %idx: index) {
  %lhs = memref.load %a[%idx] : memref<10x!fir.logical<4>>
  %rhs = memref.load %b[%idx] : memref<10x!fir.logical<4>>
  %and = fir.logical_and %lhs, %rhs : !fir.logical<4>
  memref.store %and, %c[%idx] : memref<10x!fir.logical<4>>
  return
}
