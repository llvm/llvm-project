// RUN: mlir-opt %s --canonicalize --convert-to-llvm --canonicalize --cse --split-input-file | FileCheck %s

// Verify that canonicalizing a same-type reinterpret_cast with dynamic strides
// before lowering to LLVM IR preserves the new runtime stride operand instead
// of folding back to the source descriptor's stride.

// CHECK-LABEL: llvm.func @reinterpret_cast_dynamic_stride_load
//  CHECK-SAME: (%{{.*}}: !llvm.ptr, %[[ALIGNED:.*]]: !llvm.ptr, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %[[NEW_STRIDE:.*]]: i64, %[[ROW:.*]]: i64, %[[COL:.*]]: i64)
//  CHECK-NEXT:   %[[ROW_OFF:.*]] = llvm.mul %[[ROW]], %[[NEW_STRIDE]] overflow<nsw> : i64
//  CHECK-NEXT:   %[[IDX:.*]] = llvm.add %[[ROW_OFF]], %[[COL]] overflow<nsw> : i64
//  CHECK-NEXT:   %[[PTR:.*]] = llvm.getelementptr inbounds %[[ALIGNED]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
//  CHECK-NEXT:   %[[VAL:.*]] = llvm.load %[[PTR]] : !llvm.ptr -> f32
//  CHECK-NEXT:   llvm.return %[[VAL]] : f32
func.func @reinterpret_cast_dynamic_stride_load(
    %arg: memref<4x64xf32, strided<[?, 1]>>,
    %stride: index, %r: index, %c: index) -> f32 {
  %0 = memref.reinterpret_cast %arg to offset: [0], sizes: [4, 64], strides: [%stride, 1]
      : memref<4x64xf32, strided<[?, 1]>> to memref<4x64xf32, strided<[?, 1]>>
  %v = memref.load %0[%r, %c] : memref<4x64xf32, strided<[?, 1]>>
  return %v : f32
}

// -----

// Verify that folding a same-type static reinterpret_cast with a non-zero static
// offset preserves the static offset and strides in lowered LLVM IR.

// CHECK-LABEL: llvm.func @reinterpret_cast_static_nonzero_offset_load
//  CHECK-SAME: (%{{.*}}: !llvm.ptr, %[[ALIGNED:.*]]: !llvm.ptr, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64, %[[I:.*]]: i64, %[[J:.*]]: i64, %[[K:.*]]: i64)
//   CHECK-DAG:   %[[C4:.*]] = llvm.mlir.constant(4 : i64) : i64
//   CHECK-DAG:   %[[C12:.*]] = llvm.mlir.constant(12 : i64) : i64
//   CHECK-DAG:   %[[BASE:.*]] = llvm.getelementptr %[[ALIGNED]][5] : (!llvm.ptr) -> !llvm.ptr, f32
//       CHECK:   %[[I_OFF:.*]] = llvm.mul %[[I]], %[[C12]] overflow<nsw, nuw> : i64
//       CHECK:   %[[J_OFF:.*]] = llvm.mul %[[J]], %[[C4]] overflow<nsw, nuw> : i64
//       CHECK:   %[[IJ_OFF:.*]] = llvm.add %[[I_OFF]], %[[J_OFF]] overflow<nsw, nuw> : i64
//       CHECK:   %[[IDX:.*]] = llvm.add %[[IJ_OFF]], %[[K]] overflow<nsw, nuw> : i64
//       CHECK:   %[[PTR:.*]] = llvm.getelementptr inbounds|nuw %[[BASE]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
//       CHECK:   %[[VAL:.*]] = llvm.load %[[PTR]] : !llvm.ptr -> f32
//       CHECK:   llvm.return %[[VAL]] : f32
func.func @reinterpret_cast_static_nonzero_offset_load(
    %arg: memref<2x3x4xf32, strided<[12, 4, 1], offset: 5>>,
    %i: index, %j: index, %k: index) -> f32 {
  %0 = memref.reinterpret_cast %arg to offset: [5], sizes: [2, 3, 4], strides: [12, 4, 1]
      : memref<2x3x4xf32, strided<[12, 4, 1], offset: 5>> to memref<2x3x4xf32, strided<[12, 4, 1], offset: 5>>
  %v = memref.load %0[%i, %j, %k] : memref<2x3x4xf32, strided<[12, 4, 1], offset: 5>>
  return %v : f32
}
