// RUN: fir-opt --loop-versioning %s | FileCheck %s

// The versioned loop indexes in elements, so the outer byte strides must be
// multiples of the element size.

module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
// CHECK-LABEL: func.func @rank3_f32(
// CHECK-SAME: %[[A:[^:]+]]: !fir.box<!fir.array<?x?x?xf32>>
// CHECK: %[[C0:[^ ]+]] = arith.constant 0 : index
// CHECK: %[[D0:[^:]+]]:3 = fir.box_dims %[[A]], %[[C0]]
// CHECK: %[[C1:[^ ]+]] = arith.constant 1 : index
// CHECK: %[[D1:[^:]+]]:3 = fir.box_dims %[[A]], %[[C1]]
// CHECK: %[[C2:[^ ]+]] = arith.constant 2 : index
// CHECK: %[[D2:[^:]+]]:3 = fir.box_dims %[[A]], %[[C2]]
// CHECK: %[[SIZE:[^ ]+]] = arith.constant 4 : index
// CHECK: %[[INNER:[^ ]+]] = arith.cmpi eq, %[[D0]]#2, %[[SIZE]] : index
// CHECK: %[[OR:[^ ]+]] = arith.ori %[[D1]]#2, %[[D2]]#2 : index
// CHECK: %[[MASK:[^ ]+]] = arith.constant 3 : index
// CHECK: %[[REM:[^ ]+]] = arith.andi %[[OR]], %[[MASK]] : index
// CHECK: %[[ZERO:[^ ]+]] = arith.constant 0 : index
// CHECK: %[[ALIGNED:[^ ]+]] = arith.cmpi eq, %[[REM]], %[[ZERO]] : index
// CHECK: %[[GUARD:[^ ]+]] = arith.andi %[[INNER]], %[[ALIGNED]] : i1
// CHECK: fir.if %[[GUARD]]
func.func @rank3_f32(%a: !fir.box<!fir.array<?x?x?xf32>>, %n: index) -> f32 {
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f32
  %sum = fir.do_loop %i = %c1 to %n step %c1 iter_args(%acc = %cst) -> (f32) {
    %p = fir.coordinate_of %a, %i, %i, %i : (!fir.box<!fir.array<?x?x?xf32>>, index, index, index) -> !fir.ref<f32>
    %v = fir.load %p : !fir.ref<f32>
    %s = arith.addf %acc, %v : f32
    fir.result %s : f32
  }
  return %sum : f32
}

// CHECK-LABEL: func.func @rank2_f64(
// CHECK-SAME: %[[A:[^:]+]]: !fir.box<!fir.array<?x?xf64>>
// CHECK: %[[C0:[^ ]+]] = arith.constant 0 : index
// CHECK: %[[D0:[^:]+]]:3 = fir.box_dims %[[A]], %[[C0]]
// CHECK: %[[C1:[^ ]+]] = arith.constant 1 : index
// CHECK: %[[D1:[^:]+]]:3 = fir.box_dims %[[A]], %[[C1]]
// CHECK: %[[SIZE:[^ ]+]] = arith.constant 8 : index
// CHECK: %[[INNER:[^ ]+]] = arith.cmpi eq, %[[D0]]#2, %[[SIZE]] : index
// CHECK: %[[MASK:[^ ]+]] = arith.constant 7 : index
// CHECK: %[[REM:[^ ]+]] = arith.andi %[[D1]]#2, %[[MASK]] : index
// CHECK: %[[ZERO:[^ ]+]] = arith.constant 0 : index
// CHECK: %[[ALIGNED:[^ ]+]] = arith.cmpi eq, %[[REM]], %[[ZERO]] : index
// CHECK: %[[GUARD:[^ ]+]] = arith.andi %[[INNER]], %[[ALIGNED]] : i1
// CHECK: fir.if %[[GUARD]]
func.func @rank2_f64(%a: !fir.box<!fir.array<?x?xf64>>, %n: index) -> f64 {
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.0 : f64
  %sum = fir.do_loop %i = %c1 to %n step %c1 iter_args(%acc = %cst) -> (f64) {
    %p = fir.coordinate_of %a, %i, %i : (!fir.box<!fir.array<?x?xf64>>, index, index) -> !fir.ref<f64>
    %v = fir.load %p : !fir.ref<f64>
    %s = arith.addf %acc, %v : f64
    fir.result %s : f64
  }
  return %sum : f64
}
}
