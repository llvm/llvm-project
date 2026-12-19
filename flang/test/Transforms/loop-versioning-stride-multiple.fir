// RUN: fir-opt --loop-versioning %s | FileCheck %s

// The versioned loop indexes in elements, so the outer byte strides must be
// multiples of the element size.

module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
// CHECK-LABEL: func.func @rank3_f32(
// CHECK: %[[D0:.*]]:3 = fir.box_dims %{{.*}}, %{{.*}}
// CHECK: %[[S1:.*]]:3 = fir.box_dims %{{.*}}, %{{.*}}
// CHECK: %[[S2:.*]]:3 = fir.box_dims %{{.*}}, %{{.*}}
// CHECK: %[[INNER:.*]] = arith.cmpi eq, %[[D0]]#2, %{{.*}} : index
// CHECK: %[[OR:.*]] = arith.ori %[[S1]]#2, %[[S2]]#2 : index
// CHECK: %[[MASK:.*]] = arith.constant 3 : index
// CHECK: %[[REM:.*]] = arith.andi %[[OR]], %[[MASK]] : index
// CHECK: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[ALIGNED:.*]] = arith.cmpi eq, %[[REM]], %[[ZERO]] : index
// CHECK: %[[GUARD:.*]] = arith.andi %[[INNER]], %[[ALIGNED]] : i1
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
}
