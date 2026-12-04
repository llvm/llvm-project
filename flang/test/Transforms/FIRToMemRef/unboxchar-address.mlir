// RUN: fir-opt %s --fir-to-memref | FileCheck %s

// fir.unboxchar is a view with two results. A load through its address result
// is left in FIR.
// CHECK-LABEL: func.func @unboxchar_address
// CHECK: %[[UNBOX:.*]]:2 = fir.unboxchar
// CHECK-NOT: memref.load
// CHECK: fir.load %[[UNBOX]]#0 : !fir.ref<i8>
func.func @unboxchar_address(%arg0: !fir.boxchar<1>) -> i8 {
  %0:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<i8>, index)
  %1 = fir.load %0#0 : !fir.ref<i8>
  return %1 : i8
}
