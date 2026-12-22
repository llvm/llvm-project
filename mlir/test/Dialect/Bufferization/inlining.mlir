// RUN: mlir-opt %s -inline | FileCheck %s

// CHECK-LABEL: func @test_inline
// CHECK-SAME: (%[[ARG:.*]]: memref<*xf32>)
// CHECK-NOT: call
// CHECK: %[[RES:.*]] = bufferization.dealloc (%[[ARG]] : memref<*xf32>) if (%{{.*}}) retain (%[[ARG]] : memref<*xf32>)
// CHECK-NEXT: return %[[ARG]], %[[RES]]
func.func @test_inline(%buf : memref<*xf32>) -> (memref<*xf32>, i1) {
  %0:2 = call @inner_func(%buf) : (memref<*xf32>) -> (memref<*xf32>, i1)
  return %0#0, %0#1 : memref<*xf32>, i1
}

func.func @inner_func(%buf : memref<*xf32>) -> (memref<*xf32>, i1) {
  %true = arith.constant true
  %0 = bufferization.dealloc (%buf : memref<*xf32>) if (%true) retain (%buf : memref<*xf32>)
  return %buf, %0 : memref<*xf32>, i1
}
