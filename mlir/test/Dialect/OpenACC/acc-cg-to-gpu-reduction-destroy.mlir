// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-cg-to-gpu))" | FileCheck %s

// The destroy code of a reduction is inlined in place of acc.reduction_destroy.

// CHECK-LABEL: func.func @reduction_destroy
// CHECK-SAME:    (%{{.*}}: memref<8xi32>, %[[RED:.*]]: memref<i32>)
// CHECK:         gpu.launch
// CHECK:         %[[PRIV:.*]] = memref.alloc() : memref<i32>
// CHECK:         scf.for
// CHECK:         memref.store %{{.*}}, %[[RED]][] : memref<i32>
// CHECK-NEXT:    memref.dealloc %[[PRIV]] : memref<i32>
// CHECK-NOT:     acc.reduction_destroy

func.func @reduction_destroy(%data: memref<8xi32>, %red: memref<i32>) {
  acc.compute_region ins(%arg0 = %data, %arg1 = %red) : (memref<8xi32>, memref<i32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %init = acc.reduction_init %arg1 <add> : memref<i32> {
      %alloc = memref.alloc() : memref<i32>
      memref.store %c0_i32, %alloc[] : memref<i32>
      acc.yield %alloc : memref<i32>
    }
    scf.for %iv = %c0 to %c8 step %c1 {
      %v = memref.load %arg0[%iv] : memref<8xi32>
      %cur = memref.load %init[] : memref<i32>
      %sum = arith.addi %cur, %v : i32
      memref.store %sum, %init[] : memref<i32>
    }
    acc.reduction_combine_region %init into %arg1 : memref<i32> {
      %a = memref.load %arg1[] : memref<i32>
      %b = memref.load %init[] : memref<i32>
      %s = arith.addi %a, %b : i32
      memref.store %s, %arg1[] : memref<i32>
      acc.yield
    } {acc.par_dims = #acc<par_dims[sequential]>}
    acc.reduction_destroy %init : memref<i32> {
      memref.dealloc %init : memref<i32>
      acc.yield
    }
    acc.yield
  } <{origin = "acc.serial"}>
  return
}
