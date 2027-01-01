// RUN: mlir-opt %s --finalize-memref-to-llvm --convert-vector-to-llvm \
// RUN:   --convert-func-to-llvm --convert-arith-to-llvm \
// RUN:   --reconcile-unrealized-casts | \
// RUN: mlir-runner -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_c_runner_utils | \
// RUN: FileCheck %s

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %false = arith.constant false
  %true = arith.constant true

  // vector.store must write one byte per i1 element, matching scalar memref
  // element addressing.
  %a = memref.alloca() : memref<2xi1>
  memref.store %false, %a[%c0] : memref<2xi1>
  memref.store %false, %a[%c1] : memref<2xi1>
  %v = arith.constant dense<true> : vector<2xi1>
  vector.store %v, %a[%c0] : memref<2xi1>, vector<2xi1>
  %a0 = memref.load %a[%c0] : memref<2xi1>
  %a1 = memref.load %a[%c1] : memref<2xi1>
  %a0i = arith.extui %a0 : i1 to i32
  %a1i = arith.extui %a1 : i1 to i32
  // CHECK: 1
  vector.print %a0i : i32
  // CHECK: 1
  vector.print %a1i : i32

  // vector.load must read one byte per i1 element written by scalar stores.
  %b = memref.alloca() : memref<2xi1>
  memref.store %true, %b[%c0] : memref<2xi1>
  memref.store %false, %b[%c1] : memref<2xi1>
  %w = vector.load %b[%c0] : memref<2xi1>, vector<2xi1>
  %w0 = vector.extract %w[0] : i1 from vector<2xi1>
  %w1 = vector.extract %w[1] : i1 from vector<2xi1>
  %w0i = arith.extui %w0 : i1 to i32
  %w1i = arith.extui %w1 : i1 to i32
  // CHECK: 1
  vector.print %w0i : i32
  // CHECK: 0
  vector.print %w1i : i32

  // Masked store must only update active lanes.
  %mask1 = vector.constant_mask [1] : vector<2xi1>
  %c = memref.alloca() : memref<2xi1>
  memref.store %false, %c[%c0] : memref<2xi1>
  memref.store %false, %c[%c1] : memref<2xi1>
  %trueVec = arith.constant dense<true> : vector<2xi1>
  vector.maskedstore %c[%c0], %mask1, %trueVec
    : memref<2xi1>, vector<2xi1>, vector<2xi1>
  %c0v = memref.load %c[%c0] : memref<2xi1>
  %c1v = memref.load %c[%c1] : memref<2xi1>
  %c0i = arith.extui %c0v : i1 to i32
  %c1i = arith.extui %c1v : i1 to i32
  // CHECK: 1
  vector.print %c0i : i32
  // CHECK: 0
  vector.print %c1i : i32

  // Masked load must read active lanes and preserve the pass-through for
  // inactive lanes.
  %d = memref.alloca() : memref<2xi1>
  memref.store %true, %d[%c0] : memref<2xi1>
  memref.store %true, %d[%c1] : memref<2xi1>
  %pass = arith.constant dense<false> : vector<2xi1>
  %ml = vector.maskedload %d[%c0], %mask1, %pass
    : memref<2xi1>, vector<2xi1>, vector<2xi1> into vector<2xi1>
  %m0 = vector.extract %ml[0] : i1 from vector<2xi1>
  %m1 = vector.extract %ml[1] : i1 from vector<2xi1>
  %m0i = arith.extui %m0 : i1 to i32
  %m1i = arith.extui %m1 : i1 to i32
  // CHECK: 1
  vector.print %m0i : i32
  // CHECK: 0
  vector.print %m1i : i32
  return
}
