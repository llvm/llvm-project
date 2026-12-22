// RUN: mlir-opt -arith-unsigned-when-equivalent %s | FileCheck %s

// CHECK-LABEL: func @not_with_maybe_overflow
// CHECK: arith.divsi
// CHECK: arith.ceildivsi
// CHECK: arith.floordivsi
// CHECK: arith.remsi
// CHECK: arith.minsi
// CHECK: arith.maxsi
// CHECK: arith.extsi
// CHECK: arith.cmpi sle
// CHECK: arith.cmpi slt
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi sgt
func.func @not_with_maybe_overflow(%arg0 : i32) -> (i32, i32, i32, i32, i32, i32, i64, i1, i1, i1, i1) {
    %ci32_smax = arith.constant 0x7fffffff : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %0 = arith.minui %arg0, %ci32_smax : i32
    %1 = arith.addi %0, %c1 : i32
    %2 = arith.divsi %1, %c4 : i32
    %3 = arith.ceildivsi %1, %c4 : i32
    %4 = arith.floordivsi %1, %c4 : i32
    %5 = arith.remsi %1, %c4 : i32
    %6 = arith.minsi %1, %c4 : i32
    %7 = arith.maxsi %1, %c4 : i32
    %8 = arith.extsi %1 : i32 to i64
    %9 = arith.cmpi sle, %1, %c4 : i32
    %10 = arith.cmpi slt, %1, %c4 : i32
    %11 = arith.cmpi sge, %1, %c4 : i32
    %12 = arith.cmpi sgt, %1, %c4 : i32
    func.return %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12 : i32, i32, i32, i32, i32, i32, i64, i1, i1, i1, i1
}

// CHECK-LABEL: func @yes_with_no_overflow
// CHECK: arith.divui {{.*}} exact {test.marker}
// CHECK: arith.ceildivui
// CHECK: arith.divui
// CHECK: arith.remui
// CHECK: arith.minui
// CHECK: arith.maxui
// CHECK: arith.extui %{{.*}} nneg : i32 to i64
// CHECK: arith.cmpi ule
// CHECK: arith.cmpi ult
// CHECK: arith.cmpi uge
// CHECK: arith.cmpi ugt
func.func @yes_with_no_overflow(%arg0 : i32) -> (i32, i32, i32, i32, i32, i32, i64, i1, i1, i1, i1) {
    %ci32_almost_smax = arith.constant 0x7ffffffe : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %0 = arith.minui %arg0, %ci32_almost_smax : i32
    %1 = arith.addi %0, %c1 : i32
    %2 = arith.divsi %1, %c4 exact {test.marker} : i32
    %3 = arith.ceildivsi %1, %c4 : i32
    %4 = arith.floordivsi %1, %c4 : i32
    %5 = arith.remsi %1, %c4 : i32
    %6 = arith.minsi %1, %c4 : i32
    %7 = arith.maxsi %1, %c4 : i32
    %8 = arith.extsi %1 : i32 to i64
    %9 = arith.cmpi sle, %1, %c4 : i32
    %10 = arith.cmpi slt, %1, %c4 : i32
    %11 = arith.cmpi sge, %1, %c4 : i32
    %12 = arith.cmpi sgt, %1, %c4 : i32
    func.return %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12 : i32, i32, i32, i32, i32, i32, i64, i1, i1, i1, i1
}

// CHECK-LABEL: func @preserves_structure
// CHECK: scf.for %[[arg1:.*]] =
// CHECK: %[[v:.*]] = arith.remui %[[arg1]]
// CHECK: %[[w:.*]] = arith.addi %[[v]], %[[v]]
// CHECK: %[[test:.*]] = arith.cmpi ule, %[[w]]
// CHECK: scf.if %[[test]]
// CHECK: memref.store %[[w]]
func.func @preserves_structure(%arg0 : memref<8xindex>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    scf.for %arg1 = %c0 to %c8 step %c1 {
        %v = arith.remsi %arg1, %c4 : index
        %w = arith.addi %v, %v : index
        %test = arith.cmpi sle, %w, %c4 : index
        scf.if %test {
            memref.store %w, %arg0[%arg1] : memref<8xindex>
        }
    }
    func.return
}

func.func private @external() -> i8

// CHECK-LABEL: @dead_code
func.func @dead_code() -> i8 {
  %0 = call @external() : () -> i8
  // CHECK: arith.floordivsi
  %1 = arith.floordivsi %0, %0 : i8
  return %1 : i8
}

// Make sure not crash.
// CHECK-LABEL: @no_integer_or_index
func.func @no_integer_or_index(%arg0: vector<1xi32>) -> vector<1xi1> {
  // CHECK: arith.cmpi
  %cst_0 = arith.constant dense<[0]> : vector<1xi32> 
  %cmp = arith.cmpi slt, %cst_0, %arg0 : vector<1xi32>
  return %cmp : vector<1xi1>
}

// CHECK-LABEL: @gpu_func
func.func @gpu_func(%arg0: memref<2x32xf32>, %arg1: memref<2x32xf32>, %arg2: memref<32xf32>, %arg3: f32, %arg4: !gpu.async.token, %arg5: index, %arg6: index) -> memref<2x32xf32> {
  %c1 = arith.constant 1 : index  
  %2 = gpu.launch async [%arg4] blocks(%arg7, %arg8, %arg9) in (%arg13 = %c1, %arg14 = %c1, %arg15 = %c1) threads(%arg10, %arg11, %arg12) in (%arg16 = %c1, %arg17 = %c1, %arg18 = %c1) {
    gpu.terminator
  } 
  return %arg1 : memref<2x32xf32> 
}

// Unsigned `scf.for` with a dynamic upper bound can reach values with the sign
// bit set (`>= 2^63`), so `divsi` on the IV must not be rewritten to `divui`.
// CHECK-LABEL: @unsigned_for_dynamic_ub
// CHECK:         scf.for unsigned %[[IV:.*]] =
// CHECK:           arith.divsi %[[IV]]
func.func @unsigned_for_dynamic_ub(%ub: index, %out: memref<?xindex>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %step = arith.constant 9223372036854775807 : index
  scf.for unsigned %iv = %c1 to %ub step %step {
    %q = arith.divsi %iv, %c8 : index
    memref.store %q, %out[%c0] : memref<?xindex>
  }
  return
}

// Unsigned `scf.for` with an upper bound <= INT64_MAX keeps the sign bit clear
// across the entire loop, so `divsi` on the IV can still be rewritten to
// `divui`.
// CHECK-LABEL: @unsigned_for_bounded_ub
// CHECK:         scf.for unsigned %[[IV:.*]] =
// CHECK:           arith.divui %[[IV]]
func.func @unsigned_for_bounded_ub(%out: memref<?xindex>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c1024 = arith.constant 1024 : index
  scf.for unsigned %iv = %c0 to %c1024 step %c1 {
    %q = arith.divsi %iv, %c8 : index
    memref.store %q, %out[%c0] : memref<?xindex>
  }
  return
}

// Unsigned `scf.parallel` with a dynamic upper bound can also reach values
// with the sign bit set, so `divsi` on the IV must stay signed.
// CHECK-LABEL: @unsigned_parallel_dynamic_ub
// CHECK:         scf.parallel unsigned (%[[IV:.*]]) =
// CHECK:           arith.divsi %[[IV]]
func.func @unsigned_parallel_dynamic_ub(%ub: index) -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %step = arith.constant 9223372036854775807 : index
  %res = scf.parallel unsigned (%iv) = (%c1) to (%ub) step (%step) init(%c0) -> index {
    %q = arith.divsi %iv, %c8 : index
    scf.reduce(%q : index) {
    ^bb0(%lhs: index, %rhs: index):
      %acc = arith.addi %lhs, %rhs : index
      scf.reduce.return %acc : index
    }
  }
  return %res : index
}

// CHECK-LABEL: func @extsi_nneg_scalar_with_attr
// CHECK: arith.extui %{{.*}} nneg {test.marker} : i32 to i64
func.func @extsi_nneg_scalar_with_attr(%arg0 : i32) -> i64 {
  %c0 = arith.constant 0 : i32
  %0 = arith.maxsi %arg0, %c0 : i32
  %1 = arith.extsi %0 {test.marker} : i32 to i64
  return %1 : i64
}

// CHECK-LABEL: func @extsi_nneg_vector
// CHECK: arith.extui %{{.*}} nneg : vector<4xi32> to vector<4xi64>
func.func @extsi_nneg_vector(%arg0 : vector<4xi32>) -> vector<4xi64> {
  %cst_smax = arith.constant dense<0x7fffffff> : vector<4xi32>
  %0 = arith.minui %arg0, %cst_smax : vector<4xi32>
  %1 = arith.extsi %0 : vector<4xi32> to vector<4xi64>
  return %1 : vector<4xi64>
}

// CHECK-LABEL: func @extsi_nneg_tensor
// CHECK: arith.extui %{{.*}} nneg : tensor<4xi32> to tensor<4xi64>
func.func @extsi_nneg_tensor(%arg0 : tensor<4xi32>) -> tensor<4xi64> {
  %cst_smax = arith.constant dense<0x7fffffff> : tensor<4xi32>
  %0 = arith.minui %arg0, %cst_smax : tensor<4xi32>
  %1 = arith.extsi %0 : tensor<4xi32> to tensor<4xi64>
  return %1 : tensor<4xi64>
}

// CHECK-LABEL: func @extsi_nneg_i1_zero
// CHECK: arith.extui %{{.*}} nneg : i1 to i32
func.func @extsi_nneg_i1_zero() -> i32 {
  %false = arith.constant false
  %0 = arith.extsi %false : i1 to i32
  return %0 : i32
}

// CHECK-LABEL: func @extsi_negative_or_unknown_not_converted
// CHECK-SAME: (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i1)
// CHECK: %[[E0:.*]] = arith.extsi %[[ARG0]] : i32 to i64
// CHECK: %[[CST:.*]] = arith.constant dense<[0, -1, 2, 3]> : vector<4xi32>
// CHECK: %[[E1:.*]] = arith.extsi %[[CST]] : vector<4xi32> to vector<4xi64>
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: %[[E2:.*]] = arith.extsi %[[TRUE]] : i1 to i32
// CHECK: %[[E3:.*]] = arith.extsi %[[ARG1]] : i1 to i32
// CHECK: return %[[E0]], %[[E1]], %[[E2]], %[[E3]]
func.func @extsi_negative_or_unknown_not_converted(%arg0 : i32, %arg1 : i1) -> (i64, vector<4xi64>, i32, i32) {
  %0 = arith.extsi %arg0 : i32 to i64
  %cst_neg = arith.constant dense<[0, -1, 2, 3]> : vector<4xi32>
  %1 = arith.extsi %cst_neg : vector<4xi32> to vector<4xi64>
  %true = arith.constant true
  %2 = arith.extsi %true : i1 to i32
  %3 = arith.extsi %arg1 : i1 to i32
  return %0, %1, %2, %3 : i64, vector<4xi64>, i32, i32
}
