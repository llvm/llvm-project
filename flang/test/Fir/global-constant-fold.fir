// Test the single-pass folding of constant array `fir.global` initializer
// bodies into dense constants. A partially initialized large array must be
// lowered to a compact constant instead of a long `llvm.insertvalue` chain
// (which is pathologically slow to materialize and fold back, see
// https://github.com/llvm/llvm-project/issues/209393).

// RUN: fir-opt --split-input-file --fir-to-llvm-ir %s | FileCheck %s

// A 1D array initialized with a couple of leading elements and a trailing
// range folds to a bodyless dense global.
fir.global @oned : !fir.array<8xi32> {
  %c7 = arith.constant 7 : i32
  %c77 = arith.constant 77 : i32
  %c0 = arith.constant 0 : i32
  %0 = fir.undefined !fir.array<8xi32>
  %1 = fir.insert_value %0, %c7, [0 : index] : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %2 = fir.insert_value %1, %c77, [1 : index] : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %3 = fir.insert_on_range %2, %c0 from (2) to (7) : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  fir.has_value %3 : !fir.array<8xi32>
}

// CHECK: llvm.mlir.global external @oned(dense<[7, 77, 0, 0, 0, 0, 0, 0]> : tensor<8xi32>) {{.*}} : !llvm.array<8 x i32>
// CHECK-NOT: llvm.insertvalue

// -----

// A 2D array with a mix of a single-element insert and a range insert folds to
// a dense global. The tensor shape is the reverse of the Fortran dimensions,
// and the element order is column-major (first Fortran dimension fastest).
fir.global @twod : !fir.array<3x2xi32> {
  %c9 = arith.constant 9 : i32
  %c0 = arith.constant 0 : i32
  %0 = fir.undefined !fir.array<3x2xi32>
  %1 = fir.insert_value %0, %c9, [0 : index, 0 : index] : (!fir.array<3x2xi32>, i32) -> !fir.array<3x2xi32>
  %2 = fir.insert_on_range %1, %c0 from (1,0) to (2,1) : (!fir.array<3x2xi32>, i32) -> !fir.array<3x2xi32>
  fir.has_value %2 : !fir.array<3x2xi32>
}

// CHECK: llvm.mlir.global external @twod(dense<{{\[}}[9, 0, 0], [0, 0, 0]]> : tensor<2x3xi32>) {{.*}} : !llvm.array<2 x array<3 x i32>>
// CHECK-NOT: llvm.insertvalue

// -----

// An inner lower bound may exceed its upper bound when the outer dimension
// advances: a range describes consecutive elements in column-major order.
fir.global @wrapped_range : !fir.array<4x3xi32> {
  %zero = fir.zero_bits !fir.array<4x3xi32>
  %one = arith.constant 1 : i32
  %0 = fir.insert_on_range %zero, %one from (3,0) to (1,1) : (!fir.array<4x3xi32>, i32) -> !fir.array<4x3xi32>
  fir.has_value %0 : !fir.array<4x3xi32>
}

// CHECK: llvm.mlir.global external @wrapped_range(dense<{{\[}}[0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0]]> : tensor<3x4xi32>) {{.*}} : !llvm.array<3 x array<4 x i32>>

// -----

// An overflowing element count must fall back before allocating fold storage,
// even when the initializer contains an insert rather than a bare zero root.
fir.global @huge_ins : !fir.array<5x4611686018427387904xi32> {
  %zero = fir.zero_bits !fir.array<5x4611686018427387904xi32>
  %one = arith.constant 1 : i32
  %0 = fir.insert_value %zero, %one, [0 : index, 0 : index] : (!fir.array<5x4611686018427387904xi32>, i32) -> !fir.array<5x4611686018427387904xi32>
  fir.has_value %0 : !fir.array<5x4611686018427387904xi32>
}

// CHECK: llvm.mlir.global external @huge_ins() {{.*}} : !llvm.array<4611686018427387904 x array<5 x i32>> {
// CHECK:   llvm.mlir.zero : !llvm.array<4611686018427387904 x array<5 x i32>>
// CHECK:   llvm.insertvalue
// CHECK: }

// -----

// A 3D array fully initialized by a single range folds to a dense splat.
fir.global @threed : !fir.array<2x2x2xi32> {
  %c5 = arith.constant 5 : i32
  %0 = fir.undefined !fir.array<2x2x2xi32>
  %1 = fir.insert_on_range %0, %c5 from (0,0,0) to (1,1,1) : (!fir.array<2x2x2xi32>, i32) -> !fir.array<2x2x2xi32>
  fir.has_value %1 : !fir.array<2x2x2xi32>
}

// CHECK: llvm.mlir.global external @threed(dense<5> : tensor<2x2x2xi32>) {{.*}} : !llvm.array<2 x array<2 x array<2 x i32>>>
// CHECK-NOT: llvm.insertvalue

// -----

// A large full-range insert over a zero root must build the splat directly,
// without temporary storage proportional to the number of elements.
fir.global @large_splat : !fir.array<2x5000000xf64> {
  %zero = fir.zero_bits !fir.array<2x5000000xf64>
  %value = arith.constant 1.5 : f64
  %0 = fir.insert_on_range %zero, %value from (0,0) to (1,4999999) : (!fir.array<2x5000000xf64>, f64) -> !fir.array<2x5000000xf64>
  fir.has_value %0 : !fir.array<2x5000000xf64>
}

// CHECK: llvm.mlir.global external @large_splat(dense<1.500000e+00> : tensor<5000000x2xf64>) {{.*}} : !llvm.array<5000000 x array<2 x f64>>
// CHECK-NOT: llvm.insertvalue

// -----

// Direct splat construction must still normalize same-width logical values.
fir.global @logical_splat : !fir.array<8x!fir.logical<8>> {
  %negative = arith.constant -2 : i64
  %logical = fir.convert %negative : (i64) -> !fir.logical<8>
  %root = fir.undefined !fir.array<8x!fir.logical<8>>
  %0 = fir.insert_on_range %root, %logical from (0) to (7) : (!fir.array<8x!fir.logical<8>>, !fir.logical<8>) -> !fir.array<8x!fir.logical<8>>
  fir.has_value %0 : !fir.array<8x!fir.logical<8>>
}

// CHECK: llvm.mlir.global external @logical_splat(dense<1> : tensor<8xi64>) {{.*}} : !llvm.array<8 x i64>
// CHECK-NOT: llvm.insertvalue

// -----

// A 3D array with distinct values inserted at asymmetric coordinates, with the
// remaining elements zero-filled by a full-range insert. The fold flattens in
// column-major order (first Fortran dimension fastest) and builds a tensor with
// the reversed shape, so each value must land at its exact nested position:
// coordinate (i0, i1, i2) maps to dense[i2][i1][i0].
fir.global @threed_distinct : !fir.array<2x3x2xi32> {
  %c0 = arith.constant 0 : i32
  %c11 = arith.constant 11 : i32
  %c22 = arith.constant 22 : i32
  %c33 = arith.constant 33 : i32
  %c44 = arith.constant 44 : i32
  %c55 = arith.constant 55 : i32
  %0 = fir.undefined !fir.array<2x3x2xi32>
  %1 = fir.insert_on_range %0, %c0 from (0,0,0) to (1,2,1) : (!fir.array<2x3x2xi32>, i32) -> !fir.array<2x3x2xi32>
  %2 = fir.insert_value %1, %c11, [0 : index, 0 : index, 0 : index] : (!fir.array<2x3x2xi32>, i32) -> !fir.array<2x3x2xi32>
  %3 = fir.insert_value %2, %c22, [1 : index, 0 : index, 0 : index] : (!fir.array<2x3x2xi32>, i32) -> !fir.array<2x3x2xi32>
  %4 = fir.insert_value %3, %c33, [0 : index, 2 : index, 0 : index] : (!fir.array<2x3x2xi32>, i32) -> !fir.array<2x3x2xi32>
  %5 = fir.insert_value %4, %c44, [1 : index, 1 : index, 1 : index] : (!fir.array<2x3x2xi32>, i32) -> !fir.array<2x3x2xi32>
  %6 = fir.insert_value %5, %c55, [0 : index, 0 : index, 1 : index] : (!fir.array<2x3x2xi32>, i32) -> !fir.array<2x3x2xi32>
  fir.has_value %6 : !fir.array<2x3x2xi32>
}

// CHECK: llvm.mlir.global external @threed_distinct(dense<{{\[}}{{\[}}[11, 22], [0, 0], [33, 0]], {{\[}}[55, 0], [0, 44], [0, 0]]]> : tensor<2x3x2xi32>) {{.*}} : !llvm.array<2 x array<3 x array<2 x i32>>>
// CHECK-NOT: llvm.insertvalue

// -----

// A real (floating point) array folds as well.
fir.global @reals : !fir.array<4xf32> {
  %c1 = arith.constant 1.5 : f32
  %c0 = arith.constant 0.0 : f32
  %0 = fir.undefined !fir.array<4xf32>
  %1 = fir.insert_value %0, %c1, [0 : index] : (!fir.array<4xf32>, f32) -> !fir.array<4xf32>
  %2 = fir.insert_on_range %1, %c0 from (1) to (3) : (!fir.array<4xf32>, f32) -> !fir.array<4xf32>
  fir.has_value %2 : !fir.array<4xf32>
}

// CHECK: llvm.mlir.global external @reals(dense<[1.500000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00]> : tensor<4xf32>) {{.*}} : !llvm.array<4 x f32>
// CHECK-NOT: llvm.insertvalue

// -----

// A logical array reaches the insertion through a fir.convert; the fold
// normalizes the value to a canonical 0/1 of the lowered element type.
fir.global @logicals : !fir.array<4x!fir.logical<4>> {
  %true = arith.constant true
  %0 = fir.undefined !fir.array<4x!fir.logical<4>>
  %1 = fir.convert %true : (i1) -> !fir.logical<4>
  %2 = fir.insert_on_range %0, %1 from (0) to (3) : (!fir.array<4x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<4x!fir.logical<4>>
  fir.has_value %2 : !fir.array<4x!fir.logical<4>>
}

// CHECK: llvm.mlir.global external @logicals(dense<1> : tensor<4xi32>) {{.*}} : !llvm.array<4 x i32>
// CHECK-NOT: llvm.insertvalue

// -----

// Same-width integer-to-logical conversions must normalize nonzero values,
// including range inserts and scalar inserts. A different-width conversion
// must continue to normalize as well.
fir.global @logical_values : !fir.array<5x!fir.logical<4>> {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %positive = arith.constant 2 : i32
  %negative = arith.constant -3 : i32
  %wide = arith.constant 256 : i64
  %lzero = fir.convert %zero : (i32) -> !fir.logical<4>
  %lone = fir.convert %one : (i32) -> !fir.logical<4>
  %lpositive = fir.convert %positive : (i32) -> !fir.logical<4>
  %lnegative = fir.convert %negative : (i32) -> !fir.logical<4>
  %lwide = fir.convert %wide : (i64) -> !fir.logical<4>
  %0 = fir.undefined !fir.array<5x!fir.logical<4>>
  %1 = fir.insert_on_range %0, %lpositive from (0) to (4) : (!fir.array<5x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<5x!fir.logical<4>>
  %2 = fir.insert_value %1, %lzero, [0 : index] : (!fir.array<5x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<5x!fir.logical<4>>
  %3 = fir.insert_value %2, %lone, [1 : index] : (!fir.array<5x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<5x!fir.logical<4>>
  %4 = fir.insert_value %3, %lnegative, [3 : index] : (!fir.array<5x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<5x!fir.logical<4>>
  %5 = fir.insert_value %4, %lwide, [4 : index] : (!fir.array<5x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<5x!fir.logical<4>>
  fir.has_value %5 : !fir.array<5x!fir.logical<4>>
}

// CHECK: llvm.mlir.global external @logical_values(dense<[0, 1, 1, 1, 1]> : tensor<5xi32>) {{.*}} : !llvm.array<5 x i32>

// -----

// The same normalization applies to scalar logical struct members.
fir.global @logical_member : tuple<!fir.logical<4>> {
  %negative = arith.constant -7 : i32
  %logical = fir.convert %negative : (i32) -> !fir.logical<4>
  %0 = fir.undefined tuple<!fir.logical<4>>
  %1 = fir.insert_value %0, %logical, [0 : index] : (tuple<!fir.logical<4>>, !fir.logical<4>) -> tuple<!fir.logical<4>>
  fir.has_value %1 : tuple<!fir.logical<4>>
}

// CHECK: llvm.mlir.global external @logical_member() {{.*}} : !llvm.struct<(i32)> {
// CHECK:   %[[LOGICAL:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK:   llvm.insertvalue %[[LOGICAL]],
// CHECK: }

// -----

// Same-width logical conversions across kinds 1, 4, and 8 must normalize in
// single inserts, partial ranges, full ranges, and scalar tuple members.
// Kind 4's scalar tuple member and kind 8's full range are covered above.
fir.global @logical1_single : !fir.array<1x!fir.logical<1>> {
  %value = arith.constant 7 : i8
  %logical = fir.convert %value : (i8) -> !fir.logical<1>
  %root = fir.undefined !fir.array<1x!fir.logical<1>>
  %0 = fir.insert_value %root, %logical, [0 : index] : (!fir.array<1x!fir.logical<1>>, !fir.logical<1>) -> !fir.array<1x!fir.logical<1>>
  fir.has_value %0 : !fir.array<1x!fir.logical<1>>
}
// CHECK: llvm.mlir.global external @logical1_single(dense<1> : tensor<1xi8>) {{.*}} : !llvm.array<1 x i8>

fir.global @logical1_partial : !fir.array<4x!fir.logical<1>> {
  %value = arith.constant -2 : i8
  %logical = fir.convert %value : (i8) -> !fir.logical<1>
  %root = fir.zero_bits !fir.array<4x!fir.logical<1>>
  %0 = fir.insert_on_range %root, %logical from (1) to (2) : (!fir.array<4x!fir.logical<1>>, !fir.logical<1>) -> !fir.array<4x!fir.logical<1>>
  fir.has_value %0 : !fir.array<4x!fir.logical<1>>
}
// CHECK: llvm.mlir.global external @logical1_partial(dense<[0, 1, 1, 0]> : tensor<4xi8>) {{.*}} : !llvm.array<4 x i8>

fir.global @logical1_full : !fir.array<4x!fir.logical<1>> {
  %value = arith.constant 7 : i8
  %logical = fir.convert %value : (i8) -> !fir.logical<1>
  %root = fir.undefined !fir.array<4x!fir.logical<1>>
  %0 = fir.insert_on_range %root, %logical from (0) to (3) : (!fir.array<4x!fir.logical<1>>, !fir.logical<1>) -> !fir.array<4x!fir.logical<1>>
  fir.has_value %0 : !fir.array<4x!fir.logical<1>>
}
// CHECK: llvm.mlir.global external @logical1_full(dense<1> : tensor<4xi8>) {{.*}} : !llvm.array<4 x i8>

fir.global @logical1_member : tuple<!fir.logical<1>> {
  %value = arith.constant -2 : i8
  %logical = fir.convert %value : (i8) -> !fir.logical<1>
  %root = fir.undefined tuple<!fir.logical<1>>
  %0 = fir.insert_value %root, %logical, [0 : index] : (tuple<!fir.logical<1>>, !fir.logical<1>) -> tuple<!fir.logical<1>>
  fir.has_value %0 : tuple<!fir.logical<1>>
}
// CHECK: llvm.mlir.global external @logical1_member() {{.*}} : !llvm.struct<(i8)> {
// CHECK:   %[[LOGICAL:.*]] = llvm.mlir.constant(1 : i8) : i8
// CHECK:   llvm.insertvalue %[[LOGICAL]],
// CHECK: }

// -----

fir.global @logical4_single : !fir.array<1x!fir.logical<4>> {
  %value = arith.constant 7 : i32
  %logical = fir.convert %value : (i32) -> !fir.logical<4>
  %root = fir.undefined !fir.array<1x!fir.logical<4>>
  %0 = fir.insert_value %root, %logical, [0 : index] : (!fir.array<1x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<1x!fir.logical<4>>
  fir.has_value %0 : !fir.array<1x!fir.logical<4>>
}
// CHECK: llvm.mlir.global external @logical4_single(dense<1> : tensor<1xi32>) {{.*}} : !llvm.array<1 x i32>

fir.global @logical4_partial : !fir.array<4x!fir.logical<4>> {
  %value = arith.constant -2 : i32
  %logical = fir.convert %value : (i32) -> !fir.logical<4>
  %root = fir.zero_bits !fir.array<4x!fir.logical<4>>
  %0 = fir.insert_on_range %root, %logical from (1) to (2) : (!fir.array<4x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<4x!fir.logical<4>>
  fir.has_value %0 : !fir.array<4x!fir.logical<4>>
}
// CHECK: llvm.mlir.global external @logical4_partial(dense<[0, 1, 1, 0]> : tensor<4xi32>) {{.*}} : !llvm.array<4 x i32>

fir.global @logical4_full : !fir.array<4x!fir.logical<4>> {
  %value = arith.constant 7 : i32
  %logical = fir.convert %value : (i32) -> !fir.logical<4>
  %root = fir.undefined !fir.array<4x!fir.logical<4>>
  %0 = fir.insert_on_range %root, %logical from (0) to (3) : (!fir.array<4x!fir.logical<4>>, !fir.logical<4>) -> !fir.array<4x!fir.logical<4>>
  fir.has_value %0 : !fir.array<4x!fir.logical<4>>
}
// CHECK: llvm.mlir.global external @logical4_full(dense<1> : tensor<4xi32>) {{.*}} : !llvm.array<4 x i32>

// -----

fir.global @logical8_single : !fir.array<1x!fir.logical<8>> {
  %value = arith.constant 7 : i64
  %logical = fir.convert %value : (i64) -> !fir.logical<8>
  %root = fir.undefined !fir.array<1x!fir.logical<8>>
  %0 = fir.insert_value %root, %logical, [0 : index] : (!fir.array<1x!fir.logical<8>>, !fir.logical<8>) -> !fir.array<1x!fir.logical<8>>
  fir.has_value %0 : !fir.array<1x!fir.logical<8>>
}
// CHECK: llvm.mlir.global external @logical8_single(dense<1> : tensor<1xi64>) {{.*}} : !llvm.array<1 x i64>

fir.global @logical8_partial : !fir.array<4x!fir.logical<8>> {
  %value = arith.constant -2 : i64
  %logical = fir.convert %value : (i64) -> !fir.logical<8>
  %root = fir.zero_bits !fir.array<4x!fir.logical<8>>
  %0 = fir.insert_on_range %root, %logical from (1) to (2) : (!fir.array<4x!fir.logical<8>>, !fir.logical<8>) -> !fir.array<4x!fir.logical<8>>
  fir.has_value %0 : !fir.array<4x!fir.logical<8>>
}
// CHECK: llvm.mlir.global external @logical8_partial(dense<[0, 1, 1, 0]> : tensor<4xi64>) {{.*}} : !llvm.array<4 x i64>

fir.global @logical8_member : tuple<!fir.logical<8>> {
  %value = arith.constant -2 : i64
  %logical = fir.convert %value : (i64) -> !fir.logical<8>
  %root = fir.undefined tuple<!fir.logical<8>>
  %0 = fir.insert_value %root, %logical, [0 : index] : (tuple<!fir.logical<8>>, !fir.logical<8>) -> tuple<!fir.logical<8>>
  fir.has_value %0 : tuple<!fir.logical<8>>
}
// CHECK: llvm.mlir.global external @logical8_member() {{.*}} : !llvm.struct<(i64)> {
// CHECK:   %[[LOGICAL:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK:   llvm.insertvalue %[[LOGICAL]],
// CHECK: }

// -----

// A COMMON block lowers to a single-element tuple wrapping the array. A single
// struct-level llvm.mlir.constant cannot represent a struct containing an
// array, so the array member is materialized with one llvm.mlir.constant and
// inserted into the aggregate.
fir.global @common1 {alignment = 4 : i64} : tuple<!fir.array<8xi32>> {
  %c7 = arith.constant 7 : i32
  %c77 = arith.constant 77 : i32
  %c0 = arith.constant 0 : i32
  %0 = fir.zero_bits tuple<!fir.array<8xi32>>
  %1 = fir.undefined !fir.array<8xi32>
  %2 = fir.insert_value %1, %c7, [0 : index] : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %3 = fir.insert_value %2, %c77, [1 : index] : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %4 = fir.insert_on_range %3, %c0 from (2) to (7) : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %5 = fir.insert_value %0, %4, [0 : index] : (tuple<!fir.array<8xi32>>, !fir.array<8xi32>) -> tuple<!fir.array<8xi32>>
  fir.has_value %5 : tuple<!fir.array<8xi32>>
}

// CHECK: llvm.mlir.global external @common1() {{.*}} : !llvm.struct<(array<8 x i32>)> {
// CHECK:   %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(array<8 x i32>)>
// CHECK:   %[[CST:.*]] = llvm.mlir.constant(dense<[7, 77, 0, 0, 0, 0, 0, 0]> : tensor<8xi32>) : !llvm.array<8 x i32>
// CHECK:   %[[INS:.*]] = llvm.insertvalue %[[CST]], %[[UNDEF]][0] : !llvm.struct<(array<8 x i32>)>
// CHECK:   llvm.return %[[INS]] : !llvm.struct<(array<8 x i32>)>
// CHECK: }

// -----

// A COMMON block with several members: each member folds to one constant and
// is inserted at its field index.
fir.global @common2 : tuple<!fir.array<4xi32>, !fir.array<2xi32>> {
  %c1 = arith.constant 1 : i32
  %c0 = arith.constant 0 : i32
  %c3 = arith.constant 3 : i32
  %0 = fir.zero_bits tuple<!fir.array<4xi32>, !fir.array<2xi32>>
  %1 = fir.undefined !fir.array<4xi32>
  %2 = fir.insert_on_range %1, %c1 from (0) to (3) : (!fir.array<4xi32>, i32) -> !fir.array<4xi32>
  %3 = fir.insert_value %0, %2, [0 : index] : (tuple<!fir.array<4xi32>, !fir.array<2xi32>>, !fir.array<4xi32>) -> tuple<!fir.array<4xi32>, !fir.array<2xi32>>
  %4 = fir.undefined !fir.array<2xi32>
  %5 = fir.insert_value %4, %c3, [0 : index] : (!fir.array<2xi32>, i32) -> !fir.array<2xi32>
  %6 = fir.insert_value %5, %c0, [1 : index] : (!fir.array<2xi32>, i32) -> !fir.array<2xi32>
  %7 = fir.insert_value %3, %6, [1 : index] : (tuple<!fir.array<4xi32>, !fir.array<2xi32>>, !fir.array<2xi32>) -> tuple<!fir.array<4xi32>, !fir.array<2xi32>>
  fir.has_value %7 : tuple<!fir.array<4xi32>, !fir.array<2xi32>>
}

// CHECK: llvm.mlir.global external @common2() {{.*}} : !llvm.struct<(array<4 x i32>, array<2 x i32>)> {
// CHECK:   %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK:   %[[CST0:.*]] = llvm.mlir.constant(dense<1> : tensor<4xi32>) : !llvm.array<4 x i32>
// CHECK:   %[[INS0:.*]] = llvm.insertvalue %[[CST0]], %[[UNDEF]][0] : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK:   %[[CST1:.*]] = llvm.mlir.constant(dense<[3, 0]> : tensor<2xi32>) : !llvm.array<2 x i32>
// CHECK:   %[[INS1:.*]] = llvm.insertvalue %[[CST1]], %[[INS0]][1] : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK:   llvm.return %[[INS1]] : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK: }

// -----

// An array whose leading elements are left undefined (no zero base) has no
// constant to fold to for those elements: it must stay on the regular
// per-operation lowering rather than being force-folded.
fir.global @partialundef : !fir.array<8xi32> {
  %c1 = arith.constant 1 : i32
  %0 = fir.undefined !fir.array<8xi32>
  %1 = fir.insert_on_range %0, %c1 from (5) to (7) : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  fir.has_value %1 : !fir.array<8xi32>
}

// CHECK: llvm.mlir.global external @partialundef() {{.*}} : !llvm.array<8 x i32> {
// CHECK:   llvm.insertvalue
// CHECK: }

// -----

// Bare zero and undefined initializers do not have an insert chain to fold.
fir.global @bare_zero_array : !fir.array<8xi32> {
  %0 = fir.zero_bits !fir.array<8xi32>
  fir.has_value %0 : !fir.array<8xi32>
}

// CHECK: llvm.mlir.global external @bare_zero_array() {{.*}} : !llvm.array<8 x i32> {
// CHECK-NEXT:   %[[ZERO:.*]] = llvm.mlir.zero : !llvm.array<8 x i32>
// CHECK-NEXT:   llvm.return %[[ZERO]] : !llvm.array<8 x i32>
// CHECK-NEXT: }

fir.global @bare_undef_array : !fir.array<8xi32> {
  %0 = fir.undefined !fir.array<8xi32>
  fir.has_value %0 : !fir.array<8xi32>
}

// CHECK: llvm.mlir.global external @bare_undef_array() {{.*}} : !llvm.array<8 x i32> {
// CHECK-NEXT:   %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.array<8 x i32>
// CHECK-NEXT:   llvm.return %[[UNDEF]] : !llvm.array<8 x i32>
// CHECK-NEXT: }

fir.global @bare_zero_tuple : tuple<i32, !fir.array<4xf64>> {
  %0 = fir.zero_bits tuple<i32, !fir.array<4xf64>>
  fir.has_value %0 : tuple<i32, !fir.array<4xf64>>
}

// CHECK: llvm.mlir.global external @bare_zero_tuple() {{.*}} : !llvm.struct<(i32, array<4 x f64>)> {
// CHECK-NEXT:   %[[ZERO:.*]] = llvm.mlir.zero : !llvm.struct<(i32, array<4 x f64>)>
// CHECK-NEXT:   llvm.return %[[ZERO]] : !llvm.struct<(i32, array<4 x f64>)>
// CHECK-NEXT: }

// -----

// An explicitly inserted zero array member still folds along with its sibling.
fir.global @explicit_zero_member : tuple<!fir.array<4xi32>, i32> {
  %zero = fir.zero_bits !fir.array<4xi32>
  %one = arith.constant 1 : i32
  %0 = fir.undefined tuple<!fir.array<4xi32>, i32>
  %1 = fir.insert_value %0, %zero, [0 : index] : (tuple<!fir.array<4xi32>, i32>, !fir.array<4xi32>) -> tuple<!fir.array<4xi32>, i32>
  %2 = fir.insert_value %1, %one, [1 : index] : (tuple<!fir.array<4xi32>, i32>, i32) -> tuple<!fir.array<4xi32>, i32>
  fir.has_value %2 : tuple<!fir.array<4xi32>, i32>
}

// CHECK: llvm.mlir.global external @explicit_zero_member() {{.*}} : !llvm.struct<(array<4 x i32>, i32)> {
// CHECK:   %[[ZERO:.*]] = llvm.mlir.constant(dense<0> : tensor<4xi32>) : !llvm.array<4 x i32>
// CHECK:   llvm.insertvalue %[[ZERO]],
// CHECK:   %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK:   llvm.insertvalue %[[ONE]],
// CHECK: }

// -----

// A COMMON block with an uninitialized trailing scalar (e.g. `integer m(N), k`
// with only `m` set by a DATA statement). The fir.zero_bits root
// zero-initializes any member not set by an insert, so the whole struct still
// folds to constants instead of falling back to the pathologically slow
// per-operation lowering (https://github.com/llvm/llvm-project/issues/209393).
fir.global @common_uninit_scalar : tuple<!fir.array<8xi32>, i32> {
  %c7 = arith.constant 7 : i32
  %c77 = arith.constant 77 : i32
  %c0 = arith.constant 0 : i32
  %0 = fir.zero_bits tuple<!fir.array<8xi32>, i32>
  %1 = fir.undefined !fir.array<8xi32>
  %2 = fir.insert_value %1, %c7, [0 : index] : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %3 = fir.insert_value %2, %c77, [1 : index] : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %4 = fir.insert_on_range %3, %c0 from (2) to (7) : (!fir.array<8xi32>, i32) -> !fir.array<8xi32>
  %5 = fir.insert_value %0, %4, [0 : index] : (tuple<!fir.array<8xi32>, i32>, !fir.array<8xi32>) -> tuple<!fir.array<8xi32>, i32>
  fir.has_value %5 : tuple<!fir.array<8xi32>, i32>
}

// CHECK: llvm.mlir.global external @common_uninit_scalar() {{.*}} : !llvm.struct<(array<8 x i32>, i32)> {
// CHECK:   %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(array<8 x i32>, i32)>
// CHECK:   %[[CST0:.*]] = llvm.mlir.constant(dense<[7, 77, 0, 0, 0, 0, 0, 0]> : tensor<8xi32>) : !llvm.array<8 x i32>
// CHECK:   %[[INS0:.*]] = llvm.insertvalue %[[CST0]], %[[UNDEF]][0] : !llvm.struct<(array<8 x i32>, i32)>
// CHECK:   %[[CST1:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK:   %[[INS1:.*]] = llvm.insertvalue %[[CST1]], %[[INS0]][1] : !llvm.struct<(array<8 x i32>, i32)>
// CHECK:   llvm.return %[[INS1]] : !llvm.struct<(array<8 x i32>, i32)>
// CHECK: }

// -----

// A COMMON block where an entire array member is left uninitialized: the
// fir.zero_bits root zero-initializes it to a dense zero constant.
fir.global @common_uninit_array : tuple<!fir.array<4xi32>, !fir.array<2xi32>> {
  %c1 = arith.constant 1 : i32
  %0 = fir.zero_bits tuple<!fir.array<4xi32>, !fir.array<2xi32>>
  %1 = fir.undefined !fir.array<4xi32>
  %2 = fir.insert_on_range %1, %c1 from (0) to (3) : (!fir.array<4xi32>, i32) -> !fir.array<4xi32>
  %3 = fir.insert_value %0, %2, [0 : index] : (tuple<!fir.array<4xi32>, !fir.array<2xi32>>, !fir.array<4xi32>) -> tuple<!fir.array<4xi32>, !fir.array<2xi32>>
  fir.has_value %3 : tuple<!fir.array<4xi32>, !fir.array<2xi32>>
}

// CHECK: llvm.mlir.global external @common_uninit_array() {{.*}} : !llvm.struct<(array<4 x i32>, array<2 x i32>)> {
// CHECK:   %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK:   %[[CST0:.*]] = llvm.mlir.constant(dense<1> : tensor<4xi32>) : !llvm.array<4 x i32>
// CHECK:   %[[INS0:.*]] = llvm.insertvalue %[[CST0]], %[[UNDEF]][0] : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK:   %[[CST1:.*]] = llvm.mlir.constant(dense<0> : tensor<2xi32>) : !llvm.array<2 x i32>
// CHECK:   %[[INS1:.*]] = llvm.insertvalue %[[CST1]], %[[INS0]][1] : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK:   llvm.return %[[INS1]] : !llvm.struct<(array<4 x i32>, array<2 x i32>)>
// CHECK: }
