// RUN: fir-opt --simplify-fir-operations=prefer-inline-implementation=true --canonicalize %s | FileCheck %s

// Use create_box so the inline check, rather than is_contiguous_box
// canonicalization, determines the result. All descriptors have non-unit stride.

// CHECK-LABEL: func.func @empty(
// CHECK-NEXT:    %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT:    return %[[TRUE]], %[[TRUE]] : i1, i1
func.func @empty(%base: !fir.ref<!fir.array<?xf32>>) -> (i1, i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %box = fir.create_box %base lbs(%c1) extents(%c0) strides(%c8) : (!fir.ref<!fir.array<?xf32>>, index, index, index) -> !fir.box<!fir.array<?xf32>>
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<?xf32>>) -> i1
  %inner = fir.is_contiguous_box %box innermost : (!fir.box<!fir.array<?xf32>>) -> i1
  return %whole, %inner : i1, i1
}

// CHECK-LABEL: func.func @singleton(
// CHECK-NEXT:    %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT:    return %[[TRUE]], %[[TRUE]] : i1, i1
func.func @singleton(%base: !fir.ref<!fir.array<?xf32>>) -> (i1, i1) {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %box = fir.create_box %base lbs(%c1) extents(%c1) strides(%c8) : (!fir.ref<!fir.array<?xf32>>, index, index, index) -> !fir.box<!fir.array<?xf32>>
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<?xf32>>) -> i1
  %inner = fir.is_contiguous_box %box innermost : (!fir.box<!fir.array<?xf32>>) -> i1
  return %whole, %inner : i1, i1
}

// CHECK-LABEL: func.func @two_elements(
// CHECK-NEXT:    %[[FALSE:.*]] = arith.constant false
// CHECK-NEXT:    return %[[FALSE]], %[[FALSE]] : i1, i1
func.func @two_elements(%base: !fir.ref<!fir.array<?xf32>>) -> (i1, i1) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %box = fir.create_box %base lbs(%c1) extents(%c2) strides(%c8) : (!fir.ref<!fir.array<?xf32>>, index, index, index) -> !fir.box<!fir.array<?xf32>>
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<?xf32>>) -> i1
  %inner = fir.is_contiguous_box %box innermost : (!fir.box<!fir.array<?xf32>>) -> i1
  return %whole, %inner : i1, i1
}

// CHECK-LABEL: func.func @singleton_innermost(
// CHECK-NEXT:    %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT:    return %[[TRUE]] : i1
func.func @singleton_innermost(%base: !fir.ref<!fir.array<?x?xf32>>) -> i1 {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %box = fir.create_box %base lbs(%c1, %c1) extents(%c1, %c2) strides(%c8, %c8) : (!fir.ref<!fir.array<?x?xf32>>, index, index, index, index, index, index) -> !fir.box<!fir.array<?x?xf32>>
  %inner = fir.is_contiguous_box %box innermost : (!fir.box<!fir.array<?x?xf32>>) -> i1
  return %inner : i1
}

// A descriptor may give a nonzero stride to zero-length character elements.
// The elements still occupy zero bytes, even when the extent is greater than one.
// CHECK-LABEL: func.func @zero_length_elements(
// CHECK-NEXT:    %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT:    return %[[TRUE]] : i1
func.func @zero_length_elements(%box: !fir.box<!fir.array<?x!fir.char<1,0>>>) -> i1 {
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<?x!fir.char<1,0>>>) -> i1
  return %whole : i1
}
