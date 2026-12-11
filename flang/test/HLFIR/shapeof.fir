// Test hlfir.shape_of operation parse, verify (no errors), and unparse
// RUN: fir-opt %s | fir-opt | FileCheck --check-prefix CHECK --check-prefix CHECK-ALL %s

// Test canonicalization
// RUN: fir-opt %s --canonicalize | FileCheck --check-prefix CHECK-CANON --check-prefix CHECK-ALL %s

func.func @shapeof(%arg0: !hlfir.expr<2x2xi32>) -> !fir.shape<2> {
  %shape = hlfir.shape_of %arg0 : (!hlfir.expr<2x2xi32>) -> !fir.shape<2>
  return %shape : !fir.shape<2>
}
// CHECK-ALL-LABEL: func.func @shapeof
// CHECK-ALL:          %[[EXPR:.*]]: !hlfir.expr<2x2xi32>

// CHECK-NEXT:       %[[SHAPE:.*]] = hlfir.shape_of %[[EXPR]] : (!hlfir.expr<2x2xi32>) -> !fir.shape<2>

// CHECK-CANON-NEXT: %[[C2:.*]] = arith.constant 2 : index
// CHECK-CANON-NEXT: %[[SHAPE:.*]] = fir.shape %[[C2]], %[[C2]] : (index, index) -> !fir.shape<2>

// CHECK-ALL-NEXT:   return %[[SHAPE]]

// no canonicalization of expressions with unknown extents
func.func @shapeof2(%arg0: !hlfir.expr<?x2xi32>) -> !fir.shape<2> {
  %shape = hlfir.shape_of %arg0 : (!hlfir.expr<?x2xi32>) -> !fir.shape<2>
  return %shape : !fir.shape<2>
}
// CHECK-ALL-LABEL: func.func @shapeof2
// CHECK-ALL:          %[[EXPR:.*]]: !hlfir.expr<?x2xi32>
// CHECK-ALL-NEXT:   %[[SHAPE:.*]] = hlfir.shape_of %[[EXPR]] : (!hlfir.expr<?x2xi32>) -> !fir.shape<2>
// CHECK-ALL-NEXT:   return %[[SHAPE]]

// Checks hlfir.elemental -> hlfir.shape_of folding
func.func @shapeof_fold1(%extent: index) -> !fir.shape<1> {
  %shape1 = fir.shape %extent : (index) -> !fir.shape<1>
  %elem = hlfir.elemental %shape1 : (!fir.shape<1>) -> !hlfir.expr<?xindex> {
    hlfir.yield_element %extent : index
  }
  %shape2 = hlfir.shape_of %elem : (!hlfir.expr<?xindex>) -> !fir.shape<1>
  return %shape2 : !fir.shape<1>
}
// CHECK-ALL-LABEL:   func.func @shapeof_fold1(
// CHECK-ALL-SAME:        %[[VAL_0:.*]]: index) -> !fir.shape<1> {
// CHECK-CANON-NEXT:    %[[VAL_1:.*]] = fir.shape %[[VAL_0]] : (index) -> !fir.shape<1>
// CHECK-CANON-NEXT:    %[[VAL_2:.*]] = hlfir.elemental %[[VAL_1]] : (!fir.shape<1>) -> !hlfir.expr<?xindex> {
// CHECK-CANON-NEXT:      hlfir.yield_element %[[VAL_0]] : index
// CHECK-CANON-NEXT:    }
// CHECK-CANON-NEXT:    return %[[VAL_1]] : !fir.shape<1>
// CHECK-CANON-NEXT:  }

// Checks hlfir.eval_in_mem -> hlfir.shape_of folding
func.func private @shapeof_fold2_callee(index) -> !fir.array<?xf32>
func.func @shapeof_fold2(%extent: index) -> !fir.shape<1> {
  %shape1 = fir.shape %extent : (index) -> !fir.shape<1>
  %eval = hlfir.eval_in_mem shape %shape1 : (!fir.shape<1>) -> !hlfir.expr<?xf32> {
  ^bb0(%arg0: !fir.ref<!fir.array<?xf32>>):
    %res = fir.call @shapeof_fold2_callee(%extent) : (index) -> !fir.array<?xf32>
    fir.save_result %res to %arg0(%shape1) : !fir.array<?xf32>, !fir.ref<!fir.array<?xf32>>, !fir.shape<1>
  }
  %shape2 = hlfir.shape_of %eval : (!hlfir.expr<?xf32>) -> !fir.shape<1>
  hlfir.destroy %eval : !hlfir.expr<?xf32>
  return %shape2 : !fir.shape<1>
}
// CHECK-ALL-LABEL:   func.func @shapeof_fold2(
// CHECK-ALL-SAME:        %[[VAL_0:.*]]: index) -> !fir.shape<1> {
// CHECK-CANON-NEXT:    %[[VAL_1:.*]] = fir.shape %[[VAL_0]] : (index) -> !fir.shape<1>
// CHECK-CANON-NEXT:    %[[VAL_2:.*]] = hlfir.eval_in_mem shape %[[VAL_1]] : (!fir.shape<1>) -> !hlfir.expr<?xf32> {
// CHECK-CANON-NEXT:    ^bb0(%[[VAL_3:.*]]: !fir.ref<!fir.array<?xf32>>):
// CHECK-CANON-NEXT:      %[[VAL_4:.*]] = fir.call @shapeof_fold2_callee(%[[VAL_0]]) : (index) -> !fir.array<?xf32>
// CHECK-CANON-NEXT:      fir.save_result %[[VAL_4]] to %[[VAL_3]](%[[VAL_1]]) : !fir.array<?xf32>, !fir.ref<!fir.array<?xf32>>, !fir.shape<1>
// CHECK-CANON-NEXT:    }
// CHECK-CANON-NEXT:    hlfir.destroy %[[VAL_2]] : !hlfir.expr<?xf32>
// CHECK-CANON-NEXT:    return %[[VAL_1]] : !fir.shape<1>
// CHECK-CANON-NEXT:  }
