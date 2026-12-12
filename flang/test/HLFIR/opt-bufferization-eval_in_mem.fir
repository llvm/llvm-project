// RUN: fir-opt --opt-bufferization %s | FileCheck %s

// Fortran F2023 15.5.2.14 point 4. ensures that _QPfoo cannot access _QFtestEx
// and the temporary storage for the result can be avoided.
func.func @_QPtest(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtestEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg1: !fir.ref<!fir.array<10xf32>>):
    %4 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %4 to %arg1(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  hlfir.assign %3 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %3 : !hlfir.expr<10xf32>
  return
}
func.func private @_QPfoo() -> !fir.array<10xf32>

// CHECK-LABEL: func.func @_QPtest(
// CHECK-SAME:                     %[[VAL_0:.*]]: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}) {
// CHECK:         %[[VAL_1:.*]] = arith.constant 10 : index
// CHECK:         %[[VAL_2:.*]] = fir.dummy_scope : !fir.dscope
// CHECK:         %[[VAL_3:.*]] = fir.shape %[[VAL_1]] : (index) -> !fir.shape<1>
// CHECK:         %[[VAL_4:.*]]:2 = hlfir.declare %[[VAL_0]](%[[VAL_3]]) dummy_scope %[[VAL_2]] uniq_name("_QFtestEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
// CHECK:         %[[VAL_5:.*]] = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
// CHECK:         fir.save_result %[[VAL_5]] to %[[VAL_4]]#0(%[[VAL_3]]) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
// CHECK:         return
// CHECK:       }


// Temporary storage cannot be avoided in this case since
// _QFnegative_test_is_targetEx has the TARGET attribute.
func.func @_QPnegative_test_is_target(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x", fir.target}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_is_targetEx") fortran_attrs<target> : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg1: !fir.ref<!fir.array<10xf32>>):
    %4 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %4 to %arg1(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  hlfir.assign %3 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %3 : !hlfir.expr<10xf32>
  return
}
// CHECK-LABEL: func.func @_QPnegative_test_is_target(
// CHECK-SAME:                                        %[[VAL_0:.*]]: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x", fir.target}) {
// CHECK:         %[[VAL_2:.*]] = arith.constant false
// CHECK:         %[[VAL_3:.*]] = arith.constant 10 : index
// CHECK:         %[[VAL_4:.*]] = fir.alloca !fir.array<10xf32>
// CHECK:         %[[VAL_7:.*]]:2 = hlfir.declare %[[VAL_0]]{{.*}}
// CHECK:         %[[VAL_8:.*]]:2 = hlfir.declare %[[VAL_4]]{{.*}}
// CHECK:         %[[VAL_9:.*]] = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
// CHECK:         fir.save_result %[[VAL_9]] to %[[VAL_8]]#1{{.*}}
// CHECK:         %[[VAL_10:.*]] = hlfir.as_expr %[[VAL_8]]#0 move %[[VAL_2]] : (!fir.ref<!fir.array<10xf32>>, i1) -> !hlfir.expr<10xf32>
// CHECK:         hlfir.assign %[[VAL_10]] to %[[VAL_7]]#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
// CHECK:         hlfir.destroy %[[VAL_10]] : !hlfir.expr<10xf32>
// CHECK:         return
// CHECK:       }

// A hlfir.shape_of user of the eval_in_mem (such as the one left behind by
// SeparateAllocatableAssign when sizing a reallocation) must not block the
// in-place rewrite: it is redirected to the eval_in_mem shape operand.
func.func @_QPtest_shape_of_user(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<index>) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtestEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %4 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %4 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %shp = hlfir.shape_of %3 : (!hlfir.expr<10xf32>) -> !fir.shape<1>
  %ext = hlfir.get_extent %shp dim(0) : (!fir.shape<1>) -> index
  hlfir.assign %3 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %3 : !hlfir.expr<10xf32>
  fir.store %ext to %arg1 : !fir.ref<index>
  return
}
// CHECK-LABEL: func.func @_QPtest_shape_of_user(
// CHECK:         %[[SHAPE:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
// The shape_of is redirected to the eval_in_mem shape operand...
// CHECK:         hlfir.get_extent %[[SHAPE]]
// ...and the result is still evaluated directly into the LHS (no temporary).
// CHECK:         %[[CALL:.*]] = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
// CHECK:         fir.save_result %[[CALL]] to %{{.*}}#0(%[[SHAPE]])
// CHECK-NOT:     hlfir.eval_in_mem
// CHECK-NOT:     hlfir.shape_of

// A sibling internal call may read the captured assignment destination.
// Keep a separate result buffer until the call has finished.
fir.global internal @_QFcapturedEa : !fir.array<3xi32>

func.func private @_QFcapturedPacc() attributes {fir.host_symbol = @_QPcaptured} {
  %c3 = arith.constant 3 : index
  %shape = fir.shape %c3 : (index) -> !fir.shape<1>
  %addr = fir.address_of(@_QFcapturedEa) : !fir.ref<!fir.array<3xi32>>
  %a:2 = hlfir.declare %addr(%shape) uniq_name("_QFcapturedEa") fortran_attrs<internal_assoc> : (!fir.ref<!fir.array<3xi32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3xi32>>, !fir.ref<!fir.array<3xi32>>)
  %expr = hlfir.eval_in_mem shape %shape : (!fir.shape<1>) -> !hlfir.expr<3xi32> {
  ^bb0(%result: !fir.ref<!fir.array<3xi32>>):
    %value = fir.call @_QFcapturedPg() : () -> !fir.array<3xi32>
    fir.save_result %value to %result(%shape) : !fir.array<3xi32>, !fir.ref<!fir.array<3xi32>>, !fir.shape<1>
  }
  hlfir.assign %expr to %a#0 : !hlfir.expr<3xi32>, !fir.ref<!fir.array<3xi32>>
  hlfir.destroy %expr : !hlfir.expr<3xi32>
  return
}
func.func private @_QFcapturedPg() -> !fir.array<3xi32> attributes {fir.host_symbol = @_QPcaptured}

// CHECK-LABEL: func.func private @_QFcapturedPacc()
// CHECK-DAG: %[[A:[^ ]+]]:2 = hlfir.declare {{.*}}uniq_name("_QFcapturedEa") fortran_attrs<internal_assoc>
// CHECK-DAG: %[[TMP:[^ ]+]] = fir.alloca !fir.array<3xi32>
// CHECK: %[[T:[^ ]+]]:2 = hlfir.declare %[[TMP]]
// CHECK: %[[RESULT:[^ ]+]] = fir.call @_QFcapturedPg()
// CHECK: fir.save_result %[[RESULT]] to %[[T]]#1
// CHECK: %[[EXPR:[^ ]+]] = hlfir.as_expr %[[T]]#0
// CHECK: hlfir.assign %[[EXPR]] to %[[A]]#0
// CHECK: return

// Scalar character evaluated in place when the LHS has the same length.
func.func @_QPtest_scalar_char(%i: index) {
  %c8 = arith.constant 8 : index
  %c10 = arith.constant 10 : index
  %s = fir.shape %c10 : (index) -> !fir.shape<1>
  %0 = fir.address_of(@_QFtest_scalar_charEch) : !fir.ref<!fir.array<10x!fir.char<1,8>>>
  %ch:2 = hlfir.declare %0(%s) typeparams %c8 uniq_name("_QFtest_scalar_charEch") : (!fir.ref<!fir.array<10x!fir.char<1,8>>>, !fir.shape<1>, index) -> (!fir.ref<!fir.array<10x!fir.char<1,8>>>, !fir.ref<!fir.array<10x!fir.char<1,8>>>)
  %1 = fir.address_of(@_QFtest_scalar_charEk8) : !fir.ref<!fir.array<10xi64>>
  %k8:2 = hlfir.declare %1(%s) uniq_name("_QFtest_scalar_charEk8") : (!fir.ref<!fir.array<10xi64>>, !fir.shape<1>) -> (!fir.ref<!fir.array<10xi64>>, !fir.ref<!fir.array<10xi64>>)
  %src = hlfir.designate %k8#0 (%i) : (!fir.ref<!fir.array<10xi64>>, index) -> !fir.ref<i64>
  %e = hlfir.eval_in_mem typeparams %c8 : (index) -> !hlfir.expr<!fir.char<1,8>> {
  ^bb0(%mem: !fir.ref<!fir.char<1,8>>):
    %sb = fir.convert %src : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
    %db = fir.convert %mem : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
    fir.copy %sb to %db no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
  }
  %lhs = hlfir.designate %ch#0 (%i) typeparams %c8 : (!fir.ref<!fir.array<10x!fir.char<1,8>>>, index, index) -> !fir.ref<!fir.char<1,8>>
  hlfir.assign %e to %lhs : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.char<1,8>>
  hlfir.destroy %e : !hlfir.expr<!fir.char<1,8>>
  return
}
fir.global internal @_QFtest_scalar_charEch : !fir.array<10x!fir.char<1,8>>
fir.global internal @_QFtest_scalar_charEk8 : !fir.array<10xi64>
// CHECK-LABEL: func.func @_QPtest_scalar_char(
// CHECK-NOT:     hlfir.eval_in_mem
// CHECK:         %[[SRC:.*]] = hlfir.designate %{{.*}} (%{{.*}}) : (!fir.ref<!fir.array<10xi64>>, index) -> !fir.ref<i64>
// CHECK:         %[[LHS:.*]] = hlfir.designate %{{.*}} (%{{.*}}) typeparams %{{.*}} : (!fir.ref<!fir.array<10x!fir.char<1,8>>>, index, index) -> !fir.ref<!fir.char<1,8>>
// CHECK:         %[[SB:.*]] = fir.convert %[[SRC]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// CHECK:         %[[DB:.*]] = fir.convert %[[LHS]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// CHECK:         fir.copy %[[SB]] to %[[DB]] no_overlap
// CHECK-NOT:     hlfir.assign
// CHECK:         return

// The LHS cannot be used to evaluate the character in place when the
// assignment pads the RHS.
func.func @_QPtest_scalar_char_different_length(%i: index) {
  %c8 = arith.constant 8 : index
  %c10 = arith.constant 10 : index
  %s = fir.shape %c10 : (index) -> !fir.shape<1>
  %0 = fir.address_of(@_QFtest_scalar_char_different_lengthEch) : !fir.ref<!fir.array<10x!fir.char<1,10>>>
  %ch:2 = hlfir.declare %0(%s) typeparams %c10 uniq_name("_QFtest_scalar_char_different_lengthEch") : (!fir.ref<!fir.array<10x!fir.char<1,10>>>, !fir.shape<1>, index) -> (!fir.ref<!fir.array<10x!fir.char<1,10>>>, !fir.ref<!fir.array<10x!fir.char<1,10>>>)
  %1 = fir.address_of(@_QFtest_scalar_char_different_lengthEk8) : !fir.ref<!fir.array<10xi64>>
  %k8:2 = hlfir.declare %1(%s) uniq_name("_QFtest_scalar_char_different_lengthEk8") : (!fir.ref<!fir.array<10xi64>>, !fir.shape<1>) -> (!fir.ref<!fir.array<10xi64>>, !fir.ref<!fir.array<10xi64>>)
  %src = hlfir.designate %k8#0 (%i) : (!fir.ref<!fir.array<10xi64>>, index) -> !fir.ref<i64>
  %e = hlfir.eval_in_mem typeparams %c8 : (index) -> !hlfir.expr<!fir.char<1,8>> {
  ^bb0(%mem: !fir.ref<!fir.char<1,8>>):
    %sb = fir.convert %src : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
    %db = fir.convert %mem : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
    fir.copy %sb to %db no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
  }
  %lhs = hlfir.designate %ch#0 (%i) typeparams %c10 : (!fir.ref<!fir.array<10x!fir.char<1,10>>>, index, index) -> !fir.ref<!fir.char<1,10>>
  hlfir.assign %e to %lhs : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.char<1,10>>
  hlfir.destroy %e : !hlfir.expr<!fir.char<1,8>>
  return
}
fir.global internal @_QFtest_scalar_char_different_lengthEch : !fir.array<10x!fir.char<1,10>>
fir.global internal @_QFtest_scalar_char_different_lengthEk8 : !fir.array<10xi64>
// CHECK-LABEL: func.func @_QPtest_scalar_char_different_length(
// CHECK:         %[[TMP:.*]] = fir.alloca !fir.char<1,8> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[TMP]]
// CHECK:         fir.copy
// CHECK:         %[[EXPR:.*]] = hlfir.as_expr %[[DECL]]#0
// CHECK:         hlfir.assign %[[EXPR]] to %{{.*}} : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.char<1,10>>

// A scalar assigned to an array cannot be evaluated in place.
func.func @_QPtest_scalar_to_array() {
  %c8 = arith.constant 8 : index
  %c10 = arith.constant 10 : index
  %s = fir.shape %c10 : (index) -> !fir.shape<1>
  %0 = fir.address_of(@_QFtest_scalar_to_arrayEch) : !fir.ref<!fir.array<10x!fir.char<1,8>>>
  %ch:2 = hlfir.declare %0(%s) typeparams %c8 uniq_name("_QFtest_scalar_to_arrayEch") : (!fir.ref<!fir.array<10x!fir.char<1,8>>>, !fir.shape<1>, index) -> (!fir.ref<!fir.array<10x!fir.char<1,8>>>, !fir.ref<!fir.array<10x!fir.char<1,8>>>)
  %1 = fir.address_of(@_QFtest_scalar_to_arrayEk8) : !fir.ref<i64>
  %k8:2 = hlfir.declare %1 uniq_name("_QFtest_scalar_to_arrayEk8") : (!fir.ref<i64>) -> (!fir.ref<i64>, !fir.ref<i64>)
  %e = hlfir.eval_in_mem typeparams %c8 : (index) -> !hlfir.expr<!fir.char<1,8>> {
  ^bb0(%mem: !fir.ref<!fir.char<1,8>>):
    %sb = fir.convert %k8#0 : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
    %db = fir.convert %mem : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
    fir.copy %sb to %db no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
  }
  hlfir.assign %e to %ch#0 : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.array<10x!fir.char<1,8>>>
  hlfir.destroy %e : !hlfir.expr<!fir.char<1,8>>
  return
}
fir.global internal @_QFtest_scalar_to_arrayEch : !fir.array<10x!fir.char<1,8>>
fir.global internal @_QFtest_scalar_to_arrayEk8 : i64
// CHECK-LABEL: func.func @_QPtest_scalar_to_array(
// CHECK:         %[[TMP:.*]] = fir.alloca !fir.char<1,8> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         %[[DECL:.*]]:2 = hlfir.declare %[[TMP]]
// CHECK:         fir.copy
// CHECK:         %[[EXPR:.*]] = hlfir.as_expr %[[DECL]]#0
// CHECK:         hlfir.assign %[[EXPR]] to %{{.*}} : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.array<10x!fir.char<1,8>>>
