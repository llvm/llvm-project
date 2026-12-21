// RUN: fir-opt --opt-bufferization %s | FileCheck %s

// Test that the temporary for an hlfir.eval_in_mem consumed element-wise by an
// hlfir.elemental assigned to a variable is avoided: the eval_in_mem is
// evaluated into the variable and the elemental is applied in place.

// x = s * foo(), the variable x cannot be accessed by foo (F2023 15.5.2.14).
func.func @_QPtest(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtestEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFtestEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4 = fir.load %3#0 : !fir.ref<f32>
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %7 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %7 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %6 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %7 = hlfir.apply %5, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %8 = arith.mulf %4, %7 fastmath<contract> : f32
    hlfir.yield_element %8 : f32
  }
  hlfir.assign %6 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}
func.func private @_QPfoo() -> !fir.array<10xf32>

// CHECK-LABEL: func.func @_QPtest(
// CHECK:         %[[X:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) dummy_scope %{{.*}} uniq_name("_QFtestEx")
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         %[[CALL:.*]] = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         fir.save_result %[[CALL]] to %[[X]]#0(%{{.*}}) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         fir.do_loop %[[I:.*]] = %{{.*}} to %{{.*}} step %{{.*}} unordered {
// CHECK:           %[[ELT:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           %[[VAL:.*]] = fir.load %[[ELT]] : !fir.ref<f32>
// CHECK:           %[[RES:.*]] = arith.mulf %{{.*}}, %[[VAL]] fastmath<contract> : f32
// CHECK:           %[[DST:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           hlfir.assign %[[RES]] to %[[DST]] : f32, !fir.ref<f32>
// CHECK:         }
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         return

// x = foo() + x: the elemental reads x, which cannot hold foo() result.
func.func @_QPnegative_test_reads_lhs(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_reads_lhsEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %7 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %7 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %6 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %7 = hlfir.apply %5, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %8 = hlfir.designate %2#0 (%arg2)  : (!fir.ref<!fir.array<10xf32>>, index) -> !fir.ref<f32>
    %9 = fir.load %8 : !fir.ref<f32>
    %10 = arith.addf %7, %9 fastmath<contract> : f32
    hlfir.yield_element %10 : f32
  }
  hlfir.assign %6 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_reads_lhs(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// x has the TARGET attribute: foo() may access x.
func.func @_QPnegative_test_is_target(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x", fir.target}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_is_targetEx") fortran_attrs<target> : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_is_targetEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4 = fir.load %3#0 : !fir.ref<f32>
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %7 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %7 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %6 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %7 = hlfir.apply %5, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %8 = arith.mulf %4, %7 fastmath<contract> : f32
    hlfir.yield_element %8 : f32
  }
  hlfir.assign %6 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_is_target(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// x = s * foo() where the elemental shape is hlfir.shape_of of the eval_in_mem.
func.func @_QPtest_shape_of(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtest_shape_ofEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_shape_ofEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4 = fir.load %3#0 : !fir.ref<f32>
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %7 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %7 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %shape = hlfir.shape_of %5 : (!hlfir.expr<10xf32>) -> !fir.shape<1>
  %6 = hlfir.elemental %shape unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %7 = hlfir.apply %5, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %8 = arith.mulf %4, %7 fastmath<contract> : f32
    hlfir.yield_element %8 : f32
  }
  hlfir.assign %6 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPtest_shape_of(
// CHECK:         %[[X:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) dummy_scope %{{.*}} uniq_name("_QFtest_shape_ofEx")
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.shape_of|hlfir.elemental|fir.alloca}}
// CHECK:         %[[CALL:.*]] = fir.call @_QPfoo()
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.shape_of|hlfir.elemental|fir.alloca}}
// CHECK:         fir.save_result %[[CALL]] to %[[X]]#0(%{{.*}})
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.shape_of|hlfir.elemental|fir.alloca}}
// CHECK:         fir.do_loop %[[I:.*]] =
// CHECK:           %[[ELT:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           %[[VAL:.*]] = fir.load %[[ELT]] : !fir.ref<f32>
// CHECK:           %[[RES:.*]] = arith.mulf %{{.*}}, %[[VAL]] fastmath<contract> : f32
// CHECK:           %[[DST:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           hlfir.assign %[[RES]] to %[[DST]] : f32, !fir.ref<f32>
// CHECK:         }
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.shape_of|hlfir.elemental|fir.alloca}}
// CHECK:         return

// x = s * foo() with a store to an unrelated variable y between the elemental
// and the assignment: x is not accessed there, so foo() is still evaluated
// into x.
func.func @_QPtest_unrelated_store(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}, %arg2: !fir.ref<f32> {fir.bindc_name = "y"}) {
  %c10 = arith.constant 10 : index
  %cst = arith.constant 1.0 : f32
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtest_unrelated_storeEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFtest_unrelated_storeEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4:2 = hlfir.declare %arg2 dummy_scope %0 uniq_name("_QFtest_unrelated_storeEy") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %5 = fir.load %3#0 : !fir.ref<f32>
  %6 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg3: !fir.ref<!fir.array<10xf32>>):
    %9 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %9 to %arg3(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %7 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg3: index):
    %9 = hlfir.apply %6, %arg3 : (!hlfir.expr<10xf32>, index) -> f32
    %10 = arith.mulf %5, %9 fastmath<contract> : f32
    hlfir.yield_element %10 : f32
  }
  hlfir.assign %cst to %4#0 : f32, !fir.ref<f32>
  hlfir.assign %7 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %7 : !hlfir.expr<10xf32>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPtest_unrelated_store(
// CHECK:         %[[X:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) dummy_scope %{{.*}} uniq_name("_QFtest_unrelated_storeEx")
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         %[[CALL:.*]] = fir.call @_QPfoo()
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         fir.save_result %[[CALL]] to %[[X]]#0(%{{.*}}) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>
// CHECK:         fir.do_loop %[[I:.*]] =
// CHECK:           %[[ELT:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           %[[VAL:.*]] = fir.load %[[ELT]] : !fir.ref<f32>
// CHECK:           %[[RES:.*]] = arith.mulf %{{.*}}, %[[VAL]] fastmath<contract> : f32
// CHECK:           %[[DST:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           hlfir.assign %[[RES]] to %[[DST]] : f32, !fir.ref<f32>
// CHECK:         }
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         return

// x = s * foo() with a read of x between the elemental and the assignment: x
// would then hold foo() instead of its old value, so a temporary is needed.
func.func @_QPnegative_test_read_before_assign(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}, %arg2: !fir.ref<f32> {fir.bindc_name = "y"}) {
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_read_before_assignEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_read_before_assignEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4:2 = hlfir.declare %arg2 dummy_scope %0 uniq_name("_QFnegative_test_read_before_assignEy") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %5 = fir.load %3#0 : !fir.ref<f32>
  %6 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg3: !fir.ref<!fir.array<10xf32>>):
    %9 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %9 to %arg3(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %7 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg3: index):
    %9 = hlfir.apply %6, %arg3 : (!hlfir.expr<10xf32>, index) -> f32
    %10 = arith.mulf %5, %9 fastmath<contract> : f32
    hlfir.yield_element %10 : f32
  }
  %8 = hlfir.designate %2#0 (%c1) : (!fir.ref<!fir.array<10xf32>>, index) -> !fir.ref<f32>
  %9 = fir.load %8 : !fir.ref<f32>
  hlfir.assign %9 to %4#0 : f32, !fir.ref<f32>
  hlfir.assign %7 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %7 : !hlfir.expr<10xf32>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_read_before_assign(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// x = s * foo() for an allocatable x: the reallocation of x is expanded between
// the elemental and the assignment, so the assigned variable is defined after
// the elemental and foo() cannot be evaluated into it there.
func.func @_QPnegative_test_lhs_defined_after_elemental(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0 dummy_scope %0 uniq_name("_QFnegative_test_lhs_defined_after_elementalEx") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_lhs_defined_after_elementalEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4 = fir.load %3#0 : !fir.ref<f32>
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %8 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %8 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %6 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %8 = hlfir.apply %5, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %9 = arith.mulf %4, %8 fastmath<contract> : f32
    hlfir.yield_element %9 : f32
  }
  %7 = fir.load %2#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  hlfir.assign %6 to %7 : !hlfir.expr<10xf32>, !fir.box<!fir.heap<!fir.array<?xf32>>>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_lhs_defined_after_elemental(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// x = s * foo() where x is real(8) and foo() returns real(4): the elemental
// converts each element, so the result of foo() cannot be evaluated into x.
func.func @_QPnegative_test_mixed_kinds(%arg0: !fir.ref<!fir.array<10xf64>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f64> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_mixed_kindsEx") : (!fir.ref<!fir.array<10xf64>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf64>>, !fir.ref<!fir.array<10xf64>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_mixed_kindsEs") : (!fir.ref<f64>, !fir.dscope) -> (!fir.ref<f64>, !fir.ref<f64>)
  %4 = fir.load %3#0 : !fir.ref<f64>
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %8 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %8 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %6 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf64> {
  ^bb0(%arg2: index):
    %8 = hlfir.apply %5, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %9 = fir.convert %8 : (f32) -> f64
    %10 = arith.mulf %4, %9 fastmath<contract> : f64
    hlfir.yield_element %10 : f64
  }
  hlfir.assign %6 to %2#0 : !hlfir.expr<10xf64>, !fir.ref<!fir.array<10xf64>>
  hlfir.destroy %6 : !hlfir.expr<10xf64>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_mixed_kinds(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// x(i) = s * foo()(11 - i): the elemental reads the eval_in_mem result at an
// index other than its own, so evaluating foo() into x would overwrite
// elements that are still to be read.
func.func @_QPnegative_test_reverse_index(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %c11 = arith.constant 11 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_reverse_indexEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_reverse_indexEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4 = fir.load %3#0 : !fir.ref<f32>
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %8 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %8 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %6 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %8 = arith.subi %c11, %arg2 : index
    %9 = hlfir.apply %5, %8 : (!hlfir.expr<10xf32>, index) -> f32
    %10 = arith.mulf %4, %9 fastmath<contract> : f32
    hlfir.yield_element %10 : f32
  }
  hlfir.assign %6 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_reverse_index(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// The hlfir.eval_in_mem is in a different block than the elemental and the
// assignment, so the temporary must be kept.
func.func @_QPnegative_test_elemental_in_other_block(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}, %arg2: i1) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_elemental_in_other_blockEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_elemental_in_other_blockEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %4 = fir.load %3#0 : !fir.ref<f32>
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg3: !fir.ref<!fir.array<10xf32>>):
    %8 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %8 to %arg3(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  fir.if %arg2 {
    %6 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
    ^bb0(%arg3: index):
      %8 = hlfir.apply %5, %arg3 : (!hlfir.expr<10xf32>, index) -> f32
      %9 = arith.mulf %4, %8 fastmath<contract> : f32
      hlfir.yield_element %9 : f32
    }
    hlfir.assign %6 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
    hlfir.destroy %6 : !hlfir.expr<10xf32>
  }
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_elemental_in_other_block(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// Same for an hlfir.eval_in_mem that is assigned directly, with the assignment
// in another block.
func.func @_QPnegative_test_assign_in_other_block(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: i1) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_assign_in_other_blockEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %5 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %8 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %8 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  fir.if %arg1 {
    hlfir.assign %5 to %2#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  }
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_assign_in_other_block(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// x = reshape(foo(), [5]) with x(5) and foo() of size 10: the elemental only
// reads the first elements of the hlfir.eval_in_mem, which has more elements
// than x, so it cannot be evaluated into x.
func.func @_QPnegative_test_different_shapes(%arg0: !fir.ref<!fir.array<5xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c5 = arith.constant 5 : index
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c5 : (index) -> !fir.shape<1>
  %2 = fir.shape %c10 : (index) -> !fir.shape<1>
  %3:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_different_shapesEx") : (!fir.ref<!fir.array<5xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<5xf32>>, !fir.ref<!fir.array<5xf32>>)
  %4 = hlfir.eval_in_mem shape %2 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %8 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %8 to %arg2(%2) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %5 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<5xf32> {
  ^bb0(%arg2: index):
    %8 = hlfir.apply %4, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    hlfir.yield_element %8 : f32
  }
  hlfir.assign %5 to %3#0 : !hlfir.expr<5xf32>, !fir.ref<!fir.array<5xf32>>
  hlfir.destroy %5 : !hlfir.expr<5xf32>
  hlfir.destroy %4 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_different_shapes(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// The shapes are different fir.shape operations whose extents are constants of
// different types (so they are not merged into a single value) with the same
// value, so the temporary is still avoided.
func.func @_QPtest_equal_shapes(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %c10_0 = arith.constant 10 : i64
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2 = fir.shape %c10_0 : (i64) -> !fir.shape<1>
  %3:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFtest_equal_shapesEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %4 = hlfir.eval_in_mem shape %2 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %8 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %8 to %arg2(%2) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %5 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %8 = hlfir.apply %4, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    hlfir.yield_element %8 : f32
  }
  hlfir.assign %5 to %3#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>>
  hlfir.destroy %5 : !hlfir.expr<10xf32>
  hlfir.destroy %4 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPtest_equal_shapes(
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         fir.call @_QPfoo()
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca}}
// CHECK:         return

// x = s * foo() with a CONTIGUOUS assumed-shape x. Its declare has a
// fir.shape_shift whose lower bounds are the constant 1, i.e. the default lower
// bounds, so the temporary is avoided.
func.func @_QPtest_contiguous_assumed_shape(%arg0: !fir.box<!fir.array<?xf32>> {fir.bindc_name = "x", fir.contiguous}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.box_addr %arg0 : (!fir.box<!fir.array<?xf32>>) -> !fir.ref<!fir.array<?xf32>>
  %2:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
  %3 = fir.shape_shift %c1, %2#1 : (index, index) -> !fir.shapeshift<1>
  %4:2 = hlfir.declare %1(%3) dummy_scope %0 arg 1 uniq_name("_QFtest_contiguous_assumed_shapeEx") fortran_attrs<contiguous> : (!fir.ref<!fir.array<?xf32>>, !fir.shapeshift<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
  %5:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_contiguous_assumed_shapeEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %6 = fir.load %5#0 : !fir.ref<f32>
  %7 = fir.shape %2#1 : (index) -> !fir.shape<1>
  %8 = hlfir.eval_in_mem shape %7 : (!fir.shape<1>) -> !hlfir.expr<?xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<?xf32>>):
    %11 = fir.call @_QPfoo_dynamic() fastmath<contract> : () -> !fir.array<?xf32>
    fir.save_result %11 to %arg2(%7) : !fir.array<?xf32>, !fir.ref<!fir.array<?xf32>>, !fir.shape<1>
  }
  %9 = hlfir.elemental %7 unordered : (!fir.shape<1>) -> !hlfir.expr<?xf32> {
  ^bb0(%arg2: index):
    %11 = hlfir.apply %8, %arg2 : (!hlfir.expr<?xf32>, index) -> f32
    %12 = arith.mulf %6, %11 fastmath<contract> : f32
    hlfir.yield_element %12 : f32
  }
  hlfir.assign %9 to %4#0 : !hlfir.expr<?xf32>, !fir.box<!fir.array<?xf32>>
  hlfir.destroy %9 : !hlfir.expr<?xf32>
  hlfir.destroy %8 : !hlfir.expr<?xf32>
  return
}
func.func private @_QPfoo_dynamic() -> !fir.array<?xf32>

// CHECK-LABEL: func.func @_QPtest_contiguous_assumed_shape(
// CHECK:         %[[X:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) dummy_scope %{{.*}} arg 1 uniq_name("_QFtest_contiguous_assumed_shapeEx")
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca|fir.allocmem}}
// CHECK:         %[[CALL:.*]] = fir.call @_QPfoo_dynamic() fastmath<contract> : () -> !fir.array<?xf32>
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca|fir.allocmem}}
// CHECK:         fir.save_result %[[CALL]] to %[[X]]#1(%{{.*}}) : !fir.array<?xf32>, !fir.ref<!fir.array<?xf32>>, !fir.shape<1>
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca|fir.allocmem}}
// CHECK:         fir.do_loop %[[I:.*]] = %{{.*}} to %{{.*}} step %{{.*}} unordered {
// CHECK:           %[[ELT:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           %[[VAL:.*]] = fir.load %[[ELT]] : !fir.ref<f32>
// CHECK:           %[[RES:.*]] = arith.mulf %{{.*}}, %[[VAL]] fastmath<contract> : f32
// CHECK:           %[[DST:.*]] = hlfir.designate %[[X]]#0 (%[[I]])
// CHECK:           hlfir.assign %[[RES]] to %[[DST]] : f32, !fir.ref<f32>
// CHECK:         }
// CHECK-NOT:     {{hlfir.eval_in_mem|hlfir.elemental|fir.alloca|fir.allocmem}}
// CHECK:         return

// x = s * foo() with x(0:9): the loads from x would be indexed with the lower
// bound added, which prevents turning the elemental into an in-place update of
// x, so the temporary is kept.
func.func @_QPnegative_test_lower_bounds(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c0 = arith.constant 0 : index
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape_shift %c0, %c10 : (index, index) -> !fir.shapeshift<1>
  %2 = fir.shape %c10 : (index) -> !fir.shape<1>
  %3:2 = hlfir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFnegative_test_lower_boundsEx") : (!fir.ref<!fir.array<10xf32>>, !fir.shapeshift<1>, !fir.dscope) -> (!fir.box<!fir.array<10xf32>>, !fir.ref<!fir.array<10xf32>>)
  %4:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_lower_boundsEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %5 = fir.load %4#0 : !fir.ref<f32>
  %6 = hlfir.eval_in_mem shape %2 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %9 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %9 to %arg2(%2) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %7 = hlfir.elemental %2 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %9 = hlfir.apply %6, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %10 = arith.mulf %5, %9 fastmath<contract> : f32
    hlfir.yield_element %10 : f32
  }
  hlfir.assign %7 to %3#0 : !hlfir.expr<10xf32>, !fir.box<!fir.array<10xf32>>
  hlfir.destroy %7 : !hlfir.expr<10xf32>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_lower_bounds(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()

// x = s * foo() with volatile x: evaluating foo() into x would store its result
// to x before the scaling, an intermediate value that the assignment does not
// store, so the temporary is kept.
func.func @_QPnegative_test_volatile(%arg0: !fir.ref<!fir.array<10xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<f32> {fir.bindc_name = "s"}) {
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c10 : (index) -> !fir.shape<1>
  %2 = fir.volatile_cast %arg0 : (!fir.ref<!fir.array<10xf32>>) -> !fir.ref<!fir.array<10xf32>, volatile>
  %3:2 = hlfir.declare %2(%1) dummy_scope %0 uniq_name("_QFnegative_test_volatileEx") fortran_attrs<volatile> : (!fir.ref<!fir.array<10xf32>, volatile>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<10xf32>, volatile>, !fir.ref<!fir.array<10xf32>, volatile>)
  %4:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFnegative_test_volatileEs") : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %5 = fir.load %4#0 : !fir.ref<f32>
  %6 = hlfir.eval_in_mem shape %1 : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: !fir.ref<!fir.array<10xf32>>):
    %9 = fir.call @_QPfoo() fastmath<contract> : () -> !fir.array<10xf32>
    fir.save_result %9 to %arg2(%1) : !fir.array<10xf32>, !fir.ref<!fir.array<10xf32>>, !fir.shape<1>
  }
  %7 = hlfir.elemental %1 unordered : (!fir.shape<1>) -> !hlfir.expr<10xf32> {
  ^bb0(%arg2: index):
    %9 = hlfir.apply %6, %arg2 : (!hlfir.expr<10xf32>, index) -> f32
    %10 = arith.mulf %5, %9 fastmath<contract> : f32
    hlfir.yield_element %10 : f32
  }
  hlfir.assign %7 to %3#0 : !hlfir.expr<10xf32>, !fir.ref<!fir.array<10xf32>, volatile>
  hlfir.destroy %7 : !hlfir.expr<10xf32>
  hlfir.destroy %6 : !hlfir.expr<10xf32>
  return
}

// CHECK-LABEL: func.func @_QPnegative_test_volatile(
// CHECK:         fir.alloca !fir.array<10xf32> <{bindc_name = ".tmp.expr_result"}>
// CHECK:         fir.call @_QPfoo()
