// RUN: fir-opt --function-attr="set-nocapture=true" %s | FileCheck %s

// If a function has a body and is not bind(c), and if the dummy argument doesn't have the target,
// asynchronous, volatile, or pointer attribute, then add llvm.nocapture to the dummy argument.

func.func @_QParg_nocapture(%arg0: !fir.ref<i32> {fir.bindc_name = "tar", fir.target}, %arg1: !fir.ref<i32> {fir.asynchronous, fir.bindc_name = "asynch"}, %arg2: !fir.ref<i32> {fir.bindc_name = "vol", fir.volatile}, %arg3: !fir.ref<!fir.box<!fir.ptr<i32>>> {fir.bindc_name = "ptr"}, %arg4: !fir.ref<i32> {fir.bindc_name = "nocap"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFarg_nocaptureEtar") fortran_attrs<target> : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    %2 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFarg_nocaptureEasynch") fortran_attrs<asynchronous> : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    %3 = fir.declare %arg2 dummy_scope %0 uniq_name("_QFarg_nocaptureEvol") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    %4 = fir.declare %arg3 dummy_scope %0 uniq_name("_QFarg_nocaptureEptr") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.ptr<i32>>>
    %5 = fir.declare %arg4 dummy_scope %0 uniq_name("_QFarg_nocaptureEnocap") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    return
}
// CHECK-LABEL: func.func @_QParg_nocapture(
// CHECK-SAME:                                 %[[ARG0:.*]]: !fir.ref<i32> {fir.bindc_name = "tar", fir.target},
// CHECK-SAME:                                 %[[ARG1:.*]]: !fir.ref<i32> {fir.asynchronous, fir.bindc_name = "asynch"},
// CHECK-SAME:                                 %[[ARG2:.*]]: !fir.ref<i32> {fir.bindc_name = "vol", fir.volatile},
// CHECK-SAME:                                 %[[ARG3:.*]]: !fir.ref<!fir.box<!fir.ptr<i32>>> {fir.bindc_name = "ptr", llvm.nocapture},
// CHECK-SAME:                                 %[[ARG4:.*]]: !fir.ref<i32> {fir.bindc_name = "nocap", llvm.nocapture}) {
// CHECK:    return
// CHECK-NEXT: }

func.func @arg_nocapture_bindc(%arg0: !fir.ref<i32> {fir.bindc_name = "tar", fir.target}, %arg1: !fir.ref<i32> {fir.bindc_name = "nocap"}) attributes {fir.bindc_name = "arg_nocapture_bindc", fir.proc_attrs = #fir.proc_attrs<bind_c>} {
    %0 = fir.dummy_scope : !fir.dscope
    %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFarg_nocapture_bindcEtar") fortran_attrs<target> : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    %2 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFarg_nocapture_bindcEnocap") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    return
}
// CHECK-LABEL: func.func @arg_nocapture_bindc(
// CHECK-NOT:  llvm.nocapture


// If a function declaration is from a module and is not bind(c), and if the dummy argument doesn't have
// the target, asynchronous, volatile, or pointer attribute, then add llvm.nocapture to the dummy argument.

func.func private @_QMarg_modPcheck_args(!fir.ref<i32> {fir.target}, !fir.ref<i32> {fir.asynchronous}, !fir.ref<i32> {fir.volatile}, !fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.ref<i32>, !fir.boxchar<1>, !fir.ref<complex<f32>>)
// CHECK-LABEL: func.func private @_QMarg_modPcheck_args(
// CHECK-SAME:                                 !fir.ref<i32> {fir.target},
// CHECK-SAME:                                 !fir.ref<i32> {fir.asynchronous},
// CHECK-SAME:                                 !fir.ref<i32> {fir.volatile},
// CHECK-SAME:                                 !fir.ref<!fir.box<!fir.ptr<i32>>> {llvm.nocapture},
// CHECK-SAME:                                 !fir.ref<i32> {llvm.nocapture},
// CHECK-SAME:                                 !fir.boxchar<1>,
// CHECK-SAME:                                 !fir.ref<complex<f32>> {llvm.nocapture})

// Test !fir.box arguments:
// CHECK-LABEL:   func.func private @test_box(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {llvm.nocapture}) {
func.func private @test_box(%arg0: !fir.box<i32>) {
  return
}

// CHECK-LABEL:   func.func private @test_box_target(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {fir.target, llvm.nocapture}) {
func.func private @test_box_target(%arg0: !fir.box<i32> {fir.target}) {
  return
}

// CHECK-LABEL:   func.func private @test_box_volatile(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {fir.volatile, llvm.nocapture}) {
func.func private @test_box_volatile(%arg0: !fir.box<i32> {fir.volatile}) {
  return
}

// CHECK-LABEL:   func.func private @test_box_asynchronous(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {fir.asynchronous, llvm.nocapture}) {
func.func private @test_box_asynchronous(%arg0: !fir.box<i32> {fir.asynchronous}) {
  return
}

// A dummy argument whose address is converted to an integer (the LOC
// extension) is captured: do not add llvm.nocapture to it. Converting the
// value loaded from the dummy does not capture it.
// CHECK-LABEL:   func.func @_QPloc_direct(
// CHECK-SAME:      %{{.*}}: !fir.ref<i32> {fir.bindc_name = "a"},
// CHECK-SAME:      %{{.*}}: !fir.ref<i32> {fir.bindc_name = "b", llvm.nocapture}) -> i64 {
func.func @_QPloc_direct(%arg0: !fir.ref<i32> {fir.bindc_name = "a"}, %arg1: !fir.ref<i32> {fir.bindc_name = "b"}) -> i64 {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFloc_directEa") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFloc_directEb") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.convert %1 : (!fir.ref<i32>) -> i64
  %4 = fir.load %2 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> i64
  %6 = arith.addi %3, %5 : i64
  return %6 : i64
}

// The address reaches the integer conversion through a box.
// CHECK-LABEL:   func.func @_QPloc_box(
// CHECK-SAME:      %{{.*}}: !fir.ref<!fir.array<3xi32>> {fir.bindc_name = "a"}) -> i64 {
func.func @_QPloc_box(%arg0: !fir.ref<!fir.array<3xi32>> {fir.bindc_name = "a"}) -> i64 {
  %c3 = arith.constant 3 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c3 : (index) -> !fir.shape<1>
  %2 = fir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFloc_boxEa") : (!fir.ref<!fir.array<3xi32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<3xi32>>
  %3 = fir.embox %2(%1) : (!fir.ref<!fir.array<3xi32>>, !fir.shape<1>) -> !fir.box<!fir.array<3xi32>>
  %4 = fir.box_addr %3 : (!fir.box<!fir.array<3xi32>>) -> !fir.ref<!fir.array<3xi32>>
  %5 = fir.convert %4 : (!fir.ref<!fir.array<3xi32>>) -> i64
  return %5 : i64
}
