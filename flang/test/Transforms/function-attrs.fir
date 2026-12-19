// RUN: fir-opt --function-attr="set-nocapture=true" %s | FileCheck %s

// If a function has a body and is not bind(c), and if the dummy argument doesn't have the target,
// asynchronous, or volatile attribute, then add llvm.captures = #llvm.captures<address> to the
// dummy argument: its provenance is not captured, but its address may be (LOC extension).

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
// CHECK-SAME:                                 %[[ARG3:.*]]: !fir.ref<!fir.box<!fir.ptr<i32>>> {fir.bindc_name = "ptr", llvm.captures = #llvm.captures<address>},
// CHECK-SAME:                                 %[[ARG4:.*]]: !fir.ref<i32> {fir.bindc_name = "nocap", llvm.captures = #llvm.captures<address>}) {
// CHECK:    return
// CHECK-NEXT: }

func.func @arg_nocapture_bindc(%arg0: !fir.ref<i32> {fir.bindc_name = "tar", fir.target}, %arg1: !fir.ref<i32> {fir.bindc_name = "nocap"}) attributes {fir.bindc_name = "arg_nocapture_bindc", fir.proc_attrs = #fir.proc_attrs<bind_c>} {
    %0 = fir.dummy_scope : !fir.dscope
    %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFarg_nocapture_bindcEtar") fortran_attrs<target> : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    %2 = fir.declare %arg1 dummy_scope %0 uniq_name("_QFarg_nocapture_bindcEnocap") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
    return
}
// CHECK-LABEL: func.func @arg_nocapture_bindc(
// CHECK-NOT:  llvm.captures


// If a function declaration is from a module and is not bind(c), and if the dummy argument doesn't have
// the target, asynchronous, or volatile attribute, then add llvm.captures to the dummy argument.

func.func private @_QMarg_modPcheck_args(!fir.ref<i32> {fir.target}, !fir.ref<i32> {fir.asynchronous}, !fir.ref<i32> {fir.volatile}, !fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.ref<i32>, !fir.boxchar<1>, !fir.ref<complex<f32>>)
// CHECK-LABEL: func.func private @_QMarg_modPcheck_args(
// CHECK-SAME:                                 !fir.ref<i32> {fir.target},
// CHECK-SAME:                                 !fir.ref<i32> {fir.asynchronous},
// CHECK-SAME:                                 !fir.ref<i32> {fir.volatile},
// CHECK-SAME:                                 !fir.ref<!fir.box<!fir.ptr<i32>>> {llvm.captures = #llvm.captures<address>},
// CHECK-SAME:                                 !fir.ref<i32> {llvm.captures = #llvm.captures<address>},
// CHECK-SAME:                                 !fir.boxchar<1>,
// CHECK-SAME:                                 !fir.ref<complex<f32>> {llvm.captures = #llvm.captures<address>})

// The address of the host association tuple and of the result buffer cannot
// be observed: they are not captured.
// CHECK-LABEL:   func.func private @_QFhostPinternal(
// CHECK-SAME:      !fir.ref<i32> {fir.optional, llvm.captures = #llvm.captures<address>},
// CHECK-SAME:      !fir.ref<tuple<!fir.ref<i32>>> {fir.host_assoc, llvm.captures = #llvm.captures<none>})
func.func private @_QFhostPinternal(%arg0: !fir.ref<i32> {fir.optional}, %arg1: !fir.ref<tuple<!fir.ref<i32>>> {fir.host_assoc}) {
  return
}

// CHECK-LABEL:   func.func private @_QPsret(
// CHECK-SAME:      !fir.ref<tuple<f64, f64>> {llvm.align = 4 : i32, llvm.captures = #llvm.captures<none>, llvm.sret = tuple<f64, f64>})
func.func private @_QPsret(%arg0: !fir.ref<tuple<f64, f64>> {llvm.align = 4 : i32, llvm.sret = tuple<f64, f64>}) {
  return
}

// Test !fir.box arguments:
// CHECK-LABEL:   func.func private @test_box(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {llvm.captures = #llvm.captures<none>}) {
func.func private @test_box(%arg0: !fir.box<i32>) {
  return
}

// CHECK-LABEL:   func.func private @test_box_target(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {fir.target, llvm.captures = #llvm.captures<none>}) {
func.func private @test_box_target(%arg0: !fir.box<i32> {fir.target}) {
  return
}

// CHECK-LABEL:   func.func private @test_box_volatile(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {fir.volatile, llvm.captures = #llvm.captures<none>}) {
func.func private @test_box_volatile(%arg0: !fir.box<i32> {fir.volatile}) {
  return
}

// CHECK-LABEL:   func.func private @test_box_asynchronous(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {fir.asynchronous, llvm.captures = #llvm.captures<none>}) {
func.func private @test_box_asynchronous(%arg0: !fir.box<i32> {fir.asynchronous}) {
  return
}

// Only the null test of the address of an OPTIONAL descriptor is observable.
// CHECK-LABEL:   func.func private @test_box_optional(
// CHECK-SAME:      %[[ARG0:.*]]: !fir.box<i32> {fir.optional, llvm.captures = #llvm.captures<address_is_null>}) {
func.func private @test_box_optional(%arg0: !fir.box<i32> {fir.optional}) {
  return
}

// Replace existing capture annotations with the inferred values.
// CHECK-LABEL: func.func @replace_captures(
// CHECK-SAME: !fir.ref<i32> {llvm.captures = #llvm.captures<address>},
// CHECK-SAME: !fir.box<i32> {llvm.captures = #llvm.captures<none>})
func.func @replace_captures(%x: !fir.ref<i32> {llvm.captures = #llvm.captures<none>}, %box: !fir.box<i32> {llvm.captures = #llvm.captures<address>}) {
  return
}
