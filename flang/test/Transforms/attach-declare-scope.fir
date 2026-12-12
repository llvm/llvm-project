// RUN: fir-opt --fir-attach-declare-scope %s | FileCheck %s

// The scope of the function is attached to the declarations that do not declare
// a dummy argument.

// CHECK-LABEL: func.func @simple(
// CHECK:         %[[SCOPE:.*]] = fir.dummy_scope : !fir.dscope
// CHECK:         fir.declare %{{.*}} dummy_scope %[[SCOPE]] arg 1 uniq_name("_QFsimpleEa") :
// CHECK:         fir.declare %{{.*}} scope %[[SCOPE]] uniq_name("_QFsimpleEx") :
// CHECK:         hlfir.declare %{{.*}} scope %[[SCOPE]] uniq_name("_QFsimpleEy") :
// CHECK:         fir.do_loop
// CHECK:           fir.declare %{{.*}} scope %[[SCOPE]] uniq_name("_QFsimpleEloop") :
func.func @simple(%arg0: !fir.ref<f32> {fir.bindc_name = "a"}) {
  %c1 = arith.constant 1 : index
  %scope = fir.dummy_scope : !fir.dscope
  %a = fir.declare %arg0 dummy_scope %scope arg 1 uniq_name("_QFsimpleEa") : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %x = fir.declare %a uniq_name("_QFsimpleEx") : (!fir.ref<f32>) -> !fir.ref<f32>
  %y:2 = hlfir.declare %a uniq_name("_QFsimpleEy") : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
  fir.do_loop %i = %c1 to %c1 step %c1 {
    %l = fir.declare %a uniq_name("_QFsimpleEloop") : (!fir.ref<f32>) -> !fir.ref<f32>
  }
  return
}

// -----

// The declarations that already have a scope are not modified.

// CHECK-LABEL: func.func @has_scope(
// CHECK:         %[[SCOPE:.*]] = fir.dummy_scope : !fir.dscope
// CHECK:         fir.declare %{{.*}} scope %[[SCOPE]] uniq_name("_QFhas_scopeEx") :
// CHECK-NEXT:    return
func.func @has_scope(%arg0: !fir.ref<f32> {fir.bindc_name = "a"}) {
  %scope = fir.dummy_scope : !fir.dscope
  %x = fir.declare %arg0 scope %scope uniq_name("_QFhas_scopeEx") : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  return
}

// -----

// A function that has been inlined into (it has several scopes) is not
// modified: the owner of the declarations cannot be told anymore.

// CHECK-LABEL: func.func @inlined(
// CHECK:         fir.declare %{{.*}} uniq_name("_QFinlinedEx") : (!fir.ref<f32>) -> !fir.ref<f32>
// CHECK:         fir.declare %{{.*}} uniq_name("_QFinlinedEy") : (!fir.ref<f32>) -> !fir.ref<f32>
func.func @inlined(%arg0: !fir.ref<f32> {fir.bindc_name = "a"}) {
  %scope0 = fir.dummy_scope : !fir.dscope
  %x = fir.declare %arg0 uniq_name("_QFinlinedEx") : (!fir.ref<f32>) -> !fir.ref<f32>
  %scope1 = fir.dummy_scope : !fir.dscope
  %y = fir.declare %arg0 uniq_name("_QFinlinedEy") : (!fir.ref<f32>) -> !fir.ref<f32>
  return
}

// -----

// The declarations inside the regions that may be outlined are not modified.

// CHECK-LABEL: func.func @outlinable(
// CHECK:         %[[SCOPE:.*]] = fir.dummy_scope : !fir.dscope
// CHECK:         fir.declare %{{.*}} scope %[[SCOPE]] uniq_name("_QFoutlinableEouter") :
// CHECK:         omp.parallel {
// CHECK:           fir.declare %{{.*}} uniq_name("_QFoutlinableEinner") : (!fir.ref<f32>) -> !fir.ref<f32>
// CHECK:           omp.terminator
func.func @outlinable(%arg0: !fir.ref<f32> {fir.bindc_name = "a"}) {
  %scope = fir.dummy_scope : !fir.dscope
  %outer = fir.declare %arg0 uniq_name("_QFoutlinableEouter") : (!fir.ref<f32>) -> !fir.ref<f32>
  omp.parallel {
    %inner = fir.declare %arg0 uniq_name("_QFoutlinableEinner") : (!fir.ref<f32>) -> !fir.ref<f32>
    omp.terminator
  }
  return
}
