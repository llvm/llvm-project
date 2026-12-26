// RUN: fir-opt --boxed-procedure %s | FileCheck %s
// RUN: fir-opt --boxed-procedure="use-safe-trampoline=true" %s | FileCheck %s

// A procedure-pointer initializer lives in a fir.global, not in a function.
// Both default and safe-trampoline modes must rewrite the emboxproc; it has
// no host, so it becomes a plain convert rather than a trampoline.
// CHECK-LABEL: fir.global @_QMmodEcurrent_callback : () -> () {
// CHECK-NEXT: %[[Z:.*]] = fir.zero_bits () -> ()
// CHECK-NEXT: %[[C:.*]] = fir.convert %[[Z]] : (() -> ()) -> (() -> ())
// CHECK-NEXT: fir.has_value %[[C]] : () -> ()
fir.global @_QMmodEcurrent_callback : !fir.boxproc<() -> ()> {
  %0 = fir.zero_bits () -> ()
  %1 = fir.emboxproc %0 : (() -> ()) -> !fir.boxproc<() -> ()>
  fir.has_value %1 : !fir.boxproc<() -> ()>
}

// CHECK-LABEL: fir.global @_QMmodEset_callback : () -> () {
// CHECK-NEXT: %[[A:.*]] = fir.address_of(@_QPno_op) : () -> ()
// CHECK-NEXT: %[[C:.*]] = fir.convert %[[A]] : (() -> ()) -> (() -> ())
// CHECK-NEXT: fir.has_value %[[C]] : () -> ()
fir.global @_QMmodEset_callback : !fir.boxproc<() -> ()> {
  %0 = fir.address_of(@_QPno_op) : () -> ()
  %1 = fir.emboxproc %0 : (() -> ()) -> !fir.boxproc<() -> ()>
  fir.has_value %1 : !fir.boxproc<() -> ()>
}
func.func private @_QPno_op()

// A derived type with a procedure-pointer component gets a default
// initializer global whose value is built with fir.insert_value; the nested
// emboxproc must be rewritten as well.
// CHECK-LABEL: fir.global internal @_QQ_QMmTt.DerivedInit constant : !fir.type<_QMmTtUnboxProc{p:(!fir.ref<f32>) -> f32}> {
// CHECK-NEXT: %[[U:.*]] = fir.undefined !fir.type<_QMmTtUnboxProc{p:(!fir.ref<f32>) -> f32}>
// CHECK-NEXT: %[[Z:.*]] = fir.zero_bits (!fir.ref<f32>) -> f32
// CHECK-NEXT: %[[C:.*]] = fir.convert %[[Z]] : ((!fir.ref<f32>) -> f32) -> ((!fir.ref<f32>) -> f32)
// CHECK-NEXT: %[[I:.*]] = fir.insert_value %[[U]], %[[C]], {{.*}} -> !fir.type<_QMmTtUnboxProc{p:(!fir.ref<f32>) -> f32}>
// CHECK-NEXT: fir.has_value %[[I]] : !fir.type<_QMmTtUnboxProc{p:(!fir.ref<f32>) -> f32}>
fir.global internal @_QQ_QMmTt.DerivedInit constant : !fir.type<_QMmTt{p:!fir.boxproc<(!fir.ref<f32>) -> f32>}> {
  %0 = fir.undefined !fir.type<_QMmTt{p:!fir.boxproc<(!fir.ref<f32>) -> f32>}>
  %1 = fir.zero_bits (!fir.ref<f32>) -> f32
  %2 = fir.emboxproc %1 : ((!fir.ref<f32>) -> f32) -> !fir.boxproc<(!fir.ref<f32>) -> f32>
  %3 = fir.insert_value %0, %2, ["p", !fir.type<_QMmTt{p:!fir.boxproc<(!fir.ref<f32>) -> f32>}>] : (!fir.type<_QMmTt{p:!fir.boxproc<(!fir.ref<f32>) -> f32>}>, !fir.boxproc<(!fir.ref<f32>) -> f32>) -> !fir.type<_QMmTt{p:!fir.boxproc<(!fir.ref<f32>) -> f32>}>
  fir.has_value %3 : !fir.type<_QMmTt{p:!fir.boxproc<(!fir.ref<f32>) -> f32>}>
}
