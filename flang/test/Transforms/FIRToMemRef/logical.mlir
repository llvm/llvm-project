// RUN: fir-opt %s --fir-to-memref --allow-unregistered-dialect | FileCheck %s --check-prefixes=CHECK,REWRITE
// RUN: fir-opt %s --fir-to-memref="preserve-logical-ops=true" --allow-unregistered-dialect | FileCheck %s --check-prefixes=CHECK,PRESERVE
// CHECK-LABEL: func.func @load_scalar
// CHECK:       [[DUMMY:%0]] = fir.undefined !fir.dscope
// CHECK-NEXT:  [[DECLARE:%[0-9]+]] = fir.declare %arg0 dummy_scope [[DUMMY]]
// CHECK-NEXT:  [[CONVERT:%[0-9]+]] = fir.convert [[DECLARE]] : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// CHECK-NEXT:  [[LOAD:%[0-9]+]] = memref.load [[CONVERT]][] : memref<i32>
// CHECK-NEXT:  fir.bitcast [[LOAD]] : (i32) -> !fir.logical<4>
func.func @load_scalar(%arg0: !fir.ref<!fir.logical<4>>) {
  %0 = fir.undefined !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("a") : (!fir.ref<!fir.logical<4>>, !fir.dscope) -> !fir.ref<!fir.logical<4>>
  %2 = fir.load %1 : !fir.ref<!fir.logical<4>>
  return
}

// CHECK-LABEL: func.func @store_scalar
// CHECK:       [[CONSTTRUE:%.+]] = arith.constant true
// CHECK:       [[DUMMY:%0]] = fir.undefined !fir.dscope
// CHECK:       [[DECLARE:%[0-9]+]] = fir.declare %arg0 dummy_scope [[DUMMY]]
// CHECK-NEXT:  [[CONVERT:%[0-9]+]] = fir.convert [[CONSTTRUE]] : (i1) -> !fir.logical<4>
// CHECK-NEXT:  [[CONVERT1:%[0-9]+]] = fir.convert [[DECLARE]] : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// CHECK-NEXT:  [[INT:%[0-9]+]] = fir.bitcast [[CONVERT]] : (!fir.logical<4>) -> i32
// CHECK-NEXT:  memref.store [[INT]], [[CONVERT1]][] : memref<i32>
func.func @store_scalar(%arg0: !fir.ref<!fir.logical<4>>) {
  %true = arith.constant true
  %0 = fir.undefined !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("b") : (!fir.ref<!fir.logical<4>>, !fir.dscope) -> !fir.ref<!fir.logical<4>>
  %2 = fir.convert %true : (i1) -> !fir.logical<4>
  fir.store %2 to %1 : !fir.ref<!fir.logical<4>>
  return
}

// CHECK-LABEL: func.func @logical_and_logical
// PRESERVE-NOT: fir.bitcast
// PRESERVE:     fir.logical_and %arg0, %arg1 : !fir.logical<4>
// REWRITE:      fir.logical_and {{.*}} : i32
func.func @logical_and_logical(%arg0: !fir.logical<4>, %arg1: !fir.logical<4>) -> !fir.logical<4> {
  %0 = fir.logical_and %arg0, %arg1 : !fir.logical<4>
  return %0 : !fir.logical<4>
}

// CHECK-LABEL: func.func @logical_or_logical
// PRESERVE-NOT: fir.bitcast
// PRESERVE:     fir.logical_or %arg0, %arg1 : !fir.logical<4>
// REWRITE:      fir.logical_or {{.*}} : i32
func.func @logical_or_logical(%arg0: !fir.logical<4>, %arg1: !fir.logical<4>) -> !fir.logical<4> {
  %0 = fir.logical_or %arg0, %arg1 : !fir.logical<4>
  return %0 : !fir.logical<4>
}

// CHECK-LABEL: func.func @eqv_logical
// PRESERVE-NOT: fir.bitcast
// PRESERVE:     fir.eqv %arg0, %arg1 : !fir.logical<4>
// REWRITE:      fir.eqv {{.*}} : i32
func.func @eqv_logical(%arg0: !fir.logical<4>, %arg1: !fir.logical<4>) -> !fir.logical<4> {
  %0 = fir.eqv %arg0, %arg1 : !fir.logical<4>
  return %0 : !fir.logical<4>
}

// CHECK-LABEL: func.func @neqv_logical
// PRESERVE-NOT: fir.bitcast
// PRESERVE:     fir.neqv %arg0, %arg1 : !fir.logical<4>
// REWRITE:      fir.neqv {{.*}} : i32
func.func @neqv_logical(%arg0: !fir.logical<4>, %arg1: !fir.logical<4>) -> !fir.logical<4> {
  %0 = fir.neqv %arg0, %arg1 : !fir.logical<4>
  return %0 : !fir.logical<4>
}

// When preserve-logical-ops is enabled, the logical operation is left in the
// logical type; only the load and store are rewritten to use integer memrefs,
// so bitcasts remain around the op.
// CHECK-LABEL: func.func @logical_and_load_store
// PRESERVE:    [[LHS:%[0-9]+]] = memref.load {{.*}}[] : memref<i32>
// PRESERVE:    [[LHSL:%[0-9]+]] = fir.bitcast [[LHS]] : (i32) -> !fir.logical<4>
// PRESERVE:    [[RHS:%[0-9]+]] = memref.load {{.*}}[] : memref<i32>
// PRESERVE:    [[RHSL:%[0-9]+]] = fir.bitcast [[RHS]] : (i32) -> !fir.logical<4>
// PRESERVE:    [[AND:%[0-9]+]] = fir.logical_and [[LHSL]], [[RHSL]] : !fir.logical<4>
// PRESERVE:    [[ANDI:%[0-9]+]] = fir.bitcast [[AND]] : (!fir.logical<4>) -> i32
// PRESERVE:    memref.store [[ANDI]], {{.*}}[] : memref<i32>
// REWRITE:     fir.logical_and {{.*}} : i32
func.func @logical_and_load_store(%arg0: !fir.ref<!fir.logical<4>>, %arg1: !fir.ref<!fir.logical<4>>, %arg2: !fir.ref<!fir.logical<4>>) {
  %0 = fir.load %arg0 : !fir.ref<!fir.logical<4>>
  %1 = fir.load %arg1 : !fir.ref<!fir.logical<4>>
  %2 = fir.logical_and %0, %1 : !fir.logical<4>
  fir.store %2 to %arg2 : !fir.ref<!fir.logical<4>>
  return
}
