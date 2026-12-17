// RUN: fir-opt %s --fir-to-memref --allow-unregistered-dialect | FileCheck %s --check-prefixes=CHECK,REWRITE
// RUN: fir-opt %s --fir-to-memref="preserve-logical-ops=true" --allow-unregistered-dialect | FileCheck %s --check-prefixes=CHECK,PRESERVE
// CHECK-LABEL: func.func @load_scalar
// CHECK:       [[DUMMY:%0]] = fir.undefined !fir.dscope
// CHECK-NEXT:  [[DECLARE:%[0-9]+]] = fir.declare %arg0 dummy_scope [[DUMMY]]
// REWRITE-NEXT:  [[CONVERT:%[0-9]+]] = fir.convert [[DECLARE]] : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// REWRITE-NEXT:  [[LOAD:%[0-9]+]] = memref.load [[CONVERT]][] : memref<i32>
// REWRITE-NEXT:  fir.bitcast [[LOAD]] : (i32) -> !fir.logical<4>
// PRESERVE-NEXT: [[CONVERT:%[0-9]+]] = fir.convert [[DECLARE]] : (!fir.ref<!fir.logical<4>>) -> memref<!fir.logical<4>>
// PRESERVE-NEXT: [[LOAD:%[0-9]+]] = memref.load [[CONVERT]][] : memref<!fir.logical<4>>
// PRESERVE-NOT:  fir.bitcast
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
// REWRITE-NEXT:  [[CONVERT1:%[0-9]+]] = fir.convert [[DECLARE]] : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// REWRITE-NEXT:  [[INT:%[0-9]+]] = fir.bitcast [[CONVERT]] : (!fir.logical<4>) -> i32
// REWRITE-NEXT:  memref.store [[INT]], [[CONVERT1]][] : memref<i32>
// PRESERVE-NEXT: [[CONVERT1:%[0-9]+]] = fir.convert [[DECLARE]] : (!fir.ref<!fir.logical<4>>) -> memref<!fir.logical<4>>
// PRESERVE-NOT:  fir.bitcast
// PRESERVE-NEXT: memref.store [[CONVERT]], [[CONVERT1]][] : memref<!fir.logical<4>>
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

// When preserve-logical-ops is enabled, logical types are preserved on the
// memrefs and logical ops, so no bitcasts are needed around load/store.
// CHECK-LABEL: func.func @logical_and_load_store
// PRESERVE-NOT: fir.bitcast
// PRESERVE:     [[LHS:%[0-9]+]] = memref.load {{.*}}[] : memref<!fir.logical<4>>
// PRESERVE:     [[RHS:%[0-9]+]] = memref.load {{.*}}[] : memref<!fir.logical<4>>
// PRESERVE:     [[AND:%[0-9]+]] = fir.logical_and [[LHS]], [[RHS]] : !fir.logical<4>
// PRESERVE:     memref.store [[AND]], {{.*}}[] : memref<!fir.logical<4>>
// REWRITE:     fir.logical_and {{.*}} : i32
func.func @logical_and_load_store(%arg0: !fir.ref<!fir.logical<4>>, %arg1: !fir.ref<!fir.logical<4>>, %arg2: !fir.ref<!fir.logical<4>>) {
  %0 = fir.load %arg0 : !fir.ref<!fir.logical<4>>
  %1 = fir.load %arg1 : !fir.ref<!fir.logical<4>>
  %2 = fir.logical_and %0, %1 : !fir.logical<4>
  fir.store %2 to %arg2 : !fir.ref<!fir.logical<4>>
  return
}
