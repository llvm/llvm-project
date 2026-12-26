// RUN: mlir-translate -mlir-to-cpp %s | FileCheck --match-full-lines %s
// RUN: mlir-translate -mlir-to-cpp -declare-variables-at-top %s | FileCheck --match-full-lines %s -check-prefix=DECLTOP

// emitc.dereference is always inlined; on its own it must not emit anything
// and must be inlined into the user of its result.

// CHECK: void dereference(int32_t* [[ARG0:[^ ]*]]) {
// CHECK-NEXT: int32_t [[V1:[^ ]*]] = *[[ARG0]];
// CHECK-NEXT: return;
// CHECK-NEXT: }

// DECLTOP: void dereference(int32_t* [[ARG0:[^ ]*]]) {
// DECLTOP-NEXT: int32_t [[V1:[^ ]*]];
// DECLTOP-NEXT: [[V1]] = *[[ARG0]];
// DECLTOP-NEXT: return;
// DECLTOP-NEXT: }
func.func @dereference(%arg0: !emitc.ptr<i32>) {
  %0 = emitc.dereference %arg0 : !emitc.ptr<i32>
  emitc.load %0 : !emitc.lvalue<i32>
  return
}

// CHECK: int32_t emitc_func_dereference(int32_t* [[ARG0:[^ ]*]]) {
// CHECK-NEXT: int32_t [[V1:[^ ]*]] = *[[ARG0]];
// CHECK-NEXT: return [[V1]];
// CHECK-NEXT: }

// DECLTOP: int32_t emitc_func_dereference(int32_t* [[ARG0:[^ ]*]]) {
// DECLTOP-NEXT: int32_t [[V1:[^ ]*]];
// DECLTOP-NEXT: [[V1]] = *[[ARG0]];
// DECLTOP-NEXT: return [[V1]];
// DECLTOP-NEXT: }
emitc.func @emitc_func_dereference(%arg0: !emitc.ptr<i32>) -> i32 {
  %0 = emitc.dereference %arg0 : !emitc.ptr<i32>
  %1 = emitc.load %0 : !emitc.lvalue<i32>
  emitc.return %1 : i32
}

// CHECK: void dereference_address_of() {
// CHECK-NEXT: int32_t [[V0:[^ ]*]] = 0;
// CHECK-NEXT: int32_t* [[PTR:[^ ]*]] = &[[V0]];
// CHECK-NEXT: int32_t [[V1:[^ ]*]] = *[[PTR]];
// CHECK-NEXT: return;
// CHECK-NEXT: }

// DECLTOP: void dereference_address_of() {
// DECLTOP-NEXT: int32_t [[V0:[^ ]*]];
// DECLTOP-NEXT: int32_t* [[PTR:[^ ]*]];
// DECLTOP-NEXT: int32_t [[V1:[^ ]*]];
// DECLTOP-NEXT: [[V0]] = 0;
// DECLTOP-NEXT: [[PTR]] = &[[V0]];
// DECLTOP-NEXT: [[V1]] = *[[PTR]];
// DECLTOP-NEXT: return;
// DECLTOP-NEXT: }
func.func @dereference_address_of() {
  %v = "emitc.variable"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
  %p = emitc.address_of %v : !emitc.lvalue<i32>
  %0 = emitc.dereference %p : !emitc.ptr<i32>
  emitc.load %0 : !emitc.lvalue<i32>
  return
}
