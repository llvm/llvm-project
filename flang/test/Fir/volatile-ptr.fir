// RUN: fir-opt --strict-fir-volatile-verifier %s | FileCheck %s
// RUN: fir-opt --strict-fir-volatile-verifier --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s | FileCheck %s --check-prefix=LLVM

// Test that fir.ptr can be volatile, like fir.ref, and that accesses through a
// volatile fir.ptr are volatile.

// CHECK-LABEL: func.func @volatile_ptr(
// CHECK-SAME: %[[ARG:.*]]: !fir.ref<!fir.array<4xi8>>
// CHECK: %[[PTR:.*]] = fir.convert %{{.*}} : (!fir.ref<i8>) -> !fir.ptr<f32>
// CHECK: %[[VPTR:.*]] = fir.volatile_cast %[[PTR]] : (!fir.ptr<f32>) -> !fir.ptr<f32, volatile>
// CHECK: fir.store %{{.*}} to %[[VPTR]] : !fir.ptr<f32, volatile>
// CHECK: %{{.*}} = fir.load %[[VPTR]] : !fir.ptr<f32, volatile>
// CHECK: %[[NPTR:.*]] = fir.volatile_cast %[[VPTR]] : (!fir.ptr<f32, volatile>) -> !fir.ptr<f32>
// CHECK: fir.store %{{.*}} to %[[NPTR]] : !fir.ptr<f32>

// LLVM-LABEL: llvm.func @volatile_ptr(
// LLVM: llvm.store volatile %{{.*}}, %{{.*}} : f32, !llvm.ptr
// LLVM: llvm.load volatile %{{.*}} : !llvm.ptr -> f32
// LLVM: llvm.store %{{.*}}, %{{.*}} : f32, !llvm.ptr
func.func @volatile_ptr(%arg0: !fir.ref<!fir.array<4xi8>>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 1.0 : f32
  %0 = fir.coordinate_of %arg0, %c0 : (!fir.ref<!fir.array<4xi8>>, index) -> !fir.ref<i8>
  %1 = fir.convert %0 : (!fir.ref<i8>) -> !fir.ptr<f32>
  %2 = fir.volatile_cast %1 : (!fir.ptr<f32>) -> !fir.ptr<f32, volatile>
  fir.store %cst to %2 : !fir.ptr<f32, volatile>
  %3 = fir.load %2 : !fir.ptr<f32, volatile>
  %4 = fir.volatile_cast %2 : (!fir.ptr<f32, volatile>) -> !fir.ptr<f32>
  fir.store %3 to %4 : !fir.ptr<f32>
  return
}
