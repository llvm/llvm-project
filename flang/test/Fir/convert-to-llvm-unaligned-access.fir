// RUN: fir-opt --split-input-file --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s | FileCheck %s

// Test that the module attribute fir.assume_unaligned_access, set under
// -fno-align-commons, makes loads and stores not assume the natural alignment
// of the accessed type. Without the attribute the natural alignment is kept.

// Without the attribute the loads and stores carry no explicit alignment, so
// LLVM uses the ABI alignment of the type.
func.func @aligned_scalar(%arg0: !fir.ref<f64>) {
  %0 = fir.load %arg0 : !fir.ref<f64>
  fir.store %0 to %arg0 : !fir.ref<f64>
  return
}

// CHECK-LABEL: llvm.func @aligned_scalar(
// CHECK-NEXT:    llvm.load %{{.*}} : !llvm.ptr -> f64
// CHECK-NEXT:    llvm.store %{{.*}}, %{{.*}} : f64, !llvm.ptr

// -----

module attributes {fir.assume_unaligned_access} {
  func.func @unaligned_scalar(%arg0: !fir.ref<f64>) {
    %0 = fir.load %arg0 : !fir.ref<f64>
    fir.store %0 to %arg0 : !fir.ref<f64>
    return
  }
}

// CHECK-LABEL: llvm.func @unaligned_scalar(
// CHECK-NEXT:    llvm.load %{{.*}} <alignment = 1> : !llvm.ptr -> f64
// CHECK-NEXT:    llvm.store %{{.*}}, %{{.*}} <alignment = 1> : f64, !llvm.ptr

// -----

// The load of a descriptor is a memcpy. Only its source may be misaligned.
module attributes {fir.assume_unaligned_access} {
  func.func @unaligned_box_load(%arg0: !fir.ref<!fir.box<!fir.array<10xf32>>>) {
    %0 = fir.load %arg0 : !fir.ref<!fir.box<!fir.array<10xf32>>>
    fir.call @use_box(%0) : (!fir.box<!fir.array<10xf32>>) -> ()
    return
  }
  func.func private @use_box(!fir.box<!fir.array<10xf32>>)
}

// CHECK-LABEL: llvm.func @unaligned_box_load(
// CHECK:         "llvm.intr.memcpy"
// CHECK-SAME:    arg_attrs = [{llvm.align = 8 : i64}, {llvm.align = 1 : i64}, {}]
