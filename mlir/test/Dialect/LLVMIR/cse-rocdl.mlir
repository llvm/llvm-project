// RUN: mlir-opt %s -cse | FileCheck %s

// Identical non-atomic buffer loads can be merged.
// CHECK-LABEL: @rocdl_raw_ptr_buffer_load
llvm.func @rocdl_raw_ptr_buffer_load(%rsrc : !llvm.ptr<8>, %offset : i32) -> i32 {
  // CHECK: rocdl.raw.ptr.buffer.load
  // CHECK-NOT: rocdl.raw.ptr.buffer.load
  %0 = rocdl.raw.ptr.buffer.load %rsrc, %offset, %offset, 0 : i32
  %1 = rocdl.raw.ptr.buffer.load %rsrc, %offset, %offset, 0 : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// Atomic buffer loads may synchronize with other threads, so identical ones
// must not be merged.
// CHECK-LABEL: @rocdl_raw_ptr_atomic_buffer_load
llvm.func @rocdl_raw_ptr_atomic_buffer_load(%rsrc : !llvm.ptr<8>, %offset : i32) -> i32 {
  // CHECK: rocdl.raw.ptr.atomic.buffer.load
  // CHECK: rocdl.raw.ptr.atomic.buffer.load
  %0 = rocdl.raw.ptr.atomic.buffer.load %rsrc, %offset, %offset, 0 : i32
  %1 = rocdl.raw.ptr.atomic.buffer.load %rsrc, %offset, %offset, 0 : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}
