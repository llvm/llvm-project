// RUN: mlir-opt %s -finalize-memref-to-llvm | FileCheck %s
// RUN: mlir-opt %s -convert-to-llvm="filter-dialects=memref allow-pattern-rollback=0" | FileCheck %s

// Regression test for https://github.com/llvm/llvm-project/issues/239594.
// Unranked memrefs with a non-integer memory space are left unconverted.

// CHECK-NOT: llvm.func @free

// CHECK-LABEL: @dealloc_unranked_non_integer_addrspace
// CHECK: memref.dealloc
func.func @dealloc_unranked_non_integer_addrspace(%arg0: memref<*xf32, #spirv.storage_class<StorageBuffer>>) {
  memref.dealloc %arg0 : memref<*xf32, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: @extract_aligned_pointer_unranked_non_integer_addrspace
// CHECK: memref.extract_aligned_pointer_as_index
func.func @extract_aligned_pointer_unranked_non_integer_addrspace(%arg0: memref<*xf32, #spirv.storage_class<StorageBuffer>>) -> index {
  %0 = memref.extract_aligned_pointer_as_index %arg0 : memref<*xf32, #spirv.storage_class<StorageBuffer>> -> index
  return %0 : index
}
