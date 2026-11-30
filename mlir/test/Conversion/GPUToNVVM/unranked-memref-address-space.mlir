// RUN: mlir-opt %s -convert-gpu-to-nvvm | FileCheck %s
// RUN: mlir-opt %s -convert-gpu-to-nvvm="allow-pattern-rollback=0" | FileCheck %s

// The address space of an unranked memref comes from the type converter.

gpu.module @unranked_memref_address_space {
  // CHECK-LABEL: llvm.func @extract_aligned_pointer
  // CHECK: %[[PTR:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr<3>
  // CHECK: llvm.ptrtoint %[[PTR]] : !llvm.ptr<3> to i64
  gpu.func @extract_aligned_pointer(%arg0: memref<*xf32, #gpu.address_space<workgroup>>) -> index {
    %0 = memref.extract_aligned_pointer_as_index %arg0 : memref<*xf32, #gpu.address_space<workgroup>> -> index
    gpu.return %0 : index
  }

  // CHECK-LABEL: llvm.func @dealloc
  // CHECK: %[[PTR:.*]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.ptr<1>
  // CHECK: %[[CAST:.*]] = llvm.addrspacecast %[[PTR]] : !llvm.ptr<1> to !llvm.ptr
  // CHECK: llvm.call @free(%[[CAST]])
  gpu.func @dealloc(%arg0: memref<*xf32, #gpu.address_space<global>>) {
    memref.dealloc %arg0 : memref<*xf32, #gpu.address_space<global>>
    gpu.return
  }
}
