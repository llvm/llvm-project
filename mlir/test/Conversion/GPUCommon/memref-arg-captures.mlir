// RUN: mlir-opt %s -convert-gpu-to-nvvm | FileCheck %s
// RUN: mlir-opt %s -convert-gpu-to-nvvm='use-bare-ptr-memref-call-conv=1' | FileCheck %s --check-prefix=BARE
// RUN: mlir-opt %s -convert-gpu-to-rocdl='arch=amdgpu9.42-amd-amdhsa' | FileCheck %s
// RUN: mlir-opt %s -convert-gpu-to-rocdl='arch=amdgpu9.42-amd-amdhsa use-bare-ptr-memref-call-conv=1' | FileCheck %s --check-prefix=BARE

gpu.module @capture_attrs {
  // CHECK-LABEL: llvm.func @captures_none(
  // CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<none>}, %{{.*}}: !llvm.ptr {llvm.captures = #llvm.captures<none>}, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64)
  // BARE-LABEL: llvm.func @captures_none(
  // BARE-SAME: !llvm.ptr {llvm.captures = #llvm.captures<none>})
  gpu.func @captures_none(%arg0: memref<8xf32> {llvm.captures = #llvm.captures<none>}) kernel {
    gpu.return
  }

  // CHECK-LABEL: llvm.func @captures(
  // CHECK-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address>}, %{{.*}}: !llvm.ptr {llvm.captures = #llvm.captures<address>}, %{{.*}}: i64, %{{.*}}: i64, %{{.*}}: i64)
  // BARE-LABEL: llvm.func @captures(
  // BARE-SAME: !llvm.ptr {llvm.captures = #llvm.captures<address>})
  gpu.func @captures(%arg0: memref<8xf32> {llvm.captures = #llvm.captures<address>}) kernel {
    gpu.return
  }
}
