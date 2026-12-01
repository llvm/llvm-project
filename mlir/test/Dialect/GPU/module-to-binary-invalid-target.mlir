// REQUIRES: nvptx-registered-target
// RUN: mlir-opt %s --gpu-module-to-binary="format=isa" --verify-diagnostics

module attributes {gpu.container_module} {
  // expected-error @below {{intrinsic 'llvm.amdgcn.workgroup.id.x' is not supported by the NVPTX target}}
  // expected-error @below {{An error happened while serializing the module.}}
  gpu.module @kernel_module [#nvvm.target<chip = "sm_70">] {
    llvm.func @use(i32)
    llvm.func @kernel() attributes {gpu.kernel} {
      %0 = rocdl.workgroup.id.x : i32
      llvm.call @use(%0) : (i32) -> ()
      llvm.return
    }
  }
}
