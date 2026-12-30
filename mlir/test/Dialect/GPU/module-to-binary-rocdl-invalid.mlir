// REQUIRES: amdgpu-registered-target
// RUN: mlir-opt %s --gpu-module-to-binary="format=isa" --verify-diagnostics

module attributes {gpu.container_module} {
  // expected-error @below {{local memory (400000) exceeds limit (65536) in function 'f'}}
  // expected-error @below {{LLVM code generation failed}}
  // expected-error @below {{failed translating the module to ISA}}
  // expected-error @below {{error happened while serializing the module}}
  gpu.module @g [#rocdl.target<triple = "amdgpu11.51-amd-amdhsa", chip = "gfx1151">] {
    llvm.mlir.global internal @lds() {addr_space = 3 : i32} : !llvm.array<400000 x i8>
    llvm.func @f(%v: i8) attributes {rocdl.kernel} {
      %p = llvm.mlir.addressof @lds : !llvm.ptr<3>
      llvm.store volatile %v, %p : i8, !llvm.ptr<3>
      %r = llvm.load volatile %p : !llvm.ptr<3> -> i8
      llvm.return
    }
  }
}
