// REQUIRES: spirv-registered-target
// RUN: mlir-opt %s --gpu-module-to-binary="format=isa" | FileCheck %s

// Floating-point atomics need SPV_EXT_shader_atomic_float_add. It is part of
// the default set of SPIR-V extensions of the XeVM target, so serializing the
// module to SPIR-V must succeed.

// CHECK: gpu.binary @kernels [#gpu.object<#xevm.target, properties = {O = 2 : i32}, assembly =
module attributes {gpu.container_module} {
  gpu.module @kernels [#xevm.target] {
    llvm.func spir_kernelcc @atomic_fadd(%ptr: !llvm.ptr<1>, %val: f32) attributes {gpu.kernel} {
      %0 = llvm.atomicrmw fadd %ptr, %val monotonic : !llvm.ptr<1>, f32
      llvm.return
    }
  }
}
