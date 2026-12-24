// REQUIRES: asserts, spirv-registered-target
// RUN: mlir-opt %s --xevm-attach-target="module=atomics_f16 chip=cri" \
// RUN:   --gpu-module-to-binary="format=llvm" \
// RUN:   -debug-only=serialize-to-llvm -o /dev/null 2>&1 | FileCheck %s
// RUN: mlir-opt %s --xevm-attach-target="module=atomics_f16 chip=cri" \
// RUN:   --gpu-module-to-binary="format=isa opts=-ze-opt-large-register-file" \
// RUN:   | FileCheck %s --check-prefix=ISA
// RUN: not mlir-opt %s --xevm-attach-target="module=atomics_f16 chip=bmg" \
// RUN:   --gpu-module-to-binary="format=isa" 2>&1 \
// RUN:   | FileCheck %s --check-prefix=F16-BMG

// Every kernel of the module gets the required sub-group size, not only the
// first one. Other functions get none.

// With `format=isa`, the object keeps the command line options for the JIT
// compiler of the runtime.

// Floating-point atomics need the SPIR-V atomic float extensions, which XeVM
// enables by chip: f32 add and min / max (OpAtomicFAddEXT, OpAtomicFMinEXT,
// OpAtomicFMaxEXT) on every chip, f16 add only on Xe3P (CRI). The f16 module's
// target is attached on the command line: with chip = "bmg" the same f16 add is
// rejected by the SPIR-V backend.

module attributes {gpu.container_module} {
  // CHECK-LABEL: LLVM IR for module: "kernels"
  // ISA: gpu.binary @kernels [#gpu.object<#xevm.target, properties = {O = 2 : i32, jit_options = "-ze-opt-large-register-file"}, assembly =
  gpu.module @kernels [#xevm.target] {
    // CHECK: define spir_kernel void @kernel1() !intel_reqd_sub_group_size ![[SG:[0-9]+]] {
    llvm.func spir_kernelcc @kernel1() attributes {gpu.kernel} {
      llvm.return
    }
    // CHECK: define spir_kernel void @kernel2() !intel_reqd_sub_group_size ![[SG]] {
    llvm.func spir_kernelcc @kernel2() attributes {gpu.kernel} {
      llvm.return
    }
    // CHECK: define spir_func void @helper() {
    llvm.func spir_funccc @helper() {
      llvm.return
    }
  }
  // CHECK: ![[SG]] = !{i32 16}

  // ISA: gpu.binary @atomics_f32
  // ISA-SAME: SPV_EXT_shader_atomic_float_add
  // ISA-SAME: SPV_EXT_shader_atomic_float_min_max
  gpu.module @atomics_f32 [#xevm.target] {
    llvm.func spir_kernelcc @atomic_f32(%ptr: !llvm.ptr<1>, %val: f32) attributes {gpu.kernel} {
      %0 = llvm.atomicrmw fadd %ptr, %val seq_cst : !llvm.ptr<1>, f32
      %1 = llvm.atomicrmw fmin %ptr, %val seq_cst : !llvm.ptr<1>, f32
      %2 = llvm.atomicrmw fmax %ptr, %val seq_cst : !llvm.ptr<1>, f32
      llvm.return
    }
  }

  // ISA: gpu.binary @atomics_f16
  // ISA-SAME: SPV_EXT_shader_atomic_float16_add
  // F16-BMG: requires the following SPIR-V extension: SPV_EXT_shader_atomic_float16_add
  gpu.module @atomics_f16 {
    llvm.func spir_kernelcc @atomic_f16(%ptr: !llvm.ptr<1>, %val: f16) attributes {gpu.kernel} {
      %0 = llvm.atomicrmw fadd %ptr, %val seq_cst : !llvm.ptr<1>, f16
      llvm.return
    }
  }

  // ISA: gpu.binary @split_barrier
  // ISA-SAME: SPV_INTEL_split_barrier
  gpu.module @split_barrier [#xevm.target] {
    llvm.func spir_funccc @_Z31intel_work_group_barrier_arrivej(i32) attributes {convergent}
    llvm.func spir_funccc @_Z29intel_work_group_barrier_waitj(i32) attributes {convergent}
    llvm.func spir_kernelcc @split_barrier_kernel() attributes {gpu.kernel} {
      %flags = llvm.mlir.constant(0 : i32) : i32
      llvm.call spir_funccc @_Z31intel_work_group_barrier_arrivej(%flags) {convergent} : (i32) -> ()
      llvm.call spir_funccc @_Z29intel_work_group_barrier_waitj(%flags) {convergent} : (i32) -> ()
      llvm.return
    }
  }
}
