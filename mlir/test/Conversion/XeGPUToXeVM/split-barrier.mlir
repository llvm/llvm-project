// RUN: mlir-opt %s -convert-xegpu-to-xevm | FileCheck %s --check-prefix=XEVM
// RUN: mlir-opt %s -gpu-lower-to-xevm-pipeline='xegpu-op-level=workgroup zebin-chip=cri binary-format=skip' | FileCheck %s --check-prefix=LLVM

// LLVM-DAG: llvm.func spir_funccc @_Z31intel_work_group_barrier_arrivej(i32) {{.*}}convergent
// LLVM-DAG: llvm.func spir_funccc @_Z29intel_work_group_barrier_waitj(i32) {{.*}}convergent
// XEVM-LABEL: gpu.func @split_barrier
// LLVM-LABEL: llvm.func spir_kernelcc @split_barrier
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @split_barrier() kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
      // XEVM-NEXT: xevm.barrier_arrive
      // XEVM-NEXT: xevm.barrier_wait
      // LLVM-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
      // LLVM-DAG: %[[LOCAL:.*]] = llvm.mlir.constant(1 : i32) : i32
      // LLVM-DAG: %[[GLOBAL:.*]] = llvm.mlir.constant(2 : i32) : i32
      // LLVM-DAG: %[[BOTH:.*]] = llvm.mlir.constant(3 : i32) : i32
      // LLVM: llvm.call spir_funccc @_Z31intel_work_group_barrier_arrivej(%[[ZERO]]) {{.*}}convergent
      // LLVM-NEXT: llvm.call spir_funccc @_Z29intel_work_group_barrier_waitj(%[[ZERO]]) {{.*}}convergent
      xegpu.barrier_arrive
      xegpu.barrier_wait

      // XEVM-NEXT: xevm.barrier_arrive local
      // XEVM-NEXT: xevm.barrier_wait local
      // LLVM-NEXT: llvm.call spir_funccc @_Z31intel_work_group_barrier_arrivej(%[[LOCAL]])
      // LLVM-NEXT: llvm.call spir_funccc @_Z29intel_work_group_barrier_waitj(%[[LOCAL]])
      xegpu.barrier_arrive local
      xegpu.barrier_wait local

      // XEVM-NEXT: xevm.barrier_arrive global
      // XEVM-NEXT: xevm.barrier_wait global
      // LLVM-NEXT: llvm.call spir_funccc @_Z31intel_work_group_barrier_arrivej(%[[GLOBAL]])
      // LLVM-NEXT: llvm.call spir_funccc @_Z29intel_work_group_barrier_waitj(%[[GLOBAL]])
      xegpu.barrier_arrive global
      xegpu.barrier_wait global

      // XEVM-NEXT: xevm.barrier_arrive local global
      // XEVM-NEXT: xevm.barrier_wait local global
      // LLVM-NEXT: llvm.call spir_funccc @_Z31intel_work_group_barrier_arrivej(%[[BOTH]])
      // LLVM-NEXT: llvm.call spir_funccc @_Z29intel_work_group_barrier_waitj(%[[BOTH]])
      xegpu.barrier_arrive local global
      xegpu.barrier_wait local global
      gpu.return
    }
  }
}
