// RUN: mlir-opt %s \
// RUN:   --pass-pipeline="builtin.module(gpu.module(gpu.func(acc-cg-to-gpu)))" \
// RUN:   -mlir-print-debuginfo -mlir-print-local-scope -mlir-print-op-generic \
// RUN:   | FileCheck %s

// The workgroup buffer created for a worker-private value takes the location
// of the acc.privatize it is created for. The custom form of gpu.func does not
// print the locations of workgroup attributions, so check the generic form.
// CHECK-LABEL: "gpu.func"
// CHECK-NEXT: ^bb0(%{{.*}}: memref<{{.*}}, #gpu.address_space<workgroup>> loc("private.f90":4:7)):
module attributes {gpu.container_module} {
  acc.routine @test_routine func(@test) worker

  gpu.module @cuda_device_mod {
    gpu.func @test()
        attributes {acc.specialized_routine = #acc.specialized_routine<@test_routine, <worker>, "test">} {
      %c1 = arith.constant 1 : index
      %1 = acc.par_width %c1 par_dim(#acc.par_dim<thread_x>)
      %2 = acc.par_width %c1 par_dim(#acc.par_dim<block_x>)
      %4 = acc.privatize : () -> !acc.private_type<memref<4xi8>> loc("private.f90":4:7)
      acc.compute_region launch(%arg3 = %1, %arg4 = %2) ins(%arg10 = %4) : (!acc.private_type<memref<4xi8>>) {
        %8 = acc.private_local %arg10 : (!acc.private_type<memref<4xi8>>) -> memref<f32>
        acc.yield
      } <{origin = "acc.routine"}>
      gpu.return
    }
  }
}
