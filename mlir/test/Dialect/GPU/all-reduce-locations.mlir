// RUN: mlir-opt -test-gpu-rewrite -mlir-print-debuginfo -mlir-print-local-scope \
// RUN:   -mlir-print-op-generic %s | FileCheck %s

// The workgroup buffer created for gpu.all_reduce takes the reduction's
// location. The custom form of gpu.func does not print the locations of
// workgroup attributions, so check the generic form.
// CHECK-LABEL: "gpu.func"
// CHECK-NEXT: ^bb0(%{{.*}}: f32 loc({{.*}}), %{{.*}}: memref<32xf32, #gpu.address_space<workgroup>> loc("reduce.py":4:5)):
gpu.module @kernels {
  gpu.func @kernel(%arg0 : f32) kernel {
    %sum = gpu.all_reduce add %arg0 uniform {} : (f32) -> (f32) loc("reduce.py":4:5)
    gpu.return
  }
}
