// gpu.func does not print workgroup attribution locations in its custom form.
// RUN: mlir-opt %s --verify-roundtrip -o /dev/null
// RUN: not mlir-opt %s --verify-roundtrip-custom-form -o /dev/null 2>&1 | FileCheck %s

// CHECK: error: 'builtin.module' op custom-form textual roundTrip testing roundtripped module differs from reference
// CHECK: <<<<<<Reference
// CHECK: memref<32xf32, #gpu.address_space<workgroup>> loc("buffer.py":2:2)
// CHECK: =====
// CHECK-NOT: "buffer.py"
// CHECK: >>>>>roundtripped
gpu.module @kernels {
  gpu.func @kernel(%arg0 : f32 loc("arg.py":1:1)) workgroup(%buf : memref<32xf32, #gpu.address_space<workgroup>> loc("buffer.py":2:2)) kernel {
    gpu.return loc("ret.py":3:3)
  } loc("kernel.py":4:4)
} loc("module.py":5:5)
