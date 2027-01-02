// RUN: mlir-translate --no-implicit-module --serialize-spirv --verify-diagnostics %s

spirv.module Physical64 OpenCL requires #spirv.vce<v1.0, [Kernel, Addresses, Int64, Linkage], []> {
  spirv.func @too_many_constituents() "None" {
    // expected-error @+2 {{cannot serialize a constant with 4294967298 constituents}}
    // expected-error @+1 {{cannot serialize attribute}}
    %0 = spirv.Constant dense<1> : tensor<4294967298xi32> : !spirv.array<4294967298 x i32>
    spirv.Return
  }
}
