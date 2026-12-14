// RUN: mlir-opt -set-llvm-module-datalayout -convert-func-to-llvm %s | FileCheck %s

// RUN: mlir-opt -set-llvm-module-datalayout='data-layout=p:32:32:32' -convert-func-to-llvm %s \
// RUN: | FileCheck %s --check-prefix=CHECK-32

// CHECK: module attributes {dlti.dl_spec = #dlti.dl_spec<
// CHECK-32: !llvm.ptr = dense<32> : vector<4xi64>
module {}
