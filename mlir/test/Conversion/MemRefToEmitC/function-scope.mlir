// RUN: mlir-opt -pass-pipeline='builtin.module(func.func(convert-to-emitc{filter-dialects=memref}))' %s | FileCheck %s --implicit-check-not=emitc.include

func.func @copy(%src: memref<4xi32>, %dst: memref<4xi32>) {
  memref.copy %src, %dst : memref<4xi32> to memref<4xi32>
  return
}

// CHECK-LABEL: func.func @copy
// CHECK: emitc.call_opaque "memcpy"
