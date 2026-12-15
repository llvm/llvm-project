// RUN: mlir-opt %s -split-input-file --canonicalize | FileCheck %s

// CHECK-LABEL: @subf_canonicalize
llvm.func @subf_canonicalize(%arg0 : f32, %arg1 : f32) -> f32 {
  // CHECK: %[[NEG_ARG1:.*]] = llvm.fneg %arg1 : f32
  // CHECK: %[[ADD_RESULT:.*]] = nvvm.addf %arg0, %[[NEG_ARG1]] : f32
  %0 = nvvm.subf %arg0, %arg1 : f32
  llvm.return %0 : f32
}

// -----

// CHECK-LABEL: @mulf_commutative
llvm.func @mulf_commutative(%arg0 : f32) -> f32 {
  // CHECK: %[[CST:.*]] = llvm.mlir.constant(2.000000e+00 : f32) : f32
  // CHECK: nvvm.mulf %arg0, %[[CST]] rnd = <rz> : f32
  %cst = llvm.mlir.constant(2.0 : f32) : f32
  %0 = nvvm.mulf %cst, %arg0 rnd = <rz> : f32
  llvm.return %0 : f32
}

// -----

// nvvm.mapa is side-effect free (lowers to an IntrNoMem intrinsic), so an
// unused result should be erased.
// CHECK-LABEL: @mapa_unused_dce
llvm.func @mapa_unused_dce(%a : !llvm.ptr, %a_shared : !llvm.ptr<3>, %b : i32) {
  // CHECK-NOT: nvvm.mapa
  %0 = nvvm.mapa %a, %b : !llvm.ptr -> !llvm.ptr
  %1 = nvvm.mapa %a_shared, %b : !llvm.ptr<3> -> !llvm.ptr<7>
  // CHECK: llvm.return
  llvm.return
}
