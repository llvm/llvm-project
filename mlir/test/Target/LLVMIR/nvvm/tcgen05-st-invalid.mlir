// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

llvm.func @nvvm_tcgen05_st_16x64b_offset(%a0: !llvm.ptr<6>, %a1: vector<1xi32>) {
  %z = llvm.mlir.constant(0 : i64) : i64
  // expected-error@+1 {{offset argument is only supported for shape 16x32bx2}}
  nvvm.tcgen05.st %a0, %a1, %z shape = shape_16x64b : vector<1xi32>
  llvm.return
}
