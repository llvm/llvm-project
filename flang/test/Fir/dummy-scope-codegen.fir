// RUN: fir-opt --cg-rewrite="preserve-declare=true" %s -o - | FileCheck %s --check-prefixes DECL
// RUN: fir-opt --cg-rewrite="preserve-declare=false" %s -o - | FileCheck %s --check-prefixes NODECL
// RUN: fir-opt --cg-rewrite %s -o - | FileCheck %s  --check-prefixes NODECL
// RUN: fir-opt --cg-rewrite --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s -o - | FileCheck %s --check-prefixes LLVM
// RUN: fir-opt --verify-each=false --cg-rewrite --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" --canonicalize %s -o - | FileCheck %s --check-prefixes CANON

func.func @dummy_scope(%arg0: !fir.ref<f32>) {
  %scope = fir.dummy_scope : !fir.dscope
  %0 = fir.declare %arg0 dummy_scope %scope uniq_name("x") : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  return
}
// DECL-LABEL: func.func @dummy_scope(
// DECL: fircg.ext_declare

// NODECL-LABEL: func.func @dummy_scope(
// NODECL-NEXT: return

// LLVM-LABEL: llvm.func @dummy_scope(
// LLVM-NEXT: llvm.return

func.func @dummy_scope_block_arg(%cond: i1, %arg0: !fir.ref<f32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %s1 = fir.dummy_scope : !fir.dscope
  cf.br ^bb3(%s1 : !fir.dscope)
^bb2:
  %s2 = fir.dummy_scope : !fir.dscope
  cf.br ^bb3(%s2 : !fir.dscope)
^bb3(%s: !fir.dscope):
  %0 = fir.declare %arg0 scope %s uniq_name("x") : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  return
}
// LLVM-LABEL: llvm.func @dummy_scope_block_arg(
// LLVM-NOT: unrealized_conversion_cast
// LLVM: llvm.mlir.undef : i1
// LLVM: llvm.br ^bb3(%{{.*}} : i1)
// LLVM: llvm.mlir.undef : i1
// LLVM: llvm.br ^bb3(%{{.*}} : i1)
// LLVM: ^bb3(%{{.*}}: i1):
// LLVM: llvm.return

// CANON-LABEL: llvm.func @dummy_scope_block_arg(
// CANON-NOT: unrealized_conversion_cast
// CANON-NOT: llvm.mlir.undef
// CANON: llvm.br ^bb3
// CANON: llvm.br ^bb3
// CANON: ^bb3:
// CANON-NEXT: llvm.return