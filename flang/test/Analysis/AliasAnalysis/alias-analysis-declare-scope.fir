// RUN: fir-opt %s -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis))' -split-input-file --mlir-disable-threading 2>&1 | FileCheck %s

// The declaration of an ASSOCIATE name follows the inlined callee g, but it
// belongs to the procedure s because of its scope operand. Thus, the element of
// "a" accessed through the ASSOCIATE name "x" may alias the same element
// accessed via the dummy argument "b" of the inlined g.
//
//   subroutine s(a)
//     real :: a(4)
//     call g(a)  ! inlined
//     associate (x => a)
//       x(1) = ...
//     end associate
//   end subroutine

// CHECK-LABEL: Testing : "_QMmPs"
// CHECK-DAG: b_k#0 <-> x_1#0: MayAlias
// CHECK-DAG: b_k#0 <-> a_1#0: MayAlias
// CHECK-DAG: x_1#0 <-> a_1#0: MayAlias
func.func @_QMmPs(%arg0: !fir.ref<!fir.array<4xf32>> {fir.bindc_name = "a"}) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %shape = fir.shape %c4 : (index) -> !fir.shape<1>
  %scope = fir.dummy_scope : !fir.dscope
  %a = fir.declare %arg0(%shape) dummy_scope %scope arg 1 uniq_name("_QMmFsEa") : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<4xf32>>
  %scope_g = fir.dummy_scope : !fir.dscope
  %b = fir.declare %a(%shape) dummy_scope %scope_g arg 1 uniq_name("_QMmFgEb") : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<4xf32>>
  %b_k = fir.array_coor %b(%shape) %c1 {test.ptr = "b_k"} : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  %x = fir.declare %a(%shape) scope %scope uniq_name("_QMmFsEx") : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<4xf32>>
  %x_1 = fir.array_coor %x(%shape) %c1 {test.ptr = "x_1"} : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  %a_1 = fir.array_coor %a(%shape) %c1 {test.ptr = "a_1"} : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  return
}

// -----

// A !fir.dscope block argument (for example, produced by merging blocks that
// differ only in their dummy scope) has no defining fir.dummy_scope op.
// AliasAnalysis must treat it conservatively and not refine to NoAlias.

// CHECK-LABEL: Testing : "dscope_block_arg"
// CHECK-DAG: x#0 <-> y#0: MayAlias
func.func @dscope_block_arg(%cond: i1, %arg0: !fir.ref<f32>, %arg1: !fir.ref<f32>) {
  %s0 = fir.dummy_scope : !fir.dscope
  %a1 = fir.declare %arg0 dummy_scope %s0 arg 1 uniq_name("_QFEa1") fortran_attrs<target> : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %a2 = fir.declare %arg1 dummy_scope %s0 arg 2 uniq_name("_QFEa2") fortran_attrs<target> : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %s1 = fir.dummy_scope : !fir.dscope
  %s2 = fir.dummy_scope : !fir.dscope
  cf.cond_br %cond, ^bb1(%s1 : !fir.dscope), ^bb1(%s2 : !fir.dscope)
^bb1(%scope: !fir.dscope):
  %x = fir.declare %a1 dummy_scope %scope arg 1 uniq_name("_QFEx") {test.ptr = "x"} : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %y = fir.declare %a2 dummy_scope %scope arg 2 uniq_name("_QFEy") {test.ptr = "y"} : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  return
}
