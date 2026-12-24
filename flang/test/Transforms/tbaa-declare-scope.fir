// RUN: fir-opt --split-input-file --fir-add-alias-tags %s | FileCheck %s

// A declaration that does not declare a dummy argument (e.g. the name of an
// ASSOCIATE construct) carries the scope operand that identifies the procedure
// instance owning it. The TBAA tree of an access must be selected from this
// scope, and not from the fir.dummy_scope that happens to dominate the
// declaration, which, after inlining, may belong to an inlined callee.
//
// module m
// contains
//   subroutine g(b, k, r)
//     real :: b(4), r
//     integer :: k
//     r = r + b(k)
//   end subroutine
//   subroutine s(a, k, v, r, n)
//     real :: a(4), v, r
//     integer :: k, n, i
//     do i = 1, n
//       call g(a, k, r)  ! inlined
//       associate (x => a)
//         x(1) = v + i
//       end associate
//     end do
//   end subroutine
// end module

// "b" of the inlined g is in the tree of Scope 1.
// CHECK-DAG: #[[SCOPE1:.+]] = #llvm.tbaa_root<id = "Flang function root _QMmPs - Scope 1">
// CHECK-DAG: #[[ROOT:.+]] = #llvm.tbaa_root<id = "Flang function root _QMmPs">
// CHECK-DAG: #[[ROOT_ACCESS:.+]] = #llvm.tbaa_type_desc<id = "any access", members = {<#[[ROOT]], 0>}>
// CHECK-DAG: #[[ROOT_DATA:.+]] = #llvm.tbaa_type_desc<id = "any data access", members = {<#[[ROOT_ACCESS]], 0>}>
// CHECK-DAG: #[[ROOT_DUMMY:.+]] = #llvm.tbaa_type_desc<id = "dummy arg data", members = {<#[[ROOT_DATA]], 0>}>
// CHECK-DAG: #[[SCOPE1_ACCESS:.+]] = #llvm.tbaa_type_desc<id = "any access", members = {<#[[SCOPE1]], 0>}>
// CHECK-DAG: #[[SCOPE1_DATA:.+]] = #llvm.tbaa_type_desc<id = "any data access", members = {<#[[SCOPE1_ACCESS]], 0>}>
// CHECK-DAG: #[[SCOPE1_DUMMY:.+]] = #llvm.tbaa_type_desc<id = "dummy arg data", members = {<#[[SCOPE1_DATA]], 0>}>
// CHECK-DAG: #[[B:.+]] = #llvm.tbaa_type_desc<id = "dummy arg data/_QMmFgEb", members = {<#[[SCOPE1_DUMMY]], 0>}>
// CHECK-DAG: #[[A_ROOT:.+]] = #llvm.tbaa_type_desc<id = "dummy arg data/_QMmFsEa", members = {<#[[ROOT_DUMMY]], 0>}>
// CHECK-DAG: #[[B_TAG:.+]] = #llvm.tbaa_tag<base_type = #[[B]], access_type = #[[B]], offset = 0>
// CHECK-DAG: #[[A_TAG:.+]] = #llvm.tbaa_tag<base_type = #[[A_ROOT]], access_type = #[[A_ROOT]], offset = 0>
// CHECK-LABEL: func.func @_QMmPs(
// CHECK:         fir.load %{{.*}} <{tbaa = [#[[B_TAG]]]}> : !fir.ref<f32>
// CHECK:         fir.store %{{.*}} <{tbaa = [#[[A_TAG]]]}> : !fir.ref<f32>
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.data_layout = ""} {
func.func @_QMmPs(%arg0: !fir.ref<!fir.array<4xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<f32> {fir.bindc_name = "v"}) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %shape = fir.shape %c4 : (index) -> !fir.shape<1>
  %scope = fir.dummy_scope : !fir.dscope
  %a = fir.declare %arg0(%shape) dummy_scope %scope arg 1 uniq_name("_QMmFsEa") : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<4xf32>>
  %v = fir.declare %arg1 dummy_scope %scope arg 2 uniq_name("_QMmFsEv") : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  // The inlined g.
  %scope_g = fir.dummy_scope : !fir.dscope
  %b = fir.declare %a(%shape) dummy_scope %scope_g arg 1 uniq_name("_QMmFgEb") : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<4xf32>>
  %b1 = fir.array_coor %b(%shape) %c1 : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  %val = fir.load %b1 : !fir.ref<f32>
  // ASSOCIATE (x => a) belongs to s.
  %x = fir.declare %a(%shape) scope %scope uniq_name("_QMmFsEx") : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<4xf32>>
  %x1 = fir.array_coor %x(%shape) %c1 : (!fir.ref<!fir.array<4xf32>>, !fir.shape<1>, index) -> !fir.ref<f32>
  fir.store %val to %x1 : !fir.ref<f32>
  return
}
}

// -----

// A declaration without an explicit scope has an unknown owner. In a function
// that has several fir.dummy_scope operations (it has been inlined into), no
// TBAA tag is attached to its accesses: they must alias any other access. The
// dominating fir.dummy_scope is not used to guess the owner. The declaration of
// the local 'l' has no scope, so its store has no tag, while the store to the
// local 'm', which has the explicit scope of the inlined callee, is tagged.
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.data_layout = ""} {
func.func @_QMmPunknown() {
  %c1_i32 = arith.constant 1 : i32
  %0 = fir.alloca i32 {bindc_name = "l", uniq_name = "_QMmFunknownEl"}
  %1 = fir.alloca i32 {bindc_name = "m", uniq_name = "_QMmFunknownEm"}
  %2 = fir.dummy_scope : !fir.dscope
  %3 = fir.declare %1 scope %2 uniq_name("_QMmFunknownEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.dummy_scope : !fir.dscope
  %5 = fir.declare %0 uniq_name("_QMmFunknownEl") : (!fir.ref<i32>) -> !fir.ref<i32>
  %6 = fir.declare %1 scope %4 uniq_name("_QMmFunknownEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  fir.store %c1_i32 to %5 : !fir.ref<i32>
  fir.store %c1_i32 to %6 : !fir.ref<i32>
  return
}
}
// CHECK-LABEL: func.func @_QMmPunknown()
// CHECK: fir.store %c1_i32 to %{{[^<]*}} : !fir.ref<i32>
// CHECK: fir.store %c1_i32 to %{{[^<]*}} <{tbaa = [#{{.*}}]}> : !fir.ref<i32>

// -----

// A !fir.dscope block argument has no defining fir.dummy_scope op.
// AddAliasTags must not attach a TBAA tag to accesses through such a declare,
// even when the function has fewer than two fir.dummy_scope ops.

// CHECK-LABEL: func.func @dscope_block_arg_no_tbaa(
// CHECK: fir.load %{{[^<]*}} : !fir.ref<f32>
// CHECK: return
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.data_layout = ""} {
func.func @dscope_block_arg_no_tbaa(%arg0: !fir.ref<f32>, %scope: !fir.dscope) -> f32 {
  %x = fir.declare %arg0 dummy_scope %scope arg 1 uniq_name("_QFEx") : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %v = fir.load %x : !fir.ref<f32>
  return %v : f32
}
}
