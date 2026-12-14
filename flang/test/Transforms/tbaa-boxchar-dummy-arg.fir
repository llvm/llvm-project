// Test that an access to a CHARACTER dummy that does not go through its
// fir.declare gets the same TBAA tag as the accesses that do.
// RUN: fir-opt --fir-add-alias-tags %s | FileCheck %s

// CHECK: #[[LEAF:.+]] = #llvm.tbaa_type_desc<id = "dummy arg data/_QFchrEc", members
// CHECK: #[[TAG:.+]] = #llvm.tbaa_tag<base_type = #[[LEAF]], access_type = #[[LEAF]], offset = 0>

// CHECK-LABEL: func.func @_QPchr(
// CHECK: fir.store %{{.*}} to %{{.*}} <{tbaa = [#[[TAG]]]}> : !fir.ref<i8>
// CHECK: fir.load %{{.*}} <{tbaa = [#[[TAG]]]}> : !fir.ref<i8>

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.data_layout = ""} {
  func.func @_QPchr(%arg0: !fir.boxchar<1> {fir.bindc_name = "c"}) {
    %0 = fir.dummy_scope : !fir.dscope
    %1:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
    %2 = fir.declare %1#0 typeparams %1#1 dummy_scope %0 arg 1 uniq_name("_QFchrEc") : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
    %3 = fir.convert %2 : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<i8>
    %c65 = arith.constant 65 : i8
    fir.store %c65 to %3 : !fir.ref<i8>
    %4:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
    %5 = fir.convert %4#0 : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<i8>
    %6 = fir.load %5 : !fir.ref<i8>
    return
  }
}
