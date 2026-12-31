// Test that alias analysis walks through fir.emboxchar and fir.unboxchar,
// which implement FortranObjectViewOpInterface, to the boxed CHARACTER entity.
// RUN: fir-opt %s -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis))' -split-input-file --mlir-disable-threading 2>&1 | FileCheck %s

// The address result of unboxchar(emboxchar(ref)) is a zero-offset view of
// ref. The LEN result is not a view of anything.
// CHECK-LABEL: Testing : "_QPtest_boxchar_roundtrip"
// CHECK-DAG: ref#0 <-> unbox#0: MustAlias
// CHECK-DAG: ref#0 <-> unbox#1: MayAlias
// CHECK-DAG: unbox#0 <-> unbox#1: MayAlias
func.func @_QPtest_boxchar_roundtrip() {
  %ref = fir.alloca !fir.char<1,10> {test.ptr = "ref"}
  %c10 = arith.constant 10 : index
  %boxchar = fir.emboxchar %ref, %c10 : (!fir.ref<!fir.char<1,10>>, index) -> !fir.boxchar<1>
  %unbox:2 = fir.unboxchar %boxchar {test.ptr = "unbox"} : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  return
}

// -----

// An address taken from a boxchar that wraps a local CHARACTER variable does
// not alias a dummy argument.
// CHECK-LABEL: Testing : "_QPtest_boxchar_local_vs_dummy"
// CHECK-DAG: n#0 <-> addr#0: NoAlias
func.func @_QPtest_boxchar_local_vs_dummy(%arg0: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %n = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtestEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %c10 = arith.constant 10 : index
  %s = fir.alloca !fir.char<1,10> {bindc_name = "s", uniq_name = "_QFtestEs"}
  %sdecl = fir.declare %s typeparams %c10 uniq_name("_QFtestEs") : (!fir.ref<!fir.char<1,10>>, index) -> !fir.ref<!fir.char<1,10>>
  %boxchar = fir.emboxchar %sdecl, %c10 : (!fir.ref<!fir.char<1,10>>, index) -> !fir.boxchar<1>
  %unbox:2 = fir.unboxchar %boxchar : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  %addr = fir.convert %unbox#0 {test.ptr = "addr"} : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<!fir.array<?x!fir.char<1>>>
  return
}

// -----

// A CHARACTER dummy does not alias another dummy, whether its address goes
// through its fir.declare or is unboxed from the boxchar argument again.
// CHECK-LABEL: Testing : "_QPtest_boxchar_dummy"
// CHECK-DAG: c#0 <-> n#0: NoAlias
// CHECK-DAG: c#0 <-> addr#0: MustAlias
// CHECK-DAG: n#0 <-> addr#0: NoAlias
func.func @_QPtest_boxchar_dummy(%arg0: !fir.boxchar<1> {fir.bindc_name = "c"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %unbox:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  %c = fir.declare %unbox#0 typeparams %unbox#1 dummy_scope %0 arg 1 uniq_name("_QFtestEc") {test.ptr = "c"} : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
  %n = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtestEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %unbox2:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  %addr = fir.convert %unbox2#0 {test.ptr = "addr"} : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<!fir.array<?x!fir.char<1>>>
  return
}

// -----

// TARGET dummies may alias each other.
// CHECK-LABEL: Testing : "_QPtest_boxchar_target_dummy"
// CHECK-DAG: c#0 <-> n#0: MayAlias
// CHECK-DAG: c#0 <-> addr#0: MustAlias
// CHECK-DAG: n#0 <-> addr#0: MayAlias
func.func @_QPtest_boxchar_target_dummy(%arg0: !fir.boxchar<1> {fir.bindc_name = "c", fir.target}, %arg1: !fir.ref<i32> {fir.bindc_name = "n", fir.target}) {
  %0 = fir.dummy_scope : !fir.dscope
  %unbox:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  %c = fir.declare %unbox#0 typeparams %unbox#1 dummy_scope %0 arg 1 uniq_name("_QFtestEc") fortran_attrs<target> {test.ptr = "c"} : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
  %n = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtestEn") fortran_attrs<target> {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %unbox2:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  %addr = fir.convert %unbox2#0 {test.ptr = "addr"} : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<!fir.array<?x!fir.char<1>>>
  return
}
