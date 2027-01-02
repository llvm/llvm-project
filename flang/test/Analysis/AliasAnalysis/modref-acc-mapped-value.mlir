// RUN: fir-opt -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis-modref))' \
// RUN:   --mlir-disable-threading %s -o /dev/null 2>&1 | FileCheck %s

// acc.mapped_value reads its variable and writes the buffer, which is a view of
// the variable. Neither the operation nor the environment accesses another
// variable.
// CHECK-LABEL: Testing : "test_acc_mapped_value"
// CHECK-DAG: mapped_value -> a#0: ModRef
// CHECK-DAG: mapped_value -> b#0: NoModRef
// CHECK-DAG: environment -> a#0: ModRef
// CHECK-DAG: environment -> b#0: NoModRef
func.func @test_acc_mapped_value() {
  %a = fir.alloca !fir.box<!fir.heap<!fir.array<?xf32>>> {uniq_name = "_QFEa"}
  %da = fir.declare %a uniq_name("_QFEa") fortran_attrs<allocatable> {test.ptr = "a"} : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %b = fir.alloca !fir.box<!fir.heap<!fir.array<?xf32>>> {uniq_name = "_QFEb"}
  %db = fir.declare %b uniq_name("_QFEb") fortran_attrs<allocatable> {test.ptr = "b"} : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  %pa = acc.present varPtr(%da : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>) name("a") -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  acc.kernel_environment dataOperands(%pa : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>) {
    %buffer = acc.mapped_value %pa {test.ptr = "mapped_value"} : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
    %value = fir.load %buffer : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
  } {test.ptr = "environment"}
  return
}
