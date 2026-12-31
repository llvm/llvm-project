// Check aliasing between a local (fir.alloca) TARGET variable and other
// TARGET variables. A local variable can only be accessed via its own name
// or via a POINTER.

// RUN: fir-opt %s -o /dev/null --mlir-disable-threading \
// RUN:   -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis))' \
// RUN:   2>&1 | FileCheck -match-full-lines %s

// module m
//   real, target :: gt
// end module
// subroutine test(dt, dp)
//   use m
//   real, target :: dt
//   real, pointer :: dp
//   real, target :: t1, t2
//   real, allocatable, target :: ta
//   real, pointer :: p
// end subroutine

// CHECK-LABEL: Testing : "_QPtest"

// A local TARGET does not alias another local, a dummy argument or a global,
// even if they have the TARGET attribute.
//
// CHECK-DAG: t1#0 <-> t2#0: NoAlias
// CHECK-DAG: dt#0 <-> t1#0: NoAlias
// CHECK-DAG: gt#0 <-> t1#0: NoAlias
// CHECK-DAG: t1#0 <-> ta.tgt#0: NoAlias
// CHECK-DAG: dt#0 <-> ta.tgt#0: NoAlias
// CHECK-DAG: gt#0 <-> ta.tgt#0: NoAlias

// A POINTER may be associated with a local TARGET.
//
// CHECK-DAG: t1#0 <-> p.tgt#0: MayAlias
// CHECK-DAG: t1#0 <-> dp.tgt#0: MayAlias
// CHECK-DAG: ta.tgt#0 <-> p.tgt#0: MayAlias
// CHECK-DAG: ta.tgt#0 <-> dp.tgt#0: MayAlias

// A TARGET dummy argument may be associated with a TARGET global.
//
// CHECK-DAG: dt#0 <-> gt#0: MayAlias

func.func @_QPtest(%arg0: !fir.ref<f32> {fir.bindc_name = "dt", fir.target}, %arg1: !fir.ref<!fir.box<!fir.ptr<f32>>> {fir.bindc_name = "dp"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtestEdp") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<f32>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.ptr<f32>>>, !fir.ref<!fir.box<!fir.ptr<f32>>>)
  %2:2 = hlfir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtestEdt") fortran_attrs<target> {test.ptr = "dt"} : (!fir.ref<f32>, !fir.dscope) -> (!fir.ref<f32>, !fir.ref<f32>)
  %3 = fir.address_of(@_QMmEgt) : !fir.ref<f32>
  %4:2 = hlfir.declare %3 uniq_name("_QMmEgt") fortran_attrs<target> {test.ptr = "gt"} : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
  %5 = fir.alloca !fir.box<!fir.ptr<f32>> <{bindc_name = "p", uniq_name = "_QFtestEp"}>
  %6:2 = hlfir.declare %5 uniq_name("_QFtestEp") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<f32>>>) -> (!fir.ref<!fir.box<!fir.ptr<f32>>>, !fir.ref<!fir.box<!fir.ptr<f32>>>)
  %7 = fir.alloca f32 <{bindc_name = "t1", uniq_name = "_QFtestEt1"}> {fir.target}
  %8:2 = hlfir.declare %7 uniq_name("_QFtestEt1") fortran_attrs<target> {test.ptr = "t1"} : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
  %9 = fir.alloca f32 <{bindc_name = "t2", uniq_name = "_QFtestEt2"}> {fir.target}
  %10:2 = hlfir.declare %9 uniq_name("_QFtestEt2") fortran_attrs<target> {test.ptr = "t2"} : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
  %11 = fir.alloca !fir.box<!fir.heap<f32>> <{bindc_name = "ta", uniq_name = "_QFtestEta"}> {fir.target}
  %12:2 = hlfir.declare %11 uniq_name("_QFtestEta") fortran_attrs<allocatable, target> : (!fir.ref<!fir.box<!fir.heap<f32>>>) -> (!fir.ref<!fir.box<!fir.heap<f32>>>, !fir.ref<!fir.box<!fir.heap<f32>>>)
  %13 = fir.load %12#0 : !fir.ref<!fir.box<!fir.heap<f32>>>
  %14 = fir.box_addr %13 {test.ptr = "ta.tgt"} : (!fir.box<!fir.heap<f32>>) -> !fir.heap<f32>
  %15 = fir.load %6#0 : !fir.ref<!fir.box<!fir.ptr<f32>>>
  %16 = fir.box_addr %15 {test.ptr = "p.tgt"} : (!fir.box<!fir.ptr<f32>>) -> !fir.ptr<f32>
  %17 = fir.load %1#0 : !fir.ref<!fir.box<!fir.ptr<f32>>>
  %18 = fir.box_addr %17 {test.ptr = "dp.tgt"} : (!fir.box<!fir.ptr<f32>>) -> !fir.ptr<f32>
  return
}
fir.global @_QMmEgt target : f32 {
  %0 = fir.zero_bits f32
  fir.has_value %0 : f32
}

// subroutine host()
//   real, target :: ht, t
//   call inner()
// contains
//   subroutine inner()
//     ht = 2.
//   end subroutine
// end subroutine
//
// After inner is inlined into host, the host associated variable is the
// local variable of the host that is captured in the internal procedure.

// CHECK-LABEL: Testing : "_QPhost"
// CHECK-DAG: ht#0 <-> ht.inner#0: MayAlias
// CHECK-DAG: t#0 <-> ht.inner#0: NoAlias
// CHECK-DAG: ht#0 <-> t#0: NoAlias

func.func @_QPhost() {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca f32 <{bindc_name = "ht", uniq_name = "_QFhostEht"}> {fir.target}
  %2:2 = hlfir.declare %1 uniq_name("_QFhostEht") fortran_attrs<target, internal_assoc> {test.ptr = "ht"} : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
  %3 = fir.alloca f32 <{bindc_name = "t", uniq_name = "_QFhostEt"}> {fir.target}
  %4:2 = hlfir.declare %3 uniq_name("_QFhostEt") fortran_attrs<target> {test.ptr = "t"} : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
  %5 = fir.alloca tuple<!fir.ref<f32>>
  %c0_i32 = arith.constant 0 : i32
  %6 = fir.coordinate_of %5, %c0_i32 : (!fir.ref<tuple<!fir.ref<f32>>>, i32) -> !fir.llvm_ptr<!fir.ref<f32>>
  fir.store %2#0 to %6 : !fir.llvm_ptr<!fir.ref<f32>>
  %7 = fir.dummy_scope : !fir.dscope
  %8 = fir.coordinate_of %5, %c0_i32 : (!fir.ref<tuple<!fir.ref<f32>>>, i32) -> !fir.llvm_ptr<!fir.ref<f32>>
  %9 = fir.load %8 : !fir.llvm_ptr<!fir.ref<f32>>
  %10:2 = hlfir.declare %9 uniq_name("_QFhostEht") fortran_attrs<target, host_assoc> {test.ptr = "ht.inner"} : (!fir.ref<f32>) -> (!fir.ref<f32>, !fir.ref<f32>)
  return
}
