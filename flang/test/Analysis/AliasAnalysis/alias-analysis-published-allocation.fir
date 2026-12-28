// An allocation without a declaration whose address is stored into a single
// descriptor becomes the data of the variable that the descriptor describes.
// Its accesses must alias the accesses through that descriptor.

// RUN: fir-opt %s -split-input-file -o /dev/null --mlir-disable-threading \
// RUN:   --allow-unregistered-dialect \
// RUN:   -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis))' \
// RUN:   2>&1 | FileCheck %s

// The answers do not depend on the source cache.
// RUN: fir-opt %s -split-input-file -o /dev/null --mlir-disable-threading \
// RUN:   --allow-unregistered-dialect \
// RUN:   -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis{source-cache=true}))' \
// RUN:   2>&1 | FileCheck %s

// subroutine dummy_var(j, n)
//   integer, allocatable :: j
//   integer :: n
//   j = n   ! j is not allocated: the assignment allocates a new buffer
// end subroutine
//
// The new buffer becomes the data of the dummy j. It does not alias the other
// dummy n, nor an unrelated allocation that is never stored into a descriptor.

// CHECK-LABEL: Testing : "_QPdummy_var"
// CHECK-DAG: n#0 <-> new#0: NoAlias
// CHECK-DAG: n#0 <-> j.data#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias
// CHECK-DAG: n#0 <-> tmp#0: NoAlias
// CHECK-DAG: new#0 <-> tmp#0: NoAlias
// CHECK-DAG: j.data#0 <-> tmp#0: NoAlias

func.func @_QPdummy_var(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFdummy_varEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFdummy_varEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.allocmem i32 {test.ptr = "new"}
  fir.store %3 to %4 : !fir.heap<i32>
  %5 = fir.embox %4 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %5 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %6 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %7 = fir.box_addr %6 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  %8 = fir.allocmem i32 {test.ptr = "tmp"}
  fir.store %3 to %8 : !fir.heap<i32>
  fir.freemem %8 : !fir.heap<i32>
  return
}

// -----

// subroutine save_var(n)
//   integer :: n
//   integer, allocatable, save :: j
//   j = n
// end subroutine

// CHECK-LABEL: Testing : "_QPsave_var"
// CHECK-DAG: n#0 <-> new#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

fir.global internal @_QFsave_varEj : !fir.box<!fir.heap<i32>> {
  %0 = fir.zero_bits !fir.heap<i32>
  %1 = fir.embox %0 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.has_value %1 : !fir.box<!fir.heap<i32>>
}

func.func @_QPsave_var(%arg0: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.address_of(@_QFsave_varEj) : !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %1 uniq_name("_QFsave_varEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %3 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFsave_varEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.load %3 : !fir.ref<i32>
  %5 = fir.allocmem i32 {test.ptr = "new"}
  fir.store %4 to %5 : !fir.heap<i32>
  %6 = fir.embox %5 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %6 to %2 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %7 = fir.load %2 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %8 = fir.box_addr %7 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// subroutine local_var(n)
//   integer :: n, k
//   integer, allocatable :: j
//   j = n
// end subroutine
//
// The address reaches the descriptor through conversions and a rebox.

// CHECK-LABEL: Testing : "_QPlocal_var"
// CHECK-DAG: k#0 <-> new#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias
// CHECK-DAG: k#0 <-> j.data#0: NoAlias

func.func @_QPlocal_var(%arg0: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca !fir.box<!fir.heap<i32>> {bindc_name = "j", uniq_name = "_QFlocal_varEj"}
  %2 = fir.declare %1 uniq_name("_QFlocal_varEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %3 = fir.alloca i32 {bindc_name = "k", uniq_name = "_QFlocal_varEk"}
  %4 = fir.declare %3 uniq_name("_QFlocal_varEk") {test.ptr = "k"} : (!fir.ref<i32>) -> !fir.ref<i32>
  %5 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFlocal_varEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %6 = fir.load %5 : !fir.ref<i32>
  %7 = fir.allocmem i32 {test.ptr = "new"}
  fir.store %6 to %7 : !fir.heap<i32>
  %8 = fir.convert %7 : (!fir.heap<i32>) -> !fir.ref<i32>
  %9 = fir.convert %8 : (!fir.ref<i32>) -> !fir.heap<i32>
  %10 = fir.embox %9 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  %11 = fir.rebox %10 : (!fir.box<!fir.heap<i32>>) -> !fir.box<!fir.heap<i32>>
  fir.store %11 to %2 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %12 = fir.load %2 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %13 = fir.box_addr %12 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// The new buffer reaches the descriptor through a fir.if result, as in the
// reallocation of an allocatable on assignment before the CFG conversion.
// The fir.if result is either the old or the new data of j.

// CHECK-LABEL: Testing : "_QPif_join"
// CHECK-DAG: n#0 <-> j.old#0: NoAlias
// CHECK-DAG: n#0 <-> new#0: NoAlias
// CHECK-DAG: n#0 <-> joined#0: NoAlias
// CHECK-DAG: j.old#0 <-> new#0: MayAlias
// CHECK-DAG: j.old#0 <-> joined#0: MayAlias
// CHECK-DAG: new#0 <-> joined#0: MayAlias

func.func @_QPif_join(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c0_i64 = arith.constant 0 : i64
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFif_joinEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFif_joinEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %4 = fir.box_addr %3 {test.ptr = "j.old"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  %5 = fir.convert %4 : (!fir.heap<i32>) -> i64
  %6 = arith.cmpi eq, %5, %c0_i64 : i64
  %7 = fir.if %6 -> (!fir.heap<i32>) {
    %10 = fir.allocmem i32 {test.ptr = "new"}
    fir.result %10 : !fir.heap<i32>
  } else {
    fir.result %4 : !fir.heap<i32>
  }
  %8 = fir.convert %7 {test.ptr = "joined"} : (!fir.heap<i32>) -> !fir.heap<i32>
  %9 = fir.embox %7 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %9 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  return
}

// -----

// The new buffer reaches the descriptor through a block argument, as after
// the CFG conversion.

// CHECK-LABEL: Testing : "_QPcfg_join"
// CHECK-DAG: n#0 <-> new#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPcfg_join(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: i1) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFcfg_joinEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFcfg_joinEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %4 = fir.box_addr %3 : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  cf.cond_br %arg2, ^bb1, ^bb2(%4 : !fir.heap<i32>)
^bb1:
  %5 = fir.allocmem i32 {test.ptr = "new"}
  cf.br ^bb2(%5 : !fir.heap<i32>)
^bb2(%6: !fir.heap<i32>):
  %7 = fir.embox %6 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %7 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %8 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %9 = fir.box_addr %8 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// The new buffer reaches the descriptor through arith.select.

// CHECK-LABEL: Testing : "_QPselect_join"
// CHECK-DAG: n#0 <-> new#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPselect_join(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: i1) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFselect_joinEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFselect_joinEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %4 = fir.box_addr %3 : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  %5 = fir.allocmem i32 {test.ptr = "new"}
  %6 = arith.select %arg2, %5, %4 : !fir.heap<i32>
  %7 = fir.embox %6 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %7 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %8 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %9 = fir.box_addr %8 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// The address is stored into two descriptors, so the allocation has no single
// owner and may alias anything.

// CHECK-LABEL: Testing : "_QPtwo_descriptors"
// CHECK-DAG: n#0 <-> new#0: MayAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias
// CHECK-DAG: new#0 <-> k.data#0: MayAlias

func.func @_QPtwo_descriptors(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "k"}, %arg2: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtwo_descriptorsEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtwo_descriptorsEk") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %3 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtwo_descriptorsEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.allocmem i32 {test.ptr = "new"}
  %5 = fir.embox %4 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %5 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  fir.store %5 to %2 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %6 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %7 = fir.box_addr %6 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  %8 = fir.load %2 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %9 = fir.box_addr %8 {test.ptr = "k.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// The address is stored into memory that is not a descriptor, so the analysis
// loses track of it and the allocation may alias anything.

// CHECK-LABEL: Testing : "_QPraw_slot"
// CHECK-DAG: n#0 <-> new#0: MayAlias

func.func @_QPraw_slot(%arg0: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFraw_slotEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.alloca !fir.heap<i32>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  fir.store %3 to %2 : !fir.ref<!fir.heap<i32>>
  return
}

// -----

// subroutine declared_target(p)
//   integer, pointer :: p
//   integer, target :: x
//   integer :: y
//   p => x
// end subroutine
//
// A declared allocation keeps its own identity when its address is stored
// into a descriptor: the rules for POINTER and TARGET apply.

// CHECK-LABEL: Testing : "_QPdeclared_target"
// CHECK-DAG: x#0 <-> y#0: NoAlias
// CHECK-DAG: x#0 <-> p.tgt#0: MayAlias
// CHECK-DAG: y#0 <-> p.tgt#0: NoAlias

func.func @_QPdeclared_target(%arg0: !fir.ref<!fir.box<!fir.ptr<i32>>> {fir.bindc_name = "p"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFdeclared_targetEp") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.ptr<i32>>>
  %2 = fir.alloca i32 {bindc_name = "x", fir.target, uniq_name = "_QFdeclared_targetEx"}
  %3 = fir.declare %2 uniq_name("_QFdeclared_targetEx") fortran_attrs<target> {test.ptr = "x"} : (!fir.ref<i32>) -> !fir.ref<i32>
  %4 = fir.alloca i32 {bindc_name = "y", uniq_name = "_QFdeclared_targetEy"}
  %5 = fir.declare %4 uniq_name("_QFdeclared_targetEy") {test.ptr = "y"} : (!fir.ref<i32>) -> !fir.ref<i32>
  %6 = fir.convert %3 : (!fir.ref<i32>) -> !fir.ptr<i32>
  %7 = fir.embox %6 : (!fir.ptr<i32>) -> !fir.box<!fir.ptr<i32>>
  fir.store %7 to %1 : !fir.ref<!fir.box<!fir.ptr<i32>>>
  %8 = fir.load %1 : !fir.ref<!fir.box<!fir.ptr<i32>>>
  %9 = fir.box_addr %8 {test.ptr = "p.tgt"} : (!fir.box<!fir.ptr<i32>>) -> !fir.ptr<i32>
  return
}

// -----

// x is declared, so accesses to its storage follow the rules for x, even
// though an unknown operation may store the address of the storage. The walk
// meets that operation first, because the use list of the storage starts with
// its newest use, so it must not stop at the escape.

// CHECK-LABEL: Testing : "_QPdeclared_escaped"
// CHECK-DAG: y#0 <-> x.storage#0: NoAlias
// CHECK-DAG: y#0 <-> x#0: NoAlias

func.func @_QPdeclared_escaped(%arg0: !fir.ref<i32> {fir.bindc_name = "y"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFdeclared_escapedEy") {test.ptr = "y"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.alloca i32 {bindc_name = "x", uniq_name = "_QFdeclared_escapedEx", test.ptr = "x.storage"}
  %3 = fir.declare %2 uniq_name("_QFdeclared_escapedEx") {test.ptr = "x"} : (!fir.ref<i32>) -> !fir.ref<i32>
  "test.unknown"(%2) : (!fir.ref<i32>) -> ()
  return
}

// -----

// The new buffer is also the actual argument of an inlined procedure. The
// dummy argument declaration of the inlined procedure does not declare the
// allocation, so the allocation still becomes the data of j.

// CHECK-LABEL: Testing : "_QPinlined_dummy"
// CHECK-DAG: new#0 <-> callee.x#0: MustAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias
// CHECK-DAG: callee.x#0 <-> j.data#0: MayAlias

func.func @_QPinlined_dummy(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFinlined_dummyEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFinlined_dummyEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.allocmem i32 {test.ptr = "new"}
  %5 = fir.convert %4 : (!fir.heap<i32>) -> !fir.ref<i32>
  %6 = fir.dummy_scope : !fir.dscope
  %7 = fir.declare %5 dummy_scope %6 arg 1 uniq_name("_QFcalleeEx") {test.ptr = "callee.x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  fir.store %3 to %7 : !fir.ref<i32>
  %8 = fir.embox %4 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %8 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %9 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %10 = fir.box_addr %9 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// subroutine inlined_pointer(j, p, n)
//   integer, allocatable :: j
//   integer, pointer :: p
//   integer :: n
//   j = n
//   call callee(j, p)
// contains
//   subroutine callee(x, q)
//     integer, target :: x
//     integer, pointer :: q
//     q => x
//     q = 0
//   end subroutine
// end subroutine
//
// The inlined procedure also stores the address of the new buffer into the
// descriptor of p, so the buffer is not only the data of j: inside the
// inlined procedure, the target of q is the buffer.

// CHECK-LABEL: Testing : "_QPinlined_pointer"
// CHECK-DAG: new#0 <-> q.tgt#0: MayAlias
// CHECK-DAG: callee.x#0 <-> q.tgt#0: MayAlias

func.func @_QPinlined_pointer(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<!fir.box<!fir.ptr<i32>>> {fir.bindc_name = "p"}, %arg2: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFinlined_pointerEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFinlined_pointerEp") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.ptr<i32>>>
  %3 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFinlined_pointerEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.load %3 : !fir.ref<i32>
  %5 = fir.allocmem i32 {test.ptr = "new"}
  fir.store %4 to %5 : !fir.heap<i32>
  %6 = fir.embox %5 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %6 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %7 = fir.convert %5 : (!fir.heap<i32>) -> !fir.ref<i32>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.declare %7 dummy_scope %8 arg 1 uniq_name("_QFinlined_pointerFcalleeEx") fortran_attrs<target> {test.ptr = "callee.x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %10 = fir.declare %2 dummy_scope %8 arg 2 uniq_name("_QFinlined_pointerFcalleeEq") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.ptr<i32>>>
  %11 = fir.convert %9 : (!fir.ref<i32>) -> !fir.ptr<i32>
  %12 = fir.embox %11 : (!fir.ptr<i32>) -> !fir.box<!fir.ptr<i32>>
  fir.store %12 to %10 : !fir.ref<!fir.box<!fir.ptr<i32>>>
  %13 = fir.load %10 : !fir.ref<!fir.box<!fir.ptr<i32>>>
  %14 = fir.box_addr %13 {test.ptr = "q.tgt"} : (!fir.box<!fir.ptr<i32>>) -> !fir.ptr<i32>
  %c0_i32 = arith.constant 0 : i32
  fir.store %c0_i32 to %14 : !fir.ptr<i32>
  return
}

// -----

// An operation that the analysis does not know uses the address of the new
// buffer. The operation may store the address anywhere, so the buffer may
// alias anything.

// CHECK-LABEL: Testing : "_QPunknown_use"
// CHECK-DAG: n#0 <-> new#0: MayAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPunknown_use(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFunknown_useEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFunknown_useEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  %4 = fir.convert %3 : (!fir.heap<i32>) -> !fir.ref<i32>
  "test.unknown"(%4) : (!fir.ref<i32>) -> ()
  %5 = fir.embox %3 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %5 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %6 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %7 = fir.box_addr %6 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// The address of the new buffer is returned to the caller, which may store
// it anywhere.

// CHECK-LABEL: Testing : "_QPreturned"
// CHECK-DAG: n#0 <-> new#0: MayAlias

func.func @_QPreturned(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) -> !fir.heap<i32> {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFreturnedEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFreturnedEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  %4 = fir.embox %3 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %4 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  return %3 : !fir.heap<i32>
}

// -----

// The address of the new buffer is stored into memory as a part of an
// aggregate.

// CHECK-LABEL: Testing : "_QPaggregate"
// CHECK-DAG: n#0 <-> new#0: MayAlias

func.func @_QPaggregate(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFaggregateEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFaggregateEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  %4 = fir.embox %3 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %4 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %5 = fir.alloca tuple<i64, !fir.heap<i32>>
  %6 = fir.undefined tuple<i64, !fir.heap<i32>>
  %7 = fir.insert_value %6, %3, [1 : index] : (tuple<i64, !fir.heap<i32>>, !fir.heap<i32>) -> tuple<i64, !fir.heap<i32>>
  fir.store %7 to %5 : !fir.ref<tuple<i64, !fir.heap<i32>>>
  return
}

// -----

// The new buffer is passed to a procedure and its address is compared. Neither
// stores the address, so the buffer still becomes the data of j.

// CHECK-LABEL: Testing : "_QPcall_and_compare"
// CHECK-DAG: n#0 <-> new#0: NoAlias
// CHECK-DAG: n#0 <-> j.data#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func private @_QPsub(!fir.ref<i32>)

func.func @_QPcall_and_compare(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c0_i64 = arith.constant 0 : i64
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFcall_and_compareEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFcall_and_compareEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  %4 = fir.convert %3 : (!fir.heap<i32>) -> !fir.ref<i32>
  fir.call @_QPsub(%4) : (!fir.ref<i32>) -> ()
  %5 = fir.convert %3 : (!fir.heap<i32>) -> i64
  %6 = arith.cmpi ne, %5, %c0_i64 : i64
  %7 = fir.embox %3 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %7 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %8 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %9 = fir.box_addr %8 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// An expression has no address. The assignment copies the value of the
// expression into x, so the storage of the expression stays distinct from x.
// The storage gets an address only in the variable that hlfir.associate
// returns, and that address may be stored anywhere by an unknown operation.

// CHECK-LABEL: Testing : "_QPexpr_assign"
// CHECK-DAG: x#0 <-> tmp#0: NoAlias

// CHECK-LABEL: Testing : "_QPexpr_associate"
// CHECK-DAG: x#0 <-> tmp#0: MayAlias

func.func @_QPexpr_assign(%arg0: !fir.ref<!fir.array<2xi32>> {fir.bindc_name = "x"}) {
  %c2 = arith.constant 2 : index
  %true = arith.constant true
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c2 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFexpr_assignEx") {test.ptr = "x"} : (!fir.ref<!fir.array<2xi32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<2xi32>>, !fir.ref<!fir.array<2xi32>>)
  %3 = fir.allocmem !fir.array<2xi32> {bindc_name = ".tmp.arrayctor", uniq_name = ""}
  %4:2 = hlfir.declare %3(%1) uniq_name(".tmp.arrayctor") : (!fir.heap<!fir.array<2xi32>>, !fir.shape<1>) -> (!fir.heap<!fir.array<2xi32>>, !fir.heap<!fir.array<2xi32>>)
  %5 = hlfir.as_expr %4#0 move %true {test.ptr = "tmp"} : (!fir.heap<!fir.array<2xi32>>, i1) -> !hlfir.expr<2xi32>
  hlfir.assign %5 to %2#0 : !hlfir.expr<2xi32>, !fir.ref<!fir.array<2xi32>>
  hlfir.destroy %5 : !hlfir.expr<2xi32>
  return
}

func.func @_QPexpr_associate(%arg0: !fir.ref<!fir.array<2xi32>> {fir.bindc_name = "x"}) {
  %c2 = arith.constant 2 : index
  %true = arith.constant true
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c2 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFexpr_associateEx") {test.ptr = "x"} : (!fir.ref<!fir.array<2xi32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<2xi32>>, !fir.ref<!fir.array<2xi32>>)
  %3 = fir.allocmem !fir.array<2xi32> {bindc_name = ".tmp.arrayctor", uniq_name = ""}
  %4:2 = hlfir.declare %3(%1) uniq_name(".tmp.arrayctor") : (!fir.heap<!fir.array<2xi32>>, !fir.shape<1>) -> (!fir.heap<!fir.array<2xi32>>, !fir.heap<!fir.array<2xi32>>)
  %5 = hlfir.as_expr %4#0 move %true {test.ptr = "tmp"} : (!fir.heap<!fir.array<2xi32>>, i1) -> !hlfir.expr<2xi32>
  %6:3 = hlfir.associate %5(%1) uniq_name("adapt.valuebyref") : (!hlfir.expr<2xi32>, !fir.shape<1>) -> (!fir.ref<!fir.array<2xi32>>, !fir.ref<!fir.array<2xi32>>, i1)
  "test.unknown"(%6#0) : (!fir.ref<!fir.array<2xi32>>) -> ()
  hlfir.end_associate %6#1, %6#2 : !fir.ref<!fir.array<2xi32>>, i1
  hlfir.destroy %5 : !hlfir.expr<2xi32>
  return
}

// -----

// An expression that fir.if yields is the result of fir.if, so the new buffer
// may be the storage of that result, which gets an address in the variable
// that hlfir.associate returns.

// CHECK-LABEL: Testing : "_QPexpr_yielded"
// CHECK-DAG: x#0 <-> new#0: MayAlias

func.func @_QPexpr_yielded(%arg0: !fir.ref<!fir.array<2xi32>> {fir.bindc_name = "x"}, %arg1: i1) {
  %c2 = arith.constant 2 : index
  %true = arith.constant true
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c2 : (index) -> !fir.shape<1>
  %2:2 = hlfir.declare %arg0(%1) dummy_scope %0 arg 1 uniq_name("_QFexpr_yieldedEx") {test.ptr = "x"} : (!fir.ref<!fir.array<2xi32>>, !fir.shape<1>, !fir.dscope) -> (!fir.ref<!fir.array<2xi32>>, !fir.ref<!fir.array<2xi32>>)
  %3 = fir.allocmem !fir.array<2xi32> {test.ptr = "new"}
  %4 = hlfir.as_expr %3 move %true : (!fir.heap<!fir.array<2xi32>>, i1) -> !hlfir.expr<2xi32>
  %5 = fir.if %arg1 -> (!hlfir.expr<2xi32>) {
    fir.result %4 : !hlfir.expr<2xi32>
  } else {
    %7 = hlfir.as_expr %2#0 : (!fir.ref<!fir.array<2xi32>>) -> !hlfir.expr<2xi32>
    fir.result %7 : !hlfir.expr<2xi32>
  }
  %6:3 = hlfir.associate %5(%1) uniq_name("adapt.valuebyref") : (!hlfir.expr<2xi32>, !fir.shape<1>) -> (!fir.ref<!fir.array<2xi32>>, !fir.ref<!fir.array<2xi32>>, i1)
  "test.unknown"(%6#0) : (!fir.ref<!fir.array<2xi32>>) -> ()
  hlfir.end_associate %6#1, %6#2 : !fir.ref<!fir.array<2xi32>>, i1
  hlfir.destroy %5 : !hlfir.expr<2xi32>
  return
}

// -----

// The new buffer reaches the descriptor through the iter_args and the result
// of a loop.

// CHECK-LABEL: Testing : "_QPloop_carried"
// CHECK-DAG: n#0 <-> new#0: NoAlias
// CHECK-DAG: n#0 <-> j.data#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPloop_carried(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFloop_carriedEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFloop_carriedEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  %4 = fir.do_loop %arg2 = %c1 to %c2 step %c1 iter_args(%arg3 = %3) -> (!fir.heap<i32>) {
    %8 = fir.load %2 : !fir.ref<i32>
    fir.store %8 to %arg3 : !fir.heap<i32>
    fir.result %arg3 : !fir.heap<i32>
  }
  %5 = fir.embox %4 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %5 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %6 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %7 = fir.box_addr %6 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// fir.copy accesses the memory of its operands, and does not store their
// addresses. So the new buffer that is copied into and out of is only the
// data of j, and the buffer that is only copied into is not the data of any
// variable.

// CHECK-LABEL: Testing : "_QPcopied"
// CHECK-DAG: x#0 <-> new#0: NoAlias
// CHECK-DAG: x#0 <-> j.data#0: NoAlias
// CHECK-DAG: x#0 <-> tmp#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias
// CHECK-DAG: new#0 <-> tmp#0: NoAlias
// CHECK-DAG: tmp#0 <-> j.data#0: NoAlias

func.func @_QPcopied(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<2xi32>>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<!fir.array<2xi32>> {fir.bindc_name = "x"}) {
  %c2 = arith.constant 2 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFcopiedEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<2xi32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<2xi32>>>>
  %s = fir.shape %c2 : (index) -> !fir.shape<1>
  %2 = fir.declare %arg1(%s) dummy_scope %0 arg 2 uniq_name("_QFcopiedEx") {test.ptr = "x"} : (!fir.ref<!fir.array<2xi32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<2xi32>>
  %3 = fir.allocmem !fir.array<2xi32> {test.ptr = "new"}
  fir.copy %2 to %3 no_overlap : !fir.ref<!fir.array<2xi32>>, !fir.heap<!fir.array<2xi32>>
  %4 = fir.allocmem !fir.array<2xi32> {test.ptr = "tmp"}
  fir.copy %3 to %4 no_overlap : !fir.heap<!fir.array<2xi32>>, !fir.heap<!fir.array<2xi32>>
  %5 = fir.embox %3 : (!fir.heap<!fir.array<2xi32>>) -> !fir.box<!fir.heap<!fir.array<2xi32>>>
  fir.store %5 to %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<2xi32>>>>
  %6 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<2xi32>>>>
  %7 = fir.box_addr %6 {test.ptr = "j.data"} : (!fir.box<!fir.heap<!fir.array<2xi32>>>) -> !fir.heap<!fir.array<2xi32>>
  fir.freemem %4 : !fir.heap<!fir.array<2xi32>>
  return
}

// -----

// llvm.store uses the address of the new buffer both as the stored value and
// as the address of the store, so it stores the address into the buffer. The
// address is loaded back and stored into the descriptor of j, so j.data is the
// new buffer.

// CHECK-LABEL: Testing : "_QPself_store"
// CHECK-DAG: n#0 <-> new#0: MayAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPself_store(%arg0: !fir.ref<!fir.box<!fir.heap<i64>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFself_storeEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i64>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i64>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFself_storeEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.allocmem i64 {test.ptr = "new"}
  %4 = fir.convert %3 : (!fir.heap<i64>) -> !llvm.ptr
  llvm.store %4, %4 : !llvm.ptr, !llvm.ptr
  %5 = fir.load %3 : !fir.heap<i64>
  %6 = fir.convert %5 : (i64) -> !fir.heap<i64>
  %7 = fir.embox %6 : (!fir.heap<i64>) -> !fir.box<!fir.heap<i64>>
  fir.store %7 to %1 : !fir.ref<!fir.box<!fir.heap<i64>>>
  %8 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i64>>>
  %9 = fir.box_addr %8 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i64>>) -> !fir.heap<i64>
  return
}

// -----

// fir.assert passes the address of the new buffer on through its result. It
// writes the state of the Fortran runtime, which no pointer can address, but
// a write to such a resource may keep the address. So the new buffer escapes.

// CHECK-LABEL: Testing : "_QPguarded"
// CHECK-DAG: x#0 <-> new#0: MayAlias
// CHECK-DAG: x#0 <-> j.data#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPguarded(%arg0: !fir.ref<!fir.box<!fir.heap<i32>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "x"}, %arg2: i1) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFguardedEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<i32>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<i32>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFguardedEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  %4 = fir.assert %arg2, argument, "guard" guard(%3 : !fir.heap<i32>)
  %5 = fir.embox %4 : (!fir.heap<i32>) -> !fir.box<!fir.heap<i32>>
  fir.store %5 to %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %6 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<i32>>>
  %7 = fir.box_addr %6 {test.ptr = "j.data"} : (!fir.box<!fir.heap<i32>>) -> !fir.heap<i32>
  return
}

// -----

// acc.present stores no address: the OpenACC runtime keeps the host address of
// the data only to find the device copy. So the new buffer does not escape.

// CHECK-LABEL: Testing : "_QPpresent"
// CHECK-DAG: x#0 <-> new#0: NoAlias

func.func @_QPpresent(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFpresentEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem i32 {test.ptr = "new"}
  %3 = acc.present varPtr(%2 : !fir.heap<i32>) -> !fir.heap<i32>
  return
}

// -----

// acc.copyin gives the region the device copy of the new buffer or, without a
// device, the buffer itself. An access to the copy follows the rules for the
// buffer, so the walk follows the address into the copy. The declaration of
// the copy does not declare the buffer, and the address of the copy escapes.

// CHECK-LABEL: Testing : "_QPacc_copyin"
// CHECK-DAG: x#0 <-> new#0: MayAlias

func.func @_QPacc_copyin(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFacc_copyinEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem i32 {test.ptr = "new"}
  %3 = acc.copyin varPtr(%2 : !fir.heap<i32>) -> !fir.heap<i32>
  acc.parallel dataOperands(%3 : !fir.heap<i32>) {
    %4 = fir.declare %3 uniq_name("_QFacc_copyinEy") : (!fir.heap<i32>) -> !fir.heap<i32>
    "test.unknown"(%4) : (!fir.heap<i32>) -> ()
    acc.yield
  }
  acc.copyout accPtr(%3 : !fir.heap<i32>) to varPtr(%2 : !fir.heap<i32>)
  return
}

// -----

// A private clause gives the region a copy of the new buffer. An access to the
// copy follows the rules for the buffer, so the walk follows the address into
// the copy, which escapes.

// CHECK-LABEL: Testing : "_QPomp_private"
// CHECK-DAG: x#0 <-> new#0: MayAlias

omp.private {type = private} @_QFomp_privateEy_private_i32 : i32

func.func @_QPomp_private(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFomp_privateEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem i32 {test.ptr = "new"}
  omp.parallel private(@_QFomp_privateEy_private_i32 %2 -> %arg1 : !fir.heap<i32>) {
    "test.unknown"(%arg1) : (!fir.heap<i32>) -> ()
    omp.terminator
  }
  return
}

// -----

// A task_reduction clause gives the region the new buffer itself, and the
// region passes its address to an operation that may store it anywhere.

// CHECK-LABEL: Testing : "_QPomp_task_reduction"
// CHECK-DAG: x#0 <-> new#0: MayAlias

omp.declare_reduction @add_reduction_i32 : i32 init {
^bb0(%arg0: i32):
  %c0_i32 = arith.constant 0 : i32
  omp.yield(%c0_i32 : i32)
} combiner {
^bb0(%arg0: i32, %arg1: i32):
  %0 = arith.addi %arg0, %arg1 : i32
  omp.yield(%0 : i32)
}

func.func @_QPomp_task_reduction(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFomp_task_reductionEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem i32 {test.ptr = "new"}
  omp.taskgroup task_reduction(@add_reduction_i32 %2 -> %arg1 : !fir.heap<i32>) {
    "test.unknown"(%arg1) : (!fir.heap<i32>) -> ()
    omp.terminator
  }
  return
}

// -----

// The runtime keeps the address of a mapped variable only to find its device
// copy, so omp.target_data stores no address, and neither does omp.map.info.

// CHECK-LABEL: Testing : "_QPomp_target_data"
// CHECK-DAG: x#0 <-> new#0: NoAlias

func.func @_QPomp_target_data(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFomp_target_dataEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem i32 {test.ptr = "new"}
  %3 = omp.map.info var_ptr(%2 : !fir.heap<i32>, i32) map_clauses(tofrom) capture(ByRef) -> !fir.heap<i32>
  omp.target_data map_entries(%3 : !fir.heap<i32>) {
    omp.terminator
  }
  return
}

// -----

// With a nowait clause, the task that omp.target_update makes may access the
// new buffer after the operation, through the address that the runtime keeps.
// So the new buffer escapes. Without a nowait clause, the buffer that the
// operation updates does not.

// CHECK-LABEL: Testing : "_QPomp_target_update_nowait"
// CHECK-DAG: x#0 <-> new#0: MayAlias
// CHECK-DAG: x#0 <-> waited#0: NoAlias

func.func @_QPomp_target_update_nowait(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFomp_target_update_nowaitEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem i32 {test.ptr = "new"}
  %3 = omp.map.info var_ptr(%2 : !fir.heap<i32>, i32) map_clauses(from) capture(ByRef) -> !fir.heap<i32>
  omp.target_update map_entries(%3 : !fir.heap<i32>) nowait
  %4 = fir.allocmem i32 {test.ptr = "waited"}
  %5 = omp.map.info var_ptr(%4 : !fir.heap<i32>, i32) map_clauses(from) capture(ByRef) -> !fir.heap<i32>
  omp.target_update map_entries(%5 : !fir.heap<i32>)
  return
}

// -----

// A map clause of omp.target gives the region the device copy of the new
// buffer or, without a device, the buffer itself. The walk follows the address
// into either one. The declaration in the region does not declare the buffer
// if it declares the device copy, so the walk goes on through it: the address
// of the escaped buffer escapes there, and the address of the new buffer goes
// nowhere.

// CHECK-LABEL: Testing : "_QPomp_target"
// CHECK-DAG: x#0 <-> new#0: NoAlias
// CHECK-DAG: x#0 <-> escaped#0: MayAlias

func.func @_QPomp_target(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFomp_targetEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem i32 {test.ptr = "new"}
  %3 = omp.map.info var_ptr(%2 : !fir.heap<i32>, i32) map_clauses(tofrom) capture(ByRef) -> !fir.heap<i32>
  %5 = fir.allocmem i32 {test.ptr = "escaped"}
  %6 = omp.map.info var_ptr(%5 : !fir.heap<i32>, i32) map_clauses(tofrom) capture(ByRef) -> !fir.heap<i32>
  omp.target kernel_type(generic) map_entries(%3 -> %arg1, %6 -> %arg2 : !fir.heap<i32>, !fir.heap<i32>) {
    %4 = fir.declare %arg1 uniq_name("_QFomp_targetEy") : (!fir.heap<i32>) -> !fir.heap<i32>
    %7 = fir.declare %arg2 uniq_name("_QFomp_targetEz") : (!fir.heap<i32>) -> !fir.heap<i32>
    "test.unknown"(%7) : (!fir.heap<i32>) -> ()
    omp.terminator
  }
  return
}

// -----

// omp.threadprivate gives the executing thread its copy of the new buffer,
// which is the buffer itself in the initial thread. The walk follows the
// address into the copy. Its declaration does not declare the buffer, and
// nothing passes the address on. An unused copy passes nothing on either.

// CHECK-LABEL: Testing : "_QPomp_threadprivate"
// CHECK-DAG: x#0 <-> new#0: NoAlias
// CHECK-DAG: x#0 <-> unused#0: NoAlias

func.func @_QPomp_threadprivate(%arg0: !fir.ref<i32> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFomp_threadprivateEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.alloca i32 {test.ptr = "new"}
  %3 = omp.threadprivate %2 : !fir.ref<i32> -> !fir.ref<i32>
  %4 = fir.declare %3 uniq_name("_QFomp_threadprivateEy") : (!fir.ref<i32>) -> !fir.ref<i32>
  %5 = fir.alloca i32 {test.ptr = "unused"}
  %6 = omp.threadprivate %5 : !fir.ref<i32> -> !fir.ref<i32>
  return
}

// -----

// An assignment of a derived type to a temporary reads the contents of its
// right-hand side and writes the contents of its left-hand side, but stores
// the address of neither. So the new buffer that is assigned to is only the
// data of j.

// CHECK-LABEL: Testing : "_QPassigned"
// CHECK-DAG: x#0 <-> new#0: NoAlias
// CHECK-DAG: x#0 <-> j.data#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPassigned(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassignedTt{c:i32}>>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<!fir.type<_QFassignedTt{c:i32}>> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFassignedEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.type<_QFassignedTt{c:i32}>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassignedTt{c:i32}>>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFassignedEx") {test.ptr = "x"} : (!fir.ref<!fir.type<_QFassignedTt{c:i32}>>, !fir.dscope) -> !fir.ref<!fir.type<_QFassignedTt{c:i32}>>
  %3 = fir.allocmem !fir.type<_QFassignedTt{c:i32}> {test.ptr = "new"}
  hlfir.assign %2 to %3 temporary_lhs : !fir.ref<!fir.type<_QFassignedTt{c:i32}>>, !fir.heap<!fir.type<_QFassignedTt{c:i32}>>
  %4 = fir.embox %3 : (!fir.heap<!fir.type<_QFassignedTt{c:i32}>>) -> !fir.box<!fir.heap<!fir.type<_QFassignedTt{c:i32}>>>
  fir.store %4 to %1 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassignedTt{c:i32}>>>>
  %5 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassignedTt{c:i32}>>>>
  %6 = fir.box_addr %5 {test.ptr = "j.data"} : (!fir.box<!fir.heap<!fir.type<_QFassignedTt{c:i32}>>>) -> !fir.heap<!fir.type<_QFassignedTt{c:i32}>>
  return
}

// -----

// Any other assignment of a derived type may call a final subroutine or a
// defined assignment, which may store the address of either side. So the
// new buffer that is assigned from may be reached through other pointers.

// CHECK-LABEL: Testing : "_QPassigned_from"
// CHECK-DAG: x#0 <-> new#0: MayAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPassigned_from(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<!fir.type<_QFassigned_fromTt{c:i32}>> {fir.bindc_name = "x"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFassigned_fromEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFassigned_fromEx") {test.ptr = "x"} : (!fir.ref<!fir.type<_QFassigned_fromTt{c:i32}>>, !fir.dscope) -> !fir.ref<!fir.type<_QFassigned_fromTt{c:i32}>>
  %3 = fir.allocmem !fir.type<_QFassigned_fromTt{c:i32}> {test.ptr = "new"}
  hlfir.assign %2 to %3 temporary_lhs : !fir.ref<!fir.type<_QFassigned_fromTt{c:i32}>>, !fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>
  hlfir.assign %3 to %2 : !fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>, !fir.ref<!fir.type<_QFassigned_fromTt{c:i32}>>
  %4 = fir.embox %3 : (!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>) -> !fir.box<!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>>
  fir.store %4 to %1 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>>>
  %5 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>>>
  %6 = fir.box_addr %5 {test.ptr = "j.data"} : (!fir.box<!fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>>) -> !fir.heap<!fir.type<_QFassigned_fromTt{c:i32}>>
  return
}

// -----

// fir.char_convert reads the contents of x and writes the contents of the new
// buffer, but stores neither address. So the new buffer is only the data of j.

// CHECK-LABEL: Testing : "_QPconverted"
// CHECK-DAG: x#0 <-> new#0: NoAlias
// CHECK-DAG: x#0 <-> j.data#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPconverted(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.char<2,4>>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<!fir.char<1,4>> {fir.bindc_name = "x"}) {
  %c4 = arith.constant 4 : index
  %c4_i32 = arith.constant 4 : i32
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFconvertedEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.char<2,4>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.char<2,4>>>>
  %2 = fir.declare %arg1 typeparams %c4 dummy_scope %0 arg 2 uniq_name("_QFconvertedEx") {test.ptr = "x"} : (!fir.ref<!fir.char<1,4>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,4>>
  %3 = fir.allocmem !fir.char<2,4> {test.ptr = "new"}
  fir.char_convert %2 for %c4_i32 to %3 : !fir.ref<!fir.char<1,4>>, i32, !fir.heap<!fir.char<2,4>>
  %4 = fir.embox %3 : (!fir.heap<!fir.char<2,4>>) -> !fir.box<!fir.heap<!fir.char<2,4>>>
  fir.store %4 to %1 : !fir.ref<!fir.box<!fir.heap<!fir.char<2,4>>>>
  %5 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.char<2,4>>>>
  %6 = fir.box_addr %5 {test.ptr = "j.data"} : (!fir.box<!fir.heap<!fir.char<2,4>>>) -> !fir.heap<!fir.char<2,4>>
  return
}

// -----

// hlfir.copy_in reads the data of the new buffer, and hlfir.copy_out may write
// it. Neither stores the address of the buffer. So the new buffer is only the
// data of j.

// CHECK-LABEL: Testing : "_QPcopied_in"
// CHECK-DAG: x#0 <-> new#0: NoAlias
// CHECK-DAG: x#0 <-> j.data#0: NoAlias
// CHECK-DAG: new#0 <-> j.data#0: MayAlias

func.func @_QPcopied_in(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>> {fir.bindc_name = "j"}, %arg1: !fir.ref<i32> {fir.bindc_name = "x"}, %arg2: index) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFcopied_inEj") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFcopied_inEx") {test.ptr = "x"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %tmp = fir.alloca !fir.box<!fir.heap<!fir.array<?xi32>>>
  %3 = fir.allocmem !fir.array<?xi32>, %arg2 {test.ptr = "new"}
  %s = fir.shape %arg2 : (index) -> !fir.shape<1>
  %4 = fir.embox %3(%s) : (!fir.heap<!fir.array<?xi32>>, !fir.shape<1>) -> !fir.box<!fir.heap<!fir.array<?xi32>>>
  %5:3 = hlfir.copy_in %4 to %tmp : (!fir.box<!fir.heap<!fir.array<?xi32>>>, !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>) -> (!fir.box<!fir.heap<!fir.array<?xi32>>>, i1, i1)
  hlfir.copy_out %tmp, %5#1, %5#2 to %4 : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>, i1, i1, !fir.box<!fir.heap<!fir.array<?xi32>>>) -> ()
  fir.store %4 to %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>
  %6 = fir.load %1 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xi32>>>>
  %7 = fir.box_addr %6 {test.ptr = "j.data"} : (!fir.box<!fir.heap<!fir.array<?xi32>>>) -> !fir.heap<!fir.array<?xi32>>
  return
}

// -----

// The address of the new buffer is stored into a descriptor that is a
// component of the buffer, so the source of the descriptor depends on the
// source of the buffer. new.v and self.data.v are the same memory.

// CHECK-LABEL: Testing : "_QPcycle"
// CHECK-DAG: new#0 <-> self.data#0: MayAlias
// CHECK-DAG: self.data#0 <-> new.v#0: MayAlias
// CHECK-DAG: self.data.v#0 <-> new.v#0: MayAlias

func.func @_QPcycle(%arg0: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFcycleEn") {test.ptr = "n"} : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.allocmem !fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}> {test.ptr = "new"}
  %3 = fir.coordinate_of %2, self {test.ptr = "self"} : (!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>) -> !fir.ref<!fir.box<!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>>>
  %4 = fir.embox %2 : (!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>) -> !fir.box<!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>>
  fir.store %4 to %3 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>>>
  %5 = fir.load %3 : !fir.ref<!fir.box<!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>>>
  %6 = fir.box_addr %5 {test.ptr = "self.data"} : (!fir.box<!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>>) -> !fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>
  %7 = fir.coordinate_of %6, v {test.ptr = "self.data.v"} : (!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>) -> !fir.ref<i32>
  %8 = fir.coordinate_of %2, v {test.ptr = "new.v"} : (!fir.heap<!fir.type<_QFcycleTnode{v:i32,self:!fir.box<!fir.heap<!fir.type<_QFcycleTnode>>>}>>) -> !fir.ref<i32>
  return
}

// -----

// The extent of the new buffer, read from its descriptor, is stored into x.
// The bounds of a descriptor come from its shape, not from the address of its
// data, so the new buffer does not escape.

// CHECK-LABEL: Testing : "_QPstored_extent"
// CHECK-DAG: x#0 <-> new#0: NoAlias

func.func @_QPstored_extent(%arg0: !fir.ref<i64> {fir.bindc_name = "x"}, %arg1: index) {
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFstored_extentEx") {test.ptr = "x"} : (!fir.ref<i64>, !fir.dscope) -> !fir.ref<i64>
  %2 = fir.allocmem !fir.array<?xf32>, %arg1 {test.ptr = "new"}
  %3 = fir.shape %arg1 : (index) -> !fir.shape<1>
  %4 = fir.embox %2(%3) : (!fir.heap<!fir.array<?xf32>>, !fir.shape<1>) -> !fir.box<!fir.heap<!fir.array<?xf32>>>
  %5:3 = fir.box_dims %4, %c0 : (!fir.box<!fir.heap<!fir.array<?xf32>>>, index) -> (index, index, index)
  %6 = fir.convert %5#1 : (index) -> i64
  fir.store %6 to %1 : !fir.ref<i64>
  return
}

// -----

// The index of a load from x is computed from the address of the new buffer,
// and the loaded value is stored into y. The memory of x could hold the address
// only after a store of it, so the new buffer does not escape.

// CHECK-LABEL: Testing : "_QPload_index"
// CHECK-DAG: x#0 <-> new#0: NoAlias
// CHECK-DAG: y#0 <-> new#0: NoAlias

func.func @_QPload_index(%arg0: !fir.ref<!fir.array<2xi64>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i64> {fir.bindc_name = "y"}) {
  %c0_i64 = arith.constant 0 : i64
  %c2 = arith.constant 2 : index
  %0 = fir.dummy_scope : !fir.dscope
  %s = fir.shape %c2 : (index) -> !fir.shape<1>
  %1 = fir.declare %arg0(%s) dummy_scope %0 arg 1 uniq_name("_QFload_indexEx") {test.ptr = "x"} : (!fir.ref<!fir.array<2xi64>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<2xi64>>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFload_indexEy") {test.ptr = "y"} : (!fir.ref<i64>, !fir.dscope) -> !fir.ref<i64>
  %3 = fir.allocmem i32 {test.ptr = "new"}
  %4 = fir.convert %3 : (!fir.heap<i32>) -> i64
  %5 = arith.cmpi ne, %4, %c0_i64 : i64
  %6 = arith.index_cast %5 : i1 to index
  %7 = fir.convert %1 : (!fir.ref<!fir.array<2xi64>>) -> memref<2xi64>
  %8 = memref.load %7[%6] : memref<2xi64>
  fir.store %8 to %2 : !fir.ref<i64>
  return
}

// -----

// The lower bound of the new buffer, read from its descriptor, is a part of the
// index of a load from the buffer, and the loaded value is stored into y.
// Neither the bound nor the loaded value holds the address, so the new buffer
// does not escape.

// CHECK-LABEL: Testing : "_QPbound_index"
// CHECK-DAG: y#0 <-> new#0: NoAlias

func.func @_QPbound_index(%arg0: !fir.ref<f32> {fir.bindc_name = "y"}, %arg1: index, %arg2: index, %arg3: index) {
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFbound_indexEy") {test.ptr = "y"} : (!fir.ref<f32>, !fir.dscope) -> !fir.ref<f32>
  %2 = fir.allocmem !fir.array<?xf32>, %arg1 {test.ptr = "new"}
  %3 = fir.shape_shift %arg2, %arg1 : (index, index) -> !fir.shapeshift<1>
  %4 = fir.embox %2(%3) : (!fir.heap<!fir.array<?xf32>>, !fir.shapeshift<1>) -> !fir.box<!fir.heap<!fir.array<?xf32>>>
  %5:3 = fir.box_dims %4, %c0 : (!fir.box<!fir.heap<!fir.array<?xf32>>>, index) -> (index, index, index)
  %6 = arith.subi %arg3, %5#0 : index
  %7 = fir.convert %2 : (!fir.heap<!fir.array<?xf32>>) -> memref<?xf32>
  %8 = memref.load %7[%6] : memref<?xf32>
  fir.store %8 to %1 : !fir.ref<f32>
  return
}
