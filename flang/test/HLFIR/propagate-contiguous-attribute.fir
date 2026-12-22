// RUN: fir-opt --propagate-fortran-attrs --split-input-file %s | FileCheck %s

//subroutine test1(x, n, k1, k2)
//  real :: x(n)
//  x(1:k1) = x(k1+1:k2)
//end subroutine test1

// CHECK-LABEL:   func.func @_QPtest1(
func.func @_QPtest1(%arg0: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "x"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "k1"}, %arg3: !fir.ref<i32> {fir.bindc_name = "k2"}) {
  %c1 = arith.constant 1 : index
  %c1_i32 = arith.constant 1 : i32
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg2 dummy_scope %0 uniq_name("_QFtest1Ek1") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %2:2 = hlfir.declare %arg3 dummy_scope %0 uniq_name("_QFtest1Ek2") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFtest1En") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %4 = fir.load %3#0 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> index
  %6 = arith.cmpi sgt, %5, %c0 : index
  %7 = arith.select %6, %5, %c0 : index
  %8 = fir.shape %7 : (index) -> !fir.shape<1>
  %9:2 = hlfir.declare %arg0(%8) dummy_scope %0 uniq_name("_QFtest1Ex") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
  %10 = fir.load %1#0 : !fir.ref<i32>
  %11 = arith.addi %10, %c1_i32 overflow<nsw> : i32
  %12 = fir.load %2#0 : !fir.ref<i32>
  %13 = fir.convert %11 : (i32) -> index
  %14 = fir.convert %12 : (i32) -> index
  %15 = arith.subi %14, %13 : index
  %16 = arith.addi %15, %c1 : index
  %17 = arith.cmpi sgt, %16, %c0 : index
  %18 = arith.select %17, %16, %c0 : index
  %19 = fir.shape %18 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  %20 = hlfir.designate %9#0 (%13:%14:%c1)  shape %19 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  %21 = fir.convert %10 : (i32) -> index
  %22 = arith.cmpi sgt, %21, %c0 : index
  %23 = arith.select %22, %21, %c0 : index
  %24 = fir.shape %23 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  %25 = hlfir.designate %9#0 (%c1:%21:%c1)  shape %24 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  hlfir.assign %20 to %25 : !fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>
  return
}

// -----

//subroutine test2(x, n, k1, k2)
//  real, contiguous :: x(:)
//  x(1:k1) = x(k1+1:k2)
//end subroutine test2

// CHECK-LABEL:   func.func @_QPtest2(
func.func @_QPtest2(%arg0: !fir.box<!fir.array<?xf32>> {fir.bindc_name = "x", fir.contiguous}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "k1"}, %arg3: !fir.ref<i32> {fir.bindc_name = "k2"}) {
  %c1_i32 = arith.constant 1 : i32
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg2 dummy_scope %0 uniq_name("_QFtest2Ek1") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %2:2 = hlfir.declare %arg3 dummy_scope %0 uniq_name("_QFtest2Ek2") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %3:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFtest2En") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %4 = fir.box_addr %arg0 : (!fir.box<!fir.array<?xf32>>) -> !fir.ref<!fir.array<?xf32>>
  %5:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
  %6 = fir.shape_shift %c1, %5#1 : (index, index) -> !fir.shapeshift<1>
  %7:2 = hlfir.declare %4(%6) dummy_scope %0 uniq_name("_QFtest2Ex") fortran_attrs<contiguous> : (!fir.ref<!fir.array<?xf32>>, !fir.shapeshift<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
  %8 = fir.load %1#0 : !fir.ref<i32>
  %9 = arith.addi %8, %c1_i32 overflow<nsw> : i32
  %10 = fir.load %2#0 : !fir.ref<i32>
  %11 = fir.convert %9 : (i32) -> index
  %12 = fir.convert %10 : (i32) -> index
  %13 = arith.subi %12, %11 : index
  %14 = arith.addi %13, %c1 : index
  %15 = arith.cmpi sgt, %14, %c0 : index
  %16 = arith.select %15, %14, %c0 : index
  %17 = fir.shape %16 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  %18 = hlfir.designate %7#0 (%11:%12:%c1)  shape %17 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  %19 = fir.convert %8 : (i32) -> index
  %20 = arith.cmpi sgt, %19, %c0 : index
  %21 = arith.select %20, %19, %c0 : index
  %22 = fir.shape %21 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  %23 = hlfir.designate %7#0 (%c1:%19:%c1)  shape %22 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  hlfir.assign %18 to %23 : !fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>
  return
}

// -----

//subroutine test3
//  real :: x(10:100)
//  call inner(x)
//contains
//  subroutine inner(x) ! manually inlined
//    real :: x(:)
//    x(10:20) = x(21:31)
//  end subroutine inner
//end subroutine test3

// CHECK-LABEL:   func.func @_QPtest3() {
func.func @_QPtest3() {
  %c91 = arith.constant 91 : index
  %c10 = arith.constant 10 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca !fir.array<91xf32> {bindc_name = "x", uniq_name = "_QFtest3Ex"}
  %2 = fir.shape_shift %c10, %c91 : (index, index) -> !fir.shapeshift<1>
  %3:2 = hlfir.declare %1(%2) uniq_name("_QFtest3Ex") : (!fir.ref<!fir.array<91xf32>>, !fir.shapeshift<1>) -> (!fir.box<!fir.array<91xf32>>, !fir.ref<!fir.array<91xf32>>)
  %4 = fir.convert %3#0 : (!fir.box<!fir.array<91xf32>>) -> !fir.box<!fir.array<?xf32>>
  // inner() code:
  %c20 = arith.constant 20 : index
  %c11 = arith.constant 11 : index
  %c1 = arith.constant 1 : index
  %c31 = arith.constant 31 : index
  %c21 = arith.constant 21 : index
  %100 = fir.dummy_scope : !fir.dscope
  %101:2 = hlfir.declare %4 dummy_scope %100 uniq_name("_QFtest3FinnerEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %102 = fir.shape %c11 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %103 = hlfir.designate %101#0 (%c21:%c31:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %104 = hlfir.designate %101#0 (%c10:%c20:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  hlfir.assign %103 to %104 : !fir.box<!fir.array<11xf32>>, !fir.box<!fir.array<11xf32>>
  return
}

// -----

//subroutine test4
//  real :: x(100)
//  call inner(x)
//contains
//  subroutine inner(x) ! manually inlined
//    real :: x(:)
//    x(10:20) = x(21:31)
//  end subroutine inner
//end subroutine test4

// CHECK-LABEL:   func.func @_QPtest4() {
func.func @_QPtest4() {
  %c100 = arith.constant 100 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca !fir.array<100xf32> {bindc_name = "x", uniq_name = "_QFtest4Ex"}
  %2 = fir.shape %c100 : (index) -> !fir.shape<1>
  %3:2 = hlfir.declare %1(%2) uniq_name("_QFtest4Ex") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
  %4 = fir.embox %3#0(%2) : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<100xf32>>
  %5 = fir.convert %4 : (!fir.box<!fir.array<100xf32>>) -> !fir.box<!fir.array<?xf32>>
  // inner() code:
  %c20 = arith.constant 20 : index
  %c10 = arith.constant 10 : index
  %c11 = arith.constant 11 : index
  %c1 = arith.constant 1 : index
  %c31 = arith.constant 31 : index
  %c21 = arith.constant 21 : index
  %100 = fir.dummy_scope : !fir.dscope
// CHECK: hlfir.declare{{.*}}uniq_name("_QFtest4FinnerEx") fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %101:2 = hlfir.declare %5 dummy_scope %100 uniq_name("_QFtest4FinnerEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %102 = fir.shape %c11 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %103 = hlfir.designate %101#0 (%c21:%c31:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %104 = hlfir.designate %101#0 (%c10:%c20:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  hlfir.assign %103 to %104 : !fir.box<!fir.array<11xf32>>, !fir.box<!fir.array<11xf32>>
  return
}

// -----

//subroutine test5
//  real :: x(100)
//  call inner(x(1:50))
//contains
//  subroutine inner(x) ! manually inlined
//    real :: x(:)
//    x(10:20) = x(21:31)
//  end subroutine inner
//end subroutine test5

// CHECK-LABEL:   func.func @_QPtest5() {
func.func @_QPtest5() {
  %c50 = arith.constant 50 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca !fir.array<100xf32> {bindc_name = "x", uniq_name = "_QFtest5Ex"}
  %2 = fir.shape %c100 : (index) -> !fir.shape<1>
  %3:2 = hlfir.declare %1(%2) uniq_name("_QFtest5Ex") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>) -> (!fir.ref<!fir.array<100xf32>>, !fir.ref<!fir.array<100xf32>>)
  %4 = fir.shape %c50 : (index) -> !fir.shape<1>
  %5 = hlfir.designate %3#0 (%c1:%c50:%c1)  shape %4 : (!fir.ref<!fir.array<100xf32>>, index, index, index, !fir.shape<1>) -> !fir.ref<!fir.array<50xf32>>
  %6 = fir.embox %5(%4) : (!fir.ref<!fir.array<50xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<50xf32>>
  %7 = fir.convert %6 : (!fir.box<!fir.array<50xf32>>) -> !fir.box<!fir.array<?xf32>>
  // inner() code:
  %c20 = arith.constant 20 : index
  %c10 = arith.constant 10 : index
  %c11 = arith.constant 11 : index
  %c31 = arith.constant 31 : index
  %c21 = arith.constant 21 : index
  %100 = fir.dummy_scope : !fir.dscope
// CHECK: hlfir.declare{{.*}}uniq_name("_QFtest5FinnerEx") fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %101:2 = hlfir.declare %7 dummy_scope %100 uniq_name("_QFtest5FinnerEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %102 = fir.shape %c11 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %103 = hlfir.designate %101#0 (%c21:%c31:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %104 = hlfir.designate %101#0 (%c10:%c20:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  hlfir.assign %103 to %104 : !fir.box<!fir.array<11xf32>>, !fir.box<!fir.array<11xf32>>
  return
}

// -----

//subroutine test6(x,k)
//  real, contiguous :: x(:)
//  call inner(x(1:k))
//contains
//  subroutine inner(x) ! manually inlined
//    real :: x(:)
//    x(10:20) = x(21:31)
//  end subroutine inner
//end subroutine test6

// CHECK-LABEL:   func.func @_QPtest6(
func.func @_QPtest6(%arg0: !fir.box<!fir.array<?xf32>> {fir.bindc_name = "x", fir.contiguous}, %arg1: !fir.ref<i32> {fir.bindc_name = "k"}) {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg1 dummy_scope %0 uniq_name("_QFtest6Ek") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %2 = fir.box_addr %arg0 : (!fir.box<!fir.array<?xf32>>) -> !fir.ref<!fir.array<?xf32>>
  %3:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
  %4 = fir.shape_shift %c1, %3#1 : (index, index) -> !fir.shapeshift<1>
  %5:2 = hlfir.declare %2(%4) dummy_scope %0 uniq_name("_QFtest6Ex") fortran_attrs<contiguous> : (!fir.ref<!fir.array<?xf32>>, !fir.shapeshift<1>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.ref<!fir.array<?xf32>>)
  %6 = fir.load %1#0 : !fir.ref<i32>
  %7 = fir.convert %6 : (i32) -> index
  %8 = arith.cmpi sgt, %7, %c0 : index
  %9 = arith.select %8, %7, %c0 : index
  %10 = fir.shape %9 : (index) -> !fir.shape<1>
  // hlfir.designate manually replaced with fir.rebox:
  %slice = fir.slice %c1, %7, %c1 : (index, index, index) -> !fir.slice<1>
  %11 = fir.rebox %5#0 [%slice] : (!fir.box<!fir.array<?xf32>>, !fir.slice<1>) -> !fir.box<!fir.array<?xf32>>
  // inner() code:
  %c20 = arith.constant 20 : index
  %c10 = arith.constant 10 : index
  %c11 = arith.constant 11 : index
  %c31 = arith.constant 31 : index
  %c21 = arith.constant 21 : index
  %100 = fir.dummy_scope : !fir.dscope
// CHECK: hlfir.declare{{.*}}uniq_name("_QFtest6FinnerEx") fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %101:2 = hlfir.declare %11 dummy_scope %100 uniq_name("_QFtest6FinnerEx") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %102 = fir.shape %c11 : (index) -> !fir.shape<1>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %103 = hlfir.designate %101#0 (%c21:%c31:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
// CHECK: hlfir.designate{{.*}}fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  %104 = hlfir.designate %101#0 (%c10:%c20:%c1)  shape %102 : (!fir.box<!fir.array<?xf32>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<11xf32>>
  hlfir.assign %103 to %104 : !fir.box<!fir.array<11xf32>>, !fir.box<!fir.array<11xf32>>
  return
}

// -----

// Make sure contiguous attribute is not set on hlfir.declare:
//subroutine test7()
//  real, pointer :: x(:)
//end subroutine test7

func.func @_QPtest7() {
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca !fir.box<!fir.ptr<!fir.array<?xf32>>> {bindc_name = "x", uniq_name = "_QFtest7Ex"}
  %2 = fir.zero_bits !fir.ptr<!fir.array<?xf32>>
  %3 = fir.shape %c0 : (index) -> !fir.shape<1>
  %4 = fir.embox %2(%3) : (!fir.ptr<!fir.array<?xf32>>, !fir.shape<1>) -> !fir.box<!fir.ptr<!fir.array<?xf32>>>
  fir.store %4 to %1 : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>
  %5:2 = hlfir.declare %1 uniq_name("_QFtest7Ex") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>) -> (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>)
  return
}
// CHECK-LABEL:   func.func @_QPtest7(
// CHECK-NOT: contiguous

// -----

// The CONTIGUOUS attribute is propagated to the associate name in
// the CLASS IS block. The elements of an array converted from
// a polymorphic box to a non-polymorphic box may be apart by more
// than the size of the declared type, so the attribute is not
// propagated to the associate name in the TYPE IS block.
// TODO: the dynamic type is t in the TYPE IS block, so the attribute
// may be propagated there too.
//module types
//  type t
//    integer :: i
//  end type t
//  type, extends(t) :: t2
//    integer :: j
//  end type t2
//end module types
//subroutine test8(x)
//  use types
//  class(t), contiguous :: x(:)
//  select type (x)
//  class is (t2)
//    x(2:3)%j = 1
//  type is (t)
//    x(2:3)%i = 2
//  end select
//end subroutine test8

// CHECK-LABEL:   func.func @_QPtest8(
func.func @_QPtest8(%arg0: !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>> {fir.bindc_name = "x", fir.contiguous}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest8Ex") fortran_attrs<contiguous> : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.dscope) -> (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>)
  fir.select_type %1#1 : !fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>> [#fir.class_is<!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>, ^bb1, #fir.type_is<!fir.type<_QMtypesTt{i:i32}>>, ^bb2, unit, ^bb3]
^bb1:  // pred: ^bb0
  %2 = fir.convert %1#1 : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>
// CHECK: hlfir.declare{{.*}}uniq_name("_QFtest8Ex") fortran_attrs<contiguous> : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>) -> (!fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>, !fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>)
  %3:2 = hlfir.declare %2 uniq_name("_QFtest8Ex") : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>) -> (!fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>, !fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>)
  %c1_i32 = arith.constant 1 : i32
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c1 = arith.constant 1 : index
  %c2_0 = arith.constant 2 : index
  %4 = fir.shape %c2_0 : (index) -> !fir.shape<1>
  %5 = hlfir.designate %3#0 (%c2:%c3:%c1)  shape %4 : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>, index, index, index, !fir.shape<1>) -> !fir.class<!fir.array<2x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>
  %6 = hlfir.designate %5{"j"}   shape %4 : (!fir.class<!fir.array<2x!fir.type<_QMtypesTt2{t:!fir.type<_QMtypesTt{i:i32}>,j:i32}>>>, !fir.shape<1>) -> !fir.box<!fir.array<2xi32>>
  hlfir.assign %c1_i32 to %6 : i32, !fir.box<!fir.array<2xi32>>
  cf.br ^bb3
^bb2:  // pred: ^bb0
  %7 = fir.convert %1#1 : (!fir.class<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>
// CHECK: hlfir.declare{{.*}}uniq_name("_QFtest8Ex") : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>)
  %8:2 = hlfir.declare %7 uniq_name("_QFtest8Ex") : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>) -> (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, !fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>)
  %c2_i32 = arith.constant 2 : i32
  %c2_1 = arith.constant 2 : index
  %c3_2 = arith.constant 3 : index
  %c1_3 = arith.constant 1 : index
  %c2_4 = arith.constant 2 : index
  %9 = fir.shape %c2_4 : (index) -> !fir.shape<1>
  %10 = hlfir.designate %8#0 (%c2_1:%c3_2:%c1_3)  shape %9 : (!fir.box<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>, index, index, index, !fir.shape<1>) -> !fir.ref<!fir.array<2x!fir.type<_QMtypesTt{i:i32}>>>
  %11 = hlfir.designate %10{"i"}   shape %9 : (!fir.ref<!fir.array<2x!fir.type<_QMtypesTt{i:i32}>>>, !fir.shape<1>) -> !fir.ref<!fir.array<2xi32>>
  hlfir.assign %c2_i32 to %11 : i32, !fir.ref<!fir.array<2xi32>>
  cf.br ^bb3
^bb3:  // 3 preds: ^bb0, ^bb1, ^bb2
  return
}

// -----

// The fir.embox makes a non-contiguous section, so the CONTIGUOUS
// attribute is propagated neither to the dummy argument of inner()
// nor to the dummy argument of inner2(), which is a section of it.
//subroutine test9()
//  real :: x(4,4)
//  call inner(x(1:4:2,:))
//contains
//  subroutine inner(x) ! manually inlined
//    real :: x(:,:)
//    call inner2(x(1:2,1))
//  end subroutine inner
//  subroutine inner2(x) ! manually inlined
//    real :: x(:)
//  end subroutine inner2
//end subroutine test9

// CHECK-LABEL:   func.func @_QPtest9() {
func.func @_QPtest9() {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca !fir.array<4x4xf32> {bindc_name = "x", uniq_name = "_QFtest9Ex"}
  %2 = fir.shape %c4, %c4 : (index, index) -> !fir.shape<2>
  %3:2 = hlfir.declare %1(%2) uniq_name("_QFtest9Ex") : (!fir.ref<!fir.array<4x4xf32>>, !fir.shape<2>) -> (!fir.ref<!fir.array<4x4xf32>>, !fir.ref<!fir.array<4x4xf32>>)
  // hlfir.designate manually replaced with fir.embox:
  %4 = fir.slice %c1, %c4, %c2, %c1, %c4, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %5 = fir.embox %3#0(%2) [%4] : (!fir.ref<!fir.array<4x4xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<2x4xf32>>
  %6 = fir.convert %5 : (!fir.box<!fir.array<2x4xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  // inner() code:
  %100 = fir.dummy_scope : !fir.dscope
// CHECK: hlfir.declare{{.*}}uniq_name("_QFtest9FinnerEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?x?xf32>>, !fir.box<!fir.array<?x?xf32>>)
  %101:2 = hlfir.declare %6 dummy_scope %100 uniq_name("_QFtest9FinnerEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?x?xf32>>, !fir.box<!fir.array<?x?xf32>>)
  // hlfir.designate manually replaced with fir.rebox:
  %102 = fir.undefined index
  %103 = fir.slice %c1, %c2, %c1, %c1, %102, %102 : (index, index, index, index, index, index) -> !fir.slice<2>
  %104 = fir.rebox %101#0 [%103] : (!fir.box<!fir.array<?x?xf32>>, !fir.slice<2>) -> !fir.box<!fir.array<2xf32>>
  %105 = fir.convert %104 : (!fir.box<!fir.array<2xf32>>) -> !fir.box<!fir.array<?xf32>>
  // inner2() code:
  %200 = fir.dummy_scope : !fir.dscope
// CHECK: hlfir.declare{{.*}}uniq_name("_QFtest9Finner2Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  %201:2 = hlfir.declare %105 dummy_scope %200 uniq_name("_QFtest9Finner2Ex") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  return
}
