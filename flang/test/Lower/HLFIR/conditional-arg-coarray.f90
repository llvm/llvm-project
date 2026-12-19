! Test lowering of conditional arguments (F2023 R1526 to R1528) with a
! consequent-arg that is a coarray without cosubscripts. Such a consequent-arg
! is the object on the executing image (F2023 5.4.7 p7).
! RUN: %flang_fc1 -emit-hlfir -fcoarray -o - %s | FileCheck %s

module m
  implicit none
  integer :: c[*], d[*]
  integer :: a(2)[*], b(2)[*]
  interface
    subroutine takes_int_inout(x)
      integer, intent(inout) :: x
    end subroutine
  end interface
end module

! Lowering keeps a descriptor for a coarray. The chain yields the address of
! the object that the descriptor addresses.
! CHECK-LABEL: func.func @_QPtest_scalar(
subroutine test_scalar(flag)
  use m
  logical :: flag
  ! CHECK-DAG: %[[C:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QMmEc")
  ! CHECK-DAG: %[[D:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QMmEd")

  call takes_int_inout((flag ? c : d))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   %[[C_BOX:.*]] = fir.load %[[C]]#0 : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  ! CHECK:   %[[C_ADDR:.*]] = fir.box_addr %[[C_BOX]] : (!fir.box<!fir.heap<i32>, corank:1>) -> !fir.heap<i32>
  ! CHECK:   %[[C_REF:.*]] = fir.convert %[[C_ADDR]] : (!fir.heap<i32>) -> !fir.ref<i32>
  ! CHECK:   fir.result %[[C_REF]] : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   %[[D_BOX:.*]] = fir.load %[[D]]#0 : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
  ! CHECK:   %[[D_ADDR:.*]] = fir.box_addr %[[D_BOX]] : (!fir.box<!fir.heap<i32>, corank:1>) -> !fir.heap<i32>
  ! CHECK:   %[[D_REF:.*]] = fir.convert %[[D_ADDR]] : (!fir.heap<i32>) -> !fir.ref<i32>
  ! CHECK:   fir.result %[[D_REF]] : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int_inout(%[[VAR]]#0)
end subroutine

! An element of a coarray is a coarray too (F2023 5.4.7 p8).
! CHECK-LABEL: func.func @_QPtest_element(
subroutine test_element(flag)
  use m
  logical :: flag
  ! CHECK-DAG: %[[A:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QMmEa")
  ! CHECK-DAG: %[[B:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QMmEb")

  call takes_int_inout((flag ? a(1) : b(1)))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   %[[A_BOX:.*]] = fir.load %[[A]]#0
  ! CHECK:   %[[A_ELEMENT:.*]] = hlfir.designate %[[A_BOX]] (%{{.*}})
  ! CHECK:   fir.result %[[A_ELEMENT]] : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   %[[B_BOX:.*]] = fir.load %[[B]]#0
  ! CHECK:   %[[B_ELEMENT:.*]] = hlfir.designate %[[B_BOX]] (%{{.*}})
  ! CHECK:   fir.result %[[B_ELEMENT]] : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPtakes_int_inout(%[[VAR]]#0)
end subroutine
