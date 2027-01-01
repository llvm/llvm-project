! Test lowering of COPYPRIVATE with named COMMON blocks: every member of each
! block and every other list item must be copied, in any order.
! RUN: %flang_fc1 -emit-hlfir -fopenmp -o - %s | FileCheck %s

subroutine variable_after_common()
  integer :: i
  real :: r
  double precision :: d
  common /blk/ i, r
  !$omp threadprivate(/blk/)

  !$omp parallel private(d)
  !$omp single
  i = 1
  r = 2.0
  d = 3.0d0
  !$omp end single copyprivate(/blk/, d)
  !$omp end parallel
end subroutine
! CHECK-LABEL: func.func @_QPvariable_after_common()
! CHECK:         omp.parallel
! CHECK-DAG:       %[[I:.*]]:2 = hlfir.declare {{.*}} uniq_name("_QFvariable_after_commonEi")
! CHECK-DAG:       %[[R:.*]]:2 = hlfir.declare {{.*}} uniq_name("_QFvariable_after_commonEr")
! CHECK-DAG:       %[[D:.*]]:2 = hlfir.declare {{.*}} uniq_name("_QFvariable_after_commonEd")
! CHECK:           omp.single copyprivate(
! CHECK-SAME:        %[[I]]#0 -> @_copy_ref_i32 : !fir.ref<i32>,
! CHECK-SAME:        %[[R]]#0 -> @_copy_ref_f32 : !fir.ref<f32>,
! CHECK-SAME:        %[[D]]#0 -> @_copy_ref_f64 : !fir.ref<f64>) {

subroutine two_commons()
  integer(2) :: before
  integer(8) :: after
  integer :: i
  real :: r
  common /blk1/ i
  common /blk2/ r
  !$omp threadprivate(/blk1/, /blk2/)

  !$omp parallel private(before, after)
  !$omp single
  before = 1_2
  i = 2
  r = 3.0
  after = 4_8
  !$omp end single copyprivate(before, /blk1/, /blk2/, after)
  !$omp end parallel
end subroutine
! CHECK-LABEL: func.func @_QPtwo_commons()
! CHECK:         omp.parallel
! CHECK-DAG:       %[[BEFORE:.*]]:2 = hlfir.declare {{.*}} uniq_name("_QFtwo_commonsEbefore")
! CHECK-DAG:       %[[I:.*]]:2 = hlfir.declare {{.*}} uniq_name("_QFtwo_commonsEi")
! CHECK-DAG:       %[[R:.*]]:2 = hlfir.declare {{.*}} uniq_name("_QFtwo_commonsEr")
! CHECK-DAG:       %[[AFTER:.*]]:2 = hlfir.declare {{.*}} uniq_name("_QFtwo_commonsEafter")
! CHECK:           omp.single copyprivate(
! CHECK-SAME:        %[[BEFORE]]#0 -> @_copy_ref_i16 : !fir.ref<i16>,
! CHECK-SAME:        %[[I]]#0 -> @_copy_ref_i32 : !fir.ref<i32>,
! CHECK-SAME:        %[[R]]#0 -> @_copy_ref_f32 : !fir.ref<f32>,
! CHECK-SAME:        %[[AFTER]]#0 -> @_copy_ref_i64 : !fir.ref<i64>) {
