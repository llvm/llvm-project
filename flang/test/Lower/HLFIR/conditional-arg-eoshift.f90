! Test EOSHIFT with a conditional argument (F2023 R1526) as BOUNDARY=. The
! simplification of hlfir.eoshift asks whether BOUNDARY= may be absent, and
! the declaration of the chosen consequent-arg tells it that it can't be.
! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck %s
! RUN: %flang_fc1 -emit-hlfir -o - %s | fir-opt --simplify-hlfir-intrinsics | FileCheck %s --check-prefix=SIMPLIFIED

! CHECK-LABEL: func.func @_QPtest_boundary(
! SIMPLIFIED-LABEL: func.func @_QPtest_boundary(
subroutine test_boundary(flag, v, r, b1, b2)
  logical :: flag
  integer :: v(6), r(6), b1, b2

  r = eoshift(v, 2, boundary=(flag ? b1 : b2))
  ! CHECK: %[[ADDR:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK: %[[VAR:.*]]:2 = hlfir.declare %[[ADDR]] uniq_name(".cond.arg") :
  ! CHECK: hlfir.eoshift %{{.*}} %{{.*}} boundary %[[VAR]]#0 :

  ! The inlined EOSHIFT reads the boundary value without a presence test.
  ! SIMPLIFIED: %[[VAR:.*]]:2 = hlfir.declare %{{.*}} uniq_name(".cond.arg") :
  ! SIMPLIFIED-NOT: fir.is_present
  ! SIMPLIFIED: %[[BOUNDARY:.*]] = fir.load %[[VAR]]#0 : !fir.ref<i32>
  ! SIMPLIFIED-NOT: fir.is_present
  ! SIMPLIFIED: hlfir.assign %[[BOUNDARY]] to %{{.*}} : i32, !fir.ref<i32>
end subroutine
