! Test ATOMIC UPDATE with conditional arguments (F2023 R1526) in the atomic
! variable and in the update expression. Lowering looks up each subexpression
! of the statement in a map whose key is the atomic variable, which hashes and
! compares the conditional arguments. The second RUN line checks that the
! passes after lowering accept the result.
! RUN: %flang_fc1 -emit-hlfir -fopenmp -o - %s | FileCheck %s
! RUN: %flang_fc1 -emit-llvm -fopenmp -o /dev/null %s

! CHECK-LABEL: func.func @_QPtest_atomic_update(
subroutine test_atomic_update(flag, a, i, j, k)
  interface
    pure integer function idx(n)
      integer, intent(in) :: n
    end function
  end interface
  logical :: flag
  integer :: a(10), i, j, k
  ! CHECK-DAG: %[[A:.*]]:2 = hlfir.declare {{.*}}test_atomic_updateEa"
  ! CHECK-DAG: %[[I:.*]]:2 = hlfir.declare {{.*}}test_atomic_updateEi"
  ! CHECK-DAG: %[[J:.*]]:2 = hlfir.declare {{.*}}test_atomic_updateEj"
  ! CHECK-DAG: %[[K:.*]]:2 = hlfir.declare {{.*}}test_atomic_updateEk"

  !$omp atomic update
  a(idx((flag ? i : j))) = a(idx((flag ? i : j))) + a(idx((flag ? i : k)))
  ! The reference on the right-hand side that is the same expression as the
  ! atomic variable isn't evaluated again.
  ! CHECK: %[[ADDR1:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[I]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[J]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR1:.*]]:2 = hlfir.declare %[[ADDR1]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPidx(%[[VAR1]]#0)
  ! CHECK: %[[X:.*]] = hlfir.designate %[[A]]#0 (%{{.*}})
  ! The other reference differs in a consequent-arg.
  ! CHECK: %[[ADDR2:.*]] = fir.if %{{.*}} -> (!fir.ref<i32>) {
  ! CHECK:   fir.result %[[I]]#0 : !fir.ref<i32>
  ! CHECK: } else {
  ! CHECK:   fir.result %[[K]]#0 : !fir.ref<i32>
  ! CHECK: }
  ! CHECK: %[[VAR2:.*]]:2 = hlfir.declare %[[ADDR2]] uniq_name(".cond.arg") :
  ! CHECK: fir.call @_QPidx(%[[VAR2]]#0)
  ! CHECK-NOT: fir.if
  ! CHECK: omp.atomic.update %[[X]] : !fir.ref<i32> {
end subroutine
