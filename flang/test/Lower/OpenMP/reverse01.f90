! Lowering of the REVERSE construct to omp.canonical_loop and omp.reverse.

! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 -o - %s | FileCheck %s

! Without the directive the loop runs i = 1, 4, 7, 10. The canonical loop
! computes i from the logical iteration number in that order, and omp.reverse
! executes the logical iterations in the order 3, 2, 1, 0.
subroutine reverse_loop(a)
  integer :: a(10), i
  !$omp reverse
  do i = 1, 10, 3
    a(i) = i
  end do
  !$omp end reverse
end subroutine

! CHECK-LABEL: func.func @_QPreverse_loop(
! CHECK:         %[[I:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFreverse_loopEi")
! CHECK-DAG:     %[[LB:.*]] = arith.constant 1 : i32
! CHECK-DAG:     %[[STEP:.*]] = arith.constant 3 : i32
! CHECK-DAG:     %[[TC:.*]] = arith.constant 4 : i32
! CHECK:         %[[CLI:.*]] = omp.new_cli
! CHECK:         omp.canonical_loop(%[[CLI]]) %[[IV:.*]] : i32 in range(%[[TC]]) {
! CHECK:           %[[OFFSET:.*]] = arith.muli %[[IV]], %[[STEP]] : i32
! CHECK:           %[[VAL:.*]] = arith.addi %[[LB]], %[[OFFSET]] : i32
! CHECK:           hlfir.assign %[[VAL]] to %[[I]]#0 : i32, !fir.ref<i32>
! CHECK:           omp.terminator
! CHECK:         }
! CHECK-NEXT:    %[[REVERSED:.*]] = omp.new_cli
! CHECK-NEXT:    omp.reverse (%[[REVERSED]]) <- (%[[CLI]])
! CHECK-NEXT:    return


! REVERSE affects only the outermost loop. The inner loop stays a DO loop in
! the body of the reversed loop.
subroutine reverse_outer(a, n, m)
  integer :: n, m, a(n, m), i, j
  !$omp reverse
  do i = 1, n
    do j = 1, m
      a(i, j) = i + j
    end do
  end do
end subroutine

! CHECK-LABEL: func.func @_QPreverse_outer(
! CHECK:         %[[CLI:.*]] = omp.new_cli
! CHECK:         omp.canonical_loop(%[[CLI]]) %{{.*}} : i32 in range(%{{.*}}) {
! CHECK:           fir.do_loop
! CHECK:           omp.terminator
! CHECK:         }
! CHECK-NEXT:    %[[REVERSED:.*]] = omp.new_cli
! CHECK-NEXT:    omp.reverse (%[[REVERSED]]) <- (%[[CLI]])
! CHECK-NEXT:    return
