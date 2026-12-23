! Test that a structured SELECT CASE construct in the body of an OpenACC loop
! is lowered in an scf.execute_region inside the acc.loop, which keeps its
! bounds.
! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s

subroutine select_in_loop(a, n)
  integer :: n, a(n), i
  !$acc parallel loop copy(a)
  do i = 1, n
    select case (a(i))
    case (1)
      a(i) = 0
    case (3:5)
      a(i) = 2
    case default
      a(i) = 1
    end select
  end do
end subroutine

! CHECK-LABEL: func.func @_QPselect_in_loop
! CHECK:         acc.loop combined(parallel) {{.*}} control(%{{.*}} : i32) = (%{{.*}} : i32) to (%{{.*}} : i32) step (%{{.*}} : i32) {
! CHECK:           scf.execute_region {
! CHECK:             fir.select_case %{{.*}} : i32 [#fir.point, %{{.*}}, ^{{.*}}, #fir.interval, %{{.*}}, %{{.*}}, ^{{.*}}, unit, ^{{.*}}]
! CHECK:             scf.yield
! CHECK:           }
! CHECK:           acc.yield
! CHECK:         }
