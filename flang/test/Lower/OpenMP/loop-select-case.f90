! Test that a structured SELECT CASE construct in the body of an OpenMP loop
! is lowered in an scf.execute_region inside the omp.loop_nest.
! RUN: bbc -fopenmp -emit-hlfir %s -o - | FileCheck %s

subroutine select_in_loop(a, n)
  integer :: n, a(n), i
  !$omp parallel do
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
! CHECK:         omp.loop_nest (%{{.*}}) : i32 = (%{{.*}}) to (%{{.*}}) inclusive step (%{{.*}}) {
! CHECK:           scf.execute_region {
! CHECK:             fir.select_case %{{.*}} : i32 [#fir.point, %{{.*}}, ^{{.*}}, #fir.interval, %{{.*}}, %{{.*}}, ^{{.*}}, unit, ^{{.*}}]
! CHECK:             scf.yield
! CHECK:           }
! CHECK:           omp.yield
! CHECK:         }
