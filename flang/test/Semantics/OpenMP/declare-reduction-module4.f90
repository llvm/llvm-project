!RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 %s -o - | FileCheck %s

!Check that the reduction has been materialized correctly.

!CHECK: omp.declare_reduction @"_QQMcdefsop.+_byref_rec__QMcdefsTt"

module cdefs
  type :: t
    integer :: v = 0
  end type
  !$omp declare reduction(+ : t : omp_out%v = omp_out%v + omp_in%v) initializer(omp_priv = t(0))
end module
program cuser
  use cdefs, u => t
  type(u) :: x
  integer :: i
  x%v = 0
  !$omp parallel do reduction(+ : x)
  do i = 1, 10
    x%v = x%v + i
  end do
  print *, x%v
end program
