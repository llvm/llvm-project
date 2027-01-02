!RUN: rm -rf %t && split-file %s %t && cd %t
!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 m.f90
!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 px.f90
!RUN: %flang_fc1 -fdebug-dump-symbols -fopenmp -fopenmp-version=60 p.f90 2>&1 | FileCheck p.f90
!RUN: %flang_fc1 -fsyntax-only p.f90

!Extra check: that p.f90 compiles ok without -fopenmp.

!--- m.f90
module m
  type :: t1
    integer :: v = 0
  end type
  !$omp declare reduction(adder : t1 : omp_out%v = omp_out%v + omp_in%v) &
  !$omp   initializer(omp_priv = omp_orig)
end module

!--- px.f90
module px
  use m
end module

!--- p.f90
!Check that importing the same reduction via two USE paths with one path
!renaming the type works correctly.

!CHECK: MainProgram scope
!CHECK: adder: UserReductionDetails TYPE(t1) TYPE(u1)
program p
  use m, only: u1 => t1
  use px
  type(u1) :: x
  integer :: i
  x%v = 0
  !$omp parallel do reduction(adder : x)
  do i = 1, 10
    x%v = x%v + i
  end do
  print *, x%v
end program

