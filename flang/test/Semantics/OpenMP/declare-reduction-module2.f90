!RUN: rm -rf %t && split-file %s %t && cd %t
!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 m1.f90
!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 m2.f90
!RUN: %flang_fc1 -fdebug-dump-symbols -fopenmp -fopenmp-version=60 p8x.f90 2>&1 | FileCheck p8x.f90

!Check that reduction details from different modules are merged correctly.

!--- m1.f90
module op_m1
  type :: t1
    integer :: v = 0
  end type
  !$omp declare reduction(+ : t1 : omp_out%v = omp_out%v + omp_in%v) initializer(omp_priv = t1(0))
end module

!--- m2.f90
module op_m2
  type :: t2
    integer :: v = 0
  end type
  type :: t3
    integer :: v = 0
  end type
  !$omp declare reduction(+ : t2 : omp_out%v = omp_out%v + omp_in%v) initializer(omp_priv = t2(0))
  !$omp declare reduction(+ : t3 : omp_out%v = omp_out%v + omp_in%v) initializer(omp_priv = t3(0))
end module

!--- p8x.f90
!Check that reduction for t3 is not imported.
!CHECK: MainProgram scope
!CHECK: op.+: UserReductionDetails TYPE(t1) TYPE(t2){{$}}
program p8x
  use op_m1
  use op_m2, only: t2
  type(t1) :: x
  integer :: i
  x = t1(0)
  !$omp parallel do reduction(+ : x)
  do i = 1, 10
    x%v = x%v + i
  end do
  print *, x%v
end program

