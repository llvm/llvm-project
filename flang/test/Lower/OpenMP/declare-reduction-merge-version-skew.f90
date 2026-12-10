! RUN: rm -rf %t && split-file %s %t && cd %t
! RUN: %flang_fc1 -fopenmp vs_base_v1.f90
! RUN: %flang_fc1 -fhermetic-module-files -fopenmp vs_facade_a.f90
! RUN: %flang_fc1 -fopenmp vs_base_v2.f90
! RUN: %flang_fc1 -fhermetic-module-files -fopenmp vs_facade_b.f90
! RUN: not %flang_fc1 -fsyntax-only -fopenmp vs_use.f90 2>&1 | FileCheck --check-prefix=ERROR vs_use.f90

!--- vs_base_v1.f90
module vs_base
  implicit none
  interface operator(.myop.)
    module procedure vs_f
  end interface
  !$omp declare reduction(.myop.:integer:omp_out=omp_out+omp_in) &
  !$omp   initializer(omp_priv=0)
contains
  integer function vs_f(x, y)
    integer, intent(in) :: x, y
    vs_f = x + y
  end function
end module

!--- vs_facade_a.f90
module vs_facade_a
  use vs_base
end module

!--- vs_base_v2.f90
module vs_base
  implicit none
  interface operator(.myop.)
    module procedure vs_f
  end interface
  !$omp declare reduction(.myop.:integer:omp_out=omp_out*omp_in) &
  !$omp   initializer(omp_priv=1)
contains
  integer function vs_f(x, y)
    integer, intent(in) :: x, y
    vs_f = x * y
  end function
end module

!--- vs_facade_b.f90
module vs_facade_b
  use vs_base
end module

!--- vs_use.f90
program main
  use vs_facade_a
  use vs_facade_b
  integer :: x, i
  x = 1
!ERROR: The reduction for 'x' is ambiguous: more than one user-defined reduction for its type is accessible.
  !$omp parallel do reduction(.myop.:x)
  do i = 1, 5
    x = x + i
  end do
  print *, x
end program
